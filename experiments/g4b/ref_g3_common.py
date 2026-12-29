"""Shared Form-S operator, Schmidt spectrum, data, and training utilities for G3."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import torch

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)

from ref_g1_models import FormS, normalize_rows  # noqa: E402


# ---------------------------------------------------------------------------
# stdout tee
# ---------------------------------------------------------------------------

class Tee:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.file = open(path, "w", encoding="utf-8")
        self._stdout = sys.stdout
        sys.stdout = self

    def write(self, data):
        self._stdout.write(data)
        self.file.write(data)
        self.file.flush()

    def flush(self):
        self._stdout.flush()
        self.file.flush()

    def close(self):
        if sys.stdout is self:
            sys.stdout = self._stdout
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def setup_script(log_path: str) -> Tee:
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    np.set_printoptions(precision=12, linewidth=140)
    torch.set_printoptions(precision=12, sci_mode=True, linewidth=140)
    return Tee(log_path)


def seed_all(seed: int) -> None:
    np.random.seed(int(seed) % (2**32 - 1))
    torch.manual_seed(int(seed) % (2**32 - 1))


def parse_quick() -> bool:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    return bool(p.parse_args().quick)


# ---------------------------------------------------------------------------
# Form-S helpers
# ---------------------------------------------------------------------------

def chi_list_for(K: int, chi: int) -> list[int]:
    return [1] + [int(chi)] * K


def make_form_s(K: int, d: int, chi: int, q: int, m: int) -> FormS:
    return FormS(K, d, chi_list_for(K, chi), q, m)


def last_T_truncated(Tk: torch.Tensor, chi_in: int, d: int, q: int, m: int) -> torch.Tensor:
    return Tk[: m * q, :].reshape(m, q, chi_in, d)


def T_as_site(Tk: torch.Tensor, chi_out: int, chi_in: int, d: int, q: int) -> torch.Tensor:
    return Tk.reshape(chi_out, q, chi_in, d)


def get_site_T(
    T_list: list[torch.Tensor],
    chi_list: list[int],
    q: int,
    m: int,
    d: int,
    k: int,
    K: int,
) -> torch.Tensor:
    chi_in = chi_list[k]
    if k == K - 1:
        return last_T_truncated(T_list[k], chi_in, d, q, m)
    chi_out = chi_list[k + 1]
    return T_as_site(T_list[k], chi_out, chi_in, d, q)


def build_E_from_T(
    T_list: list[torch.Tensor],
    chi_list: list[int],
    q: int,
    m: int,
    d: int,
) -> torch.Tensor:
    """Dense operator E on R^{d^K} with G = w^T E w, w = u_1 x ... x u_K."""
    K = len(T_list)
    W = torch.ones((1, 1, 1, 1), dtype=torch.float64)
    phys = 1
    for k in range(K):
        Tk = get_site_T(T_list, chi_list, q, m, d, k, K)
        chi_out = Tk.shape[0]
        W_new = torch.einsum("pqai,abxy,rqbj->pxiryj", Tk, W, Tk)
        phys = phys * d
        W = W_new.reshape(chi_out, phys, chi_out, phys).permute(0, 2, 1, 3).contiguous()
    E = torch.einsum("aaIJ->IJ", W)
    E = 0.5 * (E + E.T)
    return E


def build_E_from_model(model: FormS) -> torch.Tensor:
    T_list = model.get_T_list()
    return build_E_from_T(T_list, model.chi_list, model.q, model.m, model.d)


def G_from_E(E: torch.Tensor, u_list: list[torch.Tensor]) -> torch.Tensor:
    B = u_list[0].shape[0]
    w = u_list[0]
    for k in range(1, len(u_list)):
        w = torch.einsum("bi,bj->bij", w, u_list[k]).reshape(B, -1)
    return (w.matmul(E) * w).sum(dim=-1)


def G_from_E_indexed(E: torch.Tensor, U: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    K = idx.shape[1]
    u_list = [U[idx[:, k]] for k in range(K)]
    return G_from_E(E, u_list)


def unfold_operator(E: torch.Tensor, K: int, d: int, cut: int) -> torch.Tensor:
    """Reshape E to matrix with rows (i_1..i_cut, j_1..j_cut). cut is 1-indexed k."""
    t = E.reshape((d,) * (2 * K))
    il = list(range(0, cut))
    ir = list(range(cut, K))
    jl = list(range(K, K + cut))
    jr = list(range(K + cut, 2 * K))
    t = t.permute(*(il + jl + ir + jr))
    left = d ** cut
    right = d ** (K - cut)
    return t.reshape(left * left, right * right).contiguous()


def fold_operator(M: torch.Tensor, K: int, d: int, cut: int) -> torch.Tensor:
    left = d ** cut
    right = d ** (K - cut)
    t = M.reshape((d,) * cut + (d,) * cut + (d,) * (K - cut) + (d,) * (K - cut))
    n_il = cut
    n_jl = cut
    n_ir = K - cut
    il = list(range(0, n_il))
    jl = list(range(n_il, n_il + n_jl))
    ir = list(range(n_il + n_jl, n_il + n_jl + n_ir))
    jr = list(range(n_il + n_jl + n_ir, 2 * K))
    order = il + ir + jl + jr
    inv = [0] * (2 * K)
    for new_ax, old_ax in enumerate(order):
        inv[old_ax] = new_ax
    t = t.permute(*order)
    D = d ** K
    return t.reshape(D, D).contiguous()


def kron_all(mats: list[torch.Tensor]) -> torch.Tensor:
    out = mats[0]
    for m in mats[1:]:
        out = torch.kron(out, m)
    return out


def matrix_sqrt_psd(A: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    A = 0.5 * (A + A.T)
    if eps:
        A = A + eps * torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
    w, Q = torch.linalg.eigh(A)
    w = w.clamp_min(0.0)
    return (Q * w.sqrt()) @ Q.T


def matrix_invsqrt_psd(A: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    A = 0.5 * (A + A.T) + eps * torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
    w, Q = torch.linalg.eigh(A)
    w = w.clamp_min(1e-30)
    return (Q * (w.rsqrt())) @ Q.T


def weight_operator(E: torch.Tensor, rhos: list[torch.Tensor]) -> torch.Tensor:
    sq = [matrix_sqrt_psd(rho) for rho in rhos]
    A = kron_all(sq)
    Et = A @ E @ A
    return 0.5 * (Et + Et.T)


def unweight_truncated(Et_r: torch.Tensor, rhos: list[torch.Tensor], eps: float = 1e-6) -> torch.Tensor:
    invsq = [matrix_invsqrt_psd(rho, eps=eps) for rho in rhos]
    A = kron_all(invsq)
    E = A @ Et_r @ A
    return 0.5 * (E + E.T)


# ---------------------------------------------------------------------------
# Spectra
# ---------------------------------------------------------------------------

def _p_from_s2(s2: torch.Tensor) -> torch.Tensor:
    s2 = s2.clamp_min(0.0)
    tot = s2.sum()
    p = s2 / tot.clamp_min(1e-30)
    zero = (tot <= 0.0).to(dtype=s2.dtype)
    if p.numel() == 0:
        return p
    p = p * (1.0 - zero)
    p0 = p[0] + zero
    if p.numel() == 1:
        return p0.reshape_as(p)
    return torch.cat([p0.reshape(1), p[1:]], dim=0)


def entropy_from_p(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp_min(0.0)
    tot = p.sum().clamp_min(1e-30)
    p = p / tot
    logp = torch.where(p > 0.0, p.log(), torch.zeros_like(p))
    return -(p * logp).sum()


def purity_from_unfold(M: torch.Tensor) -> torch.Tensor:
    fro2 = (M * M).sum()
    gram_f2 = (M @ M.T).pow(2).sum()
    return gram_f2 / (fro2 * fro2).clamp_min(1e-30)


def purity_from_svd_s(s: torch.Tensor) -> torch.Tensor:
    s2 = s * s
    tot = s2.sum().clamp_min(1e-30)
    p = s2 / tot
    return (p * p).sum()


def spectrum_from_unfold(M: torch.Tensor) -> dict:
    s = torch.linalg.svdvals(M)
    s2 = s * s
    p = _p_from_s2(s2)
    pur_svd = (p * p).sum()
    pur_ns = purity_from_unfold(M)
    S = entropy_from_p(p)
    fro = M.norm()
    p1 = p[0] if p.numel() else torch.tensor(1.0, dtype=torch.float64)
    return {
        "s": s,
        "p": p,
        "S": S,
        "p1": p1,
        "purity_svd": pur_svd,
        "purity_nosvd": pur_ns,
        "renyi2": -pur_ns.clamp(min=1e-30).log(),
        "fro": fro,
    }


def spectrum_at_cut(E: torch.Tensor, K: int, d: int, cut: int) -> dict:
    M = unfold_operator(E, K, d, cut)
    out = spectrum_from_unfold(M)
    out["M"] = M
    return out


def truncate_unfold(M: torch.Tensor, r: int) -> torch.Tensor:
    U, s, Vh = torch.linalg.svd(M, full_matrices=False)
    r = min(int(r), s.numel())
    return (U[:, :r] * s[:r]) @ Vh[:r, :]


def rank1_approx_E(E: torch.Tensor, K: int, d: int, cut: int) -> tuple[torch.Tensor, dict]:
    spec = spectrum_at_cut(E, K, d, cut)
    M1 = truncate_unfold(spec["M"], 1)
    E1 = fold_operator(M1, K, d, cut)
    E1 = 0.5 * (E1 + E1.T)
    return E1, spec


def truncate_E_rank(E: torch.Tensor, K: int, d: int, cut: int, r: int) -> torch.Tensor:
    M = unfold_operator(E, K, d, cut)
    Mr = truncate_unfold(M, r)
    Er = fold_operator(Mr, K, d, cut)
    return 0.5 * (Er + Er.T)


def all_cut_spectra(E: torch.Tensor, K: int, d: int) -> list[dict]:
    return [spectrum_at_cut(E, K, d, k) for k in range(1, K)]


def renyi2_sum_unweighted(E: torch.Tensor, K: int, d: int) -> torch.Tensor:
    acc = E.sum() * 0.0
    for k in range(1, K):
        M = unfold_operator(E, K, d, k)
        pur = purity_from_unfold(M)
        acc = acc + (-pur.clamp(min=1e-30).log())
    return acc


# ---------------------------------------------------------------------------
# Efficient Gram-matrix spectra (no dense E)
# ---------------------------------------------------------------------------

def _physical_C(Tk: torch.Tensor, rho: Optional[torch.Tensor]) -> torch.Tensor:
    """C[α,μ,a,α',μ',a'] = sum_{i,i'} T[α,μ,a,i] rho[i,i'] T[α',μ',a',i']."""
    if rho is None:
        return torch.einsum("oqai,prbi->oqaprb", Tk, Tk)
    return torch.einsum("oqai,ij,prbj->oqaprb", Tk, rho, Tk)


def _gram_update_left(S: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    # S[a_in, b_in, ap_in, bp_in]; C[α, μ, a_in, αp, μp, ap_in]
    # out[α, β, αp, βp]
    return torch.einsum("ABCD,xQAyRC,zQBwRD->xzyw", S, C, C)


def _gram_update_right(Q: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    # Q[α, β, αp, βp]; C[α, μ, a_in, αp, μp, ap_in]
    # out[a_in, b_in, ap_in, bp_in]
    return torch.einsum("WXYZ,WmaYnc,XmbZnd->abcd", Q, C, C)


def gram_GL_GR(
    T_list: list[torch.Tensor],
    chi_list: list[int],
    q: int,
    m: int,
    d: int,
    cut: int,
    rhos: Optional[list[Optional[torch.Tensor]]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Left/right operator-block Grams at 1-based cut, each (chi,chi,chi,chi)."""
    K = len(T_list)
    sites = []
    for k in range(K):
        sites.append(get_site_T(T_list, chi_list, q, m, d, k, K))
    if rhos is None:
        rhos = [None] * K

    S = torch.ones((1, 1, 1, 1), dtype=torch.float64)
    for k in range(cut):
        C = _physical_C(sites[k], rhos[k])
        S = _gram_update_left(S, C)

    chi_last = sites[-1].shape[0]
    Q = torch.zeros((chi_last, chi_last, chi_last, chi_last), dtype=torch.float64)
    for a in range(chi_last):
        for ap in range(chi_last):
            Q[a, a, ap, ap] = 1.0
    for k in range(K - 1, cut - 1, -1):
        C = _physical_C(sites[k], rhos[k])
        Q = _gram_update_right(Q, C)
    return S, Q


def _flatten_gram(G4: torch.Tensor) -> torch.Tensor:
    c = G4.shape[0]
    return G4.reshape(c * c, c * c)


def purity_from_grams(GL4: torch.Tensor, GR4: torch.Tensor) -> torch.Tensor:
    GL = 0.5 * (_flatten_gram(GL4) + _flatten_gram(GL4).T)
    GR = 0.5 * (_flatten_gram(GR4) + _flatten_gram(GR4).T)
    M = GL @ GR
    tr1 = torch.trace(M)
    tr2 = torch.trace(M @ M)
    return tr2 / (tr1 * tr1).clamp_min(1e-30)


def spectrum_from_grams(GL4: torch.Tensor, GR4: torch.Tensor) -> dict:
    GL = 0.5 * (_flatten_gram(GL4) + _flatten_gram(GL4).T)
    GR = 0.5 * (_flatten_gram(GR4) + _flatten_gram(GR4).T)
    wl, Ql = torch.linalg.eigh(GL)
    wl = wl.clamp_min(0.0)
    GLh = (Ql * wl.sqrt()) @ Ql.T
    mid = GLh @ GR @ GLh
    mid = 0.5 * (mid + mid.T)
    lam = torch.linalg.eigvalsh(mid).flip(0).clamp_min(0.0)
    p = _p_from_s2(lam)
    S = entropy_from_p(p)
    pur = (p * p).sum()
    return {
        "s2": lam,
        "p": p,
        "S": S,
        "p1": p[0],
        "purity": pur,
        "renyi2": -pur.clamp(min=1e-30).log(),
        "fro2": lam.sum(),
    }


def efficient_spectrum_at_cut(
    model: FormS,
    cut: int,
    rhos: Optional[list[Optional[torch.Tensor]]] = None,
) -> dict:
    T_list = model.get_T_list()
    GL, GR = gram_GL_GR(
        T_list, model.chi_list, model.q, model.m, model.d, cut, rhos=rhos
    )
    return spectrum_from_grams(GL, GR)


def efficient_renyi2_sum(model: FormS) -> torch.Tensor:
    T_list = model.get_T_list()
    K = model.K
    d = model.d
    q = model.q
    m = model.m
    chi_list = model.chi_list
    Cs = []
    for k in range(K):
        Tk = get_site_T(T_list, chi_list, q, m, d, k, K)
        Cs.append(_physical_C(Tk, None))
    S = torch.ones((1, 1, 1, 1), dtype=torch.float64)
    lefts = [S]
    for k in range(K):
        S = _gram_update_left(S, Cs[k])
        lefts.append(S)
    chi_last = Cs[-1].shape[0]
    Q = torch.zeros((chi_last, chi_last, chi_last, chi_last), dtype=torch.float64)
    eye = torch.eye(chi_last, dtype=torch.float64)
    Q = torch.einsum("ab,cd->abcd", eye, eye)
    rights = [None] * (K + 1)
    rights[K] = Q
    for k in range(K - 1, -1, -1):
        Q = _gram_update_right(Q, Cs[k])
        rights[k] = Q
    acc = T_list[0].reshape(-1)[0] * 0.0
    for cut in range(1, K):
        pur = purity_from_grams(lefts[cut], rights[cut])
        acc = acc + (-pur.clamp(min=1e-30).log())
    return acc


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

RULE_NAMES_HARD = ("R1", "R2", "R3", "R4", "R4p")
LAMBDAS = (0.25, 0.5, 0.75)
SOFT_NAMES = tuple(f"L{lam}" for lam in LAMBDAS)
ALL_RULES = RULE_NAMES_HARD + SOFT_NAMES

SEPARABLE_CUTS = {
    "R1": {2},
    "R2": set(),
    "R3": {1},
    "R4": set(),
    "R4p": {2},
}


def _as_np_bool_to_float(mask: np.ndarray) -> np.ndarray:
    return mask.astype(np.float64)


def target_from_classes(rule: str, classes_idx: np.ndarray, lam: float = 0.0) -> np.ndarray:
    c = classes_idx
    same12 = c[:, 0] == c[:, 1]
    same23 = c[:, 1] == c[:, 2]
    same34 = c[:, 2] == c[:, 3]
    same14 = c[:, 0] == c[:, 3]
    r1 = _as_np_bool_to_float(same12 & same34)
    r2 = _as_np_bool_to_float(same12 & same23 & same34)
    r3 = _as_np_bool_to_float((c[:, 0] == 0) & same23 & same34)
    r4 = _as_np_bool_to_float(same14 & same23)
    if rule == "R1":
        return r1
    if rule == "R2":
        return r2
    if rule == "R3":
        return r3
    if rule in ("R4", "R4p"):
        return r4
    if rule.startswith("L"):
        return (1.0 - lam) * r1 + lam * r2
    raise ValueError(rule)


def permute_R4p(idx: np.ndarray) -> np.ndarray:
    out = np.empty_like(idx)
    out[:, 0] = idx[:, 0]
    out[:, 1] = idx[:, 3]
    out[:, 2] = idx[:, 1]
    out[:, 3] = idx[:, 2]
    return out


def generate_embeddings(
    n_ent: int,
    d: int,
    n_classes: int,
    per_class: int,
    noise: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    assert n_ent == n_classes * per_class
    A = rng.standard_normal((d, n_classes)).astype(np.float64)
    Q, _ = np.linalg.qr(A, mode="reduced")
    prototypes = Q[:, :n_classes].T.copy()
    classes = np.repeat(np.arange(n_classes), per_class)
    perm = rng.permutation(n_ent)
    classes = classes[perm]
    eps_std = noise / math.sqrt(d)
    eps = rng.standard_normal((n_ent, d)).astype(np.float64) * eps_std
    raw = prototypes[classes] + eps
    nrm = np.linalg.norm(raw, axis=-1, keepdims=True)
    U = raw / np.maximum(nrm, 1e-30)
    return U, classes


def _sample_balanced_idx(
    n_ent: int,
    classes: np.ndarray,
    rule: str,
    lam: float,
    n_hi: int,
    n_lo: int,
    rng: np.random.Generator,
    forbidden: set[tuple],
) -> tuple[np.ndarray, np.ndarray]:
    """Sample n_hi tuples with target>=0.5 and n_lo with target<0.5, unique, not in forbidden."""
    want_hi = n_hi
    want_lo = n_lo
    hi_rows: list[tuple] = []
    lo_rows: list[tuple] = []
    seen = set(forbidden)
    batch = max(4096, 4 * (n_hi + n_lo))
    guard = 0
    while len(hi_rows) < want_hi or len(lo_rows) < want_lo:
        guard += 1
        if guard > 20000:
            raise RuntimeError(f"tuple sampling failed for rule={rule}")
        cand = rng.integers(0, n_ent, size=(batch, 4), dtype=np.int64)
        y = target_from_classes(rule, classes[cand], lam=lam)
        hi_mask = y >= 0.5
        for i in range(batch):
            t = (int(cand[i, 0]), int(cand[i, 1]), int(cand[i, 2]), int(cand[i, 3]))
            if t in seen:
                continue
            if hi_mask[i] and len(hi_rows) < want_hi:
                seen.add(t)
                hi_rows.append(t)
            elif (not hi_mask[i]) and len(lo_rows) < want_lo:
                seen.add(t)
                lo_rows.append(t)
            if len(hi_rows) >= want_hi and len(lo_rows) >= want_lo:
                break
    idx = np.array(hi_rows + lo_rows, dtype=np.int64)
    y_hi = target_from_classes(rule, classes[np.array(hi_rows, dtype=np.int64)], lam=lam)
    y_lo = target_from_classes(rule, classes[np.array(lo_rows, dtype=np.int64)], lam=lam)
    y = np.concatenate([y_hi, y_lo], axis=0)
    return idx, y


def make_dataset(
    rule: str,
    data_seed: int,
    n_ent: int = 30,
    d: int = 4,
    n_classes: int = 3,
    per_class: int = 10,
    noise: float = 0.3,
    n_pos: int = 4000,
    n_neg: int = 4000,
    n_test_pos: int = 4000,
    n_test_neg: int = 4000,
    K: int = 4,
) -> dict:
    rng = np.random.default_rng(data_seed)
    U, classes = generate_embeddings(n_ent, d, n_classes, per_class, noise, rng)
    lam = 0.0
    if rule.startswith("L"):
        lam = float(rule[1:])
    sample_rule = "R4" if rule == "R4p" else rule
    train_idx, train_y = _sample_balanced_idx(
        n_ent, classes, sample_rule, lam, n_pos, n_neg, rng, forbidden=set()
    )
    forbidden = {tuple(int(x) for x in row) for row in train_idx}
    test_idx, test_y = _sample_balanced_idx(
        n_ent, classes, sample_rule, lam, n_test_pos, n_test_neg, rng, forbidden=forbidden
    )
    if rule == "R4p":
        train_idx = permute_R4p(train_idx)
        test_idx = permute_R4p(test_idx)
    rho = (U.T @ U) / U.shape[0]
    return {
        "rule": rule,
        "lam": lam,
        "U": torch.tensor(U, dtype=torch.float64),
        "classes": classes,
        "train_idx": torch.tensor(train_idx, dtype=torch.int64),
        "train_y": torch.tensor(train_y, dtype=torch.float64),
        "test_idx": torch.tensor(test_idx, dtype=torch.int64),
        "test_y": torch.tensor(test_y, dtype=torch.float64),
        "rho": torch.tensor(rho, dtype=torch.float64),
        "K": K,
        "d": d,
        "n_ent": n_ent,
        "data_seed": data_seed,
        "is_soft": rule.startswith("L"),
    }


# ---------------------------------------------------------------------------
# Training / eval
# ---------------------------------------------------------------------------

@dataclass
class TrainCfg:
    K: int = 4
    d: int = 4
    chi: int = 4
    q: int = 2
    m: int = 2
    steps: int = 2000
    lr: float = 0.03
    n_pos: int = 4000
    n_neg: int = 4000
    n_test_pos: int = 4000
    n_test_neg: int = 4000
    n_ent: int = 30
    n_classes: int = 3
    per_class: int = 10
    noise: float = 0.3
    log_every: int = 500
    betas: tuple = (0.0, 0.03)
    data_seeds: tuple = (0, 1)
    model_seeds: tuple = (0, 1)
    rules: tuple = ALL_RULES
    ckpt_dir: str = "ckpts"


def cfg_quick() -> TrainCfg:
    return TrainCfg(
        steps=25,
        n_pos=48,
        n_neg=48,
        n_test_pos=48,
        n_test_neg=48,
        log_every=25,
        data_seeds=(0,),
        model_seeds=(0,),
        ckpt_dir="ckpts_quick",
    )


def cfg_full() -> TrainCfg:
    return TrainCfg()


def bce_clamped(G: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    g = G.clamp(1e-6, 1.0 - 1e-6)
    return -(y * g.log() + (1.0 - y) * (1.0 - g).log()).mean()


def accuracy_from_G(G: torch.Tensor, y: torch.Tensor) -> float:
    pred = (G >= 0.5).to(torch.float64)
    lab = (y >= 0.5).to(torch.float64)
    return float((pred == lab).to(torch.float64).mean())


def eval_G(model: FormS, U: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    K = idx.shape[1]
    U_list = [U for _ in range(K)]
    idx_list = [idx[:, k] for k in range(K)]
    return model.forward_indexed(U_list, idx_list)


def train_model(
    ds: dict,
    beta: float,
    model_seed: int,
    cfg: TrainCfg,
    verbose: bool = True,
) -> tuple[FormS, dict]:
    seed_all(model_seed + 10007 * (ds["data_seed"] + 1) + int(round(1000 * beta)))
    model = make_form_s(cfg.K, cfg.d, cfg.chi, cfg.q, cfg.m)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    U = ds["U"]
    idx = ds["train_idx"]
    y = ds["train_y"]
    t0 = time.perf_counter()
    last_loss = None
    for step in range(1, cfg.steps + 1):
        opt.zero_grad(set_to_none=True)
        G = eval_G(model, U, idx)
        loss = bce_clamped(G, y)
        if beta > 0.0:
            loss = loss + float(beta) * efficient_renyi2_sum(model)
        loss.backward()
        opt.step()
        last_loss = float(loss.detach())
        if verbose and (step == 1 or step % cfg.log_every == 0 or step == cfg.steps):
            with torch.no_grad():
                acc = accuracy_from_G(G.detach(), y)
            print(
                f"    step {step:4d}/{cfg.steps}  loss={last_loss:.6f}  "
                f"train_acc={acc:.4f}  Gmean={float(G.detach().mean()):.4f}",
                flush=True,
            )
    dt = time.perf_counter() - t0
    hist = {"final_loss": last_loss, "train_seconds": dt, "steps": cfg.steps}
    return model, hist


def cut_report(E: torch.Tensor, Et: torch.Tensor, K: int, d: int) -> dict:
    out = {}
    for k in range(1, K):
        su = spectrum_at_cut(E, K, d, k)
        sw = spectrum_at_cut(Et, K, d, k)
        out[k] = {
            "S": float(su["S"]),
            "p1": float(su["p1"]),
            "S_w": float(sw["S"]),
            "p1_w": float(sw["p1"]),
            "purity": float(su["purity_nosvd"]),
            "purity_w": float(sw["purity_nosvd"]),
        }
    return out


def evaluate_trained(model: FormS, ds: dict, cfg: TrainCfg) -> dict:
    U = ds["U"]
    idx_te = ds["test_idx"]
    y_te = ds["test_y"]
    with torch.no_grad():
        G = eval_G(model, U, idx_te)
        E = build_E_from_model(model)
        G_E = G_from_E_indexed(E, U, idx_te[: min(32, idx_te.shape[0])])
        G_m = eval_G(model, U, idx_te[: min(32, idx_te.shape[0])])
        agree = float((G_E - G_m).abs().max())
        rhos = [ds["rho"] for _ in range(cfg.K)]
        Et = weight_operator(E, rhos)
        cuts = cut_report(E, Et, cfg.K, cfg.d)
        acc = accuracy_from_G(G, y_te)
        mae = float((G - y_te).abs().mean())
        pos = y_te >= 0.5
        neg = ~pos
        mean_g_pos = float(G[pos].mean()) if int(pos.sum()) else float("nan")
        mean_g_neg = float(G[neg].mean()) if int(neg.sum()) else float("nan")
    return {
        "test_acc": acc,
        "test_mae": mae,
        "mean_G_pos": mean_g_pos,
        "mean_G_neg": mean_g_neg,
        "mean_G": float(G.mean()),
        "E_agree_maxabs": agree,
        "cuts": cuts,
        "fro_E": float(E.norm()),
        "is_soft": bool(ds["is_soft"]),
    }


def auc_score(y: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y).astype(np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    n_pos = pos.size
    n_neg = neg.size
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    greater = np.sum(pos[:, None] > neg[None, :])
    equal = np.sum(pos[:, None] == neg[None, :])
    return float((greater + 0.5 * equal) / (n_pos * n_neg))


def ckpt_path(cfg: TrainCfg, rule: str, beta: float, data_seed: int, model_seed: int) -> str:
    tag = f"{rule}_b{beta:g}_d{data_seed}_m{model_seed}.pt"
    return os.path.join(cfg.ckpt_dir, tag)


def save_ckpt(
    path: str,
    model: FormS,
    ds: dict,
    beta: float,
    model_seed: int,
    cfg: TrainCfg,
    metrics: dict,
    hist: dict,
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "rule": ds["rule"],
        "lam": ds["lam"],
        "beta": float(beta),
        "data_seed": ds["data_seed"],
        "model_seed": int(model_seed),
        "U": ds["U"].cpu(),
        "classes": ds["classes"],
        "train_idx": ds["train_idx"].cpu(),
        "train_y": ds["train_y"].cpu(),
        "test_idx": ds["test_idx"].cpu(),
        "test_y": ds["test_y"].cpu(),
        "rho": ds["rho"].cpu(),
        "K": cfg.K,
        "d": cfg.d,
        "chi": cfg.chi,
        "q": cfg.q,
        "m": cfg.m,
        "metrics": metrics,
        "hist": hist,
        "cfg": asdict(cfg),
        "is_soft": ds["is_soft"],
    }
    torch.save(payload, path)


def load_ckpt(path: str) -> tuple[FormS, dict, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = make_form_s(payload["K"], payload["d"], payload["chi"], payload["q"], payload["m"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    ds = {
        "rule": payload["rule"],
        "lam": payload["lam"],
        "U": payload["U"].to(dtype=torch.float64),
        "classes": payload["classes"],
        "train_idx": payload["train_idx"],
        "train_y": payload["train_y"].to(dtype=torch.float64),
        "test_idx": payload["test_idx"],
        "test_y": payload["test_y"].to(dtype=torch.float64),
        "rho": payload["rho"].to(dtype=torch.float64),
        "K": payload["K"],
        "d": payload["d"],
        "data_seed": payload["data_seed"],
        "is_soft": payload["is_soft"],
    }
    meta = {
        "beta": payload["beta"],
        "model_seed": payload["model_seed"],
        "metrics": payload.get("metrics", {}),
        "hist": payload.get("hist", {}),
        "chi": payload["chi"],
        "q": payload["q"],
        "m": payload["m"],
    }
    return model, ds, meta


def dump_json(path: str, obj) -> None:
    def conv(x):
        if isinstance(x, dict):
            return {str(k): conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            return float(x) if isinstance(x, np.floating) else int(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        if torch.is_tensor(x):
            return x.detach().cpu().tolist()
        if isinstance(x, (float, int, str, bool)) or x is None:
            return x
        return str(x)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(conv(obj), f, indent=2)
