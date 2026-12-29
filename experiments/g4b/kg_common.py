"""Shared utilities: logging, data, filtered ranking, Gram spectra, Spearman."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from typing import Optional

import numpy as np
import torch

from kg_models import (
    FormS,
    KGFormN,
    KGFormS,
    MLPPred,
    NCP,
    SplitFormS,
    chi_list_sites,
    count_params,
)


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


def seed_all(seed: int) -> None:
    seed = int(seed) % (2**32 - 1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dump_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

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


def load_npz(name: str, prep_dir: str = "prep") -> dict:
    path = os.path.join(prep_dir, f"{name}.npz")
    z = np.load(path, allow_pickle=False)
    return {
        "name": name,
        "train": np.array(z["train"], dtype=np.int64),
        "valid": np.array(z["valid"], dtype=np.int64),
        "test": np.array(z["test"], dtype=np.int64),
        "n_ent": int(z["n_ent"]),
        "n_rel": int(z["n_rel"]),
        "K": int(z["K"]),
        "n_train_rel": np.array(z["n_train_rel"], dtype=np.int64),
        "n_valid_rel": np.array(z["n_valid_rel"], dtype=np.int64),
        "n_test_rel": np.array(z["n_test_rel"], dtype=np.int64),
    }


def build_filter(facts: np.ndarray, K: int):
    index = [defaultdict(set) for _ in range(K)]
    for row in facts:
        r = int(row[0])
        ents = [int(x) for x in row[1:]]
        for pos in range(K):
            key = (r,) + tuple(ents[k] for k in range(K) if k != pos)
            index[pos][key].add(ents[pos])
    return index


def facts_key(rel_i: int, ents_row, pos: int, K: int):
    return (rel_i,) + tuple(int(ents_row[k]) for k in range(K) if k != pos)


@torch.no_grad()
def evaluate(
    model,
    facts: np.ndarray,
    filt,
    device,
    batch_size: int = 32,
    per_rel: bool = False,
    chunk: int = 4096,
):
    model.eval()
    K = int(model.K)
    n_ent = None
    ranks_all = []
    rel_ranks = defaultdict(list)
    n = facts.shape[0]
    for start in range(0, n, batch_size):
        batch = facts[start : start + batch_size]
        rel = torch.as_tensor(batch[:, 0], dtype=torch.int64, device=device)
        ents = torch.as_tensor(batch[:, 1:], dtype=torch.int64, device=device)
        B = rel.shape[0]
        pos_scores = model.score_all_positions(rel, ents, chunk=chunk)
        rel_cpu = batch[:, 0].tolist()
        ents_cpu = batch[:, 1:].tolist()
        for pos in range(K):
            scores = pos_scores[pos]
            if n_ent is None:
                n_ent = scores.shape[1]
            mask = torch.zeros(B, n_ent, dtype=torch.bool, device=device)
            true_idx = ents[:, pos]
            for i in range(B):
                key = facts_key(int(rel_cpu[i]), ents_cpu[i], pos, K)
                true_e = int(ents_cpu[i][pos])
                for e in filt[pos][key]:
                    if e != true_e:
                        mask[i, e] = True
            scores = scores.masked_fill(mask, -1.0e9)
            true_s = scores[torch.arange(B, device=device), true_idx]
            ranks = (scores > true_s.unsqueeze(1)).sum(dim=1) + 1
            ranks_cpu = ranks.detach().cpu().tolist()
            ranks_all.extend(ranks_cpu)
            if per_rel:
                for i, rk in enumerate(ranks_cpu):
                    rel_ranks[int(rel_cpu[i])].append(rk)
        if start == 0 or (start // batch_size) % 10 == 0:
            print(
                f"    eval {min(start + batch_size, n)}/{n} facts  "
                f"running_mrr={float(np.mean(1.0 / np.asarray(ranks_all, dtype=np.float64))):.4f}",
                flush=True,
            )
    ranks_np = np.asarray(ranks_all, dtype=np.float64)
    out = {
        "mrr": float(np.mean(1.0 / ranks_np)),
        "hits1": float(np.mean(ranks_np <= 1.0)),
        "hits3": float(np.mean(ranks_np <= 3.0)),
        "hits10": float(np.mean(ranks_np <= 10.0)),
        "n_ranks": int(ranks_np.size),
        "mean_rank": float(np.mean(ranks_np)),
    }
    if per_rel:
        per = {}
        for r, rks in rel_ranks.items():
            a = np.asarray(rks, dtype=np.float64)
            per[int(r)] = {
                "mrr": float(np.mean(1.0 / a)),
                "hits1": float(np.mean(a <= 1.0)),
                "hits10": float(np.mean(a <= 10.0)),
                "n": int(a.size),
            }
        out["per_rel"] = per
    return out


def make_model(kind: str, n_ent: int, n_rel: int, K: int, args) -> torch.nn.Module:
    d = int(args.d)
    d_r = int(args.dr)
    chi = int(args.chi)
    q = int(args.q)
    m = int(args.m)
    if kind == "forms":
        return KGFormS(n_ent, n_rel, K, d, d_r, chi, q, m)
    if kind == "formn":
        return KGFormN(n_ent, n_rel, K, d, d_r, chi)
    if kind == "ncp":
        return NCP(n_ent, n_rel, K, d)
    if kind == "mlp":
        return MLPPred(n_ent, n_rel, K, d, d_r, hidden=int(getattr(args, "hidden", 64)))
    if kind == "split":
        return SplitFormS(n_ent, n_rel, K, d, d_r, chi, q, m, cut=int(args.split_cut))
    raise ValueError(kind)


def print_cuda_mem():
    if torch.cuda.is_available():
        print(
            "torch.cuda.max_memory_allocated()",
            int(torch.cuda.max_memory_allocated()),
            flush=True,
        )
    else:
        print("torch.cuda.max_memory_allocated()", 0, flush=True)


# ---------------------------------------------------------------------------
# Gram-matrix spectra (copied index conventions from ref_g3_common.py)
# ---------------------------------------------------------------------------

def _physical_C(Tk: torch.Tensor, rho: Optional[torch.Tensor]) -> torch.Tensor:
    if rho is None:
        return torch.einsum("oqai,prbi->oqaprb", Tk, Tk)
    return torch.einsum("oqai,ij,prbj->oqaprb", Tk, rho, Tk)


def _gram_update_left(S: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ABCD,xQAyRC,zQBwRD->xzyw", S, C, C)


def _gram_update_right(Q: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    return torch.einsum("WXYZ,WmaYnc,XmbZnd->abcd", Q, C, C)


def gram_GL_GR_T4(T4s, cut: int, rhos=None):
    K = len(T4s)
    if rhos is None:
        rhos = [None] * K
    dtype, device = T4s[0].dtype, T4s[0].device
    S = torch.ones((1, 1, 1, 1), dtype=dtype, device=device)
    for k in range(cut):
        C = _physical_C(T4s[k], rhos[k])
        S = _gram_update_left(S, C)
    chi_last = T4s[-1].shape[0]
    Q = torch.zeros((chi_last, chi_last, chi_last, chi_last), dtype=dtype, device=device)
    for a in range(chi_last):
        for ap in range(chi_last):
            Q[a, a, ap, ap] = 1.0
    for k in range(K - 1, cut - 1, -1):
        C = _physical_C(T4s[k], rhos[k])
        Q = _gram_update_right(Q, C)
    return S, Q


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


def _flatten_gram(G4: torch.Tensor) -> torch.Tensor:
    c = G4.shape[0]
    return G4.reshape(c * c, c * c)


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


def efficient_spectrum_at_cut_T4(T4s, cut: int, rhos=None) -> dict:
    GL, GR = gram_GL_GR_T4(T4s, cut, rhos=rhos)
    return spectrum_from_grams(GL, GR)


def build_E_from_T4(T4s) -> torch.Tensor:
    W = torch.ones((1, 1, 1, 1), dtype=T4s[0].dtype, device=T4s[0].device)
    for k in range(len(T4s)):
        Tk = T4s[k]
        chi_out = Tk.shape[0]
        d_k = Tk.shape[3]
        W_new = torch.einsum("pqai,abxy,rqbj->pxiryj", Tk, W, Tk)
        phys = int(W.shape[2]) * d_k
        W = W_new.reshape(chi_out, phys, chi_out, phys).permute(0, 2, 1, 3).contiguous()
    E = torch.einsum("aaIJ->IJ", W)
    return 0.5 * (E + E.T)


def unfold_operator(E: torch.Tensor, K: int, d: int, cut: int) -> torch.Tensor:
    t = E.reshape((d,) * (2 * K))
    il = list(range(0, cut))
    ir = list(range(cut, K))
    jl = list(range(K, K + cut))
    jr = list(range(K + cut, 2 * K))
    t = t.permute(*(il + jl + ir + jr))
    left = d ** cut
    right = d ** (K - cut)
    return t.reshape(left * left, right * right).contiguous()


def matrix_sqrt_psd(A: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    A = 0.5 * (A + A.T)
    if eps:
        A = A + eps * torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
    w, Q = torch.linalg.eigh(A)
    w = w.clamp_min(0.0)
    return (Q * w.sqrt()) @ Q.T


def kron_all(mats):
    out = mats[0]
    for m in mats[1:]:
        out = torch.kron(out, m)
    return out


def weight_operator(E: torch.Tensor, rhos) -> torch.Tensor:
    sq = [matrix_sqrt_psd(rho) for rho in rhos]
    A = kron_all(sq)
    Et = A @ E @ A
    return 0.5 * (Et + Et.T)


def spectrum_from_unfold(M: torch.Tensor) -> dict:
    s = torch.linalg.svdvals(M)
    s2 = s * s
    p = _p_from_s2(s2)
    pur = (p * p).sum()
    S = entropy_from_p(p)
    return {"S": S, "renyi2": -pur.clamp(min=1e-30).log(), "p": p, "purity": pur}


def rankdata_average(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    sorter = np.argsort(x, kind="mergesort")
    x_sorted = x[sorter]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and x_sorted[j] == x_sorted[i]:
            j += 1
        avg = 0.5 * (i + 1 + j)
        ranks[sorter[i:j]] = avg
        i = j
    return ranks


def spearman_with_p(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = int(x.size)
    if n < 3:
        return float("nan"), float("nan"), n
    rx = rankdata_average(x)
    ry = rankdata_average(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if den < 1e-30:
        return float("nan"), float("nan"), n
    r = float(np.sum(rx * ry) / den)
    if abs(r) >= 1.0:
        return r, 0.0, n
    t = r * math.sqrt((n - 2) / (1.0 - r * r))
    df = float(n - 2)
    tt = torch.tensor(abs(t), dtype=torch.float64)
    p = float(2.0 * (1.0 - torch.distributions.StudentT(df=df).cdf(tt)))
    return r, p, n
