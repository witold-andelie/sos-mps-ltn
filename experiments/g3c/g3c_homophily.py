"""G3c: the entropy detector on homophilous graphs."""

from __future__ import annotations

import math
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)

from ref_g1_models import normalize_rows  # noqa: E402
from ref_g3_common import (  # noqa: E402
    SEPARABLE_CUTS,
    accuracy_from_G,
    auc_score,
    bce_clamped,
    dump_json,
    efficient_renyi2_sum,
    efficient_spectrum_at_cut,
    eval_G,
    make_form_s,
    parse_quick,
    seed_all,
    setup_script,
    target_from_classes,
)


ENCODERS = ("E0", "E1", "E2")
RULES = ("R1", "R2", "R3")
CUTS = (1, 2, 3)
H_VALUES = (0.0, 0.5, 0.9)


def _linear_param(out_dim: int, in_dim: int) -> nn.Parameter:
    return nn.Parameter(torch.randn(out_dim, in_dim) / math.sqrt(in_dim))


def neighbor_means(h: torch.Tensor, out_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """in-mean and out-mean of h; isolated in-neighbourhood -> 0."""
    n, dim = h.shape
    deg = out_idx.shape[1]
    out_mean = h[out_idx].mean(dim=1)
    src = torch.arange(n, device=h.device).unsqueeze(1).expand(n, deg).reshape(-1)
    dst = out_idx.reshape(-1)
    in_sum = torch.zeros((n, dim), dtype=h.dtype, device=h.device)
    in_sum.index_add_(0, dst, h[src])
    cnt = torch.zeros((n, 1), dtype=h.dtype, device=h.device)
    cnt.index_add_(0, dst, torch.ones((src.shape[0], 1), dtype=h.dtype, device=h.device))
    in_mean = in_sum / cnt.clamp_min(1.0)
    return in_mean, out_mean


class EncoderE0(nn.Module):
    def __init__(self, fdim: int, d: int):
        super().__init__()
        self.W = _linear_param(d, fdim)

    def forward(self, f: torch.Tensor, out_idx: torch.Tensor, f_means=None) -> torch.Tensor:
        return normalize_rows(F.linear(f, self.W))


class EncoderE1(nn.Module):
    def __init__(self, fdim: int, d: int):
        super().__init__()
        self.W = _linear_param(d, fdim)
        self.W_in = _linear_param(d, fdim)
        self.W_out = _linear_param(d, fdim)

    def forward(self, f: torch.Tensor, out_idx: torch.Tensor, f_means=None) -> torch.Tensor:
        if f_means is None:
            m_in, m_out = neighbor_means(f, out_idx)
        else:
            m_in, m_out = f_means
        h = F.linear(f, self.W) + F.linear(m_in, self.W_in) + F.linear(m_out, self.W_out)
        return normalize_rows(h)


class EncoderE2(nn.Module):
    def __init__(self, fdim: int, hidden: int, d: int):
        super().__init__()
        self.W1 = _linear_param(hidden, fdim)
        self.W1_in = _linear_param(hidden, fdim)
        self.W1_out = _linear_param(hidden, fdim)
        self.W2 = _linear_param(d, hidden)
        self.W2_in = _linear_param(d, hidden)
        self.W2_out = _linear_param(d, hidden)

    def forward(self, f: torch.Tensor, out_idx: torch.Tensor, f_means=None) -> torch.Tensor:
        if f_means is None:
            m_in, m_out = neighbor_means(f, out_idx)
        else:
            m_in, m_out = f_means
        z = F.linear(f, self.W1) + F.linear(m_in, self.W1_in) + F.linear(m_out, self.W1_out)
        h = torch.tanh(z)
        m_in2, m_out2 = neighbor_means(h, out_idx)
        out = F.linear(h, self.W2) + F.linear(m_in2, self.W2_in) + F.linear(m_out2, self.W2_out)
        return normalize_rows(out)


def make_encoder(name: str, fdim: int, d: int, hidden: int) -> nn.Module | None:
    if name == "F":
        return None
    if name == "E0":
        return EncoderE0(fdim, d)
    if name == "E1":
        return EncoderE1(fdim, d)
    if name == "E2":
        return EncoderE2(fdim, hidden, d)
    raise ValueError(name)


def all_walks(out_idx: np.ndarray) -> np.ndarray:
    n, deg = out_idx.shape
    w = np.arange(n, dtype=np.int64).reshape(-1, 1)
    for _ in range(3):
        nxt = out_idx[w[:, -1]]
        w = np.concatenate([np.repeat(w, deg, axis=0), nxt.reshape(-1, 1)], axis=1)
    return w


def sample_homophily_out(
    n: int,
    classes: np.ndarray,
    deg: int,
    h: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Each node gets `deg` distinct out-neighbours; each edge is same-class with prob h."""
    n_classes = int(classes.max()) + 1
    members = [np.flatnonzero(classes == c).astype(np.int64) for c in range(n_classes)]
    out_idx = np.zeros((n, deg), dtype=np.int64)
    all_idx = np.arange(n, dtype=np.int64)
    h = float(h)
    for x in range(n):
        cx = int(classes[x])
        same = members[cx]
        same = same[same != x]
        others = np.empty(n - 1, dtype=np.int64)
        others[:x] = all_idx[:x]
        others[x:] = all_idx[x + 1 :]
        chosen = np.empty(deg, dtype=np.int64)
        for j in range(deg):
            use_h = bool(rng.random() < h)
            pool = same if use_h else others
            if j > 0:
                mask = np.ones(pool.shape[0], dtype=bool)
                for t in range(j):
                    mask &= pool != chosen[t]
                pool_j = pool[mask]
                if pool_j.size == 0:
                    mask2 = np.ones(others.shape[0], dtype=bool)
                    for t in range(j):
                        mask2 &= others != chosen[t]
                    pool_j = others[mask2]
            else:
                pool_j = pool
            chosen[j] = int(rng.choice(pool_j))
        out_idx[x] = chosen
    return out_idx


def make_world(data_seed: int, h: float, cfg: dict) -> dict:
    ss = np.random.SeedSequence([int(data_seed), int(round(1000.0 * float(h)))])
    rng = np.random.default_rng(ss)
    n = int(cfg["n_ent"])
    n_classes = int(cfg["n_classes"])
    per_class = int(cfg["per_class"])
    deg = int(cfg["out_deg"])
    fdim = int(cfg["fdim"])
    d = int(cfg["d"])
    assert n == n_classes * per_class

    classes = np.repeat(np.arange(n_classes, dtype=np.int64), per_class)
    classes = classes[rng.permutation(n)]

    out_idx = sample_homophily_out(n, classes, deg, float(h), rng)

    A = rng.standard_normal((fdim, n_classes)).astype(np.float64)
    Q, _ = np.linalg.qr(A, mode="reduced")
    proto = Q[:, :n_classes].T.copy()
    eps_std = float(cfg["feat_noise"]) / math.sqrt(fdim)
    eps = rng.standard_normal((n, fdim)).astype(np.float64) * eps_std
    feats = proto[classes] + eps

    A2 = rng.standard_normal((d, n_classes)).astype(np.float64)
    Q2, _ = np.linalg.qr(A2, mode="reduced")
    proto2 = Q2[:, :n_classes].T.copy()
    eps2_std = float(cfg["emb_noise"]) / math.sqrt(d)
    eps2 = rng.standard_normal((n, d)).astype(np.float64) * eps2_std
    raw_f = proto2[classes] + eps2
    nrm = np.linalg.norm(raw_f, axis=-1, keepdims=True)
    U_F = raw_f / np.maximum(nrm, 1e-30)

    walks = all_walks(out_idx)
    n_w = walks.shape[0]
    expect = n * (deg ** 3)
    if n_w != expect:
        raise RuntimeError(f"walk count {n_w} != {expect}")
    perm = rng.permutation(n_w)
    n_train = int(0.7 * n_w)
    train_walks = walks[perm[:n_train]]
    test_walks = walks[perm[n_train:]]

    in_deg = np.zeros(n, dtype=np.int64)
    for x in range(n):
        in_deg[out_idx[x]] += 1

    same_edge = 0
    for x in range(n):
        for j in range(deg):
            if int(classes[out_idx[x, j]]) == int(classes[x]):
                same_edge += 1
    realized_h = float(same_edge) / float(n * deg)

    return {
        "data_seed": int(data_seed),
        "h": float(h),
        "classes": classes,
        "out_idx": torch.tensor(out_idx, dtype=torch.int64),
        "feats": torch.tensor(feats, dtype=torch.float64),
        "U_F": torch.tensor(U_F, dtype=torch.float64),
        "train_walks": torch.tensor(train_walks, dtype=torch.int64),
        "test_walks": torch.tensor(test_walks, dtype=torch.int64),
        "all_walks": torch.tensor(walks, dtype=torch.int64),
        "in_deg": in_deg,
        "n_walks": int(n_w),
        "n_train_walks": int(n_train),
        "n_test_walks": int(n_w - n_train),
        "realized_h": realized_h,
        "n_same_edges": int(same_edge),
        "rng_state": rng.bit_generator.state,
    }


def balanced_train(train_walks: np.ndarray, classes: np.ndarray, rule: str, rng: np.random.Generator):
    y = target_from_classes(rule, classes[train_walks])
    pos = train_walks[y >= 0.5]
    neg = train_walks[y < 0.5]
    n_pos = int(pos.shape[0])
    n_neg = int(neg.shape[0])
    if n_pos == 0:
        raise RuntimeError(f"no positives for {rule}")
    if n_neg == 0:
        raise RuntimeError(f"no negatives for {rule}")
    n_use = min(n_pos, n_neg)
    if n_pos > n_use:
        pos = pos[rng.choice(n_pos, size=n_use, replace=False)]
    if n_neg > n_use:
        neg = neg[rng.choice(n_neg, size=n_use, replace=False)]
    idx = np.concatenate([pos, neg], axis=0)
    yb = np.concatenate(
        [np.ones(n_use, dtype=np.float64), np.zeros(n_use, dtype=np.float64)],
        axis=0,
    )
    p = rng.permutation(idx.shape[0])
    return idx[p], yb[p], n_pos, n_neg, n_use


def balanced_accuracy_from_G(G: torch.Tensor, y: torch.Tensor) -> float:
    pred = G >= 0.5
    lab = y >= 0.5
    pos = lab
    neg = ~lab
    rec_pos = float(pred[pos].to(torch.float64).mean()) if int(pos.sum()) else float("nan")
    rec_neg = float((~pred[neg]).to(torch.float64).mean()) if int(neg.sum()) else float("nan")
    return 0.5 * (rec_pos + rec_neg)


def effective_rank(rho: torch.Tensor) -> float:
    w = torch.linalg.eigvalsh(0.5 * (rho + rho.T)).clamp_min(0.0)
    s = w.sum()
    return float((s * s) / w.pow(2).sum().clamp_min(1e-30))


def embeddings_of(encoder: nn.Module | None, world: dict, f_means) -> torch.Tensor:
    if encoder is None:
        return world["U_F"]
    return encoder(world["feats"], world["out_idx"], f_means)


def leakage_probe(
    U: torch.Tensor,
    train_walks: torch.Tensor,
    test_walks: torch.Tensor,
    classes: torch.Tensor,
    n_classes: int,
    steps: int,
    lr: float,
) -> dict:
    Xtr = U[train_walks[:, 1]].detach()
    ytr = classes[train_walks[:, 0]]
    Xte = U[test_walks[:, 1]].detach()
    yte = classes[test_walks[:, 0]]
    d = Xtr.shape[1]
    W = torch.zeros((d, n_classes), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((n_classes,), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    last = None
    with torch.enable_grad():
        for _ in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(Xtr @ W + b, ytr)
            loss.backward()
            opt.step()
            last = float(loss.detach())
    with torch.no_grad():
        pred_tr = (Xtr @ W + b).argmax(dim=1)
        pred_te = (Xte @ W + b).argmax(dim=1)
        acc_tr = float((pred_tr == ytr).to(torch.float64).mean())
        acc_te = float((pred_te == yte).to(torch.float64).mean())
    return {"train_acc": acc_tr, "test_acc": acc_te, "final_loss": last}


def class_only_baseline_acc(
    train_walks: torch.Tensor,
    test_walks: torch.Tensor,
    classes: np.ndarray,
    n_classes: int,
) -> float:
    """For each class of x2, predict the most frequent class of x1 on training walks."""
    tr = train_walks.detach().cpu().numpy()
    te = test_walks.detach().cpu().numpy()
    c1_tr = classes[tr[:, 0]]
    c2_tr = classes[tr[:, 1]]
    c1_te = classes[te[:, 0]]
    c2_te = classes[te[:, 1]]
    pred_of = np.zeros(n_classes, dtype=np.int64)
    for c in range(int(n_classes)):
        m = c2_tr == c
        if int(m.sum()) == 0:
            pred_of[c] = 0
        else:
            pred_of[c] = int(np.bincount(c1_tr[m], minlength=int(n_classes)).argmax())
    pred = pred_of[c2_te]
    return float((pred == c1_te).mean())


def model_seed_value(model_seed: int, data_seed: int, beta: float) -> int:
    return int(model_seed) + 10007 * (int(data_seed) + 1) + int(round(1000 * float(beta)))


def train_one(
    encoder_name: str,
    world: dict,
    train_idx: torch.Tensor,
    train_y: torch.Tensor,
    test_idx: torch.Tensor,
    test_y: torch.Tensor,
    classes_t: torch.Tensor,
    beta: float,
    model_seed: int,
    cfg: dict,
    verbose: bool,
) -> dict:
    seed_all(model_seed_value(model_seed, world["data_seed"], beta))
    model = make_form_s(cfg["K"], cfg["d"], cfg["chi"], cfg["q"], cfg["m"])
    encoder = make_encoder(encoder_name, cfg["fdim"], cfg["d"], cfg["hidden"])
    groups = [{"params": list(model.parameters()), "lr": float(cfg["lr_pred"])}]
    if encoder is not None:
        groups.append({"params": list(encoder.parameters()), "lr": float(cfg["lr_enc"])})
    opt = torch.optim.Adam(groups)

    f_means = None
    if encoder_name in ("E1", "E2"):
        with torch.no_grad():
            f_means = neighbor_means(world["feats"], world["out_idx"])

    t0 = time.perf_counter()
    last_loss = None
    steps = int(cfg["steps"])
    log_every = int(cfg["log_every"])
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        U = embeddings_of(encoder, world, f_means)
        G = eval_G(model, U, train_idx)
        loss = bce_clamped(G, train_y)
        if float(beta) > 0.0:
            loss = loss + float(beta) * efficient_renyi2_sum(model)
        loss.backward()
        opt.step()
        last_loss = float(loss.detach())
        if verbose and (step == 1 or step % log_every == 0 or step == steps):
            with torch.no_grad():
                acc = accuracy_from_G(G.detach(), train_y)
            print(
                f"    step {step:4d}/{steps}  loss={last_loss:.6f}  "
                f"train_acc={acc:.4f}  Gmean={float(G.detach().mean()):.4f}",
                flush=True,
            )
    dt = time.perf_counter() - t0

    with torch.no_grad():
        U = embeddings_of(encoder, world, f_means)
        Gte = eval_G(model, U, test_idx)
        acc = accuracy_from_G(Gte, test_y)
        bacc = balanced_accuracy_from_G(Gte, test_y)
        pos = test_y >= 0.5
        neg = ~pos
        mean_g_pos = float(Gte[pos].mean()) if int(pos.sum()) else float("nan")
        mean_g_neg = float(Gte[neg].mean()) if int(neg.sum()) else float("nan")

        rhos = []
        rho_erank = []
        for k in range(int(cfg["K"])):
            uk = U[train_idx[:, k]]
            rho = (uk.T @ uk) / float(uk.shape[0])
            rho = 0.5 * (rho + rho.T)
            rhos.append(rho)
            rho_erank.append(effective_rank(rho))

        cuts = {}
        for k in CUTS:
            su = efficient_spectrum_at_cut(model, k, rhos=None)
            sw = efficient_spectrum_at_cut(model, k, rhos=rhos)
            cuts[k] = {
                "S": float(su["S"]),
                "p1": float(su["p1"]),
                "S_w": float(sw["S"]),
                "p1_w": float(sw["p1"]),
            }

        probe = leakage_probe(
            U,
            world["train_walks"],
            world["test_walks"],
            classes_t,
            int(cfg["n_classes"]),
            int(cfg["probe_steps"]),
            float(cfg["probe_lr"]),
        )

    return {
        "encoder": encoder_name,
        "rule": None,  # filled by caller
        "h": float(world["h"]),
        "beta": float(beta),
        "data_seed": int(world["data_seed"]),
        "model_seed": int(model_seed),
        "test_acc": float(acc),
        "test_bacc": float(bacc),
        "mean_G_pos": mean_g_pos,
        "mean_G_neg": mean_g_neg,
        "mean_G": float(Gte.mean()),
        "n_test": int(test_idx.shape[0]),
        "n_test_pos": int(pos.sum()),
        "n_train": int(train_idx.shape[0]),
        "final_loss": last_loss,
        "train_seconds": float(dt),
        "cuts": cuts,
        "rho_eff_rank": rho_erank,
        "probe_acc": float(probe["test_acc"]),
        "probe_train_acc": float(probe["train_acc"]),
        "probe_loss": probe["final_loss"],
        "leakage_acc": float(probe["test_acc"]),
        "leakage_train_acc": float(probe["train_acc"]),
        "leakage_loss": probe["final_loss"],
    }


def _mean(xs):
    xs = [float(x) for x in xs]
    if not xs:
        return float("nan")
    return float(sum(xs) / len(xs))


def _hs_from_runs(runs: list[dict]) -> list[float]:
    return sorted({float(r["h"]) for r in runs})


def aggregate(runs: list[dict]) -> dict:
    table1 = []
    grouped = defaultdict(list)
    for r in runs:
        grouped[(float(r["h"]), r["encoder"], r["rule"])].append(r)
    hs = _hs_from_runs(runs)
    for h in hs:
        for enc in ENCODERS:
            for rule in RULES:
                rs = grouped[(float(h), enc, rule)]
                if not rs:
                    continue
                row = {
                    "h": float(h),
                    "encoder": enc,
                    "rule": rule,
                    "beta": 0.0,
                    "n": len(rs),
                    "frac_pos": _mean([x["frac_pos"] for x in rs]),
                    "test_acc": _mean([x["test_acc"] for x in rs]),
                    "test_bacc": _mean([x["test_bacc"] for x in rs]),
                    "mean_G_pos": _mean([x["mean_G_pos"] for x in rs]),
                    "mean_G_neg": _mean([x["mean_G_neg"] for x in rs]),
                    "probe_acc": _mean([x["probe_acc"] for x in rs]),
                    "class_only_acc": _mean([x["class_only_acc"] for x in rs]),
                    "leakage": _mean([x["leakage"] for x in rs]),
                }
                for k in CUTS:
                    row[f"S_{k}"] = _mean([x["cuts"][k]["S"] for x in rs])
                    row[f"S_w_{k}"] = _mean([x["cuts"][k]["S_w"] for x in rs])
                    row[f"p1_{k}"] = _mean([x["cuts"][k]["p1"] for x in rs])
                    row[f"p1_w_{k}"] = _mean([x["cuts"][k]["p1_w"] for x in rs])
                row["rho_eff_rank"] = [
                    _mean([x["rho_eff_rank"][i] for x in rs]) for i in range(4)
                ]
                table1.append(row)

    table2 = []
    for h in hs:
        for enc in ENCODERS:
            for spec in ("unweighted", "weighted"):
                y = []
                svals = []
                key = "S" if spec == "unweighted" else "S_w"
                for r in runs:
                    if r["encoder"] != enc or float(r["h"]) != float(h):
                        continue
                    sep_set = SEPARABLE_CUTS[r["rule"]]
                    for k in CUTS:
                        y.append(1 if k in sep_set else 0)
                        svals.append(float(r["cuts"][k][key]))
                y_arr = np.asarray(y, dtype=np.int64)
                s_arr = np.asarray(svals, dtype=np.float64)
                scores = -s_arr
                auc = auc_score(y_arr, scores)
                sep = s_arr[y_arr == 1]
                non = s_arr[y_arr == 0]
                mean_sep = float(sep.mean()) if sep.size else float("nan")
                mean_non = float(non.mean()) if non.size else float("nan")
                min_non = float(non.min()) if non.size else float("nan")
                if sep.size:
                    max_sep = float(sep.max())
                    n_below = int(np.sum(non < max_sep))
                else:
                    max_sep = float("nan")
                    n_below = 0
                table2.append(
                    {
                        "h": float(h),
                        "encoder": enc,
                        "beta": 0.0,
                        "spectrum": spec,
                        "n_points": int(y_arr.size),
                        "n_sep": int(sep.size),
                        "n_non": int(non.size),
                        "auc": float(auc),
                        "mean_S_sep": mean_sep,
                        "mean_S_non": mean_non,
                        "max_S_sep": max_sep,
                        "min_S_non": min_non,
                        "n_non_below_max_sep": n_below,
                    }
                )

    table3 = []
    grouped3 = defaultdict(list)
    for r in runs:
        grouped3[(float(r["h"]), r["encoder"])].append(r)
    for h in hs:
        for enc in ENCODERS:
            xs = grouped3[(float(h), enc)]
            if not xs:
                continue
            probe = _mean([x["probe_acc"] for x in xs])
            base = _mean([x["class_only_acc"] for x in xs])
            leak = _mean([x["leakage"] for x in xs])
            table3.append(
                {
                    "h": float(h),
                    "encoder": enc,
                    "probe_acc": probe,
                    "class_only_acc": base,
                    "leakage": leak,
                    "probe_acc_min": float(min(x["probe_acc"] for x in xs)),
                    "probe_acc_max": float(max(x["probe_acc"] for x in xs)),
                    "leakage_min": float(min(x["leakage"] for x in xs)),
                    "leakage_max": float(max(x["leakage"] for x in xs)),
                    "n": len(xs),
                }
            )

    table4 = []
    for h in hs:
        for enc in ENCODERS:
            xs = [
                r["cuts"][2]["S_w"]
                for r in runs
                if r["encoder"] == enc and r["rule"] == "R2" and float(r["h"]) == float(h)
            ]
            table4.append(
                {
                    "h": float(h),
                    "encoder": enc,
                    "S_w_2_R2": _mean(xs),
                    "n": len(xs),
                }
            )

    def auc_of(h, enc, spec):
        for row in table2:
            if (
                float(row["h"]) == float(h)
                and row["encoder"] == enc
                and row["spectrum"] == spec
            ):
                return float(row["auc"])
        return float("nan")

    def s2w_of(h, enc):
        for row in table4:
            if float(row["h"]) == float(h) and row["encoder"] == enc:
                return float(row["S_w_2_R2"])
        return float("nan")

    auc_h = {}
    for h in hs:
        auc_h[str(h)] = {enc: auc_of(h, enc, "weighted") for enc in ENCODERS}

    def all_ge(h, thr):
        vals = [auc_of(h, enc, "weighted") for enc in ENCODERS]
        ok = all(v == v and v >= thr for v in vals)
        return ok, vals

    met_h0, aucs_h0 = all_ge(0.0, 0.95) if 0.0 in hs else (False, [])
    met_h05, aucs_h05 = all_ge(0.5, 0.9) if 0.5 in hs else (False, [])
    met_h09, aucs_h09 = all_ge(0.9, 0.9) if 0.9 in hs else (False, [])

    leak_pairs = []
    leak_above = False
    max_leak_mp = float("-inf")
    max_leak_mp_where = None
    for row in table3:
        if row["encoder"] in ("E1", "E2"):
            leak_pairs.append(row)
            lv = float(row["leakage"])
            if lv == lv and lv > 0.05:
                leak_above = True
            if lv == lv and lv > max_leak_mp:
                max_leak_mp = lv
                max_leak_mp_where = (float(row["h"]), row["encoder"])

    s2_half = []
    s2_half_all = True
    for enc in ENCODERS:
        a = s2w_of(0.0, enc)
        b = s2w_of(0.9, enc)
        ratio = (b / a) if (a == a and a != 0.0) else float("nan")
        ok = bool(b == b and a == a and b >= 0.5 * a)
        if not ok:
            s2_half_all = False
        s2_half.append(
            {
                "encoder": enc,
                "S_w_2_R2_h0": a,
                "S_w_2_R2_h09": b,
                "ratio": ratio,
                "met": ok,
            }
        )

    bacc_pairs = []
    for h in hs:
        for enc in ENCODERS:
            for rule in RULES:
                xs = [
                    r["test_bacc"]
                    for r in runs
                    if r["encoder"] == enc
                    and r["rule"] == rule
                    and float(r["h"]) == float(h)
                ]
                bacc_pairs.append(
                    {
                        "h": float(h),
                        "encoder": enc,
                        "rule": rule,
                        "mean_bacc": _mean(xs),
                        "min_bacc": float(min(xs)) if xs else float("nan"),
                        "n": len(xs),
                    }
                )
    bacc_all_met = all(
        p["mean_bacc"] >= 0.9 for p in bacc_pairs if p["mean_bacc"] == p["mean_bacc"]
    )
    bacc_all_min_met = all(
        p["min_bacc"] >= 0.9 for p in bacc_pairs if p["min_bacc"] == p["min_bacc"]
    )

    checks = {
        "auc_weighted": auc_h,
        "h0_aucs": aucs_h0,
        "h0_met": bool(met_h0),
        "h05_aucs": aucs_h05,
        "h05_met": bool(met_h05),
        "h09_aucs": aucs_h09,
        "h09_met": bool(met_h09),
        "leakage_above_0_05": bool(leak_above),
        "max_leakage_E1_E2": float(max_leak_mp) if max_leak_mp_where is not None else float("nan"),
        "max_leakage_E1_E2_where": None
        if max_leak_mp_where is None
        else {"h": max_leak_mp_where[0], "encoder": max_leak_mp_where[1]},
        "s2_half": s2_half,
        "s2_half_all_met": bool(s2_half_all),
        "bacc_pairs": bacc_pairs,
        "bacc_all_met": bool(bacc_all_met),
        "bacc_all_min_met": bool(bacc_all_min_met),
    }
    return {
        "table1": table1,
        "table2": table2,
        "table3": table3,
        "table4": table4,
        "checks": checks,
    }


def fmt(x, nd=4):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if v != v:
        return "nan"
    return f"{v:.{nd}f}"


def print_tables(agg: dict) -> None:
    print("\n========== TABLE 1: mean over seeds ==========", flush=True)
    hdr = (
        "h    enc  rule  frac   acc    bacc   Gpos   Gneg   "
        "S1     S2     S3     Sw1    Sw2    Sw3"
    )
    print(hdr, flush=True)
    for row in agg["table1"]:
        print(
            f"{row['h']:<4g} {row['encoder']:<3}  {row['rule']:<3}  "
            f"{fmt(row['frac_pos'])} {fmt(row['test_acc'])} {fmt(row['test_bacc'])} "
            f"{fmt(row['mean_G_pos'])} {fmt(row['mean_G_neg'])} "
            f"{fmt(row['S_1'])} {fmt(row['S_2'])} {fmt(row['S_3'])} "
            f"{fmt(row['S_w_1'])} {fmt(row['S_w_2'])} {fmt(row['S_w_3'])}",
            flush=True,
        )

    print("\n========== TABLE 2: detector AUC (-S_k vs separable) ==========", flush=True)
    print(
        "h    enc  spectrum    n  auc     meanS_sep  meanS_non  maxS_sep  minS_non  n_non_below",
        flush=True,
    )
    for row in agg["table2"]:
        print(
            f"{row['h']:<4g} {row['encoder']:<3}  {row['spectrum']:<10}  "
            f"{row['n_points']:<3} {fmt(row['auc'])}  {fmt(row['mean_S_sep'])}     "
            f"{fmt(row['mean_S_non'])}     {fmt(row['max_S_sep'])}    "
            f"{fmt(row['min_S_non'])}    {row['n_non_below_max_sep']}",
            flush=True,
        )

    print("\n========== TABLE 3: leakage (probe - class-only baseline) ==========", flush=True)
    print("h    enc  probe   class   leak    n", flush=True)
    for row in agg["table3"]:
        print(
            f"{row['h']:<4g} {row['encoder']:<3}  {fmt(row['probe_acc'])} {fmt(row['class_only_acc'])} "
            f"{fmt(row['leakage'])} {row['n']}",
            flush=True,
        )

    print("\n========== TABLE 4: mean data-weighted S_2 of R2 ==========", flush=True)
    print("h    enc  Sw2_R2  n", flush=True)
    for row in agg["table4"]:
        print(
            f"{row['h']:<4g} {row['encoder']:<3}  {fmt(row['S_w_2_R2'])} {row['n']}",
            flush=True,
        )

    ch = agg["checks"]
    print("\n========== CHECKS ==========", flush=True)
    print(f"h=0 weighted AUC E0,E1,E2={ch['h0_aucs']}  met={ch['h0_met']}", flush=True)
    print(f"h=0.5 weighted AUC E0,E1,E2={ch['h05_aucs']}  met={ch['h05_met']}", flush=True)
    print(f"h=0.9 weighted AUC E0,E1,E2={ch['h09_aucs']}  met={ch['h09_met']}", flush=True)
    print(
        f"leakage > 0.05 for E1 or E2 at some h: met={ch['leakage_above_0_05']} "
        f"max={fmt(ch['max_leakage_E1_E2'])} where={ch['max_leakage_E1_E2_where']}",
        flush=True,
    )
    print(f"R2 Sw2 h=0.9 >= half of h=0 for each encoder: met={ch['s2_half_all_met']}", flush=True)
    for p in ch["s2_half"]:
        print(
            f"  {p['encoder']}: h0={fmt(p['S_w_2_R2_h0'])} h09={fmt(p['S_w_2_R2_h09'])} "
            f"ratio={fmt(p['ratio'])} met={p['met']}",
            flush=True,
        )
    print(f"bacc all (h,encoder,rule) mean>=0.9: {ch['bacc_all_met']}", flush=True)
    print(f"bacc all (h,encoder,rule) min>=0.9: {ch['bacc_all_min_met']}", flush=True)
    for p in ch["bacc_pairs"]:
        print(
            f"  h={p['h']:g} {p['encoder']} {p['rule']}: mean_bacc={fmt(p['mean_bacc'])} "
            f"min_bacc={fmt(p['min_bacc'])} n={p['n']}",
            flush=True,
        )


def write_report(path: str, cfg: dict, agg: dict, log_path: str, total_seconds: float) -> None:
    ch = agg["checks"]
    lines = []
    lines.append("# G3c: the entropy detector on homophilous graphs")
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(
        f"Graph: {cfg['n_ent']} nodes, {cfg['n_classes']} classes "
        f"({cfg['per_class']} each), out-degree {cfg['out_deg']}, "
        f"h in {list(cfg['h_values'])}. "
        f"Features in R^{cfg['fdim']} with noise {cfg['feat_noise']}. "
        f"Form-S K={cfg['K']} d={cfg['d']} chi={cfg['chi']} q={cfg['q']} m={cfg['m']}. "
        f"Steps={cfg['steps']}, lr_pred={cfg['lr_pred']}, lr_enc={cfg['lr_enc']}. "
        f"Data seeds={list(cfg['data_seeds'])}, model seeds={list(cfg['model_seeds'])}, "
        f"beta=0 only. Encoders={list(ENCODERS)}. Wall time {total_seconds:.1f}s."
    )
    lines.append("")
    lines.append(
        "Each out-edge goes to a uniformly random other node of the same class with "
        "probability h, otherwise to a uniformly random other node of any class; the two "
        "out-neighbours of a node are distinct. Walks are all length-3 directed walks "
        f"({cfg['n_ent']} * {cfg['out_deg']}^3). Train/test is a 70/30 split of walks. "
        "Each rule trains on min(#positives, #negatives) of each label, sampled once from "
        "the training walks. Evaluation is on all test walks. Data-weighted spectra use "
        "rho_k = mean u u^T over the k-th members of the balanced training tuples, from "
        "the final embeddings. Leakage probe: multinomial logistic regression predicts "
        "class(x1) from u_{x2} on training walks, test accuracy on test walks. Class-only "
        "baseline: for each class of x2, predict the most frequent class of x1 among "
        "training walks. Leakage = probe accuracy - class-only baseline."
    )
    lines.append("")
    lines.append("## Table 1. Mean over seeds: positives, accuracy, cut entropies")
    lines.append("")
    lines.append(
        "| h | encoder | rule | frac_pos | acc | bacc | "
        "S1 | S2 | S3 | Sw1 | Sw2 | Sw3 |"
    )
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in agg["table1"]:
        lines.append(
            f"| {row['h']:g} | {row['encoder']} | {row['rule']} | "
            f"{fmt(row['frac_pos'])} | {fmt(row['test_acc'])} | {fmt(row['test_bacc'])} | "
            f"{fmt(row['S_1'])} | {fmt(row['S_2'])} | {fmt(row['S_3'])} | "
            f"{fmt(row['S_w_1'])} | {fmt(row['S_w_2'])} | {fmt(row['S_w_3'])} |"
        )
    lines.append("")
    lines.append("## Table 2. Detector AUC of -S_k for cut-is-separable (pooled over R1, R2, R3)")
    lines.append("")
    lines.append(
        "| h | encoder | spectrum | n | AUC | mean S sep | mean S non | "
        "max S sep | min S non | n non-sep with S < max sep |"
    )
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in agg["table2"]:
        lines.append(
            f"| {row['h']:g} | {row['encoder']} | {row['spectrum']} | "
            f"{row['n_points']} | {fmt(row['auc'])} | {fmt(row['mean_S_sep'])} | "
            f"{fmt(row['mean_S_non'])} | {fmt(row['max_S_sep'])} | "
            f"{fmt(row['min_S_non'])} | {row['n_non_below_max_sep']} |"
        )
    lines.append("")
    lines.append("## Table 3. Leakage per (h, encoder)")
    lines.append("")
    lines.append("| h | encoder | probe | class-only | leakage | n |")
    lines.append("|---:|---|---:|---:|---:|---:|")
    for row in agg["table3"]:
        lines.append(
            f"| {row['h']:g} | {row['encoder']} | {fmt(row['probe_acc'])} | "
            f"{fmt(row['class_only_acc'])} | {fmt(row['leakage'])} | {row['n']} |"
        )
    lines.append("")
    lines.append("## Table 4. Mean data-weighted S_2 of R2")
    lines.append("")
    lines.append("| h | encoder | Sw2(R2) | n |")
    lines.append("|---:|---|---:|---:|")
    for row in agg["table4"]:
        lines.append(
            f"| {row['h']:g} | {row['encoder']} | {fmt(row['S_w_2_R2'])} | {row['n']} |"
        )
    lines.append("")
    lines.append("## Checks")
    lines.append("")

    def met(flag: bool) -> str:
        return "met" if flag else "not met"

    def auc_list(vals):
        return ", ".join(f"{enc}={v:.6f}" for enc, v in zip(ENCODERS, vals))

    lines.append(
        f"- h = 0: data-weighted detector AUC >= 0.95 for each of E0, E1, E2. "
        f"**{met(ch['h0_met'])}** ({auc_list(ch['h0_aucs'])})"
    )
    lines.append(
        f"- h = 0.5: data-weighted detector AUC >= 0.9 for each of E0, E1, E2. "
        f"**{met(ch['h05_met'])}** ({auc_list(ch['h05_aucs'])})"
    )
    lines.append(
        f"- h = 0.9: data-weighted detector AUC >= 0.9 for each of E0, E1, E2. "
        f"**{met(ch['h09_met'])}** ({auc_list(ch['h09_aucs'])})"
    )
    where = ch["max_leakage_E1_E2_where"]
    where_s = "none" if where is None else f"h={where['h']:g}, {where['encoder']}"
    lines.append(
        f"- The leakage is above 0.05 for E1 or E2 at some h. "
        f"**{met(ch['leakage_above_0_05'])}** "
        f"(max leakage={ch['max_leakage_E1_E2']:.6f} at {where_s})"
    )
    s2_nums = ", ".join(
        f"{p['encoder']}: h0={p['S_w_2_R2_h0']:.6f}, h0.9={p['S_w_2_R2_h09']:.6f}, "
        f"ratio={p['ratio']:.6f}"
        for p in ch["s2_half"]
    )
    lines.append(
        f"- For each encoder, the mean data-weighted S_2 of R2 at h = 0.9 is at least half "
        f"of its value at h = 0. **{met(ch['s2_half_all_met'])}** ({s2_nums})"
    )
    bacc_nums = ", ".join(
        f"h={p['h']:g}/{p['encoder']}/{p['rule']}={p['mean_bacc']:.6f}(min {p['min_bacc']:.6f})"
        for p in ch["bacc_pairs"]
    )
    lines.append(
        f"- Every (h, encoder, rule) reaches test balanced accuracy >= 0.9. "
        f"**{met(ch['bacc_all_met'])}** ({bacc_nums})"
    )
    lines.append("")
    lines.append("## Unfinished or uncertain")
    lines.append("")
    lines.append(
        "Nothing unfinished. Detector AUC pools -S_k over R1, R2, R3 and all seeds "
        "(36 points in the full run: 3 rules x 3 cuts x 2 data seeds x 2 model seeds). "
        "Balanced-accuracy check uses the mean over seeds for each (h, encoder, rule) pair. "
        "rho_k is the mean outer product over the balanced training tuples, not all training walks. "
        "The class-only baseline uses all training walks, matching the leakage probe split."
    )
    lines.append("")
    lines.append("## Verbatim stdout of the final full run")
    lines.append("")
    lines.append("```")
    if os.path.isfile(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            lines.append(f.read().rstrip("\n"))
    else:
        lines.append("(log file missing)")
    lines.append("```")
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def run_experiment(quick: bool) -> dict:
    h_values = H_VALUES
    if quick:
        cfg = {
            "n_ent": 1500,
            "n_classes": 3,
            "per_class": 500,
            "out_deg": 2,
            "fdim": 8,
            "d": 4,
            "hidden": 8,
            "K": 4,
            "chi": 4,
            "q": 2,
            "m": 2,
            "feat_noise": 0.5,
            "emb_noise": 0.3,
            "steps": 40,
            "log_every": 20,
            "lr_pred": 0.03,
            "lr_enc": 0.01,
            "betas": (0.0,),
            "h_values": h_values,
            "data_seeds": (0,),
            "model_seeds": (0,),
            "probe_steps": 80,
            "probe_lr": 0.1,
            "quick": True,
        }
    else:
        cfg = {
            "n_ent": 1500,
            "n_classes": 3,
            "per_class": 500,
            "out_deg": 2,
            "fdim": 8,
            "d": 4,
            "hidden": 8,
            "K": 4,
            "chi": 4,
            "q": 2,
            "m": 2,
            "feat_noise": 0.5,
            "emb_noise": 0.3,
            "steps": 2000,
            "log_every": 500,
            "lr_pred": 0.03,
            "lr_enc": 0.01,
            "betas": (0.0,),
            "h_values": h_values,
            "data_seeds": (0, 1),
            "model_seeds": (0, 1),
            "probe_steps": 400,
            "probe_lr": 0.1,
            "quick": False,
        }

    print("G3c homophily experiment", flush=True)
    print(f"quick={quick}", flush=True)
    print(f"cfg={cfg}", flush=True)

    n_total = (
        len(h_values)
        * len(ENCODERS)
        * len(RULES)
        * len(cfg["betas"])
        * len(cfg["data_seeds"])
        * len(cfg["model_seeds"])
    )
    print(f"planned runs={n_total}", flush=True)

    runs = []
    t_all = time.perf_counter()
    i = 0
    for data_seed in cfg["data_seeds"]:
        for h in h_values:
            world = make_world(int(data_seed), float(h), cfg)
            in_deg = world["in_deg"]
            print(
                f"\n[world data_seed={data_seed} h={h:g}] n_walks={world['n_walks']} "
                f"n_train_walks={world['n_train_walks']} n_test_walks={world['n_test_walks']} "
                f"realized_h={world['realized_h']:.4f} n_same_edges={world['n_same_edges']} "
                f"in_deg min={int(in_deg.min())} max={int(in_deg.max())} "
                f"mean={float(in_deg.mean()):.3f} n_in0={int((in_deg == 0).sum())}",
                flush=True,
            )
            classes = world["classes"]
            classes_t = torch.tensor(classes, dtype=torch.int64)
            train_walks_np = world["train_walks"].numpy()
            test_walks_np = world["test_walks"].numpy()
            all_walks_np = world["all_walks"].numpy()
            class_only = class_only_baseline_acc(
                world["train_walks"],
                world["test_walks"],
                classes,
                int(cfg["n_classes"]),
            )
            print(f"  class-only baseline acc={class_only:.6f}", flush=True)
            for r_i, rule in enumerate(RULES):
                ss = np.random.SeedSequence(
                    [int(data_seed), 9001, int(r_i), int(round(1000.0 * float(h)))]
                )
                rng_b = np.random.default_rng(ss)
                tr_idx_np, tr_y_np, n_pos, n_neg_avail, n_use = balanced_train(
                    train_walks_np, classes, rule, rng_b
                )
                te_y_np = target_from_classes(rule, classes[test_walks_np])
                n_te_pos = int((te_y_np >= 0.5).sum())
                y_all = target_from_classes(rule, classes[all_walks_np])
                frac_pos = float((y_all >= 0.5).mean())
                print(
                    f"  rule {rule}: frac_pos={frac_pos:.6f} "
                    f"train_pos={n_pos} train_neg_avail={n_neg_avail} "
                    f"train_used_each={n_use} train_used={tr_idx_np.shape[0]} "
                    f"test_n={test_walks_np.shape[0]} "
                    f"test_pos={n_te_pos} test_neg={test_walks_np.shape[0] - n_te_pos}",
                    flush=True,
                )
                train_idx = torch.tensor(tr_idx_np, dtype=torch.int64)
                train_y = torch.tensor(tr_y_np, dtype=torch.float64)
                test_idx = world["test_walks"]
                test_y = torch.tensor(te_y_np, dtype=torch.float64)
                for beta in cfg["betas"]:
                    for model_seed in cfg["model_seeds"]:
                        for enc_name in ENCODERS:
                            i += 1
                            print(
                                f"\n=== [{i}/{n_total}] h={h:g} enc={enc_name} rule={rule} "
                                f"beta={beta:g} data_seed={data_seed} model_seed={model_seed} ===",
                                flush=True,
                            )
                            rec = train_one(
                                enc_name,
                                world,
                                train_idx,
                                train_y,
                                test_idx,
                                test_y,
                                classes_t,
                                float(beta),
                                int(model_seed),
                                cfg,
                                verbose=True,
                            )
                            rec["rule"] = rule
                            rec["n_train_pos"] = int(n_pos)
                            rec["n_train_neg"] = int(n_neg_avail)
                            rec["n_train_used_each"] = int(n_use)
                            rec["n_test_pos"] = n_te_pos
                            rec["frac_pos"] = float(frac_pos)
                            rec["class_only_acc"] = float(class_only)
                            rec["leakage"] = float(rec["probe_acc"] - class_only)
                            rec["realized_h"] = float(world["realized_h"])
                            runs.append(rec)
                            print(
                                f"    DONE acc={rec['test_acc']:.4f} bacc={rec['test_bacc']:.4f} "
                                f"Gpos={rec['mean_G_pos']:.4f} Gneg={rec['mean_G_neg']:.4f} "
                                f"S=[{rec['cuts'][1]['S']:.4f}, {rec['cuts'][2]['S']:.4f}, "
                                f"{rec['cuts'][3]['S']:.4f}] "
                                f"Sw=[{rec['cuts'][1]['S_w']:.4f}, {rec['cuts'][2]['S_w']:.4f}, "
                                f"{rec['cuts'][3]['S_w']:.4f}] "
                                f"erank={['%.3f' % x for x in rec['rho_eff_rank']]} "
                                f"probe={rec['probe_acc']:.4f} class_only={class_only:.4f} "
                                f"leak={rec['leakage']:.4f} "
                                f"time={rec['train_seconds']:.2f}s",
                                flush=True,
                            )

    total_seconds = time.perf_counter() - t_all
    print(f"\nall runs finished in {total_seconds:.1f}s", flush=True)
    agg = aggregate(runs)
    print_tables(agg)
    out = {
        "cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
        "runs": runs,
        "table1": agg["table1"],
        "table2": agg["table2"],
        "table3": agg["table3"],
        "table4": agg["table4"],
        "checks": agg["checks"],
        "total_seconds": float(total_seconds),
    }
    return out


def main() -> None:
    quick = parse_quick()
    log_path = "g3c_homophily_quick.log" if quick else "g3c_homophily.log"
    report_path = "REPORT.md"
    results_path = "results.json"
    tee = setup_script(log_path)
    t0 = time.perf_counter()
    try:
        out = run_experiment(quick)
        dump_json(results_path, out)
        print(f"wrote {results_path}", flush=True)
        total = time.perf_counter() - t0
        print(f"wall_seconds={total:.3f}", flush=True)
    finally:
        tee.close()
    with open(results_path, "r", encoding="utf-8") as f:
        import json

        out = json.load(f)
    write_report(report_path, out["cfg"], out, log_path, float(out["total_seconds"]))
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
