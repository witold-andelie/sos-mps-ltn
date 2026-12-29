"""Coordinator check of the Colab AXW results by explicit walk enumeration (no forward_p2, no enumerate_S).

For every run in runs/: load ckpt.pt (step 1000), encode all edges, enumerate every temporal 3-walk of
  - the training prefix (first n_train edges): G on each walk; r1 = mean over walks with a laundering
    edge of (1 - G)^2, r2 = mean over the other walks of G^2, A = 1 - sqrt(r + EPS), Sat = (A1 + A2) / 2;
  - the validation prefix (first n_val edges) and the full graph: per-edge score = mean over positions k
    with c_k(e) > 0 of (sum of G over walks with w_k = e) / c_k(e); PR-AUC and ROC-AUC on [n_train, n_val)
    and [n_val, E).
and compare with result.json. The successor lists of the walk index are first checked against a numpy
brute force on random edges (src(e') = dst(e), 0 < t(e') - t(e) <= D).

Run from experiments/axw (GPU): python axw_verify_bf.py [run names...]
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from aml_walks import TemporalWalkIndex
from axw_core import D_DEFAULT, EPS, K_DEFAULT
from g4a2_common import WalkClassifier, load_aml_npz

RUNS = "runs"
dev = torch.device("cuda")
K = K_DEFAULT
assert K == 3


def check_index(index, src, dst, t, n_check=2000, seed=0):
    """Successor sets of the index vs numpy brute force on random edges."""
    rng = np.random.default_rng(seed)
    order = np.argsort(src, kind="stable")
    s_sorted = src[order]
    succ_lo = index.succ_lo.cpu().numpy()
    succ_hi = index.succ_hi.cpu().numpy()
    ord_src = index.ord_src.cpu().numpy()
    bad = 0
    tot = 0
    for e in rng.integers(0, len(src), n_check):
        a, b = np.searchsorted(s_sorted, dst[e], "left"), np.searchsorted(s_sorted, dst[e], "right")
        cand = order[a:b]
        dt = t[cand] - t[e]
        ref = set(cand[(dt > 0) & (dt <= math.floor(D_DEFAULT))].tolist())
        got = set(ord_src[succ_lo[e]:succ_hi[e]].tolist())
        bad += ref != got
        tot += len(ref)
    return bad, tot


def enumerate_walks(index, chunk=200_000):
    """All temporal 3-walks as int32 (N, 3) on the GPU, built from start edges by successor expansion."""
    parts = []
    E = index.E
    for s in range(0, E, chunk):
        w = torch.arange(s, min(s + chunk, E), device=dev, dtype=torch.int64).unsqueeze(1)
        for _ in range(K - 1):
            cur = w[:, -1]
            lo, hi = index.succ_lo[cur], index.succ_hi[cur]
            deg = hi - lo
            n = int(deg.sum())
            if n == 0:
                w = w[:0]
                break
            row = torch.repeat_interleave(torch.arange(w.shape[0], device=dev), deg)
            off = torch.arange(n, device=dev) - torch.repeat_interleave(torch.cumsum(deg, 0) - deg, deg)
            nxt = index.ord_src[torch.repeat_interleave(lo, deg) + off]
            w = torch.cat([w[row], nxt.unsqueeze(1)], 1)
        if w.shape[0]:
            parts.append(w.to(torch.int32))
    return torch.cat(parts, 0)


@torch.no_grad()
def G_on(model, U, walks, chunk=2_000_000):
    out = torch.empty(walks.shape[0], dtype=torch.float64, device=dev)
    for s in range(0, walks.shape[0], chunk):
        w = walks[s:s + chunk].to(torch.int64)
        out[s:s + chunk] = model.W.forward_indexed([U] * K, [w[:, k] for k in range(K)]).to(torch.float64)
    return out


@torch.no_grad()
def edge_scores_bf(walks, g, E):
    num = torch.zeros((K, E), dtype=torch.float64, device=dev)
    cnt = torch.zeros((K, E), dtype=torch.float64, device=dev)
    for k in range(K):
        idx = walks[:, k].to(torch.int64)
        num[k].index_add_(0, idx, g)
        cnt[k].index_add_(0, idx, torch.ones_like(g))
    pos = cnt > 0
    ratio = torch.where(pos, num / cnt.clamp_min(1), torch.zeros_like(num))
    npos = pos.sum(0)
    return torch.where(npos > 0, ratio.sum(0) / npos.clamp_min(1), torch.zeros(E, dtype=torch.float64, device=dev))


def main():
    data = load_aml_npz()
    src, dst, t, label = data["src"], data["dst"], data["t"], data["label"]
    X = torch.from_numpy(data["X_edge"]).to(dev, torch.float32)
    E, n_train, n_val = len(src), data["n_train"], data["n_val"]
    names = sys.argv[1:] or sorted(os.listdir(RUNS))
    lab_t = torch.as_tensor(label, device=dev) > 0

    walks = {}
    for tag, n in (("train", n_train), ("val", n_val), ("test", E)):
        t0 = time.time()
        idx = TemporalWalkIndex(src[:n], dst[:n], t[:n], D_DEFAULT, device=dev)
        if tag == "train":
            bad, tot = check_index(idx, src[:n], dst[:n], t[:n])
            print(f"index check on 2000 random training edges: {bad} mismatching successor sets ({tot} successors)")
        walks[tag] = enumerate_walks(idx)
        del idx
        torch.cuda.empty_cache()
        print(f"{tag}: E={n:,} walks={walks[tag].shape[0]:,} ({time.time() - t0:.1f} s)", flush=True)
    inS = lab_t[walks["train"].to(torch.int64)].any(1)
    n_S = int(inS.sum())
    print(f"train: |S| = {n_S:,}, N_w = {walks['train'].shape[0]:,}", flush=True)

    out = {"N_w_train": int(walks["train"].shape[0]), "n_S_train": n_S, "runs": {}}
    worst = {}
    for name in names:
        r = json.load(open(os.path.join(RUNS, name, "result.json")))
        ck = torch.load(os.path.join(RUNS, name, "ckpt.pt"), map_location=dev, weights_only=False)
        model = WalkClassifier(feat_dim=X.shape[1], mode="exact", K=K).to(dev)
        model.load_state_dict(ck["model"])
        model.eval()
        with torch.no_grad():
            U = model.encode_all(X, chunk_size=500_000)
        res = {"ckpt_step": int(ck["step"])}
        g = G_on(model, U[:n_train].contiguous(), walks["train"])
        r1 = float(((1 - g[inS]) ** 2).mean())
        r2 = float((g[~inS] ** 2).mean())
        A1, A2 = 1 - math.sqrt(r1 + EPS), 1 - math.sqrt(r2 + EPS)
        res.update(r1=r1, r2=r2, A1=A1, A2=A2, Sat=(A1 + A2) / 2)
        for tag, n, lo, hi in (("val", n_val, n_train, n_val), ("test", E, n_val, E)):
            g = G_on(model, U[:n].contiguous(), walks[tag])
            sc = edge_scores_bf(walks[tag], g, n).cpu().numpy()[lo:hi]
            y = label[lo:hi] > 0
            res[f"{tag}_pr_auc"] = float(average_precision_score(y, sc))
            res[f"{tag}_roc_auc"] = float(roc_auc_score(y, sc))
        diffs = {k: res[k] - r[k] for k in ("A1", "A2", "Sat", "val_pr_auc", "val_roc_auc", "test_pr_auc", "test_roc_auc")}
        res["diff_vs_colab"] = diffs
        out["runs"][name] = res
        for k, v in diffs.items():
            worst[k] = max(worst.get(k, 0.0), abs(v))
        print(f"{name:22s} Sat {res['Sat']:.6f} (colab {r['Sat']:.6f})  test PR-AUC {res['test_pr_auc']:.5f} "
              f"(colab {r['test_pr_auc']:.5f})  max|diff| {max(abs(v) for v in diffs.values()):.2e}", flush=True)
        del model, U, g
        torch.cuda.empty_cache()
    out["max_abs_diff"] = worst
    print("max |brute force - colab| over runs:", {k: f"{v:.2e}" for k, v in worst.items()})
    with open("verify_bf.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
