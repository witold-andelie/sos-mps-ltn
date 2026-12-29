"""Coordinator's independent check of G4a-1 (agy).

1. Parse the raw CSV myself (csv module) and compare per row with prep/aml.npz via orig_row.
2. Walk counts for sampled edges by direct enumeration on my own predecessor lists, against
   the agent's count_walks; my own totals N_2 and all-laundering 2-walks.
3. Marginals m_3(e), m_2(e) of a random FormS on the full graph (agent's forward_backward,
   float64) against brute-force enumeration with my own Kraus propagation.

run: PYTHONPATH=...\\work\\pyfix py -3.13 -X utf8 verify_g4a.py <agent dir> <raw csv>
"""
import csv
import sys
import time
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch

AGENT, CSV = sys.argv[1], sys.argv[2]
sys.path.insert(0, AGENT)
import aml_walks  # noqa: E402
from ref_g1_models import FormS  # noqa: E402

torch.set_num_threads(4)
torch.set_default_dtype(torch.float64)
t0 = time.time()

# ---------------------------------------------------------------- 1. raw parse
acc_id = {}
src, dst, tmin, lab = [], [], [], []
base = datetime(2022, 9, 1)
with open(CSV, newline="") as f:
    r = csv.reader(f)
    header = next(r)
    for row in r:
        a = (row[1], row[2]); b = (row[3], row[4])
        src.append(acc_id.setdefault(a, len(acc_id)))
        dst.append(acc_id.setdefault(b, len(acc_id)))
        ts = datetime.strptime(row[0], "%Y/%m/%d %H:%M")
        tmin.append(int((ts - base).total_seconds() // 60))
        lab.append(int(row[10]))
src = np.array(src, np.int64); dst = np.array(dst, np.int64)
tmin = np.array(tmin, np.int64); lab = np.array(lab, np.int8)
tmin -= tmin.min()
E = len(src)
print(f"raw: E={E} accounts={len(acc_id)} positives={int(lab.sum())} "
      f"self={int((src == dst).sum())} t_max={tmin.max()}  ({time.time()-t0:.0f}s)")

z = np.load(f"{AGENT}/prep/aml.npz", allow_pickle=False)
orow = z["orig_row"].astype(np.int64)
print("npz keys:", sorted(z.files))
assert len(orow) == E and np.array_equal(np.sort(orow), np.arange(E))
ok_t = np.array_equal(z["t"].astype(np.int64), tmin[orow])
ok_l = np.array_equal(z["label"].astype(np.int8), lab[orow])
ok_self = np.array_equal(z["src"] == z["dst"], (src == dst)[orow])
# account relabeling must be a bijection consistent on both endpoints
pairs = np.unique(np.stack([np.concatenate([z["src"], z["dst"]]),
                            np.concatenate([src[orow], dst[orow]])], 1), axis=0)
ok_map = len(pairs) == len(acc_id) == len(np.unique(pairs[:, 0])) == len(np.unique(pairs[:, 1]))
ok_sort = bool(np.all(np.diff(z["t"].astype(np.int64)) >= 0))
print(f"1. per-row t {ok_t}, label {ok_l}, self-transfer {ok_self}, account bijection {ok_map}, "
      f"time-sorted {ok_sort}")
del pairs

# my own index: per account, incoming edges sorted by time (in raw row ids)
order_in = np.lexsort((tmin, dst))
dst_s, t_in = dst[order_in], tmin[order_in]
start_in = np.searchsorted(dst_s, np.arange(len(acc_id) + 1))


def preds(e, D):
    a = src[e]; lo, hi = start_in[a], start_in[a + 1]
    ts = t_in[lo:hi]
    i0 = np.searchsorted(ts, tmin[e] - D, "left") if np.isfinite(D) else 0
    i1 = np.searchsorted(ts, tmin[e], "left")
    return order_in[lo + i0: lo + i1]


# my totals for K = 2
for D in (240, 1440):
    lo = np.searchsorted(dst_s * 10**6 + t_in, src * 10**6 + (tmin - D), "left")
    hi = np.searchsorted(dst_s * 10**6 + t_in, src * 10**6 + tmin, "left")
    n2 = int((hi - lo).sum())
    L = np.flatnonzero(lab == 1)
    allL = sum(int(lab[preds(e, D)].sum()) for e in L)
    onL = set()
    for e in L:
        p = preds(e, D); p = p[lab[p] == 1]
        if len(p):
            onL.add(e); onL.update(p.tolist())
    print(f"2. mine D={D}: N_2={n2} all-laundering 2-walks={allL} "
          f"f_L(allL)={len(onL)/len(L):.6f}")

# ---------------------------------------------------------------- 2. sampled counts
rng = np.random.default_rng(7)
sample = np.concatenate([rng.choice(np.flatnonzero(lab == 1), 300, replace=False),
                         rng.choice(E, 700, replace=False)])
inv = np.empty(E, np.int64); inv[orow] = np.arange(E)
zsrc = torch.as_tensor(z["src"].astype(np.int64)); zdst = torch.as_tensor(z["dst"].astype(np.int64))
zt = torch.as_tensor(z["t"].astype(np.int64))
for D in (240, 1440):
    idx = aml_walks.TemporalWalkIndex(zsrc, zdst, zt, D)
    c = aml_walks.count_walks(idx, 3).cpu().numpy()
    worst2 = worst3 = 0
    for e in sample:
        p = preds(e, D)
        c2 = len(p); c3 = sum(len(preds(x, D)) for x in p)
        worst2 = max(worst2, abs(c2 - c[1, inv[e]]))
        worst3 = max(worst3, abs(c3 - c[2, inv[e]]))
    print(f"2. sampled counts D={D}: max |c_2 diff| {worst2}, max |c_3 diff| {worst3} "
          f"(1000 edges)  ({time.time()-t0:.0f}s)")
    del idx, c

# ---------------------------------------------------------------- 3. marginals
K, d, chi, q, m, D = 3, 8, 4, 2, 2, 240
torch.manual_seed(11)
model = FormS(K, d, [1, chi, chi, chi], q, m)
g = torch.Generator().manual_seed(12)
U = torch.randn(E, d, generator=g); U = U / U.norm(dim=1, keepdim=True)   # sorted order
dev = "cuda" if torch.cuda.is_available() else "cpu"
idx = aml_walks.TemporalWalkIndex(zsrc, zdst, zt, D, device=dev)
with torch.no_grad():
    Z, marg = aml_walks.forward_backward(model.to(dev), U.to(dev), idx)
marg = marg.cpu().numpy(); Z = float(Z)
model = model.cpu()
with torch.no_grad():
    Ts = [T.numpy() for T in model.get_T_list()]
Uraw = np.empty((E, d)); Uraw[orow] = U.numpy()
print(f"3. agent Z={Z:.6e}, spread of sum_e m_k over k: "
      f"{np.ptp(marg.sum(1))/abs(Z):.2e}, peak GPU {torch.cuda.max_memory_allocated()/2**30:.2f} GB")


def G(es):
    sigma = np.ones((1, 1)); chi_in = 1
    for T, e in zip(Ts, es):
        u = Uraw[e]
        Y = (T @ np.kron(sigma, np.outer(u, u)) @ T.T).reshape(chi, q, chi, q)
        sigma = np.einsum("akbk->ab", Y)
    return float(np.trace(sigma[:m, :m]))


order_out = np.lexsort((tmin, src)); src_s, t_out = src[order_out], tmin[order_out]
start_out = np.searchsorted(src_s, np.arange(len(acc_id) + 1))


def succs(e):
    a = dst[e]; lo, hi = start_out[a], start_out[a + 1]
    ts = t_out[lo:hi]
    return order_out[lo + np.searchsorted(ts, tmin[e], "right"):
                     lo + np.searchsorted(ts, tmin[e] + D, "right")]


worst = {3: 0.0, 2: 0.0}; n_w = {3: 0, 2: 0}; checked = {3: 0, 2: 0}
for e in sample[:400]:
    walks3 = [(a, b, e) for b in preds(e, D) for a in preds(b, D)]
    if 0 < len(walks3) <= 20000:
        bf = sum(G(w) for w in walks3)
        worst[3] = max(worst[3], abs(bf - marg[2, inv[e]]) / max(1.0, abs(bf)))
        n_w[3] += len(walks3); checked[3] += 1
    p, s = preds(e, D), succs(e)
    if 0 < len(p) * len(s) <= 20000:
        bf = sum(G((a, e, c)) for a in p for c in s)
        worst[2] = max(worst[2], abs(bf - marg[1, inv[e]]) / max(1.0, abs(bf)))
        n_w[2] += len(p) * len(s); checked[2] += 1
for k in (3, 2):
    print(f"3. m_{k}: {checked[k]} edges with walks, {n_w[k]} walks enumerated, "
          f"max diff (abs below 1, rel above) {worst[k]:.3e}")
print(f"done in {time.time()-t0:.0f}s")
