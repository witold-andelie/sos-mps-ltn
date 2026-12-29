"""Coordinator's check of G4a-2: why is per-edge walk sampling nearly exact on this graph?

On G_train (first 60 % of edges, D = 1440, K = 3):
1. distribution of c_k(e) over edges with at least one walk;
2. for a random FormS W and random unit vectors, the agent's sampler (S = 8) on 30,000 random
   edges per position: walk validity checked with my own code, G evaluated with my own Kraus
   propagation, relative error of c * mean(G) against the exact marginal from forward_backward.

run: PYTHONPATH=...\\work\\pyfix py -3.13 -X utf8 verify_g4a2.py <agent dir>
"""
import sys

import numpy as np
import torch

AGENT = sys.argv[1]
sys.path.insert(0, AGENT)
import aml_walks  # noqa: E402
from g4a2_common import WalkSampler  # noqa: E402
from ref_g1_models import FormS  # noqa: E402

torch.set_num_threads(4)
dev = "cuda"
z = np.load(f"{AGENT}/prep/aml.npz", allow_pickle=False)
n_tr = int(0.6 * len(z["src"]))
src = torch.as_tensor(z["src"][:n_tr].astype(np.int64))
dst = torch.as_tensor(z["dst"][:n_tr].astype(np.int64))
t = torch.as_tensor(z["t"][:n_tr].astype(np.int64))
lab = z["label"][:n_tr]
print(f"G_train: {n_tr} edges, {int(lab.sum())} positives")
idx = aml_walks.TemporalWalkIndex(src, dst, t, 1440, device=dev)
c = aml_walks.count_walks(idx, 3).cpu().numpy()
for k in range(3):
    ck = c[k][c[k] > 0]
    q = np.quantile(ck, [0.5, 0.9, 0.99, 0.999])
    print(f"1. k={k+1}: edges with walks {len(ck)} ({len(ck)/n_tr:.3f}); c quantiles 50/90/99/99.9 % "
          f"= {q.astype(int).tolist()}, max {int(ck.max())}; share with c <= 8: {np.mean(ck <= 8):.3f}; "
          f"share of all walks on edges with c <= 8: {ck[ck <= 8].sum()/ck.sum():.4f}")
    pk = c[k][lab == 1]
    print(f"   positives: with walks {np.mean(pk > 0):.3f}, median c among them "
          f"{int(np.median(pk[pk > 0])) if (pk > 0).any() else 0}")

torch.manual_seed(5)
d, chi, q_, m = 8, 4, 2, 2
W = FormS(3, d, [1, chi, chi, chi], q_, m).to(dev).float()
U = torch.randn(n_tr, d, device=dev)
U = U / U.norm(dim=1, keepdim=True)
with torch.no_grad():
    _, M = aml_walks.forward_backward(W, U, idx)
    Ts = [T.float() for T in W.get_T_list()]
M = M.double().cpu().numpy()


def G_batch(walks):  # walks (n, 3) edge ids -> truth values, my own propagation
    sigma = torch.ones(walks.shape[0], 1, 1, device=dev)
    for k, T in enumerate(Ts):
        u = U[walks[:, k]]
        chi_in = sigma.shape[1]
        R = torch.einsum("ni,nj->nij", u, u)
        X = torch.einsum("nab,nij->naibj", sigma, R).reshape(-1, chi_in * d, chi_in * d)
        Y = T @ X @ T.T
        Y = Y.reshape(-1, T.shape[0] // q_, q_, T.shape[0] // q_, q_)
        sigma = torch.einsum("nakbk->nab", Y)
    return torch.diagonal(sigma[:, :m, :m], dim1=1, dim2=2).sum(1)


sampler = WalkSampler(idx, K=3)
gen = torch.Generator(device=dev).manual_seed(9)
rng = np.random.default_rng(3)
S = 8
srcd, dstd, td = src.to(dev), dst.to(dev), t.to(dev)
for k in range(3):
    cand = np.flatnonzero(c[k] > 0)
    e = torch.as_tensor(rng.choice(cand, min(30000, len(cand)), replace=False), device=dev)
    w = sampler.sample_walks(e, k, S, gen).reshape(-1, 3)
    ok = ((dstd[w[:, 0]] == srcd[w[:, 1]]) & (dstd[w[:, 1]] == srcd[w[:, 2]])
          & (td[w[:, 0]] < td[w[:, 1]]) & (td[w[:, 1]] < td[w[:, 2]])
          & (td[w[:, 1]] - td[w[:, 0]] <= 1440) & (td[w[:, 2]] - td[w[:, 1]] <= 1440)
          & (w.view(-1, S, 3)[:, :, k] == e[:, None]).reshape(-1))
    with torch.no_grad():
        g = G_batch(w).view(-1, S).double().mean(1).cpu().numpy()
    ec = e.cpu().numpy()
    est = c[k][ec] * g
    ex = M[k][ec]
    rel = np.abs(est - ex) / np.maximum(ex, 1e-12)
    print(f"2. k={k+1}: walks valid {bool(ok.all())}; rel. error of S=8 estimate: median {np.median(rel):.4f}, "
          f"90 % {np.quantile(rel, 0.9):.4f}, max {rel.max():.4f}; corr(est, exact) "
          f"{np.corrcoef(est, ex)[0, 1]:.6f}; G across walks: mean {g.mean():.4f}")
print(f"peak GPU {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
