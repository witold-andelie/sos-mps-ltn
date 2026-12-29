"""Coordinator's check of G5 at K = 3, D = 1440 on G_train.

1. N_walks and c_k quantiles from count_walks; Z from forward_backward; times of both.
2. ST estimate of Z with my own truth evaluation: draw position-1 edges with probability
   proportional to c_1(e), one uniform walk through each, Z_hat = N_walks * mean G.
3. CT: probability that K uniform edges form a temporal walk = N_walks / E^K (exact), and the
   expected number of valid tuples in the largest budget the agent used.

run (from the agent directory): PYTHONPATH=...\\work\\pyfix py -3.13 -X utf8 verify_g5.py
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
import aml_walks  # noqa: E402
from g4a2_common import WalkClassifier, WalkSampler, load_aml_npz  # noqa: E402

torch.set_num_threads(4)
dev = "cuda"
K, D = 3, 1440
data = load_aml_npz(cap=None)
n = data["n_train"]
src = torch.as_tensor(data["src"][:n].astype(np.int64))
dst = torch.as_tensor(data["dst"][:n].astype(np.int64))
t = torch.as_tensor(data["t"][:n].astype(np.int64))
X = data["X_edge"][:n]
ckpt = torch.load("ckpt/best_exact_seed0.pt", map_location="cpu", weights_only=False)
clf = WalkClassifier(feat_dim=ckpt["feat_dim"], mode="exact", K=K)
clf.load_state_dict(ckpt["state_dict"])
clf = clf.to(dev).eval()
with torch.no_grad():
    U = torch.cat([clf.encode_slice(torch.from_numpy(X[s:s + 500_000]).to(dev)) for s in range(0, n, 500_000)])
print(f"E_train {n}, U {tuple(U.shape)}, row norms {U.norm(dim=1).min():.4f}..{U.norm(dim=1).max():.4f}")

idx = aml_walks.TemporalWalkIndex(src, dst, t, D, device=dev)
torch.cuda.synchronize(); t0 = time.time()
c = aml_walks.count_walks(idx, K)
torch.cuda.synchronize(); t_count = time.time() - t0
N_walks = float(c[0].sum())
ck = c[0][c[0] > 0].cpu().numpy()
print(f"1. N_walks {N_walks:.0f}; count_walks {t_count:.4f} s; c_1 quantiles 50/90/99/99.9 % "
      f"{np.quantile(ck, [0.5, 0.9, 0.99, 0.999]).astype(int).tolist()} max {int(ck.max())}")
with torch.no_grad():
    torch.cuda.synchronize(); t0 = time.time()
    Z, _ = aml_walks.forward_backward(clf.W, U, idx)
    torch.cuda.synchronize(); t_ex = time.time() - t0
Z = float(Z)
print(f"   Z exact {Z:.6e}; Z / N_walks {Z / N_walks:.6f}; forward_backward (no grad) {t_ex:.2f} s")

Ts = [T.float() for T in clf.W.get_T_list()]
d, q_, m = 8, 2, 2


def G_batch(walks):  # my own Kraus propagation, as in verify_g4a2
    sigma = torch.ones(walks.shape[0], 1, 1, device=dev)
    for k, T in enumerate(Ts):
        u = U[walks[:, k]]
        chi_in = sigma.shape[1]
        R = torch.einsum("ni,nj->nij", u, u)
        Xk = torch.einsum("nab,nij->naibj", sigma, R).reshape(-1, chi_in * d, chi_in * d)
        Y = (T @ Xk @ T.T).reshape(-1, T.shape[0] // q_, q_, T.shape[0] // q_, q_)
        sigma = torch.einsum("nakbk->nab", Y)
    return torch.diagonal(sigma[:, :m, :m], dim1=1, dim2=2).sum(1)


sampler = WalkSampler(idx, K=K)
srcd, dstd, td = src.to(dev), dst.to(dev), t.to(dev)
p1 = (c[0] / c[0].sum()).float()
for rep in range(3):
    gen = torch.Generator(device=dev).manual_seed(100 + rep)
    torch.cuda.synchronize(); t0 = time.time()
    total, cnt, ok = 0.0, 0, True
    for _ in range(4):
        e = torch.multinomial(p1, 500_000, replacement=True, generator=gen)
        w = sampler.sample_walks(e, 0, 1, gen).reshape(-1, K)
        ok &= bool(((dstd[w[:, 0]] == srcd[w[:, 1]]) & (dstd[w[:, 1]] == srcd[w[:, 2]])
                    & (td[w[:, 0]] < td[w[:, 1]]) & (td[w[:, 1]] < td[w[:, 2]])
                    & (td[w[:, 1]] - td[w[:, 0]] <= D) & (td[w[:, 2]] - td[w[:, 1]] <= D)).all())
        with torch.no_grad():
            g = G_batch(w).double()
        total += float(g.sum()); cnt += len(g)
    torch.cuda.synchronize(); dt = time.time() - t0
    Zh = N_walks * total / cnt
    print(f"2. ST rep {rep}: N = {cnt}, walks valid {ok}, Z_hat {Zh:.6e}, rel. error {abs(Zh - Z) / Z:.5f}, {dt:.2f} s")

p_valid = N_walks / float(n) ** K
print(f"3. CT: P(valid tuple) = N_walks / E^K = {p_valid:.3e}; expected valid tuples in 2e9 draws = {2e9 * p_valid:.4f}")
print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
