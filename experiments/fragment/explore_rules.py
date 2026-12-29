"""Exploration: exact support and confidence of crisp chain rules on the AML training graph, and the cost of one exact
evaluation (value, value + gradient) of a clause over an MLP predicate on all temporal 3-walks."""
import itertools
import os
import pathlib
import time

import torch

from clause_walks import AXW, TemporalWalkIndex, clause_factors, count, walk_product_sum

os.chdir(AXW)
from g4a2_common import load_aml_npz  # noqa: E402

dev = torch.device("cuda")
data = load_aml_npz()
n = data["n_train"]
K = 3
y = torch.as_tensor(data["label"][:n] > 0, device=dev).double()
for D in (240.0, 1440.0, 4320.0):
    t0 = time.perf_counter()
    idx = TemporalWalkIndex(data["src"][:n], data["dst"][:n], data["t"][:n], D, device=dev)
    N = float(count(idx, K))
    print(f"D={D:.0f} min  E={n:,}  N_w={N:,.0f}  index {time.perf_counter() - t0:.1f}s", flush=True)
    one = torch.ones_like(y)
    for r in (1, 2):
        for A in itertools.combinations(range(K), r):
            sup = float(walk_product_sum([y if k in A else one for k in range(K)], idx))
            for c in range(K):
                if c in A:
                    continue
                both = float(walk_product_sum([y if (k in A or k == c) else one for k in range(K)], idx))
                base = float(walk_product_sum([y if k == c else one for k in range(K)], idx)) / N
                print(f"   L{[a + 1 for a in A]} -> L[{c + 1}]: support {sup:8.0f}  confidence {both / max(sup, 1):.3f}  base rate {base:.2e}")
    if D != 1440.0:
        del idx
        continue
    X = torch.from_numpy(data["X_edge"][:n]).to(dev, torch.float32)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 1)).to(dev)
    for p in (2.0, 6.0):
        for rep in range(3):
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            with torch.no_grad():
                a = torch.sigmoid(net(X).squeeze(1))
            torch.cuda.synchronize(); t1 = time.perf_counter()
            with torch.no_grad():
                s = walk_product_sum([f ** p for f in clause_factors(a, {0, 1}, {2}, K)], idx)
                v = 1 - (s / N) ** (1 / p)
            torch.cuda.synchronize(); t2 = time.perf_counter()
            a = torch.sigmoid(net(X).squeeze(1))
            s = walk_product_sum([f ** p for f in clause_factors(a, {0, 1}, {2}, K)], idx)
            g = 1 - (s / N) ** (1 / p)
            g.backward()
            torch.cuda.synchronize(); t3 = time.perf_counter()
        print(f"   p={p}: forall = {float(v):.6f}; MLP {t1 - t0:.4f}s, recursion {t2 - t1:.4f}s, MLP + recursion + backward {t3 - t2:.4f}s, "
              f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    del idx, X
