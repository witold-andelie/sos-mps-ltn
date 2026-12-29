"""Coordinator check (round E): guarded p = 2 axioms with recursions only, no enumeration of S.

The walks with no laundering edge are exactly the temporal walks of the subgraph G_M obtained by deleting the
laundering edges (precedence between two edges depends only on those two edges). Hence, with recursion sums
  N, Z1 = sum G, Z2 = sum G^2 over all walks of G_train, and N_M, Z1_M, Z2_M over all walks of G_M,
  r2 = Z2_M / N_M                                       (mean of G^2 over the walks outside S)
  r1 = [(N - 2 Z1 + Z2) - (N_M - 2 Z1_M + Z2_M)] / (N - N_M)   (mean of (1 - G)^2 over S)
and A = 1 - sqrt(r + EPS). This script computes them for given runs and compares with the brute-force values in
verify_bf.json. Run from experiments/axw (GPU): python axw_guard_recursion.py exact_s0 uniform_B1024_s0
"""
import json
import math
import sys
import time

import numpy as np
import torch

from aml_walks import TemporalWalkIndex, forward_backward
from axw_core import D_DEFAULT, EPS, K_DEFAULT
from g4a2_common import WalkClassifier, load_aml_npz
from p2_walks import forward_p2

dev = torch.device("cuda")
data = load_aml_npz()
n = data["n_train"]
src, dst, t, lab = data["src"][:n], data["dst"][:n], data["t"][:n], data["label"][:n]
X = torch.from_numpy(data["X_edge"][:n]).to(dev, torch.float32)
keep = np.flatnonzero(lab == 0)
idx_all = TemporalWalkIndex(src, dst, t, D_DEFAULT, device=dev)
idx_M = TemporalWalkIndex(src[keep], dst[keep], t[keep], D_DEFAULT, device=dev)
keep_t = torch.as_tensor(keep, device=dev)
bf = json.load(open("verify_bf.json"))
out = {}
for name in sys.argv[1:]:
    ck = torch.load(f"runs/{name}/ckpt.pt", map_location=dev, weights_only=False)
    model = WalkClassifier(feat_dim=X.shape[1], mode="exact", K=K_DEFAULT).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        U = model.encode_all(X, chunk_size=500_000).to(torch.float64)
        W = model.W.to(torch.float64)
        Z2, N = forward_p2(W, U, idx_all, chunk_size=100_000)
        Z1, _ = forward_backward(W, U, idx_all, chunk_size=100_000)
        U_M = U[keep_t].contiguous()
        Z2m, Nm = forward_p2(W, U_M, idx_M, chunk_size=100_000)
        Z1m, _ = forward_backward(W, U_M, idx_M, chunk_size=100_000)
        model.W.to(torch.float32)
    Z1, Z2, Z1m, Z2m = (float(x) for x in (Z1, Z2, Z1m, Z2m))
    N, Nm = int(N), int(Nm)
    r2 = Z2m / Nm
    r1 = ((N - 2 * Z1 + Z2) - (Nm - 2 * Z1m + Z2m)) / (N - Nm)
    A1, A2 = 1 - math.sqrt(r1 + EPS), 1 - math.sqrt(r2 + EPS)
    ref = bf["runs"][name]
    res = {"N_w": N, "N_M": Nm, "n_S": N - Nm, "r1": r1, "r2": r2, "A1": A1, "A2": A2, "Sat": (A1 + A2) / 2,
           "seconds": time.perf_counter() - t0,
           "abs_diff_vs_enumeration": {k: abs((A1, A2, (A1 + A2) / 2, r1, r2)[i] - ref[k])
                                       for i, k in enumerate(("A1", "A2", "Sat", "r1", "r2"))}}
    out[name] = res
    print(f"{name}: N_w={N:,} N_M={Nm:,} |S|={N - Nm:,} (enumeration {bf['n_S_train']:,})  A1={A1:.8f} A2={A2:.8f} "
          f"Sat={(A1 + A2) / 2:.8f}  max|diff| vs enumeration {max(res['abs_diff_vs_enumeration'].values()):.2e}  "
          f"({res['seconds']:.1f} s)", flush=True)
    del U, U_M, model
    torch.cuda.empty_cache()
json.dump(out, open("guard_recursion.json", "w"), indent=1)
