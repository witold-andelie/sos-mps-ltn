"""Effective share of the clause, computed before the study with four premises was designed. No training: evaluation of three trained networks only.

The clause is "a transfer inside a chain of suspicious transfers is suspicious" for chains of 3, 5 and 7 transfers (two, four and six premises), with the
networks trained on the 3-chain clause (../ckpt, written by aml_clause_train.py), training graph, windows 1,440 min and none. The lines with a window of
1,440 minutes and p = 6 are the comparison of the effective share for two, four and six premises in the section on the size of a batch."""
import pathlib
import sys
import time

import torch

FR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FR))
import aml_clause_train as act  # noqa: E402
from clause_walks import TemporalWalkIndex, count, walk_product_sum  # noqa: E402

dev = torch.device("cuda")
data = act.load_aml_npz()
n = data["n_train"]
X = torch.from_numpy(data["X_edge"][:n].astype("float32")).to(dev)
for D in (1440.0, float("inf")):
    index = TemporalWalkIndex(data["src"][:n], data["dst"][:n], data["t"][:n], D, device=dev)
    for K in (3, 5, 7):
        N = float(count(index, K))
        for name in ("exact_p6_B0", "exact_p2_B0"):
            p = float(name.split("_p")[1].split("_")[0])
            out = []
            for seed in range(3):
                net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 1)).to(dev)
                net.load_state_dict(torch.load(FR / "ckpt" / f"clause_{name}_s{seed}.pt", map_location=dev))
                with torch.no_grad():
                    a = act.truth(net, X)
                    f = lambda q: [((1 - a) if k == K // 2 else a) ** q for k in range(K)]
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    m1 = float(walk_product_sum(f(p), index)) / N
                    torch.cuda.synchronize(); dt = time.perf_counter() - t0
                    m2 = float(walk_product_sum(f(2 * p), index)) / N
                    out.append((m1 ** (1 / p), m2 / m1 ** 2, dt, float((a > 0.5).double().mean())))
            print(f"D={D:6.0f} K={K} walks {N:,.0f} p={p:.0f}: violation " + " ".join(f"{o[0]:.4f}" for o in out) + " | 1/s_eff " + " ".join(f"{o[1]:,.0f}" for o in out)
                  + f" | value {1000 * out[-1][2]:.1f} ms | share a>0.5 " + " ".join(f"{o[3]:.4f}" for o in out), flush=True)
    del index
