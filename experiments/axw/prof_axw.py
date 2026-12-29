"""Coordinator profiling of one exact step on edge prefixes: which part grows faster than |E|?
Run from experiments/axw: python prof_axw.py 200000 400000 800000"""
import sys
import time

import torch

from aml_walks import TemporalWalkIndex, count_walks
from g4a2_common import WalkClassifier, load_aml_npz
from axw_core import D_DEFAULT, EPS, K_DEFAULT, enumerate_S, eval_walks_on_U
from p2_walks import forward_p2

dev = torch.device("cuda")
data = load_aml_npz()


def sync():
    torch.cuda.synchronize(dev)
    return time.perf_counter()


for P in [int(x) for x in sys.argv[1:]]:
    src, dst, t, lab = data["src"][:P], data["dst"][:P], data["t"][:P], data["label"][:P]
    X = torch.from_numpy(data["X_edge"][:P]).to(dev, torch.float32)
    index = TemporalWalkIndex(src, dst, t, D_DEFAULT, device=dev)
    S_walks = enumerate_S(index, lab, K=K_DEFAULT)
    torch.manual_seed(0)
    model = WalkClassifier(feat_dim=X.shape[1], mode="exact", K=K_DEFAULT).to(dev)
    for rep in range(2):
        t0 = sync()
        U = model.encode_all(X, chunk_size=500_000)
        t1 = sync()
        Z2, _ = forward_p2(model.W, U, index, chunk_size=100_000)
        t2 = sync()
        gS = eval_walks_on_U(model.W, U, S_walks, chunk_size=100_000)
        t3 = sync()
        loss = Z2 * 1e-6 + gS.sum()
        loss.backward()
        t4 = sync()
        model.zero_grad(set_to_none=True)
    print(f"E={P:>9,} |S|={S_walks.shape[0]:>6} encode {t1-t0:7.2f}s  forward_p2 {t2-t1:7.2f}s  "
          f"S-eval {t3-t2:6.2f}s  backward {t4-t3:7.2f}s  peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB",
          flush=True)
    del index, S_walks, X, U, Z2, gS, loss, model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
