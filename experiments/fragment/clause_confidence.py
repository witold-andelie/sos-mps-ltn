"""Confidence of the clauses with two, four and six premises on the training labels, over all temporal walks (window 1,440 minutes); on the CPU.

confidence = (walks whose premises and conclusion are laundering transfers) / (walks whose premises are laundering transfers), by the recursion with the labels as
truth values. Run: py -3.13 -X utf8 clause_confidence.py
"""
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
torch.set_num_threads(2)
import shift_noise as sn  # noqa: E402
from clause_walks import TemporalWalkIndex, count, walk_product_sum  # noqa: E402

act = sn.act


def main():
    data = act.load_aml_npz()
    n = data["n_train"]
    index = TemporalWalkIndex(data["src"][:n], data["dst"][:n], data["t"][:n], act.D, device="cpu")
    y = torch.from_numpy((data["label"][:n] > 0).astype(np.float64))
    print(f"{n:,} transfers, base rate {float(y.mean()):.5f}")
    for K in (3, 5, 7):
        N = float(count(index, K))
        one = torch.ones_like(y)
        prem = float(walk_product_sum([one if k == K // 2 else y for k in range(K)], index))
        both = float(walk_product_sum([y] * K, index))
        print(f"K={K}: {N:,.0f} walks, premises true on {prem:,.0f}, conclusion true on {both:,.0f} of them, confidence {both / prem:.3f}, "
              f"violated walks {prem - both:,.0f} = share 1/{N / (prem - both):,.0f}", flush=True)


if __name__ == "__main__":
    main()
