"""Time and memory of one training step with a sampled clause against batch size, next to the exact step.

Setting: the clause L(e1) and L(e3) -> L(e2) on 27,440,166 temporal walks of the AML training graph, p = 6, network and labels of
aml_clause_train.py (seed 0). A step is forward pass, backward pass and Adam update, the label sentences included. A batch of B walks evaluates the
network on 3 B edges, the exact recursion on all 3,047,007 edges once, so the two should cost about the same for B near one million.

Run: py -3.13 -X utf8 batch_cost.py        (about 2 minutes on an RTX 4060 Laptop GPU)
"""
from __future__ import annotations

import json
import pathlib
import time

import numpy as np
import torch

import shift_noise as sn
from shift_noise import Clause, dev

HERE = pathlib.Path(__file__).resolve().parent
SIZES = [2 ** k for k in range(10, 22)]


def measure(G, arm, B, reps=30, warm=5):
    prob = Clause(G, 0)
    gen = torch.Generator(device=dev).manual_seed(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ms = []
    for i in range(warm + reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        prob.opt.zero_grad(set_to_none=True)
        prob.loss(arm, None, 6.0, B, gen, {}).backward()
        prob.opt.step()
        torch.cuda.synchronize()
        if i >= warm:
            ms.append(1000 * (time.perf_counter() - t0))
    return dict(arm=arm, B=B, median_ms=float(np.median(ms)), min_ms=float(min(ms)), max_ms=float(max(ms)), peak_gb=torch.cuda.max_memory_allocated() / 1e9)


def main():
    G = sn.act.load()
    out = [measure(G, "exact", None)]
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in out[0].items()}, flush=True)
    for B in SIZES:
        try:
            out.append(measure(G, "plugin", B))
        except torch.cuda.OutOfMemoryError:
            print("B", B, "out of memory", flush=True)
            break
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in out[-1].items()}, flush=True)
    out.append(measure(G, "exact", None))
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in out[-1].items()}, flush=True)
    (HERE / "results_batch_cost.json").write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), rows=out), indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
