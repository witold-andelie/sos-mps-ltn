"""Break-even batch of the guarded sentences on the synthetic domain with 64^4 tuples and a guard share of 1/512 (shift_noise.Guard, p = 2).

The counterpart of batch_cost.py for the second setting of the comparison at equal time: median time of one training step (forward pass, backward pass,
Adam update) with the exact quantifiers and with one uniform batch of B tuples, for B = 2^6, 2^8, ..., and the batch size whose step costs as much as the
exact one (linear interpolation between the two neighboring sizes).

Run: py -3.13 -X utf8 batch_cost_guard.py        (about 2 minutes on an RTX 4060 Laptop GPU; nothing else may use the GPU)
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

from shift_noise import Guard, P2B, dev

HERE = pathlib.Path(__file__).resolve().parent
SIZES = [2 ** k for k in range(6, 23)]


def measure(core, arm, B, reps=30, warm=5):
    prob = Guard(core, 0)
    gen = torch.Generator(device=dev).manual_seed(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ms = []
    for i in range(warm + reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        prob.opt.zero_grad(set_to_none=True)
        prob.loss(arm, None, 2.0, B, gen, {}).backward()
        prob.opt.step()
        torch.cuda.synchronize()
        if i >= warm:
            ms.append(1000 * (time.perf_counter() - t0))
    return dict(arm=arm, B=B, median_ms=float(np.median(ms)), min_ms=float(min(ms)), max_ms=float(max(ms)), peak_gb=torch.cuda.max_memory_allocated() / 1e9)


def show(r):
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)


def main():
    os.chdir(P2B)
    sys.path.insert(0, str(P2B))
    sys.modules.pop("ref_g1_models", None)  # experiments/axw has a file of the same name
    import p2b_core as core
    rows = [measure(core, "exact", None)]
    show(rows[0])
    for B in SIZES:
        try:
            rows.append(measure(core, "plugin", B))
        except torch.cuda.OutOfMemoryError:
            print("B", B, "out of memory", flush=True)
            break
        show(rows[-1])
        if rows[-1]["median_ms"] > 2 * rows[0]["median_ms"]:
            break
    rows.append(measure(core, "exact", None))
    show(rows[-1])
    exact = np.mean([r["median_ms"] for r in rows if r["arm"] == "exact"])
    s = [r for r in rows if r["arm"] == "plugin"]
    B_eq = None
    for a, b in zip(s, s[1:]):
        if a["median_ms"] <= exact < b["median_ms"]:
            B_eq = a["B"] + (b["B"] - a["B"]) * (exact - a["median_ms"]) / (b["median_ms"] - a["median_ms"])
    print(f"exact step {exact:.1f} ms; break-even batch " + (f"{B_eq:,.0f} tuples" if B_eq else f"above {s[-1]['B']:,} tuples"))
    (HERE / "results_batch_cost_guard.json").write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), B_eq=B_eq, rows=rows), indent=1),
                                                        encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
