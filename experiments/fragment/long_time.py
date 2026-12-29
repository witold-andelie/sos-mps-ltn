"""The largest and the smallest batches of equal_time.py, trained for as long as 5,000 exact steps take.

equal_time.py stops sampled training after 10,000 steps, about the time of 1,000 exact steps, but exact training goes on to 5,000 steps. Here sampled
training gets the same time. The numbers of steps were fixed before the first run, from the step times of equal_time.py, so that every run takes at
least as long as 5,000 exact steps (164 s and 253 s). 5 seeds each.

  largest batch, the best case for sampling, with one batch per step and with the moving average of weight 0.01
      clause  p = 6, B = 65,536: 46,000 steps        guard  p = 2, B = 1,024: 56,000 steps
  smallest batch, the worst case, with the moving average only (single batches of this size were far behind already)
      clause  p = 6, B = 1,024: 76,000 steps         guard  p = 2, B = 64: 58,000 steps

Settings, data, initial parameters and random draws are those of equal_time.py, so the first 10,000 steps repeat its runs. The summary compares
sampled with exact training at the seconds at which 1,000, 2,000 and 5,000 exact steps ended (sampled curve interpolated between its marks, linear in
the logarithm of time), paired by seed, with 95 % t intervals (n = 5).

Run: py -3.13 -X utf8 long_time.py        (about 110 minutes on an RTX 4060 Laptop GPU, after equal_time.py; finished runs are kept)
     py -3.13 -X utf8 long_time.py --summary        (only the summary, from the kept runs)
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np
import torch
from scipy import stats

import shift_noise as sn
from equal_time import curve
from shift_noise import Clause, Guard

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "results_long_time.json"
MARKS = [100, 200, 500, 1000, 2000, 5000, 10000, 20000]
ONE, AVERAGE = ("plugin", None), ("running", 0.01)
SETTINGS = (("clause", 6.0, 65536, 46000, (ONE, AVERAGE)), ("guard", 2.0, 1024, 56000, (ONE, AVERAGE)),
            ("guard", 2.0, 64, 58000, (AVERAGE,)), ("clause", 6.0, 1024, 76000, (AVERAGE,)))


def ci(x):
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def summary(runs):
    ref = json.loads((HERE / "results_equal_time.json").read_text(encoding="utf-8"))["runs"]
    out = []
    for setting, _, B, last, arms in SETTINGS:
        exact = {r["seed"]: {c["step"]: c for c in r["curve"]} for r in ref if (r["setting"], r["arm"]) == (setting, "exact")}
        for arm, _ in arms:
            mine = {r["seed"]: r["curve"] for r in runs if (r["setting"], r["arm"], r["B"]) == (setting, arm, B)}
            if len(mine) < 5:
                continue
            row = dict(setting=setting, arm=arm, B=B, steps=last, seconds=float(np.mean([mine[s][-1]["seconds"] for s in range(5)])),
                       violation={str(c["step"]): float(np.mean([1 - mine[s][i]["Sat"] for s in range(5)])) for i, c in enumerate(mine[0])})
            for exact_steps in (1000, 2000, 5000):
                t = [exact[s][exact_steps]["seconds"] for s in range(5)]
                v = np.array([np.interp(np.log(t[s]), np.log([c["seconds"] for c in mine[s]]), [1 - c["Sat"] for c in mine[s]]) for s in range(5)])
                e = np.array([1 - exact[s][exact_steps]["Sat"] for s in range(5)])
                row[f"at_exact_{exact_steps}"] = dict(seconds=float(np.mean(t)), exact=float(e.mean()), sampled=float(v.mean()), increase=ci(100 * (v / e - 1)), dSat=ci(e - v))
            out.append(row)
            print(f"{setting:6s} B={B:6d} {arm:8s} {last:,} steps in {row['seconds']:.0f} s | violation " + " ".join(f"{k}: {v:.4f}" for k, v in row["violation"].items() if int(k) >= 1000))
            for exact_steps in (1000, 2000, 5000):
                r = row[f"at_exact_{exact_steps}"]
                print(f"       at {r['seconds']:4.0f} s ({exact_steps:,} exact steps): exact {r['exact']:.4f}, sampled {r['sampled']:.4f}, increase " + "{:+.1f} [{:+.1f}, {:+.1f}] %".format(*r["increase"]), flush=True)
    (HERE / "results_long_time_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


def main():
    if "--summary" in sys.argv:
        return summary(json.loads(OUT.read_text(encoding="utf-8"))["runs"])
    os.chdir(sn.P2B)
    sys.path.insert(0, str(sn.P2B))
    sys.modules.pop("ref_g1_models", None)                 # experiments/axw has a file of the same name
    import p2b_core as core
    os.chdir(sn.act.AXW)
    G = sn.act.load()
    runs = json.loads(OUT.read_text(encoding="utf-8"))["runs"] if OUT.exists() else []
    done = {(r["setting"], r["arm"], r["B"], r["seed"]) for r in runs}
    for setting, p, B, last, arms in SETTINGS:
        for seed in sn.SEEDS:
            for arm, beta in arms:
                if (setting, arm, B, seed) in done:
                    continue
                prob = Clause(G, seed) if setting == "clause" else Guard(core, seed)
                rows = curve(prob, arm, beta, p, B, seed, MARKS + [last])
                runs.append(dict(setting=setting, p=p, arm=arm, beta=beta, B=B, seed=seed, curve=rows))
                print(setting, arm, "B", B, "seed", seed, " ".join(f"{r['step']}:{r['Sat']:.4f}({r['seconds']:.0f}s)" for r in rows), flush=True)
                OUT.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), runs=runs), indent=1), encoding="utf-8", newline="\n")
    summary(runs)


if __name__ == "__main__":
    main()
