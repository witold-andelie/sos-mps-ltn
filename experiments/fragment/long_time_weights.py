"""Is the moving average of weight 0.01 a poor choice for the smallest batches of long_time.py?

With the smallest batches (B s_eff near 0.1) the runs of long_time.py with a moving average of weight 0.01 end behind exact training. Here the same runs
(same seeds, draws, and numbers of steps) use the weights 0.1 and 0.001. A step costs the same for every weight, so the comparison at the second at which
5,000 exact steps ended uses the times of the runs with weight 0.01; the runs of this program may share the GPU with others.

  clause  p = 6, B = 1,024: 76,000 steps        guard  p = 2, B = 64: 58,000 steps        5 seeds each

Run: py -3.13 -X utf8 long_time_weights.py        (about 75 minutes on an RTX 4060 Laptop GPU; finished runs are kept)
     py -3.13 -X utf8 long_time_weights.py --summary        (all runs and the summary; this is the content of long_time_weights.out)
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np
import torch

import shift_noise as sn
from equal_time import curve
from long_time import MARKS, ci
from shift_noise import Clause, Guard

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "results_long_time_weights.json"
SETTINGS = (("clause", 6.0, 1024, 76000), ("guard", 2.0, 64, 58000))
WEIGHTS = (0.001, 0.1)


def line(r):
    return f"{r['setting']} weight {r['beta']} B {r['B']} seed {r['seed']} " + " ".join(f"{c['step']}:{c['Sat']:.4f}" for c in r["curve"] if c["step"] >= 1000)


def summary(runs):
    print("\n".join(line(r) for r in sorted(runs, key=lambda r: (r["setting"], -r["beta"], r["seed"]))))
    ref = json.loads((HERE / "results_equal_time.json").read_text(encoding="utf-8"))["runs"]
    old = json.loads((HERE / "results_long_time.json").read_text(encoding="utf-8"))["runs"]
    out = []
    for setting, _, B, last in SETTINGS:
        exact = {r["seed"]: {c["step"]: c for c in r["curve"]} for r in ref if (r["setting"], r["arm"]) == (setting, "exact")}
        base = {r["seed"]: r["curve"] for r in old if (r["setting"], r["arm"], r["B"]) == (setting, "running", B)}
        for w in (0.1, 0.01, 0.001):
            mine = base if w == 0.01 else {r["seed"]: r["curve"] for r in runs if (r["setting"], r["beta"], r["B"]) == (setting, w, B)}
            seeds = sorted(mine)
            if len(seeds) < 2:
                continue
            row = dict(setting=setting, B=B, weight=w, seeds=len(seeds), violation={str(c["step"]): float(np.mean([1 - mine[s][i]["Sat"] for s in seeds])) for i, c in enumerate(mine[seeds[0]])})
            for name, exact_steps in (("short", None), ("full", 5000)):
                v, e = [], []
                for s in seeds:
                    sec, viol = [c["seconds"] for c in base[s]], [1 - c["Sat"] for c in mine[s]]
                    if exact_steps is None:                    # the end of 10,000 sampled steps, exact curve interpolated in the logarithm of time
                        i = [c["step"] for c in base[s]].index(10000)
                        ex = sorted(exact[s].values(), key=lambda c: c["seconds"])
                        v.append(viol[i])
                        e.append(np.interp(np.log(sec[i]), np.log([c["seconds"] for c in ex]), [1 - c["Sat"] for c in ex]))
                    else:
                        v.append(np.interp(np.log(exact[s][exact_steps]["seconds"]), np.log(sec), viol))
                        e.append(1 - exact[s][exact_steps]["Sat"])
                row[name] = ci(100 * (np.array(v) / np.array(e) - 1))
            out.append(row)
            print(f"{setting:6s} B={B:5d} weight {w:5g} ({len(seeds)} seeds) | violation " + " ".join(f"{k}: {x:.4f}" for k, x in row["violation"].items() if int(k) >= 1000)
                  + " | increase at equal time: short {:+.1f} [{:+.1f}, {:+.1f}] %".format(*row["short"]) + ", full {:+.1f} [{:+.1f}, {:+.1f}] %".format(*row["full"]), flush=True)
    (HERE / "results_long_time_weights_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


def main():
    runs = json.loads(OUT.read_text(encoding="utf-8"))["runs"] if OUT.exists() else []
    if "--summary" in sys.argv:
        return summary(runs)
    os.chdir(sn.P2B)
    sys.path.insert(0, str(sn.P2B))
    sys.modules.pop("ref_g1_models", None)                 # experiments/axw has a file of the same name
    import p2b_core as core
    os.chdir(sn.act.AXW)
    G = sn.act.load()
    done = {(r["setting"], r["beta"], r["seed"]) for r in runs}
    for w in WEIGHTS:
        for setting, p, B, last in SETTINGS:
            for seed in sn.SEEDS:
                if (setting, w, seed) in done:
                    continue
                prob = Clause(G, seed) if setting == "clause" else Guard(core, seed)
                rows = curve(prob, "running", w, p, B, seed, MARKS + [last])
                runs.append(dict(setting=setting, p=p, arm="running", beta=w, B=B, seed=seed, curve=rows))
                print(line(runs[-1]), flush=True)
                OUT.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), runs=runs), indent=1), encoding="utf-8", newline="\n")
    summary(runs)


if __name__ == "__main__":
    main()
