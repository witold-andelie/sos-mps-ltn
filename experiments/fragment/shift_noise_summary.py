"""Summary of shift_noise.py: how much of the loss of sampled training comes from the shifted objective and how much from gradient noise.

violation = 1 - Sat (exact value of the final network), all differences paired by seed, 95 % t intervals (n = 5), in percent of the exact run.
    total   = plugin - exact          shift = averaged - exact          noise = plugin - averaged
    without = plugin - unbiased and plugin - running: what removing the shift saves, with the exact expectation or with a moving average
Run: py -3.13 -X utf8 shift_noise_summary.py
"""
import json
import pathlib

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
runs = json.loads((HERE / "results_shift_noise.json").read_text(encoding="utf-8"))["runs"]
SEEDS = sorted({r["seed"] for r in runs})


def get(setting, p, B, arm, beta=None, key="Sat"):
    d = {r["seed"]: r[key] for r in runs if (r["setting"], r["p"], r["B"], r["arm"], r["beta"]) == (setting, p, B, arm, beta)}
    return np.array([d[s] for s in SEEDS]) if len(d) == len(SEEDS) else None


def ci(x):
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    return x.mean(), x.mean() - h, x.mean() + h


def fmt(x):
    return "{:+6.1f} [{:+6.1f}, {:+6.1f}]".format(*ci(100 * x))


out = []
for setting, p, B in sorted({(r["setting"], r["p"], r["B"]) for r in runs if r["B"]}, key=lambda t: (t[0], -t[1], t[2])):
    ex = 1 - get(setting, p, None, "exact")
    row = dict(setting=setting, p=p, B=B, exact_violation=float(ex.mean()))
    print(f"\n{setting} p={p:g} B={B}   violation after exact training {ex.mean():.4f}")
    v = {}
    for arm, beta in (("plugin", None), ("averaged", None), ("unbiased", None), ("running", 0.1), ("running", 0.01)):
        s = get(setting, p, B, arm, beta)
        if s is None:
            continue
        v[arm, beta] = 1 - s
        name = arm + (f" {beta:g}" if beta else "")
        parts = {k: float(get(setting, p, B, arm, beta, k).mean()) for k in runs[0] if k.startswith("A_")} if setting == runs[0]["setting"] else \
                {k: float(get(setting, p, B, arm, beta, k).mean()) for k in ("A_rule", "A_pos", "A_neg")}
        rel = v[arm, beta] / ex - 1
        row[name] = dict(violation=float((1 - s).mean()), increase=ci(100 * rel), **parts)
        print(f"  {name:13s} violation {(1 - s).mean():.4f}  increase {fmt(rel)} %   " + "  ".join(f"{k} {x:.3f}" for k, x in parts.items()))
    if ("averaged", None) in v and ("plugin", None) in v:
        shift, noise, total = v["averaged", None] / ex - 1, (v["plugin", None] - v["averaged", None]) / ex, v["plugin", None] / ex - 1
        row["shift"], row["noise"], row["total"] = ci(100 * shift), ci(100 * noise), ci(100 * total)
        print(f"  total {fmt(total)}   shift {fmt(shift)}   noise {fmt(noise)}   share of the shift {shift.mean() / total.mean():.2f}")
    for key in (("unbiased", None), ("running", 0.1), ("running", 0.01)):
        if key in v and ("plugin", None) in v:
            name = key[0] + (f" {key[1]:g}" if key[1] else "")
            row["saved by " + name] = ci(100 * (v["plugin", None] - v[key]) / ex)
            print(f"  plugin minus {name:13s} {fmt((v['plugin', None] - v[key]) / ex)}")
    out.append(row)
(HERE / "results_shift_noise_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
