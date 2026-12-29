"""Sampled steps first, exact steps at the end: is that a better use of a fixed training time than either of them alone?

Every run takes 5,000 steps with one batch of size B per step and then 400 exact steps with the same optimizer state. In all settings this takes no
longer than about 1,000 exact steps or 10,000 sampled steps, the two runs of equal_time.py it is compared with. Settings, data, initial parameters and
random draws are those of equal_time.py, so the first 5,000 steps repeat its runs `plugin`.

The numbers of steps were fixed before the first run. The runs of equal_time.py are read at the second at which a run ended here (interpolated between
their marks, linear in the logarithm of time; at their last mark if they ended up to 4 s earlier). Differences are paired by seed, with 95 % t intervals
(n = 5).

Run: py -3.13 -X utf8 sample_then_exact.py        (about 20 minutes on an RTX 4060 Laptop GPU, after equal_time.py; finished runs are kept)
     py -3.13 -X utf8 sample_then_exact.py --summary        (only the summary, from the kept runs)
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import numpy as np
import torch
from scipy import stats

import shift_noise as sn
from shift_noise import Clause, Guard, dev

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "results_sample_then_exact.json"
SAMPLED, EXACT = 5000, 400


def train(prob, p, B, seed):
    gen = torch.Generator(device=dev).manual_seed(5000 + seed)
    rows, seconds = [], 0.0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(1, SAMPLED + EXACT + 1):
        prob.opt.zero_grad(set_to_none=True)
        prob.loss("plugin" if step <= SAMPLED else "exact", None, p, B, gen, {}).backward()
        prob.opt.step()
        if step in (SAMPLED, SAMPLED + 100, SAMPLED + 200, SAMPLED + EXACT):
            torch.cuda.synchronize()
            seconds += time.perf_counter() - t0
            rows.append(dict(step=step, seconds=seconds, **prob.exact_values(p)))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
    return rows


def ci(x):
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def summary(runs):
    ref = json.loads((HERE / "results_equal_time.json").read_text(encoding="utf-8"))["runs"]
    fmt = lambda x: "{:+6.1f} [{:+6.1f}, {:+6.1f}]".format(*x)  # noqa: E731
    out = []

    def at(setting, arm, B, seed, seconds):
        c = next(r["curve"] for r in ref if (r["setting"], r["arm"], r["B"], r["seed"]) == (setting, arm, B, seed))
        assert c[-1]["seconds"] > seconds - 4
        return float(np.interp(np.log(seconds), np.log([x["seconds"] for x in c]), [1 - x["Sat"] for x in c]))

    for setting, Bs in (("guard", (64, 256, 1024)), ("clause", (1024, 8192, 65536))):
        for B in Bs:
            mine = sorted((r for r in runs if (r["setting"], r["B"]) == (setting, B)), key=lambda r: r["seed"])
            if len(mine) < 5:
                continue
            end = [r["curve"][-1]["seconds"] for r in mine]
            v = np.array([1 - r["curve"][-1]["Sat"] for r in mine])
            row = dict(setting=setting, B=B, violation=float(v.mean()), before_exact=float(np.mean([1 - r["curve"][0]["Sat"] for r in mine])), seconds=float(np.mean(end)))
            for name, arm, b in (("exact", "exact", None), ("one_batch", "plugin", B), ("moving_average", "running", B)):
                other = np.array([at(setting, arm, b, r["seed"], s) for r, s in zip(mine, end)])
                row["against_" + name] = ci(100 * (v / other - 1))
            out.append(row)
            print(f"{setting:6s} B={B:6d}: violation {row['before_exact']:.4f} -> {row['violation']:.4f} in {row['seconds']:.0f} s | at the same second (%): against exact {fmt(row['against_exact'])}"
                  f" | against one batch {fmt(row['against_one_batch'])} | against moving average {fmt(row['against_moving_average'])}", flush=True)
    (HERE / "results_sample_then_exact_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


def main():
    if "--summary" in sys.argv:
        return summary(json.loads(OUT.read_text(encoding="utf-8"))["runs"])
    os.chdir(sn.P2B)
    sys.path.insert(0, str(sn.P2B))
    sys.modules.pop("ref_g1_models", None)                 # experiments/axw has a file of the same name
    import p2b_core as core
    os.chdir(sn.act.AXW)
    runs = json.loads(OUT.read_text(encoding="utf-8"))["runs"] if OUT.exists() else []
    done = {(r["setting"], r["B"], r["seed"]) for r in runs}
    G = sn.act.load()
    for setting, p, Bs in (("clause", 6.0, (65536, 8192, 1024)), ("guard", 2.0, (64, 256, 1024))):
        for B in Bs:
            for seed in sn.SEEDS:
                if (setting, B, seed) in done:
                    continue
                prob = Clause(G, seed) if setting == "clause" else Guard(core, seed)
                rows = train(prob, p, B, seed)
                runs.append(dict(setting=setting, p=p, B=B, seed=seed, curve=rows))
                print(setting, "B", B, "seed", seed, " ".join(f"{r['step']}:{r['Sat']:.4f}({r['seconds']:.0f}s)" for r in rows), flush=True)
                OUT.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), sampled_steps=SAMPLED, exact_steps=EXACT, runs=runs), indent=1), encoding="utf-8", newline="\n")
    summary(runs)


if __name__ == "__main__":
    main()
