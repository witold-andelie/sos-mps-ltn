"""Why does the clause with the smallest batches and a moving average lose ground after 10,000 steps?

In long_time.py (clause, p = 6, B = 1,024, moving average of weight 0.01) the violation falls until step 10,000 and rises afterwards, while the truth
value of the clause grows and that of the positive labels falls. The arm multiplies the gradient of the batch mean r by (1/p) u^(1/p - 1), where u is
the moving average. This function of u is convex, so a fluctuating u gives the clause too much weight on average. Two measurements:

  A  the five runs of long_time.py again (same seeds and draws), with u and r of every step and the exact mean E[Y] every 20 steps. Printed are, per
     range of steps, B s_eff and the push of the clause, the mean of (u / E[Y])^(1/p - 1) r / E[Y]. It is 1 for an unbiased step and above 1 if the
     clause gets too much weight; the factor and the batch are taken together because u contains the batch. (The mean of the factor alone says nothing
     late in training: u falls towards 0 while no batch contains a violated walk, and the factor then exceeds 10^10 in steps whose gradient is 0.)
     r / E[Y] itself averages about 1.2 and not 1, because E[Y] is interpolated between its values and moves quickly.
  B  control: the same draws with the exact E[Y] in the factor, recomputed every 10 steps, for the same 76,000 steps. The noise of the batches is the
     same, the factor is right.

Run: py -3.13 -X utf8 late_weight.py        (about 65 minutes on an RTX 4060 Laptop GPU; finished runs are kept)
     py -3.13 -X utf8 late_weight.py --summary        (all runs and the summary; this is the content of late_weight.out)
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np
import torch

import shift_noise as sn
from long_time import ci
from shift_noise import Clause, dev

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "results_late_weight.json"
P, B, LAST, EVERY = 6.0, 1024, 76000, 20
RANGES = [(1000, 5000), (5000, 10000), (10000, 20000), (20000, 40000), (40000, 76000)]
MARKS = [1000, 2000, 5000, 10000, 20000, LAST]


def traced(G, seed):
    """The run of long_time.py with u and r of every step and E[Y] every 20 steps."""
    prob, gen = Clause(G, seed), torch.Generator(device=dev).manual_seed(5000 + seed)
    u, rows, means, shares = torch.zeros(LAST, device=dev), [], [], []
    state = {}
    for step in range(1, LAST + 1):
        if step % EVERY == 1:                                # parameters before the step, the ones the batch is evaluated with
            with torch.no_grad():
                means.append(float(prob.mean_Y(P)[0]))
                if step % 200 == 1:
                    shares.append(means[-1] ** 2 / float(prob.mean_Y(2 * P)[0]))
        prob.opt.zero_grad(set_to_none=True)
        prob.loss("running", 0.01, P, B, gen, state).backward()
        u[step - 1] = state["u"]
        prob.opt.step()
        if step in MARKS:
            rows.append(dict(step=step, **prob.exact_values(P)))
    u = u.double().cpu().numpy()
    r = np.empty_like(u)
    r[0], r[1:] = u[0], (u[1:] - 0.99 * u[:-1]) / 0.01      # the batch mean of every step follows from the moving average
    mu = np.exp(np.interp(np.arange(LAST), np.arange(0, LAST, EVERY), np.log(means)))
    w = ((u + sn.EPS) / (mu + sn.EPS)) ** (1 / P - 1)
    windows = []
    for a, b in RANGES:
        windows.append(dict(steps=[a, b], mean=float(mu[a:b].mean()), B_s_eff=float(B * np.mean(shares[a // 200:b // 200])), weight=float(w[a:b].mean()),
                            weight_median=float(np.median(w[a:b])), weight_with_batch=float((w[a:b] * r[a:b] / mu[a:b]).mean()), batch_ratio=float((r[a:b] / mu[a:b]).mean())))
    return dict(part="A", seed=seed, curve=rows, windows=windows)


def control(G, seed, marks=MARKS):
    """The same run with the exact mean, at most 9 steps old, in place of the moving average."""
    prob, gen = Clause(G, seed), torch.Generator(device=dev).manual_seed(5000 + seed)
    rows, u = [], None
    for step in range(1, marks[-1] + 1):
        if step % 10 == 1:
            with torch.no_grad():
                u = prob.mean_Y(P)[0]
        prob.opt.zero_grad(set_to_none=True)
        Y, al = prob.batch(P, B, 1, gen)
        A_pos, A_neg = prob.labels_sat(al)
        (1 - (A_pos + A_neg + 1 - (1 / P) * (u + sn.EPS) ** (1 / P - 1) * Y.mean()) / 3).backward()
        prob.opt.step()
        if step in marks:
            rows.append(dict(step=step, **prob.exact_values(P)))
    return dict(part="B", seed=seed, curve=rows)


def line(r):
    return f"{r['part']} seed {r['seed']} " + " ".join(f"{c['step']}:{c['Sat']:.4f}" for c in r["curve"])


def summary(runs):
    print("\n".join(line(r) for r in sorted(runs, key=lambda r: (r["part"], r["seed"]))))
    A = [r for r in runs if r["part"] == "A"]
    ref = {(r["arm"], r["B"], r["seed"]): r["curve"] for r in json.loads((HERE / "results_long_time.json").read_text(encoding="utf-8"))["runs"] if r["setting"] == "clause"}
    if A:
        same = max(abs(c["Sat"] - next(d["Sat"] for d in ref[("running", B, r["seed"])] if d["step"] == c["step"])) for r in A for c in r["curve"])
        print(f"A: {len(A)} runs, clause p = {P:g}, B = {B:,}, moving average 0.01; largest difference in Sat to long_time.py {same:.1e}")
        for i, (a, b) in enumerate(RANGES):
            v = {k: np.array([r["windows"][i][k] for r in A]) for k in ("mean", "B_s_eff", "weight", "weight_median", "weight_with_batch", "batch_ratio")}
            print(f"  steps {a:6,} to {b:6,}: E[Y] {v['mean'].mean():.2e}, B s_eff {v['B_s_eff'].mean():.3f} (seeds {v['B_s_eff'].min():.3f} to {v['B_s_eff'].max():.3f}), push of the clause relative to an unbiased step "
                  f"{v['weight_with_batch'].mean():.2f} (seeds {v['weight_with_batch'].min():.2f} to {v['weight_with_batch'].max():.2f}), r / E[Y] {v['batch_ratio'].mean():.2f}, median of the factor alone {v['weight_median'].mean():.2f}")
    U = {r["seed"]: r["curve"] for r in runs if r["part"] == "B"}
    if len(U) > 1:
        seeds = sorted(U)
        print(f"B: {len(U)} runs with the exact mean in the factor, recomputed every 10 steps")
        for i, m in enumerate(MARKS):
            old = [next(d for d in ref[("running", B, s)] if d["step"] == m) for s in seeds]
            d = np.array([U[s][i]["Sat"] - o["Sat"] for s, o in zip(seeds, old)])
            print(f"  step {m:6,}: Sat exact factor {np.mean([U[s][i]['Sat'] for s in seeds]):.4f}, moving average {np.mean([o['Sat'] for o in old]):.4f}, difference " + "{:+.4f} [{:+.4f}, {:+.4f}]".format(*ci(d))
                  + "   clause, positive, negative labels: " + " ".join(f"{np.mean([U[s][i][k] for s in seeds]):.3f} / {np.mean([o[k] for o in old]):.3f}" for k in ("A_rule", "A_pos", "A_neg")), flush=True)


def main():
    runs = json.loads(OUT.read_text(encoding="utf-8"))["runs"] if OUT.exists() else []
    if "--summary" in sys.argv:
        return summary(runs)
    os.chdir(sn.act.AXW)
    G = sn.act.load()
    done = {(r["part"], r["seed"]) for r in runs}
    for part, seed in [("B", s) for s in sn.SEEDS] + [("A", s) for s in sn.SEEDS]:
        if (part, seed) in done:
            continue
        runs.append(traced(G, seed) if part == "A" else control(G, seed))
        print(line(runs[-1]), flush=True)
        OUT.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), p=P, B=B, runs=runs), indent=1), encoding="utf-8", newline="\n")
    summary(runs)


if __name__ == "__main__":
    main()
