"""Training without the clause for as long as 5,000 exact steps take: the clauses with four and with two premises on AML walks, p = 6.

The comparisons at equal time (equal_time.py, long_time.py, long_clause.py) give exact and sampled quantifiers the same time. Training on the label
sentences alone was run only for as many steps as exact training, which takes a small part of that time (15 s against 354 s for four premises), and
its violation was still falling. This program continues it to the second at which 5,000 exact steps ended.

Design, fixed on 2026-12-26 at 18:20, before the first of these runs:
  program, data, label sentences, initial parameters, optimizer and seeds 0 to 4 are those of long_clause.py (four premises) and of shift_noise.Clause
  (two premises); the loss is one minus the mean of the two label sentences
  compared, paired by seed, at the end of 5,000 exact steps: the exact violation 1 - Sat of all three sentences, and each truth value by itself
  the result is reported whichever training ends with the lower violation
Changed at 20:00, after the first seed (four premises): after 20,000 steps a step took 4.5 to 5.1 ms instead of 3.0 ms, for a reason that was not found (other
  programs were running on the computer), and the run ended with 82,000 steps where about 117,000 fit. The time is therefore counted in steps: the time of
  5,000 exact steps divided by the 3.04 ms that a step took in the five runs of long_clause.py, rounded up to a thousand. This gives the training without the
  clause more steps than the clock did. `seconds` is the number of steps times 3.04 ms. The labels, the network and the random numbers are the same for
  both clauses, so one training per seed serves both, read off at 84,000 and at 117,000 steps. Exact values are formed without a subtraction
  (window_sums.py).

Run: py -3.13 -X utf8 no_clause_equal_time.py            (about 30 minutes on an RTX 4060 Laptop GPU; finished seeds are kept)
     py -3.13 -X utf8 no_clause_equal_time.py --summary
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "results_no_clause_equal_time.json"
KEEP = HERE.parents[1] / "work" / "longclause"                       # networks at the last step, for test_window_sums.py
MARKS = {100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000}
P, EXACT_STEPS = 6.0, 5000
NAMES = {"clause4": "four premises", "clause": "two premises"}
LENGTH = {"clause4": 5, "clause": 3}                                  # variables of the clause
load = lambda name: json.loads((HERE / name).read_text(encoding="utf-8"))["runs"]  # noqa: E731
STEP = float(np.mean([r["curve"][-1]["seconds"] / r["curve"][-1]["step"] for r in load("results_long_clause.json") if r["arm"] == "none"]))      # seconds per step


def exact_curves(setting):
    """The exact runs of the two studies, {seed: curve}."""
    runs = load("results_long_clause.json" if setting == "clause4" else "results_equal_time.json")
    return {r["seed"]: r["curve"] for r in runs if r["arm"] == "exact" and r.get("setting", "clause4") == setting}


def last_step(setting):
    longest = max(next(c["seconds"] for c in curve if c["step"] == EXACT_STEPS) for curve in exact_curves(setting).values())
    return int(np.ceil(longest / STEP / 1000) * 1000)


def train():
    import torch

    import long_clause as lc
    from clause_walks import count
    from window_sums import walk_sum
    act = lc.act
    G = lc.load()
    walks = {s: float(count(G["index"], K)) for s, K in LENGTH.items()}
    last = {s: last_step(s) for s in NAMES}
    print("walks", walks, "steps", last, f"{1000 * STEP:.3f} ms per step", flush=True)

    def factors(a, K, p):
        return [((1 - a) if k == K // 2 else a) ** p for k in range(K)]

    @torch.no_grad()
    def values(prob, setting):
        a, K = act.truth(prob.net, G["X"]), LENGTH[setting]
        m1, m2 = (float(walk_sum(factors(a, K, q), G["index"])) / walks[setting] for q in (P, 2 * P))
        A_pos, A_neg = (float(v) for v in prob.labels_sat(a[prob.facts]))
        rule = 1 - (m1 + lc.sn.EPS) ** (1 / P)
        return dict(A_rule=rule, A_pos=A_pos, A_neg=A_neg, Sat=(rule + A_pos + A_neg) / 3, s_eff=m1 * m1 / m2)

    runs = load(OUT.name) if OUT.exists() else []
    done = {r["seed"] for r in runs}
    for seed in lc.sn.SEEDS:
        if seed in done:
            continue
        prob, curves = lc.LongClause(G, seed), {s: [] for s in NAMES}
        for step in range(1, max(last.values()) + 1):
            A_pos, A_neg = prob.labels_sat(act.truth(prob.net, G["X"][prob.facts]))
            prob.opt.zero_grad(set_to_none=True)
            (1 - (A_pos + A_neg) / 2).backward()
            prob.opt.step()
            for s in NAMES:
                if step == last[s] or (step in MARKS and step < last[s]):
                    curves[s].append(dict(step=step, seconds=step * STEP, **values(prob, s)))
        torch.save(prob.net.state_dict(), KEEP / f"labels_only_{seed}.pt")
        for s in NAMES:
            runs.append(dict(setting=s, arm="none", seed=seed, curve=curves[s]))
            print(NAMES[s], "seed", seed, " ".join(f"{r['step']}:{r['Sat']:.4f}/{r['A_rule']:.3f}" for r in curves[s]), flush=True)
        OUT.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), seconds_per_step=STEP, runs=runs), indent=1), encoding="utf-8", newline="\n")
    summary()


def interval(x):
    x = np.asarray(x, dtype=float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    return x.mean(), x.mean() - h, x.mean() + h


def summary():
    runs = load(OUT.name)
    for setting, name in NAMES.items():
        mine, exact = {r["seed"]: r["curve"] for r in runs if r["setting"] == setting}, exact_curves(setting)
        seeds = sorted(mine)
        if len(seeds) < 5:
            continue
        end = {s: next(c for c in exact[s] if c["step"] == EXACT_STEPS) for s in seeds}

        def at(s, key):
            return float(np.interp(np.log(end[s]["seconds"]), np.log([c["seconds"] for c in mine[s]]), [c[key] for c in mine[s]]))
        v, e = np.array([1 - at(s, "Sat") for s in seeds]), np.array([1 - end[s]["Sat"] for s in seeds])
        print(f"{name}: without the clause {np.mean([mine[s][-1]['step'] for s in seeds]):,.0f} steps in {np.mean([end[s]['seconds'] for s in seeds]):.0f} s; violation {v.mean():.4f}, exact training {e.mean():.4f}; "
              "without the clause above exact training by {:+.1f} % [{:+.1f}, {:+.1f}]".format(*interval(100 * (v / e - 1))))
        for key, lab in (("Sat", "Sat"), ("A_rule", "clause"), ("A_pos", "labeled laundering transfers"), ("A_neg", "other labeled transfers")):
            a, b = np.array([at(s, key) for s in seeds]), np.array([end[s][key] for s in seeds])
            print(f"   {lab}: without {a.mean():.4f}, exact {b.mean():.4f}, exact minus without " + "{:+.4f} [{:+.4f}, {:+.4f}]".format(*interval(b - a)) + "  by seed " + " ".join(f"{x:+.3f}" for x in b - a))
        steps = sorted({c["step"] for s in seeds for c in mine[s]} & MARKS)
        print("   violation by step: " + "  ".join(f"{k:,}: {1 - np.mean([next(c['Sat'] for c in mine[s] if c['step'] == k) for s in seeds]):.4f}" for k in steps if all(any(c["step"] == k for c in mine[s]) for s in seeds)))


if __name__ == "__main__":
    summary() if "--summary" in sys.argv else train()
