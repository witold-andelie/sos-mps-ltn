"""Five more seeds (5 to 9) for one comparison: clause with two premises, p = 6, exact training for 5,000 steps against training on the labels alone for the same time.

Why: with seeds 0 to 4 the labels alone ended with a violation 9 % lower, the clause held better by 0.064 with exact training, and the sentence on the labeled laundering transfers less well by 0.114. All three intervals
exclude zero, but only just. Exact runs are not reproducible bit by bit, and with repeated exact runs of the same seeds (repeat_choices.py) the signs stayed in all 108 choices of one run per seed, while zero was
excluded in 52, 72, and 37 of them. Five seeds do not settle this comparison. With four premises all 32 choices agree, so no seeds are added there.

Design, fixed on 2026-12-26 at 23:55, before the first of these runs:
  program, data, label sentences, optimizer and numbers of steps as before: 5,000 exact steps (equal_time.py), 84,000 steps on the labels alone (no_clause_equal_time.py)
  primary      10 seeds, paired: for seeds 0 to 4 the runs that the paper reports, for seeds 5 to 9 the new ones; 95 % t intervals for the change of the violation in percent, the clause, and the laundering sentence
  further      seeds 5 to 9 alone; and 10 seeds with the mean of the repeats for seeds 0 to 4
  decision     a difference is called detectable for two premises only if the interval of the primary analysis excludes zero; the result is reported whatever it is, and no further seeds are added
  networks are kept, so that no run has to be repeated for another measure

Run: py -3.13 -X utf8 more_seeds.py               (about 43 minutes on an RTX 4060 Laptop GPU; finished seeds are kept)
     py -3.13 -X utf8 more_seeds.py --summary
     py -3.13 -X utf8 more_seeds.py --test        (a few steps, nothing is written)
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from scipy import stats

import no_clause_equal_time as nc

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "results_more_seeds.json"
KEEP = HERE.parents[1] / "work" / "longclause" / "more_seeds"
P, SEEDS, KEYS = 6.0, range(5, 10), ("Sat", "A_rule", "A_pos", "A_neg")
EXACT_STEPS, LABEL_STEPS = nc.EXACT_STEPS, nc.last_step("clause")


def train(test=False):
    import torch

    import long_clause as lc
    from clause_walks import count
    from shift_noise import Clause
    from window_sums import walk_sum
    act, G4 = lc.act, lc.load()
    G = dict(G4, N=float(count(G4["index"], 3)), sampler=None)
    exact_steps, label_steps = (30, 300) if test else (EXACT_STEPS, LABEL_STEPS)
    marks = {"exact": {1000, 2000, exact_steps}, "labels alone": {1000, 5000, 20000, 50000, label_steps}}
    print("exact steps", exact_steps, "steps on the labels alone", label_steps, flush=True)

    @torch.no_grad()
    def values(prob):
        a = act.truth(prob.net, G["X"])
        mean = float(walk_sum([(a if k != 1 else 1 - a) ** P for k in range(3)], G["index"])) / G["N"]
        A_pos, A_neg = (float(v) for v in prob.labels_sat(a[prob.facts]))
        rule = 1 - (mean + lc.sn.EPS) ** (1 / P)
        return dict(A_rule=rule, A_pos=A_pos, A_neg=A_neg, Sat=(rule + A_pos + A_neg) / 3)

    runs = json.loads(OUT.read_text(encoding="utf-8")) if OUT.is_file() else []
    done = {(r["arm"], r["seed"]) for r in runs}
    KEEP.mkdir(parents=True, exist_ok=True)
    for seed in ([0] if test else SEEDS):
        for arm, steps in (("exact", exact_steps), ("labels alone", label_steps)):
            if (arm, seed) in done and not test:
                continue
            prob, curve = Clause(G, seed), []
            for step in range(1, steps + 1):
                prob.opt.zero_grad(set_to_none=True)
                if arm == "exact":
                    prob.loss("exact", None, P, None, None, {}).backward()
                else:
                    A_pos, A_neg = prob.labels_sat(act.truth(prob.net, G["X"][prob.facts]))
                    (1 - (A_pos + A_neg) / 2).backward()
                prob.opt.step()
                if step in marks[arm]:
                    curve.append(dict(step=step, **values(prob)))
            print(arm, "seed", seed, "  ".join(f"{c['step']}: Sat {c['Sat']:.4f} clause {c['A_rule']:.4f} laundering {c['A_pos']:.4f} other {c['A_neg']:.4f}" for c in curve), flush=True)
            if test:
                print("   the values by the earlier program:", {k: round(v, 6) for k, v in prob.exact_values(P).items()})
                continue
            torch.save(prob.net.state_dict(), KEEP / f"{arm.split()[0]}_{seed}.pt")
            runs.append(dict(arm=arm, seed=seed, curve=curve))
            OUT.write_text(json.dumps(runs, indent=1), encoding="utf-8", newline="\n")


def both():
    """Values at the end of 5,000 exact steps for seeds 0 to 9: exact training (the runs that the paper reports), its mean over the repeated runs of seeds 0 to 4, and training on the labels alone."""
    new = {(r["arm"], r["seed"]): r["curve"][-1] for r in json.loads(OUT.read_text(encoding="utf-8"))}
    exact = {s: [next(c for c in v if c["step"] == EXACT_STEPS)] for s, v in nc.exact_curves("clause").items()}
    first = {s: v[0] for s, v in exact.items()}
    labels = {}
    for r in nc.load("results_no_clause_equal_time.json"):
        if r["setting"] == "clause":                              # read off at the second at which the exact run of the seed ended, as in the paper
            t = first[r["seed"]]["seconds"]
            labels[r["seed"]] = {k: float(np.interp(np.log(t), np.log([c["seconds"] for c in r["curve"]]), [c[k] for c in r["curve"]])) for k in KEYS}
    for r in nc.load("results_share_over_time.json"):
        if r["arm"] == "exact" and r["setting"] == "clause":
            exact[r["seed"]].append(next(c for c in r["curve"] if c["step"] == EXACT_STEPS))
    for r in json.loads((HERE / "results_exact_networks.json").read_text(encoding="utf-8")):
        if r["setting"] == "clause" and r["step"] == EXACT_STEPS:
            exact[r["seed"]].append(r)
    mean = {s: {k: float(np.mean([x[k] for x in v])) for k in KEYS} for s, v in exact.items()}
    for s in SEEDS:
        first[s] = mean[s] = new["exact", s]
        labels[s] = new["labels alone", s]
    return first, mean, labels


def interval(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    return x.mean(), x.mean() - h, x.mean() + h


def summary():
    first, mean, labels = both()
    for name, e, seeds in (("seeds 0 to 4, as in the paper", first, range(5)), ("PRIMARY, 10 seeds", first, range(10)), ("seeds 5 to 9 alone", first, SEEDS), ("10 seeds, mean of the repeats for 0 to 4", mean, range(10))):
        print(name)
        v = interval([100 * ((1 - labels[s]["Sat"]) / (1 - e[s]["Sat"]) - 1) for s in seeds])
        print("   violation, labels alone against exact: {:+.1f} [{:+.1f}, {:+.1f}] %".format(*v), "" if v[1] > 0 or v[2] < 0 else "  zero is inside")
        for k, lab in (("A_rule", "clause"), ("A_pos", "labeled laundering transfers"), ("A_neg", "other labeled transfers")):
            v = interval([e[s][k] - labels[s][k] for s in seeds])
            print(f"   {lab}, exact minus labels alone: " + "{:+.4f} [{:+.4f}, {:+.4f}]".format(*v), "" if v[1] > 0 or v[2] < 0 else "  zero is inside")


if __name__ == "__main__":
    if "--summary" not in sys.argv:
        train("--test" in sys.argv)
    if "--test" not in sys.argv:
        summary()
