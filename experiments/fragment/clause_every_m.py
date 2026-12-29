"""The clause at every m-th training step only: exact and sampled quantifiers on AML walks, p = 6, at the time of 5,000 exact steps.

At equal time, training on the labels alone ended with a lower violation of the whole theory than exact training (no_clause_equal_time.py): it takes about 20
times as many steps, and the label sentences profit from them, while the clause itself holds better with exact training. Nothing forces an exact evaluation at
every step, however. This program takes the exact value at every m-th step and trains on the label sentences alone in between.

Design, fixed on 2026-12-26 at 20:25, before the first run (the first seed of no_clause_equal_time.py was known):
  m           one value, by rule and not tuned: between two steps with the clause, as many steps on the label sentences as take the same time as such a step
              costs in addition, so that the clause gets about half of the time (four premises m = 23, two premises m = 17)
  loss        at a step with the clause 1 - (A_pos + A_neg + m A_cl) / 3, at the other steps 1 - (A_pos + A_neg) / 3, so that the gradients of m steps add
              up to those of 1 - Sat at every step
  time        that of 5,000 exact steps, counted in steps as in no_clause_equal_time.py: 3.04 ms for a step on the labels, and for a step with the clause the
              mean of the runs of long_clause.py and equal_time.py
  arms        exact; and at the same cost per step the moving average (weight 0.01) with B = 1,048,576 walks (four premises)
  data, network, initial parameters, optimizer, random numbers and seeds 0 to 4 are those of long_clause.py and shift_noise.Clause
  compared, paired by seed, at the end of the time: exact violation 1 - Sat and each truth value, against exact training at every step, training on the labels
  alone and the sampled variants; the result is reported whichever training ends with the lower violation
  the training ends with a step that contains the clause; the values one step earlier, after m - 1 steps on the labels alone, are recorded as well

Outcome of the first seed (20:44, four premises, exact): violation 0.149, higher than exact training at every step (0.132) and the labels alone (0.109). A
likely reason is given in clause_reuse.py. The other seeds were not run; labels_first.py takes the place of this study.

Run: py -3.13 -X utf8 clause_every_m.py clause4 exact      (about 30 minutes on an RTX 4060 Laptop GPU; finished seeds are kept)
     py -3.13 -X utf8 clause_every_m.py clause4 running    (about 30 minutes)
     py -3.13 -X utf8 clause_every_m.py clause exact       (about 22 minutes)
     py -3.13 -X utf8 clause_every_m.py --summary
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

import no_clause_equal_time as nc

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "results_clause_every_m.json"
KEEP = HERE.parents[1] / "work" / "longclause" / "every_m"           # networks at the last step
B = 1048576
P = 6.0


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))["runs"]


def per_step(setting, arm):
    """Mean seconds of a step with the clause in the runs at every step."""
    if arm == "exact":
        return float(np.mean([next(c["seconds"] for c in curve if c["step"] == 5000) / 5000 for curve in nc.exact_curves(setting).values()]))
    return float(np.mean([r["curve"][-1]["seconds"] / r["curve"][-1]["step"] for r in read("results_long_clause.json") if (r["arm"], r["B"]) == (arm, B)]))


def schedule(setting, arm):
    """(m, number of steps, seconds of a step with the clause)."""
    exact, own = per_step(setting, "exact"), per_step(setting, arm)
    m = 1 + round((exact - nc.STEP) / nc.STEP)
    blocks = int(np.ceil(5000 * exact / (own + (m - 1) * nc.STEP)))
    return m, m * blocks, own


def train(setting, arm):
    import torch

    import long_clause as lc
    from clause_walks import count
    from shift_noise import Clause
    from window_sums import walk_sum
    act, dev, K = lc.act, lc.dev, nc.LENGTH[setting]
    G = lc.load()
    walks = float(count(G["index"], K))
    if K != 5:
        G = dict(G, N=walks, sampler=act.UniformWalkSampler(G["index"], K))
    kind = lc.LongClause if setting == "clause4" else Clause
    m, last, own = schedule(setting, arm)
    marks = sorted({m * max(1, round(s / m)) for s in (100, 200, 500, 1000, 2000, 5000, 10000, 20000, 40000) if s < last} | {last - 1, last})
    print(setting, arm, f"m = {m}, {last:,} steps, {last // m:,} with the clause, {1000 * own:.1f} ms each, marks {marks}", flush=True)

    @torch.no_grad()
    def values(prob):
        a = act.truth(prob.net, G["X"])
        f = lambda q: [((1 - a) if k == K // 2 else a) ** q for k in range(K)]  # noqa: E731
        m1, m2 = (float(walk_sum(f(q), G["index"])) / walks for q in (P, 2 * P))
        A_pos, A_neg = (float(v) for v in prob.labels_sat(a[prob.facts]))
        rule = 1 - (m1 + lc.sn.EPS) ** (1 / P)
        return dict(A_rule=rule, A_pos=A_pos, A_neg=A_neg, Sat=(rule + A_pos + A_neg) / 3, s_eff=m1 * m1 / m2)

    runs = read(OUT.name) if OUT.exists() else []
    done = {(r["setting"], r["arm"], r["seed"]) for r in runs}
    for seed in lc.sn.SEEDS:
        if (setting, arm, seed) in done:
            continue
        prob, gen, state, rows = kind(G, seed), torch.Generator(device=dev).manual_seed(5000 + seed), {}, []
        for step in range(1, last + 1):
            prob.opt.zero_grad(set_to_none=True)
            A_pos, A_neg = prob.labels_sat(act.truth(prob.net, G["X"][prob.facts]))
            loss = 1 - (A_pos + A_neg) / 3
            if step % m == 0:                                    # prob.loss is 1 - Sat; its label part is replaced by the one above
                full = prob.loss(arm, 0.01 if arm == "running" else None, P, None if arm == "exact" else B, gen, state)
                loss = loss + m * (full - (1 - (A_pos + A_neg + 1) / 3))
            loss.backward()
            prob.opt.step()
            if step in marks:
                rows.append(dict(step=step, seconds=(step // m) * own + (step - step // m) * nc.STEP, **values(prob)))
        runs = [r for r in (read(OUT.name) if OUT.exists() else []) if (r["setting"], r["arm"], r["seed"]) != (setting, arm, seed)]
        runs.append(dict(setting=setting, arm=arm, m=m, B=None if arm == "exact" else B, seed=seed, curve=rows))
        KEEP.mkdir(parents=True, exist_ok=True)
        torch.save(prob.net.state_dict(), KEEP / f"{setting}_{arm}_{seed}.pt")
        OUT.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), runs=runs), indent=1), encoding="utf-8", newline="\n")
        print("seed", seed, " ".join(f"{r['step']}:{r['Sat']:.4f}/{r['A_rule']:.3f}/{r['A_pos']:.3f}/{r['A_neg']:.3f}({r['seconds']:.0f}s)" for r in rows), flush=True)


def summary():
    runs = {}
    for r in read(OUT.name):
        runs.setdefault((r["setting"], r["arm"]), {})[r["seed"]] = r["curve"]
    for (setting, arm), mine in runs.items():
        if len(mine) < 5:
            print(setting, arm, "only", len(mine), "seeds")
            continue
        exact = {s: next(c for c in curve if c["step"] == 5000) for s, curve in nc.exact_curves(setting).items()}
        at = lambda curve, s, key: float(np.interp(np.log(exact[s]["seconds"]), np.log([c["seconds"] for c in curve]), [c[key] for c in curve]))  # noqa: E731
        others = {"exact at every step": {s: exact[s] for s in range(5)}}
        alone = {r["seed"]: r["curve"] for r in read(nc.OUT.name) if r["setting"] == setting} if nc.OUT.exists() else {}
        if len(alone) == 5:
            others["labels alone"] = {s: {k: at(alone[s], s, k) for k in ("Sat", "A_rule", "A_pos", "A_neg")} for s in range(5)}
        if arm != "exact" and len(runs.get((setting, "exact"), {})) == 5:
            others["exact at every m-th step"] = {s: runs[setting, "exact"][s][-1] for s in range(5)}
        if setting == "clause4":
            for a in ("plugin", "running"):
                o = {r["seed"]: r["curve"] for r in read("results_long_clause.json") if (r["arm"], r["B"]) == (a, B)}
                others[f"{a} B = {B:,} at every step"] = {s: {k: at(o[s], s, k) for k in ("Sat", "A_rule", "A_pos", "A_neg")} for s in range(5)}
        me = {s: mine[s][-1] for s in range(5)}
        assert all(abs(me[s]["seconds"] / exact[s]["seconds"] - 1) < 0.01 for s in range(5))
        print(f"{setting} {arm} every {schedule(setting, arm)[0]} steps: violation {1 - np.mean([me[s]['Sat'] for s in range(5)]):.4f}; clause {np.mean([me[s]['A_rule'] for s in range(5)]):.4f}, "
              f"laundering {np.mean([me[s]['A_pos'] for s in range(5)]):.4f}, other {np.mean([me[s]['A_neg'] for s in range(5)]):.4f}")
        others["the values one step earlier"] = {s: mine[s][-2] for s in range(5)}
        for name, o in others.items():
            print(f"   minus {name}: " + "; ".join("{} {:+.4f} [{:+.4f}, {:+.4f}]".format(k, *nc.interval([me[s][k] - o[s][k] for s in range(5)])) for k in ("Sat", "A_rule", "A_pos", "A_neg"))
                  + "; increase of the violation {:+.1f} % [{:+.1f}, {:+.1f}]".format(*nc.interval([100 * ((1 - me[s]["Sat"]) / (1 - o[s]["Sat"]) - 1) for s in range(5)])))


if __name__ == "__main__":
    summary() if "--summary" in sys.argv else train(*sys.argv[1:3])
