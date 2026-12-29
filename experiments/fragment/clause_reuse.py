"""The gradient of the clause computed at every m-th training step and reused in between: AML walks, p = 6, at the time of 5,000 exact steps.

Second design, fixed on 2026-12-26 at 20:50, before its first run and after the first seed of clause_every_m.py was known. In that design the clause enters only
every m-th step, with m times its weight, and the first seed ended with a higher violation than exact training at every step and than training on the labels
alone. A likely reason is the optimizer: Adam divides by a running root mean square of the gradients, which a rare gradient of m times the size dominates, so
that the steps on the labels in between become small. Here every step has the full gradient of 1 - Sat, with a clause part that is up to m - 1 steps old:

  step        gradient of the two label sentences at the current parameters, plus the gradient of the clause from the last step at which it was computed
              (steps 1, m + 1, 2 m + 1, ...); both enter with the weights of 1 - Sat; the optimizer is unchanged
  m, time     as in clause_every_m.py: m = 23 (four premises) and 17 (two premises) by the rule that the clause takes about half of the time, not tuned; the time
              of 5,000 exact steps, counted in steps
  arms        exact; and at the same cost the two sampled quantifiers with B = 1,048,576 walks, single batches and the moving average (weight 0.01), whose
              gradients are computed and reused at the same steps (four premises)
  data, network, initial parameters, optimizer, random numbers and seeds 0 to 4 are those of long_clause.py and shift_noise.Clause
  compared, paired by seed, at the end of the time: exact violation 1 - Sat and each truth value, against exact training at every step, the labels alone, the
              sampled variants, and the first design; both designs are reported, whatever the result
Outcome of the first seed (21:01): ahead of all other trainings for about 2,000 steps (Sat 0.852 after 12 s), then unstable (0.779 at step 4,991) and without a
finite value from step 10,005 on. The other seeds and the sampled arms were not run. The plan said that there would be no third design; it was changed at
21:05, and labels_first.py, which needs neither rare large gradients nor old ones, was written and run with all five seeds.

Run: py -3.13 -X utf8 clause_reuse.py clause4 exact      (about 30 minutes on an RTX 4060 Laptop GPU; finished seeds are kept)
     py -3.13 -X utf8 clause_reuse.py clause4 plugin
     py -3.13 -X utf8 clause_reuse.py clause4 running
     py -3.13 -X utf8 clause_reuse.py clause exact       (about 22 minutes)
     py -3.13 -X utf8 clause_reuse.py --summary
"""
from __future__ import annotations

import json
import sys

import numpy as np

import clause_every_m as first
import no_clause_equal_time as nc

HERE = first.HERE
OUT = HERE / "results_clause_reuse.json"
KEEP = HERE.parents[1] / "work" / "longclause" / "reuse"             # networks at the last step
B, P = first.B, first.P
KEYS = ("Sat", "A_rule", "A_pos", "A_neg")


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
    m, last, own = first.schedule(setting, arm)
    marks = sorted({m * max(1, round(s / m)) for s in (100, 200, 500, 1000, 2000, 5000, 10000, 20000, 40000) if s < last} | {last})
    print(setting, arm, f"m = {m}, {last:,} steps, {last // m:,} clause gradients, {1000 * own:.1f} ms each, marks {marks}", flush=True)

    @torch.no_grad()
    def values(prob):
        a = act.truth(prob.net, G["X"])
        f = lambda q: [((1 - a) if k == K // 2 else a) ** q for k in range(K)]  # noqa: E731
        m1, m2 = (float(walk_sum(f(q), G["index"])) / walks for q in (P, 2 * P))
        A_pos, A_neg = (float(v) for v in prob.labels_sat(a[prob.facts]))
        rule = 1 - (m1 + lc.sn.EPS) ** (1 / P)
        return dict(A_rule=rule, A_pos=A_pos, A_neg=A_neg, Sat=(rule + A_pos + A_neg) / 3, s_eff=m1 * m1 / m2)

    runs = first.read(OUT.name) if OUT.exists() else []
    done = {(r["setting"], r["arm"], r["seed"]) for r in runs}
    for seed in lc.sn.SEEDS:
        if (setting, arm, seed) in done:
            continue
        prob, gen, state, rows = kind(G, seed), torch.Generator(device=dev).manual_seed(5000 + seed), {}, []
        params, held = prob.params(), None
        for step in range(1, last + 1):
            A_pos, A_neg = prob.labels_sat(act.truth(prob.net, G["X"][prob.facts]))
            if step % m == 1:                                    # prob.loss is 1 - Sat with the clause of this arm; without its label part the clause part is left
                full = prob.loss(arm, 0.01 if arm == "running" else None, P, None if arm == "exact" else B, gen, state)
                held = torch.autograd.grad(full - (1 - (A_pos + A_neg + 1) / 3), params, retain_graph=True)
            prob.opt.zero_grad(set_to_none=True)
            (1 - (A_pos + A_neg) / 3).backward()
            for q, g in zip(params, held):
                q.grad.add_(g)
            prob.opt.step()
            if step in marks:
                n = (step - 1) // m + 1                          # clause gradients so far
                rows.append(dict(step=step, seconds=n * own + (step - n) * nc.STEP, **values(prob)))
        runs = [r for r in (first.read(OUT.name) if OUT.exists() else []) if (r["setting"], r["arm"], r["seed"]) != (setting, arm, seed)]
        runs.append(dict(setting=setting, arm=arm, m=m, B=None if arm == "exact" else B, seed=seed, curve=rows))
        KEEP.mkdir(parents=True, exist_ok=True)
        torch.save(prob.net.state_dict(), KEEP / f"{setting}_{arm}_{seed}.pt")
        OUT.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), runs=runs), indent=1), encoding="utf-8", newline="\n")
        print("seed", seed, " ".join(f"{r['step']}:{r['Sat']:.4f}/{r['A_rule']:.3f}/{r['A_pos']:.3f}/{r['A_neg']:.3f}({r['seconds']:.0f}s)" for r in rows), flush=True)


def summary():
    groups = {}
    for name, file in (("reuse", OUT.name), ("m-fold weight", first.OUT.name)):
        for r in (first.read(file) if (HERE / file).exists() else []):
            groups.setdefault((r["setting"], r["arm"], name), {})[r["seed"]] = r["curve"]
    groups = {k: v for k, v in groups.items() if len(v) == 5}
    for (setting, arm, name), mine in groups.items():
        exact = {s: next(c for c in curve if c["step"] == 5000) for s, curve in nc.exact_curves(setting).items()}
        at = lambda curve, s, key: float(np.interp(np.log(exact[s]["seconds"]), np.log([c["seconds"] for c in curve]), [c[key] for c in curve]))  # noqa: E731
        me = {s: mine[s][-1] for s in range(5)}
        assert all(abs(me[s]["seconds"] / exact[s]["seconds"] - 1) < 0.01 for s in range(5))
        others = {"exact at every step": exact}
        alone = {r["seed"]: r["curve"] for r in first.read(nc.OUT.name) if r["setting"] == setting} if nc.OUT.exists() else {}
        if len(alone) == 5:
            others["labels alone"] = {s: {k: at(alone[s], s, k) for k in KEYS} for s in range(5)}
        if setting == "clause4":
            for a in ("plugin", "running"):
                o = {r["seed"]: r["curve"] for r in first.read("results_long_clause.json") if (r["arm"], r["B"]) == (a, B)}
                others[f"{a} B = {B:,} at every step"] = {s: {k: at(o[s], s, k) for k in KEYS} for s in range(5)}
        for (st, a, n), o in groups.items():
            if st == setting and (a, n) != (arm, name):
                others[f"{a}, {n}"] = {s: o[s][-1] for s in range(5)}
        mean = lambda k: np.mean([me[s][k] for s in range(5)])  # noqa: E731
        print(f"{setting} {arm}, {name}: violation {1 - mean('Sat'):.4f}; clause {mean('A_rule'):.4f}, laundering {mean('A_pos'):.4f}, other {mean('A_neg'):.4f}")
        for label, o in others.items():
            print(f"   minus {label}: " + "; ".join("{} {:+.4f} [{:+.4f}, {:+.4f}]".format(k, *nc.interval([me[s][k] - o[s][k] for s in range(5)])) for k in KEYS)
                  + "; increase of the violation {:+.1f} % [{:+.1f}, {:+.1f}]".format(*nc.interval([100 * ((1 - me[s]["Sat"]) / (1 - o[s]["Sat"]) - 1) for s in range(5)])))


if __name__ == "__main__":
    summary() if "--summary" in sys.argv else train(*sys.argv[1:3])
