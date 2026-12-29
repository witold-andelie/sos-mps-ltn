"""Half of the time on the labels alone, the other half with the clause: AML walks, p = 6, total time that of 5,000 exact steps.

For the same time, training on the labels alone ended with a lower violation of the whole theory than exact training with the clause (no_clause_equal_time.py):
it takes about 20 times as many steps, and the label sentences profit from them, while the clause itself holds better with exact training. This program divides
the time between the two.

Design, fixed on 2026-12-26 at 21:05, before the first of these runs:
  phase one   the two label sentences alone, as in no_clause_equal_time.py, for half of the time of 5,000 exact steps
  phase two   1 - Sat with the clause at every step, for the other half; the optimizer starts anew (Adam, same learning rate)
  time        counted in steps: 3.04 ms for a step on the labels, for a step with the clause the mean of the earlier runs (long_clause.py, equal_time.py, long_time.py)
  arms        exact; four premises: at the same cost per step single batches and the moving average (weight 0.01) with B = 1,048,576 walks; two premises: the moving
              average with B = 65,536, which kept up with exact training there
  data, labels, initial parameters, random numbers and seeds 0 to 4 are those of the earlier runs; the halves are a rule and were not tuned
  compared, paired by seed, at the end of the time: exact violation 1 - Sat and each truth value, against exact training throughout, the labels alone throughout,
              the sampled variants, and the state after phase one; the result is reported whatever it is

Two other schedules were tried before with one seed (seed 0, four premises), both with an exact value of the clause at every 23rd step only. With 23 times the
weight at these steps the violation ended at 0.149 (clause_every_m.py; exact training 0.132, labels alone 0.109). With the last gradient of the clause reused in
the steps between, training was ahead for about 2,000 steps, then became unstable and ended without a finite value (clause_reuse.py). They were not run with more seeds.

Run: py -3.13 -X utf8 labels_first.py exact       (phase one and the exact arms of both clauses, about 40 minutes on an RTX 4060 Laptop GPU; finished runs are kept)
     py -3.13 -X utf8 labels_first.py sampled     (the sampled arms, about 40 minutes)
     py -3.13 -X utf8 labels_first.py --summary
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

import no_clause_equal_time as nc

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "results_labels_first.json"
KEEP = HERE.parents[1] / "work" / "longclause" / "labels_first"      # networks after each phase
P, KEYS = 6.0, ("Sat", "A_rule", "A_pos", "A_neg")
ARMS = {"exact": [("clause4", "exact", None), ("clause", "exact", None)],
        "sampled": [("clause4", "plugin", 1048576), ("clause4", "running", 1048576), ("clause", "running", 65536)]}


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))["runs"]


def per_step(setting, arm, B):
    """Mean seconds of a training step with the clause in the earlier runs."""
    if arm == "exact":
        return float(np.mean([next(c["seconds"] for c in curve if c["step"] == 5000) / 5000 for curve in nc.exact_curves(setting).values()]))
    runs = [r for r in read("results_long_clause.json" if setting == "clause4" else "results_long_time.json") if r["arm"] == arm and r["B"] == B and r.get("setting", "clause4") == setting]
    assert len(runs) == 5
    return float(np.mean([r["curve"][-1]["seconds"] / r["curve"][-1]["step"] for r in runs]))


def halves(setting, arm, B):
    """Steps of phase one and of phase two, seconds per step of phase two."""
    half, own = 5000 * per_step(setting, "exact", None) / 2, per_step(setting, arm, B)
    return round(half / nc.STEP), round(half / own), own


def train(part):
    import torch

    import long_clause as lc
    from clause_walks import count
    from shift_noise import Clause
    from window_sums import walk_sum
    act, dev = lc.act, lc.dev
    G4 = lc.load()
    walks = {s: float(count(G4["index"], K)) for s, K in nc.LENGTH.items()}
    graph = {"clause4": G4, "clause": dict(G4, N=walks["clause"], sampler=act.UniformWalkSampler(G4["index"], 3))}
    kind = {"clause4": lc.LongClause, "clause": Clause}
    KEEP.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def values(prob, setting):
        a, K = act.truth(prob.net, G4["X"]), nc.LENGTH[setting]
        f = lambda q: [((1 - a) if k == K // 2 else a) ** q for k in range(K)]  # noqa: E731
        m1, m2 = (float(walk_sum(f(q), G4["index"])) / walks[setting] for q in (P, 2 * P))
        A_pos, A_neg = (float(v) for v in prob.labels_sat(a[prob.facts]))
        rule = 1 - (m1 + lc.sn.EPS) ** (1 / P)
        return dict(A_rule=rule, A_pos=A_pos, A_neg=A_neg, Sat=(rule + A_pos + A_neg) / 3, s_eff=m1 * m1 / m2)

    first = {s: halves(s, "exact", None)[0] for s in nc.NAMES}
    print("phase one", first, "phase two", {(s, a, B): halves(s, a, B)[1:] for s, a, B in ARMS[part]}, flush=True)
    for seed in lc.sn.SEEDS:
        saved = {s: KEEP / f"phase_one_{s}_{seed}.pt" for s in nc.NAMES}
        if not all(f.is_file() for f in saved.values()):
            prob = lc.LongClause(G4, seed)
            for step in range(1, max(first.values()) + 1):
                A_pos, A_neg = prob.labels_sat(act.truth(prob.net, G4["X"][prob.facts]))
                prob.opt.zero_grad(set_to_none=True)
                (1 - (A_pos + A_neg) / 2).backward()
                prob.opt.step()
                for s in nc.NAMES:
                    if step == first[s]:
                        torch.save(prob.net.state_dict(), saved[s])
        for setting, arm, B in ARMS[part]:
            runs = read(OUT) if OUT.exists() else []
            if any((r["setting"], r["arm"], r["seed"]) == (setting, arm, seed) for r in runs):
                continue
            n1, n2, own = halves(setting, arm, B)
            prob, gen, state = kind[setting](graph[setting], seed), torch.Generator(device=dev).manual_seed(5000 + seed), {}         # a new optimizer
            prob.net.load_state_dict(torch.load(saved[setting], map_location=dev))
            rows = [dict(step=0, seconds=n1 * nc.STEP, **values(prob, setting))]
            marks = {s for s in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000) if s < n2} | {n2}
            for step in range(1, n2 + 1):
                prob.opt.zero_grad(set_to_none=True)
                prob.loss(arm, 0.01 if arm == "running" else None, P, B, gen, state).backward()
                prob.opt.step()
                if step in marks:
                    rows.append(dict(step=step, seconds=n1 * nc.STEP + step * own, **values(prob, setting)))
                    assert np.isfinite(rows[-1]["Sat"]), (setting, arm, seed, step)
            runs = [*(read(OUT) if OUT.exists() else []), dict(setting=setting, arm=arm, B=B, seed=seed, phase_one=n1, curve=rows)]
            OUT.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), runs=runs), indent=1), encoding="utf-8", newline="\n")
            torch.save(prob.net.state_dict(), KEEP / f"{setting}_{arm}_{seed}.pt")
            print(nc.NAMES[setting], arm, "seed", seed, " ".join(f"{r['step']}:{r['Sat']:.4f}/{r['A_rule']:.3f}/{r['A_pos']:.3f}/{r['A_neg']:.3f}" for r in rows), flush=True)


def ends(setting):
    """{name: {seed: values at the end of the time}} of the trainings that are compared."""
    exact = {s: next(c for c in curve if c["step"] == 5000) for s, curve in nc.exact_curves(setting).items()}
    at = lambda curve, s, key: float(np.interp(np.log(exact[s]["seconds"]), np.log([c["seconds"] for c in curve]), [c[key] for c in curve]))  # noqa: E731
    out = {}
    for r in read(OUT):
        if r["setting"] == setting:
            out.setdefault(f"labels first, then {r['arm']}", {})[r["seed"]] = r["curve"][-1]
            out.setdefault("after phase one", {})[r["seed"]] = r["curve"][0]
    out["exact throughout"] = exact
    alone = {r["seed"]: r["curve"] for r in read(nc.OUT.name) if r["setting"] == setting}
    out["labels alone throughout"] = {s: {k: at(c, s, k) for k in KEYS} for s, c in alone.items()}
    for B, file in ((1048576, "results_long_clause.json"), (65536, "results_long_clause.json" if setting == "clause4" else "results_long_time.json"), (1024, "results_small_batch.json")):
        for arm in ("plugin", "running"):                       # two runs with B = 1,024 ended at 92 and 95 % of the time; their last value is used
            o = {r["seed"]: r["curve"] for r in read(file) if r["arm"] == arm and r["B"] == B and r.get("setting", "clause4") == setting}
            if o:
                out[f"{arm} {B:,} throughout"] = {s: {k: at(c, s, k) for k in KEYS} for s, c in o.items()}
    return {k: v for k, v in out.items() if len(v) == 5}


def summary():
    for setting, name in nc.NAMES.items():
        E = ends(setting)
        print(name)
        for k, v in E.items():
            print(f"   {k:34s} violation {1 - np.mean([v[s]['Sat'] for s in range(5)]):.4f}  clause {np.mean([v[s]['A_rule'] for s in range(5)]):.4f}  laundering {np.mean([v[s]['A_pos'] for s in range(5)]):.4f}  "
                  f"other {np.mean([v[s]['A_neg'] for s in range(5)]):.4f}")
        for k in [k for k in E if k.startswith("labels first")]:
            for o in [o for o in E if o != k]:
                d = {q: nc.interval([E[k][s][q] - E[o][s][q] for s in range(5)]) for q in KEYS}
                rel = nc.interval([100 * ((1 - E[k][s]["Sat"]) / (1 - E[o][s]["Sat"]) - 1) for s in range(5)])
                print(f"   {k} minus {o}: " + "; ".join("{} {:+.4f} [{:+.4f}, {:+.4f}]".format(q, *d[q]) for q in KEYS) + "; violation {:+.1f} % [{:+.1f}, {:+.1f}]".format(*rel))


if __name__ == "__main__":
    summary() if "--summary" in sys.argv else train(sys.argv[1])
