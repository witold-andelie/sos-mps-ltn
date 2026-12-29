"""How does the effective share s_eff change while the predicate is trained?

kappa_law.py computes s_eff for the predicate after 1,000 exact steps, and B s_eff in the paper refers to this state. Here s_eff is computed exactly on
the way, for exact training and for the runs of long_time.py with the moving average that kept up with it (largest batches) or did not (B = 64):

  clause  p = 6:  exact, 5,000 steps;  B = 65,536, 46,000 steps        (B = 1,024: part A of late_weight.py)
  guard   p = 2:  exact, 5,000 steps;  B = 1,024, 56,000 steps;  B = 64, 58,000 steps

For the clause s_eff = E[Y]^2 / E[Y^2] with both means from the recursion; for the guard all guarded tuples are enumerated, and s_eff is their share times
E_S[v]^2 / E_S[v^2]. Same seeds and draws as in the other programs, so the value at step 1,000 of exact training repeats the one in results_kappa_law.json.

Run: py -3.13 -X utf8 share_over_time.py        (about 17 minutes per seed on an RTX 4060 Laptop GPU; finished runs are kept)
     py -3.13 -X utf8 share_over_time.py --summary
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np
import torch

import shift_noise as sn
from shift_noise import Clause, Guard, dev

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "results_share_over_time.json"
MARKS = [100, 200, 500, 1000, 2000, 5000]
JOBS = [("clause", 6.0, "exact", None, 5000), ("clause", 6.0, "running", 65536, 46000), ("guard", 2.0, "exact", None, 5000), ("guard", 2.0, "running", 1024, 56000), ("guard", 2.0, "running", 64, 58000)]
SEEDS = (0, 1, 2)


@torch.no_grad()
def share(prob, p):
    if isinstance(prob, Clause):
        return float(prob.mean_Y(p)[0].double() ** 2 / prob.mean_Y(2 * p)[0].double())
    c = prob.cfg
    if not hasattr(prob, "tuples"):
        prob.tuples = torch.cat([torch.cartesian_prod(*[torch.nonzero(prob.labels == k).squeeze(1)] * c["K"]) for k in range(c["C"])])
        assert abs(prob.tuples.shape[0] / float(c["N"]) ** c["K"] - prob.share) < 1e-12
    v = (1 - prob.net.forward_indexed([prob.U] * c["K"], [prob.tuples[:, k] for k in range(c["K"])]).double()) ** p
    return float(prob.share * v.mean() ** 2 / (v ** 2).mean())


def run(prob, arm, p, B, seed, last):
    marks = MARKS + ([10000, 20000, last] if arm == "running" else [])
    gen, state, rows = torch.Generator(device=dev).manual_seed(5000 + seed), {}, []
    for step in range(1, last + 1):
        prob.opt.zero_grad(set_to_none=True)
        prob.loss(arm, 0.01, p, B, gen, state).backward()
        prob.opt.step()
        if step in marks:
            rows.append(dict(step=step, s_eff=share(prob, p), **prob.exact_values(p)))
    return rows


def summary(runs):
    law = json.loads((HERE / "results_kappa_law.json").read_text(encoding="utf-8"))["settings"]
    ref = {(s, r["seed"]): 1 / r["kappa"] for s, n in (("clause", "clause_p6"), ("guard", "p2b_cfgB")) for r in law[n]}
    old = {(r["setting"], r["arm"], r["B"], r["seed"]): {c["step"]: c for c in r["curve"]} for n in ("results_equal_time.json", "results_long_time.json") for r in json.loads((HERE / n).read_text(encoding="utf-8"))["runs"]}
    for r in runs:
        if r["arm"] == "exact":
            now = next(c["s_eff"] for c in r["curve"] if c["step"] == 1000)
            print(f"check: {r['setting']} exact seed {r['seed']}, step 1,000: 1/s_eff {1 / now:,.0f}, in results_kappa_law.json {1 / ref[r['setting'], r['seed']]:,.0f}")
        else:
            both = [abs(c["Sat"] - old[r["setting"], r["arm"], r["B"], r["seed"]][c["step"]]["Sat"]) for c in r["curve"] if c["step"] in old.get((r["setting"], r["arm"], r["B"], r["seed"]), {})]
            print(f"check: {r['setting']} B = {r['B']:,} seed {r['seed']}: largest difference in Sat to the earlier run {max(both):.1e} ({len(both)} marks)")
    out = []
    for setting, p, arm, B, last in JOBS:
        mine = [r for r in runs if (r["setting"], r["arm"], r["B"]) == (setting, arm, B)]
        if not mine:
            continue
        rows = []
        for i, c in enumerate(mine[0]["curve"]):
            s = np.array([r["curve"][i]["s_eff"] for r in mine])
            rows.append(dict(step=c["step"], s_eff=float(s.mean()), low=float(s.min()), high=float(s.max()), violation=float(np.mean([1 - r["curve"][i]["Sat"] for r in mine]))))
        out.append(dict(setting=setting, p=p, arm=arm, B=B, seeds=len(mine), rows=rows))
        size = lambda x: f"B s_eff {B * x['s_eff']:.2g} ({B * x['low']:.2g} to {B * x['high']:.2g})" if B else f"1/s_eff {1 / x['s_eff']:,.0f} ({1 / x['high']:,.0f} to {1 / x['low']:,.0f})"  # noqa: E731, B023
        print(f"{setting} {'exact' if arm == 'exact' else f'moving average 0.01, B = {B:,}'} ({len(mine)} seeds): " + "; ".join(f"step {x['step']:,}: {size(x)}, violation {x['violation']:.3f}" for x in rows))
    (HERE / "results_share_over_time_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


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
    done = {(r["setting"], r["arm"], r["B"], r["seed"]) for r in runs}
    for seed in SEEDS:
        for setting, p, arm, B, last in JOBS:
            if (setting, arm, B, seed) in done:
                continue
            prob = Clause(G, seed) if setting == "clause" else Guard(core, seed)
            rows = run(prob, arm, p, B, seed, last)
            runs.append(dict(setting=setting, p=p, arm=arm, B=B, seed=seed, curve=rows))
            print(setting, arm, "B", B, "seed", seed, " ".join(f"{r['step']}:{r['s_eff']:.3g}/{r['Sat']:.4f}" for r in rows), flush=True)
            OUT.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), runs=runs), indent=1), encoding="utf-8", newline="\n")
    summary(runs)


if __name__ == "__main__":
    main()
