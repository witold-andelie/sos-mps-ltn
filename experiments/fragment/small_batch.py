"""The clause with four premises, B = 1,024: the two runs without an exact value once more, measured with sums that contain no subtraction.

In eight of the ten runs of long_clause.py with B = 1,024 the clause was true up to rounding at the last mark (88,000 steps), because the truth values of almost
all transfers had fallen to zero. The mean violation was then below the rounding error of the prefix sums, and in two runs (plugin, seed 4, and running, seed 2)
the difference of the prefix sums was negative, so that its sixth root was nan. This program repeats these two runs with the same data, initial parameters,
optimizer and random numbers, and changes only the measurement:
  exact values with sums that contain no subtraction (window_sums.py)
  marks every 4,000 steps after step 20,000, to see when the truth values fall
  in addition the share of the transfers with a truth value above 0.5, over all training transfers and over the labeled laundering transfers
The runs share the GPU, so their times mean nothing: `seconds` is the time of the first run at the same step (interpolated between its marks).
The networks at the last step are kept in work/longclause/ for test_window_sums.py. The other eight runs keep their values. In the two repeated runs the mean of
the sixth powers was 3e-44 and 6e-51. In the others it is not known; the rounding error of the prefix sums is about 1e-15 in this mean (an estimate from sums of
about 2e4 in float64), so that a recorded truth value of 1.000 stands for a value above about 0.995.

Run: py -3.13 -X utf8 small_batch.py plugin 4      (one process, about 7 minutes on an RTX 4060 Laptop GPU; writes its own part)
     py -3.13 -X utf8 small_batch.py running 2
     py -3.13 -X utf8 small_batch.py --merge       (all ten runs with B = 1,024 to results_small_batch.json, comparison with the first runs)
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
KEEP = HERE.parents[1] / "work" / "longclause"
B, LAST = 1024, 88000
FIRST = {(r["arm"], r["seed"]): r["curve"] for r in json.loads((HERE / "results_long_clause.json").read_text(encoding="utf-8"))["runs"] if r["B"] == B}


def part(arm, seed):
    return KEEP / f"small_batch_{arm}_{seed}.json"


def train(arm, seeds):
    import torch

    import long_clause as lc
    from window_sums import walk_sum

    class Measured(lc.LongClause):
        """Training is that of LongClause; only the exact values are computed differently."""

        @torch.no_grad()
        def exact_values(self, p):
            a = lc.act.truth(self.net, self.G["X"])
            m1, m2 = (float(walk_sum(lc.factors(a, q), self.G["index"])) / self.G["N"] for q in (p, 2 * p))
            A_pos, A_neg = (float(v) for v in self.labels_sat(a[self.facts]))
            rule = 1 - (m1 + lc.sn.EPS) ** (1 / p)
            return dict(A_rule=rule, A_pos=A_pos, A_neg=A_neg, Sat=(rule + A_pos + A_neg) / 3, s_eff=m1 * m1 / m2 if m2 > 0 else float("nan"), EY=m1,
                        above_half=float((a > 0.5).double().mean()), above_half_laundering=float((a[self.pos] > 0.5).double().mean()))

    lc.MARKS = [100, 200, 500, 1000, 2000, 5000, 10000] + list(range(20000, LAST, 4000))
    G = lc.load()
    for seed in seeds:
        if part(arm, seed).exists():
            continue
        prob = Measured(G, seed)
        rows = lc.curve(prob, arm, 0.01 if arm == "running" else None, B, seed, LAST)
        first = FIRST[arm, seed]
        for r in rows:
            r["seconds"] = float(np.interp(r["step"], [0] + [c["step"] for c in first], [0.0] + [c["seconds"] for c in first]))
        torch.save(prob.net.state_dict(), KEEP / f"small_batch_{arm}_{seed}.pt")
        part(arm, seed).write_text(json.dumps(dict(arm=arm, beta=0.01 if arm == "running" else None, B=B, seed=seed, curve=rows)), encoding="utf-8", newline="\n")
        print(arm, seed, " ".join(f"{r['step']}:{r['Sat']:.3f}/{r['A_rule']:.3f}/{r['A_pos']:.2f}/{r['above_half']:.4f}" for r in rows), flush=True)


def merge():
    runs, full = [], []
    for (arm, seed), first in sorted(FIRST.items()):
        if not any(np.isnan(c["Sat"]) for c in first):
            runs.append(dict(arm=arm, beta=0.01 if arm == "running" else None, B=B, seed=seed, curve=first))
            continue
        again = json.loads(part(arm, seed).read_text(encoding="utf-8"))
        full.append(again)
        now, keys = {c["step"]: c for c in again["curve"]}, ("Sat", "A_rule", "A_pos", "A_neg")
        print(arm, seed, "largest difference to the first run: " + " ".join(f"{c['step']}: {max(abs(now[c['step']][k] - c[k]) for k in keys if not np.isnan(c[k])):.1e}" for c in first))
        print("   step: clause / labeled laundering transfers / other / share of truth values above 0.5 (all, labeled laundering) / E[Y]")
        for c in again["curve"]:
            print(f"   {c['step']:6,}: " + " / ".join(f"{c[k]:.4f}" for k in ("A_rule", "A_pos", "A_neg", "above_half", "above_half_laundering")) + f" / {c['EY']:.1e}")
        runs.append(dict(again, curve=[now[c["step"]] for c in first]))                       # the marks of the first run
    for arm in ("plugin", "running"):
        ends = [r["curve"][-1] for r in runs if r["arm"] == arm]
        print(arm, "end of the runs, seeds 0 to 4: clause " + " ".join(f"{c['A_rule']:.4f}" for c in ends) + " | labeled laundering transfers " + " ".join(f"{c['A_pos']:.3f}" for c in ends)
              + " | other " + " ".join(f"{c['A_neg']:.3f}" for c in ends))
    (HERE / "results_small_batch.json").write_text(json.dumps(dict(runs=runs, repeated_with_all_marks=full), indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    merge() if "--merge" in sys.argv else train(sys.argv[1], [int(s) for s in sys.argv[2:]])
