"""Networks of the exact training runs of 5,000 steps (AML walks, p = 6, clauses with two and with four premises), for the test PR-AUC after long training.

The runs of equal_time.py (two premises) and long_clause.py (four premises) recorded the truth values and not the networks. This program repeats the exact runs with the
same data, labels, initial parameters and seeds 0 to 4, prints Sat next to the recorded values after 1,000, 2,000 and 5,000 steps, and saves the networks. Sums on the
GPU are not reproducible bit by bit, so a repeated run can end somewhere else (up to 0.006 in Sat in earlier repeats); a difference above 0.03 stops the program.

Question, written down on 2026-12-26 at 22:20, before the first of these runs: is the test PR-AUC after 5,000 exact steps higher than that of training on the labels alone,
(a) for the same time and (b) after 1,000 steps? detection_long.py makes the comparison, paired by seed; the result is reported whatever it is.

Run: py -3.13 -X utf8 exact_networks.py      (about 51 minutes on an RTX 4060 Laptop GPU; finished runs are kept)
"""
from __future__ import annotations

import pathlib

import torch

import long_clause as lc
import no_clause_equal_time as nc
from clause_walks import count
from shift_noise import Clause

HERE = pathlib.Path(__file__).resolve().parent
KEEP = HERE.parents[1] / "work" / "longclause" / "exact"
P, MARKS = 6.0, (1000, 2000, 5000)


def main():
    G4 = lc.load()
    graph = {"clause4": G4, "clause": dict(G4, N=float(count(G4["index"], 3)), sampler=lc.act.UniformWalkSampler(G4["index"], 3))}
    kind = {"clause4": lc.LongClause, "clause": Clause}
    KEEP.mkdir(parents=True, exist_ok=True)
    for seed in lc.sn.SEEDS:
        for setting in ("clause4", "clause"):
            if (KEEP / f"{setting}_{seed}_5000.pt").is_file():
                continue
            recorded = {c["step"]: c["Sat"] for c in nc.exact_curves(setting)[seed]}
            prob, gen, state, line = kind[setting](graph[setting], seed), torch.Generator(device=lc.dev).manual_seed(5000 + seed), {}, []
            for step in range(1, max(MARKS) + 1):
                prob.opt.zero_grad(set_to_none=True)
                prob.loss("exact", None, P, None, gen, state).backward()
                prob.opt.step()
                if step in MARKS:
                    sat = float(prob.exact_values(P)["Sat"])
                    assert abs(sat - recorded[step]) < 0.03, (setting, seed, step, sat, recorded[step])
                    line.append(f"{step}: Sat {sat:.4f} (recorded {recorded[step]:.4f})")
                    torch.save(prob.net.state_dict(), KEEP / f"{setting}_{seed}_{step}.pt")
            print(nc.NAMES[setting], "seed", seed, "; ".join(line), flush=True)


if __name__ == "__main__":
    main()
