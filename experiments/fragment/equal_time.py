"""Exact against sampled quantifiers at equal training time and after more steps.

The training studies compare the two at an equal number of steps (1,000), but a sampled step is about ten times faster. Here every run is continued:
exact training to 5,000 steps, sampled training to 10,000 steps, which takes about as long as 1,000 exact steps. The exact truth values are recorded
on the way, together with the training time (evaluations excluded). Settings, data, initial parameters and random seeds are those of shift_noise.py,
so the values at step 1,000 of the arms exact, plugin and running repeat the runs in results_shift_noise.json.

  guard   forall_2 on a guard of share 1/512 of 64^4 synthetic tuples and its negation outside; B = 64, 256, 1024
  clause  L(e1) and L(e3) -> L(e2) on 27,440,166 AML walks with two label sentences, p = 6; B = 1024, 8192, 65536

Run: py -3.13 -X utf8 equal_time.py        (about 75 minutes on an RTX 4060 Laptop GPU; finished runs are kept, so it can be restarted)
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import torch

import shift_noise as sn
from shift_noise import Clause, Guard, dev

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "results_equal_time.json"
EXACT_MARKS = [100, 200, 500, 1000, 2000, 5000]
SAMPLED_MARKS = EXACT_MARKS + [10000]


def curve(prob, arm, beta, p, B, seed, marks):
    gen = torch.Generator(device=dev).manual_seed(5000 + seed)
    state, rows, seconds = {}, [], 0.0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(1, marks[-1] + 1):
        prob.opt.zero_grad(set_to_none=True)
        prob.loss(arm, beta, p, B, gen, state).backward()
        prob.opt.step()
        if step in marks:
            torch.cuda.synchronize()
            seconds += time.perf_counter() - t0
            rows.append(dict(step=step, seconds=seconds, **prob.exact_values(p)))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
    return rows


def main():
    os.chdir(sn.P2B)
    sys.path.insert(0, str(sn.P2B))
    sys.modules.pop("ref_g1_models", None)                 # experiments/axw has a file of the same name
    import p2b_core as core
    os.chdir(sn.act.AXW)
    G = sn.act.load()
    runs = json.loads(OUT.read_text(encoding="utf-8"))["runs"] if OUT.exists() else []
    done = {(r["setting"], r["arm"], r["B"], r["seed"]) for r in runs}
    for setting, p, Bs in (("clause", 6.0, (1024, 8192, 65536)), ("guard", 2.0, (64, 256, 1024))):
        for arm, beta, B in [("exact", None, None)] + [(a, b, B) for B in Bs for a, b in (("plugin", None), ("running", 0.01))]:
            for seed in sn.SEEDS:
                if (setting, arm, B, seed) in done:
                    continue
                prob = Clause(G, seed) if setting == "clause" else Guard(core, seed)
                rows = curve(prob, arm, beta, p, B, seed, EXACT_MARKS if arm == "exact" else SAMPLED_MARKS)
                runs.append(dict(setting=setting, p=p, arm=arm, beta=beta, B=B, seed=seed, curve=rows))
                print(setting, arm, "B", B, "seed", seed, " ".join(f"{r['step']}:{r['Sat']:.4f}({r['seconds']:.0f}s)" for r in rows), flush=True)
                OUT.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), runs=runs), indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
