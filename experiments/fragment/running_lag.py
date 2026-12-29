"""Does the moving average of shift_noise.py lag behind the violation?

The arm `running` multiplies the gradient of the batch mean by (1/p) u^(1/p - 1), u = moving average of the batch means. If the violation falls during
training, u is larger than the exact mean E[Y], and the sentence enters the step with the weight (u / E[Y])^(1/p - 1) < 1 relative to an unbiased step.
This program repeats the runs with weight 0.01 (seeds 0 to 4, 1,000 steps) and records u, E[Y] and this relative weight.

Run: py -3.13 -X utf8 running_lag.py        (about 3 minutes on an RTX 4060 Laptop GPU)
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
MARKS = [10, 30, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]


def main():
    os.chdir(sn.P2B)
    sys.path.insert(0, str(sn.P2B))
    sys.modules.pop("ref_g1_models", None)                 # experiments/axw has a file of the same name
    import p2b_core as core
    os.chdir(sn.act.AXW)
    G = sn.act.load()
    out = []
    for setting, p, B in (("clause", 2.0, 1024), ("clause", 2.0, 8192), ("clause", 2.0, 65536), ("clause", 6.0, 8192), ("guard", 2.0, 256)):
        for seed in sn.SEEDS:
            prob = Clause(G, seed) if setting == "clause" else Guard(core, seed)
            gen = torch.Generator(device=dev).manual_seed(5000 + seed)
            state, rows = {}, []
            for step in range(1, 1001):
                prob.opt.zero_grad(set_to_none=True)
                loss = prob.loss("running", 0.01, p, B, gen, state)
                if step in MARKS:                           # u is the average used in this step, E[Y] belongs to the same parameters
                    with torch.no_grad():
                        if setting == "clause":
                            u, mu = float(state["u"]), float(prob.mean_Y(p)[0])
                        else:
                            u, mu = float(state["u"][0]), float(core.exact_guarded(prob.net, prob.U, prob.labels, prob.cfg["C"])[0])
                    rows.append(dict(step=step, u=u, mean=mu, weight=((u + sn.EPS) / (mu + sn.EPS)) ** (1 / p - 1)))
                loss.backward()
                prob.opt.step()
            out.append(dict(setting=setting, p=p, B=B, seed=seed, curve=rows, **prob.exact_values(p)))
        W = np.array([[c["weight"] for c in r["curve"]] for r in out if (r["setting"], r["p"], r["B"]) == (setting, p, B)])
        print(f"{setting} p={p:g} B={B}: weight of the sentence relative to an unbiased step, median over 5 seeds: "
              + " ".join(f"{s}:{w:.2f}" for s, w in zip(MARKS, np.median(W, 0))) + f"   mean over steps 100 to 1,000: {W[:, 3:].mean():.3f} (seeds {W[:, 3:].mean(1).min():.3f} to {W[:, 3:].mean(1).max():.3f})", flush=True)
    (HERE / "results_running_lag.json").write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), runs=out), indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
