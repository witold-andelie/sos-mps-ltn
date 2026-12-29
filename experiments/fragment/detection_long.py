"""Detection of laundering transfers after long training: test PR-AUC of the networks saved by aml_clause_train.py (1,000 steps), no_clause_equal_time.py,
exact_networks.py and labels_first.py.

Every network gives the truth value of Susp for each test transfer (the last 20 % of the transfers in time). Average precision as in aml_clause_train.py. Runs on the CPU.

Run: py -3.13 -X utf8 detection_long.py      (about a minute)
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import average_precision_score

import long_clause as lc

HERE = pathlib.Path(__file__).resolve().parent
W = HERE.parents[1] / "work" / "longclause"
SETS = {"labels alone, 1,000 steps": HERE / "ckpt" / "clause_none_p1_B0_s{}.pt",
        "exact, 1,000 steps, two premises": HERE / "ckpt" / "clause_exact_p6_B0_s{}.pt",
        "exact, 5,000 steps, two premises": W / "exact" / "clause_{}_5000.pt",
        "exact, 1,000 steps, four premises": W / "exact" / "clause4_{}_1000.pt",
        "exact, 5,000 steps, four premises": W / "exact" / "clause4_{}_5000.pt",
        "labels alone, 117,000 steps": W / "labels_only_{}.pt",
        "labels alone, first half (four premises)": W / "labels_first" / "phase_one_clause4_{}.pt",
        "labels first, then exact, four premises": W / "labels_first" / "clause4_exact_{}.pt",
        "labels first, then single batches, four premises": W / "labels_first" / "clause4_plugin_{}.pt",
        "labels first, then moving average, four premises": W / "labels_first" / "clause4_running_{}.pt",
        "labels alone, first half (two premises)": W / "labels_first" / "phase_one_clause_{}.pt",
        "labels first, then exact, two premises": W / "labels_first" / "clause_exact_{}.pt",
        "labels first, then moving average, two premises": W / "labels_first" / "clause_running_{}.pt"}


def main():
    data = lc.act.load_aml_npz()
    nv = data["n_val"]                                               # index at which the validation part ends, as in aml_clause_train.py
    X, y = torch.from_numpy(data["X_edge"][nv:].astype(np.float32)), (data["label"][nv:] > 0).astype(np.int64)
    print(f"{len(y):,} test transfers, {y.sum():,} laundering ({y.mean():.5f})")
    out = {}
    for name, path in SETS.items():
        ap = []
        for seed in range(5):
            f = pathlib.Path(str(path).format(seed))
            if not f.is_file():
                continue
            net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
            net.load_state_dict(torch.load(f, map_location="cpu"))
            with torch.no_grad():
                ap.append(float(average_precision_score(y, torch.cat([net(x).squeeze(1) for x in X.split(500_000)]).numpy())))
        out[name] = ap
        if len(ap) > 1:
            print(f"{name}: test PR-AUC {np.mean(ap):.4f} +- {stats.t.ppf(0.975, len(ap) - 1) * np.std(ap, ddof=1) / len(ap) ** 0.5:.4f} ({len(ap)} seeds)  " + " ".join(f"{a:.4f}" for a in ap), flush=True)
        elif ap:
            print(f"{name}: {ap[0]:.4f} (one seed)", flush=True)
    a, d = out["labels alone, 117,000 steps"], lambda x: (np.mean(x), *(np.mean(x) + s * stats.t.ppf(0.975, 4) * np.std(x, ddof=1) / 5 ** 0.5 for s in (-1, 1)))
    for name, ap in out.items():
        if len(ap) == 5 and name.startswith(("labels first", "exact", "labels alone, 1,000")):
            print(f"   {name} minus labels alone, 117,000 steps: " + "{:+.4f} [{:+.4f}, {:+.4f}]".format(*d(np.array(ap) - np.array(a))))
        if len(ap) == 5 and name.startswith("exact"):
            print(f"   {name} minus labels alone, 1,000 steps: " + "{:+.4f} [{:+.4f}, {:+.4f}]".format(*d(np.array(ap) - np.array(out["labels alone, 1,000 steps"]))))
    (HERE / "results_detection_long.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
