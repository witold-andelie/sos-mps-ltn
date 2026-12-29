"""Coordinator analysis of the Colab AXW runs (runs/ = MyDrive/ltn_axw/runs, downloaded 2026-11-17).

Checks every run (files, commit, steps, curve vs result.json, checkpoint step, resume events), prints the
PR-AUC base rates, the change of the exact Sat over the last 100 steps, and per-method means with
paired (same seed) differences to the exact method and 95 % t intervals over the 5 seeds.
Writes results_axw.json. Run from experiments/axw: python axw_analyze.py
"""
import csv
import json
import os
import statistics as st

import numpy as np
import torch
from scipy import stats

RUNS = "runs"
COMMIT = "4a5b12c"
SEEDS = [0, 1, 2, 3, 4]
STEPS = 1000
METHODS = {"exact": "exact_s{}", "uniform_B1024": "uniform_B1024_s{}",
           "uniform_B8192": "uniform_B8192_s{}", "stratified_B1024": "stratified_B1024_s{}"}
METRICS = ["A1", "A2", "Sat", "val_pr_auc", "val_roc_auc", "test_pr_auc", "test_roc_auc"]

problems = []


def check(cond, msg):
    if not cond:
        problems.append(msg)
    return cond


def load_curve(path):
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


runs = {}
for m, pat in METHODS.items():
    for s in SEEDS:
        name = pat.format(s)
        d = os.path.join(RUNS, name)
        r = json.load(open(os.path.join(d, "result.json")))
        curve = load_curve(os.path.join(d, "curve.csv"))
        commit = open(os.path.join(d, "commit.txt")).read().strip()
        log = open(os.path.join(d, "log.txt"), encoding="utf-8").read()
        ck = torch.load(os.path.join(d, "ckpt.pt"), map_location="cpu", weights_only=False)
        steps = [int(c["step"]) for c in curve]
        check(commit.startswith(COMMIT), f"{name}: commit {commit[:7]}")
        check(r["steps"] == STEPS and r["seed"] == s and r["method"] == m.split("_")[0], f"{name}: config")
        check(steps == list(range(0, STEPS + 1, 10)), f"{name}: curve steps {steps[:3]}...{steps[-3:]} n={len(steps)}")
        last = curve[-1]
        for k in ("A1", "A2", "Sat"):
            check(abs(last[f"{k}_exact"] - r[k]) < 1e-6, f"{name}: {k} curve {last[f'{k}_exact']} vs result {r[k]}")
        check(int(ck["step"]) == STEPS, f"{name}: ckpt step {ck['step']}")
        check(r["n_S_train"] == 40376 and r["N_w_train"] == 27440166, f"{name}: domain sizes")
        check(r["gpu_name"] == "NVIDIA L4", f"{name}: gpu {r['gpu_name']}")
        if m == "exact" or m.startswith("stratified"):
            check(r["absent_axiom_steps"] == 0, f"{name}: absent steps {r['absent_axiom_steps']}")
        resumed = [ln for ln in log.splitlines() if "Resumed" in ln]
        runs[name] = dict(method=m, seed=s, r=r, curve=curve, resumed=resumed)

print(f"runs checked: {len(runs)}; problems: {len(problems)}")
for p in problems:
    print("  PROBLEM", p)
for name, v in runs.items():
    if v["resumed"]:
        print(f"  resume event in {name}: {v['resumed']}")

# base rates of the PR-AUC (fraction of laundering edges among the scored edges)
data = np.load("prep/aml.npz")
lab = data["label"]
E = lab.shape[0]
n_train, n_val = int(0.6 * E), int(0.8 * E)
base = {"val": float(lab[n_train:n_val].mean()), "test": float(lab[n_val:].mean()),
        "n_val_edges": int(n_val - n_train), "n_test_edges": int(E - n_val),
        "n_val_pos": int(lab[n_train:n_val].sum()), "n_test_pos": int(lab[n_val:].sum())}
print("PR-AUC base rates:", base)

# the exact objective over the last 100 steps (is training still moving at step 1000?)
print("Sat_exact at steps 900 -> 1000 (and max over the curve):")
for name, v in runs.items():
    c = {int(x["step"]): x for x in v["curve"]}
    print(f"  {name:22s} {c[900]['Sat_exact']:.4f} -> {c[1000]['Sat_exact']:.4f}   max {max(x['Sat_exact'] for x in v['curve']):.4f}")

t975 = stats.t.ppf(0.975, len(SEEDS) - 1)
summary = {"base_rates": base, "problems": problems, "methods": {}, "paired_minus_exact": {}}
print("\nmean ± sd over seeds")
for m, pat in METHODS.items():
    row = {}
    for k in METRICS + ["absent_axiom_frac", "median_step_time_s"]:
        xs = [runs[pat.format(s)]["r"][k] for s in SEEDS]
        row[k] = {"mean": st.mean(xs), "sd": st.stdev(xs), "values": xs}
    summary["methods"][m] = row
    print(f"  {m:17s} " + "  ".join(f"{k} {row[k]['mean']:.4f}±{row[k]['sd']:.4f}" for k in METRICS + ["absent_axiom_frac"]))

print("\npaired difference method - exact, mean [95% t CI over 5 seeds]")
for m, pat in METHODS.items():
    if m == "exact":
        continue
    row = {}
    for k in METRICS:
        d = [runs[pat.format(s)]["r"][k] - runs[f"exact_s{s}"]["r"][k] for s in SEEDS]
        mu, h = st.mean(d), t975 * st.stdev(d) / len(d) ** 0.5
        row[k] = {"mean": mu, "lo": mu - h, "hi": mu + h, "values": d}
    summary["paired_minus_exact"][m] = row
    print(f"  {m:17s} " + " | ".join(f"{k} {row[k]['mean']:+.4f} [{row[k]['lo']:+.4f},{row[k]['hi']:+.4f}]" for k in METRICS))

with open("results_axw.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=1)
print("\nwrote results_axw.json")
