"""KG completion under one rule for every model and data set (answers the referee points on missing
cells and the under-trained n-CP on WikiPeople).

Protocol, fixed before the runs:
- models and fixed hyper-parameters as chosen earlier on JF17K-4 validation (results/search_*.json):
    forms  d=32 chi=8 q=2 m=4 dr=16, loss l1, tau 0.05
    formn  d=32 chi=8,               loss l2, tau 0.05
    ncp    d=64,                     loss l2, tau 0.1
    mlp    d=64 hidden=64,           loss l2, tau 0.05
- for every (model, data set): learning rate chosen from {0.001, 0.003} by the best validation MRR of
  seed 0; then seeds 1 and 2 at that learning rate (seed 0 is reused); test MRR of the best-validation
  checkpoint;
- at most 500 epochs, validation every 2 epochs, early stopping after 8 validations without
  improvement, at most 60 minutes per run (the stop reason is recorded); batch 128.
A finished run (its JSON exists) is skipped, so the script can be restarted.
Run from this folder: python kg_uniform.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import time

from kg_common import Tee, dump_json, print_cuda_mem
from train_kg import parse_args, run_training, tag_of

DATASETS = ["JF17K-3", "JF17K-4", "WikiPeople-3", "WikiPeople-4"]
MODELS = {
    "forms": dict(d=32, chi=8, q=2, m=4, dr=16, loss="l1", tau=0.05),
    "formn": dict(d=32, chi=8, loss="l2", tau=0.05),
    "ncp": dict(d=64, loss="l2", tau=0.1),
    "mlp": dict(d=64, hidden=64, loss="l2", tau=0.05),
}
LRS = [0.001, 0.003]
SEEDS = [0, 1, 2]
OUT = "results_uniform"


def make_args(dataset, model, lr, seed, quick):
    base = ["--dataset", dataset, "--model", model, "--lr", str(lr), "--seed", str(seed),
            "--epochs", "500", "--eval_every", "2", "--patience", "8", "--max_minutes", "60",
            "--batch", "128", "--eval_batch", "64"]
    for k, v in MODELS[model].items():
        base += [f"--{k}", str(v)]
    a = parse_args(base)
    if quick:
        a.quick = True
    a.ckpt = os.path.join("ckpt_uniform", f"u_{tag_of(a)}.pt")
    a.out_json = os.path.join(OUT, f"u_{tag_of(a)}.json")
    return a


def run(a):
    if os.path.exists(a.out_json):
        print(f"skip existing {a.out_json}", flush=True)
        return json.load(open(a.out_json, encoding="utf-8"))
    t = time.perf_counter()
    res = run_training(a)
    dump_json(a.out_json, res)
    print(f"  done {a.out_json}: valid {res['best_valid']['mrr']:.4f} test {res['test']['mrr']:.4f} "
          f"stopped={res['stopped']} {time.perf_counter() - t:.0f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    for d in (OUT, "ckpt_uniform", "logs"):
        os.makedirs(d, exist_ok=True)
    datasets = DATASETS[:1] if args.quick else DATASETS
    models = list(MODELS)
    with Tee("logs/kg_uniform_quick.log" if args.quick else "logs/kg_uniform.log"):
        t0 = time.perf_counter()
        chosen = {}
        # cheap models first so that partial results are useful if the run is interrupted
        for model in ["ncp", "formn", "mlp", "forms"]:
            if model not in models:
                continue
            for ds in datasets:
                print(f"=== {model} {ds}", flush=True)
                r0 = {lr: run(make_args(ds, model, lr, 0, args.quick)) for lr in LRS}
                lr_best = max(LRS, key=lambda lr: r0[lr]["best_valid"]["mrr"])
                chosen[f"{model}/{ds}"] = lr_best
                print(f"  chosen lr {lr_best} (valid {r0[lr_best]['best_valid']['mrr']:.4f} vs "
                      f"{[round(r0[lr]['best_valid']['mrr'], 4) for lr in LRS]})", flush=True)
                for s in SEEDS[1:]:
                    if args.quick:
                        break
                    run(make_args(ds, model, lr_best, s, args.quick))
        dump_json(os.path.join(OUT, "chosen_lr_quick.json" if args.quick else "chosen_lr.json"), chosen)
        print(f"all done in {time.perf_counter() - t0:.0f}s", flush=True)
        print_cuda_mem()


if __name__ == "__main__":
    main()
