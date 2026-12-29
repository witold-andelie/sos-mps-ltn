"""Round 2 search: L1 for FormS/FormN/MLP, L2 for n-CP."""
from __future__ import annotations

import argparse
import os
import time

from kg_common import Tee, dump_json, print_cuda_mem
from train_kg import parse_args, run_training, tag_of


def trial_args(**kw):
    base = [
        "--dataset", "JF17K-4", "--no_test", "--eval_every", "4", "--patience", "5",
        "--batch", "128", "--eval_batch", "64", "--seed", "0",
    ]
    for k, v in kw.items():
        if isinstance(v, bool):
            if v:
                base.append(f"--{k}")
        else:
            base.extend([f"--{k}", str(v)])
    return parse_args(base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--max_minutes", type=float, default=18.0)
    args = ap.parse_args()
    os.makedirs("logs", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("ckpt", exist_ok=True)
    t0 = time.perf_counter()
    deadline = t0 + args.max_minutes * 60.0
    trials = [
        dict(model="forms", d=32, chi=8, m=4, lr=0.001, loss="l1", epochs=12),
        dict(model="forms", d=32, chi=8, m=1, lr=0.003, loss="l1", epochs=12),
        dict(model="forms", d=64, chi=8, m=1, lr=0.001, loss="l1", epochs=12),
        dict(model="forms", d=32, chi=16, m=4, lr=0.001, loss="l1", epochs=12),
        dict(model="ncp", d=32, lr=0.001, loss="l2", tau=0.05, epochs=40),
        dict(model="ncp", d=64, lr=0.001, loss="l2", tau=0.05, epochs=40),
        dict(model="ncp", d=64, lr=0.003, loss="l2", tau=0.1, epochs=40),
        dict(model="ncp", d=64, lr=0.003, loss="l1", epochs=40),
        dict(model="formn", d=32, chi=8, lr=0.001, loss="l1", epochs=12),
        dict(model="formn", d=64, chi=8, lr=0.001, loss="l1", epochs=12),
        dict(model="mlp", d=32, hidden=64, lr=0.001, loss="l1", epochs=12),
        dict(model="mlp", d=64, hidden=64, lr=0.001, loss="l1", epochs=12),
        dict(model="mlp", d=64, hidden=64, lr=0.003, loss="l1", epochs=12),
    ]
    if args.quick:
        trials = trials[:2]
        for t in trials:
            t["epochs"] = 2
    summary = []
    log = "logs/search_round2_quick.log" if args.quick else "logs/search_round2.log"
    with Tee(log):
        print(f"search_round2 n_trials={len(trials)}", flush=True)
        for i, spec in enumerate(trials):
            remain = deadline - time.perf_counter()
            if remain < 80 and not args.quick:
                print(f"stop, {remain:.0f}s left", flush=True)
                break
            ta = trial_args(**spec)
            ta.max_minutes = min(7.0, max(1.0, remain / 60.0 - 0.15))
            if args.quick:
                ta.quick = True
                ta.max_minutes = 2.0
            ta.ckpt = os.path.join("ckpt", "search_" + tag_of(ta) + ".pt")
            ta.out_json = os.path.join("results", "search_" + tag_of(ta) + ".json")
            print(f"\n=== trial {i+1}/{len(trials)} {spec} ===", flush=True)
            try:
                rec = run_training(ta)
            except Exception as exc:
                print(f"FAILED {exc}", flush=True)
                summary.append({"spec": spec, "valid_mrr": -1.0, "error": str(exc)})
                dump_json("results/search_round2.json", {"trials": summary})
                continue
            row = {
                "spec": spec,
                "valid_mrr": rec.get("best_valid", {}).get("mrr", -1),
                "valid": rec.get("best_valid", {}),
                "n_params": rec.get("n_params"),
                "train_seconds": rec.get("train_seconds"),
                "ckpt": rec.get("ckpt"),
            }
            summary.append(row)
            dump_json("results/search_round2.json", {"trials": summary})
            print(f"trial done valid_mrr={row['valid_mrr']:.4f}", flush=True)
        best_by = {}
        for row in summary:
            m = row["spec"]["model"]
            if m not in best_by or row["valid_mrr"] > best_by[m]["valid_mrr"]:
                best_by[m] = row
        print("BEST PER MODEL", flush=True)
        for m, row in best_by.items():
            print(f"  {m}: valid_mrr={row['valid_mrr']:.4f} spec={row['spec']}", flush=True)
        dump_json("results/search_round2.json", {"trials": summary, "best": best_by})
        print_cuda_mem()


if __name__ == "__main__":
    main()
