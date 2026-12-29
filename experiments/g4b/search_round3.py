"""Remaining fast search: n-CP L2, FormN/MLP L1, FormS L1 m=4 lr=3e-3."""
from __future__ import annotations

import os
import time

from kg_common import Tee, dump_json, print_cuda_mem
from train_kg import parse_args, run_training, tag_of


def trial_args(**kw):
    base = [
        "--dataset", "JF17K-4", "--no_test", "--eval_every", "5", "--patience", "6",
        "--batch", "128", "--eval_batch", "64", "--seed", "0",
    ]
    for k, v in kw.items():
        base.extend([f"--{k}", str(v)])
    return parse_args(base)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    cli = ap.parse_args()
    os.makedirs("logs", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    t0 = time.perf_counter()
    deadline = t0 + (3 if cli.quick else 12) * 60.0
    trials = [
        dict(model="ncp", d=32, lr=0.001, loss="l2", tau=0.05, epochs=40),
        dict(model="ncp", d=64, lr=0.001, loss="l2", tau=0.05, epochs=40),
        dict(model="ncp", d=64, lr=0.003, loss="l2", tau=0.1, epochs=40),
        dict(model="forms", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=12),
        dict(model="formn", d=32, chi=8, lr=0.003, loss="l1", epochs=12),
        dict(model="formn", d=32, chi=8, lr=0.001, loss="l1", epochs=12),
        dict(model="mlp", d=64, hidden=64, lr=0.001, loss="l1", epochs=16),
        dict(model="mlp", d=32, hidden=64, lr=0.003, loss="l1", epochs=16),
    ]
    summary = []
    with Tee("logs/search_round3.log"):
        for i, spec in enumerate(trials):
            remain = deadline - time.perf_counter()
            if remain < 70:
                print("stop search", remain, flush=True)
                break
            ta = trial_args(**spec)
            if cli.quick:
                ta.quick = True
                spec = dict(spec)
                ta.epochs = 2
            ta.max_minutes = min(6.0, max(1.0, remain / 60.0 - 0.1))
            ta.ckpt = os.path.join("ckpt", "search_" + tag_of(ta) + ".pt")
            ta.out_json = os.path.join("results", "search_" + tag_of(ta) + ".json")
            print(f"\n=== trial {i+1}/{len(trials)} {spec} ===", flush=True)
            try:
                rec = run_training(ta)
            except Exception as exc:
                print("FAILED", exc, flush=True)
                summary.append({"spec": spec, "valid_mrr": -1.0, "error": str(exc)})
                continue
            row = {
                "spec": spec,
                "valid_mrr": rec.get("best_valid", {}).get("mrr", -1),
                "valid": rec.get("best_valid", {}),
                "n_params": rec.get("n_params"),
                "train_seconds": rec.get("train_seconds"),
            }
            summary.append(row)
            dump_json("results/search_round3.json", {"trials": summary})
            print("trial done", row["valid_mrr"], flush=True)
        print_cuda_mem()


if __name__ == "__main__":
    main()
