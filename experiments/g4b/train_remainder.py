"""FormN-L2, MLP, n-CP adjustments, split models."""
from __future__ import annotations

import argparse
import os
import time

from kg_common import Tee, dump_json, print_cuda_mem
from train_kg import parse_args, run_training, tag_of


def job_args(**kw):
    base = ["--eval_every", "5", "--patience", "6", "--batch", "128", "--eval_batch", "64", "--seed", "0"]
    for k, v in kw.items():
        base.extend([f"--{k}", str(v)])
    return parse_args(base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--max_minutes", type=float, default=40.0)
    args = ap.parse_args()
    t0 = time.perf_counter()
    deadline = t0 + args.max_minutes * 60.0
    jobs = [
        dict(dataset="JF17K-4", model="formn", d=32, chi=8, lr=0.003, loss="l2", tau=0.05, epochs=25),
        dict(dataset="JF17K-3", model="formn", d=32, chi=8, lr=0.003, loss="l2", tau=0.05, epochs=15),
        dict(dataset="JF17K-4", model="mlp", d=64, hidden=64, lr=0.001, loss="l2", tau=0.05, epochs=20),
        dict(dataset="JF17K-3", model="mlp", d=64, hidden=64, lr=0.001, loss="l2", tau=0.05, epochs=15),
        dict(dataset="WikiPeople-3", model="ncp", d=64, lr=0.001, loss="l2", tau=0.05, epochs=40),
        dict(dataset="WikiPeople-4", model="ncp", d=32, lr=0.001, loss="l2", tau=0.05, epochs=40),
        dict(dataset="JF17K-3", model="split", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=20, split_cut=1),
        dict(dataset="JF17K-3", model="split", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=20, split_cut=2),
        dict(dataset="WikiPeople-3", model="split", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=20, split_cut=1),
        dict(dataset="WikiPeople-3", model="split", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=20, split_cut=2),
        dict(dataset="JF17K-4", model="split", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=25, split_cut=1),
        dict(dataset="JF17K-4", model="split", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=25, split_cut=2),
        dict(dataset="JF17K-4", model="split", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=25, split_cut=3),
    ]
    if args.quick:
        jobs = jobs[:1]
        jobs[0]["epochs"] = 2
    summary = []
    log = "logs/train_remainder_quick.log" if args.quick else "logs/train_remainder.log"
    os.makedirs("logs", exist_ok=True)
    with Tee(log):
        for i, spec0 in enumerate(jobs):
            remain = deadline - time.perf_counter()
            if remain < 80 and not args.quick:
                print("stop remainder", remain, flush=True)
                break
            spec = dict(spec0)
            ta = job_args(**spec)
            if args.quick:
                ta.quick = True
            ta.max_minutes = min(18.0, max(1.5, remain / 60.0 - 0.15))
            ta.ckpt = os.path.join("ckpt", "final_" + tag_of(ta) + ".pt")
            ta.out_json = os.path.join("results", "final_" + tag_of(ta) + ".json")
            if os.path.exists(ta.out_json) and not args.quick:
                print("skip", ta.out_json, flush=True)
                continue
            print(f"\n=== rem {i+1}/{len(jobs)} {spec} ===", flush=True)
            try:
                rec = run_training(ta)
            except Exception as exc:
                print("FAILED", exc, flush=True)
                summary.append({"spec": spec, "error": str(exc)})
                continue
            row = {
                "spec": spec,
                "test_mrr": rec.get("test", {}).get("mrr"),
                "valid_mrr": rec.get("best_valid", {}).get("mrr"),
                "n_params": rec.get("n_params"),
                "train_seconds": rec.get("train_seconds"),
                "ckpt": rec.get("ckpt"),
            }
            summary.append(row)
            dump_json("results/train_remainder.json", {"jobs": summary})
            print("done", row.get("test_mrr"), flush=True)
        print_cuda_mem()


if __name__ == "__main__":
    main()
