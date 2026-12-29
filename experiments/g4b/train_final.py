"""Final training jobs with a wall-clock budget. Skips existing result JSON."""
from __future__ import annotations

import argparse
import os
import time

from kg_common import Tee, dump_json, print_cuda_mem
from train_kg import parse_args, run_training, tag_of


def job_args(**kw):
    base = ["--eval_every", "5", "--patience", "8", "--batch", "128", "--eval_batch", "64", "--seed", "0"]
    for k, v in kw.items():
        base.extend([f"--{k}", str(v)])
    return parse_args(base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--max_minutes", type=float, default=70.0)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    os.makedirs("logs", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("ckpt", exist_ok=True)
    t0 = time.perf_counter()
    deadline = t0 + args.max_minutes * 60.0
    # Chosen from JF17K-4 search (see results/search_*.json):
    # FormS: L1, d=32, chi=8, m=1, lr=3e-3 (valid 0.286 @ 12 ep, still rising)
    # adjustment: m=4 (helped at lr=1e-3 and in L2)
    # n-CP: L2 tau=0.1 d=64 lr=3e-3 (valid 0.771)
    # FormN/MLP: L1, same d/lr family
    jobs = [
        dict(dataset="JF17K-4", model="forms", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=50, tag="final"),
        dict(dataset="JF17K-3", model="forms", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=40, tag="final"),
        dict(dataset="WikiPeople-3", model="forms", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=40, tag="final"),
        dict(dataset="WikiPeople-4", model="forms", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=40, tag="final"),
        dict(dataset="JF17K-4", model="ncp", d=64, lr=0.003, loss="l2", tau=0.1, epochs=25, tag="final"),
        dict(dataset="JF17K-3", model="ncp", d=64, lr=0.003, loss="l2", tau=0.1, epochs=25, tag="final"),
        dict(dataset="WikiPeople-3", model="ncp", d=64, lr=0.003, loss="l2", tau=0.1, epochs=25, tag="final"),
        dict(dataset="WikiPeople-4", model="ncp", d=64, lr=0.003, loss="l2", tau=0.1, epochs=25, tag="final"),
        dict(dataset="JF17K-4", model="formn", d=32, chi=8, lr=0.003, loss="l1", epochs=30, tag="final"),
        dict(dataset="JF17K-3", model="formn", d=32, chi=8, lr=0.003, loss="l1", epochs=25, tag="final"),
        dict(dataset="JF17K-4", model="mlp", d=64, hidden=64, lr=0.001, loss="l1", epochs=25, tag="final"),
        dict(dataset="JF17K-3", model="mlp", d=64, hidden=64, lr=0.001, loss="l1", epochs=20, tag="final"),
        dict(dataset="JF17K-3", model="split", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=40, split_cut=1, tag="final"),
        dict(dataset="JF17K-3", model="split", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=40, split_cut=2, tag="final"),
        dict(dataset="WikiPeople-3", model="split", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=30, split_cut=1, tag="final"),
        dict(dataset="WikiPeople-3", model="split", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=30, split_cut=2, tag="final"),
        dict(dataset="JF17K-4", model="split", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=30, split_cut=1, tag="final"),
        dict(dataset="JF17K-4", model="split", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=30, split_cut=2, tag="final"),
        dict(dataset="JF17K-4", model="split", d=32, chi=8, m=4, lr=0.003, loss="l1", epochs=30, split_cut=3, tag="final"),
    ]
    if args.only:
        jobs = [j for j in jobs if args.only in j["dataset"] + "_" + j["model"]]
    if args.quick:
        jobs = jobs[:2]
        for j in jobs:
            j["epochs"] = 2
    summary = []
    log = "logs/train_final_quick.log" if args.quick else "logs/train_final.log"
    with Tee(log):
        print(f"train_final n_jobs={len(jobs)} max_min={args.max_minutes}", flush=True)
        for i, spec in enumerate(jobs):
            remain = deadline - time.perf_counter()
            if remain < 90 and not args.quick:
                print(f"stop, {remain:.0f}s left before job {i} {spec}", flush=True)
                break
            spec = dict(spec)
            tag = spec.pop("tag", "final")
            ta = job_args(**spec)
            if args.quick:
                ta.quick = True
            ta.max_minutes = min(20.0, max(1.5, remain / 60.0 - 0.2))
            ta.ckpt = os.path.join("ckpt", f"{tag}_{tag_of(ta)}.pt")
            ta.out_json = os.path.join("results", f"{tag}_{tag_of(ta)}.json")
            if os.path.exists(ta.out_json) and not args.quick:
                print(f"skip existing {ta.out_json}", flush=True)
                continue
            print(f"\n=== job {i+1}/{len(jobs)} {spec} maxmin={ta.max_minutes:.1f} ===", flush=True)
            try:
                rec = run_training(ta)
            except Exception as exc:
                print("FAILED", spec, exc, flush=True)
                summary.append({"spec": spec, "error": str(exc)})
                dump_json("results/train_final.json", {"jobs": summary})
                continue
            row = {
                "spec": spec,
                "test_mrr": rec.get("test", {}).get("mrr"),
                "valid_mrr": rec.get("best_valid", {}).get("mrr"),
                "n_params": rec.get("n_params"),
                "train_seconds": rec.get("train_seconds"),
                "ckpt": rec.get("ckpt"),
                "out_json": ta.out_json,
            }
            summary.append(row)
            dump_json("results/train_final.json", {"jobs": summary})
            print("job done", row.get("test_mrr"), row.get("valid_mrr"), flush=True)
        print_cuda_mem()


if __name__ == "__main__":
    main()
