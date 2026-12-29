"""Evaluate a saved checkpoint on valid and test (filtered ranking)."""
from __future__ import annotations

import argparse
import os
from types import SimpleNamespace

import numpy as np
import torch

torch.set_num_threads(4)

from kg_common import (  # noqa: E402
    Tee,
    build_filter,
    count_params,
    dump_json,
    evaluate,
    load_npz,
    make_model,
    print_cuda_mem,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--dataset", default="")
    p.add_argument("--out_json", default="")
    p.add_argument("--log", default="")
    p.add_argument("--eval_batch", type=int, default=64)
    p.add_argument("--chunk", type=int, default=4096)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--no_valid", action="store_true")
    args = p.parse_args()
    log = args.log or os.path.join("logs", "eval_" + os.path.basename(args.ckpt).replace(".pt", ".log"))
    os.makedirs(os.path.dirname(log) or ".", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with Tee(log):
        payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        a = payload["args"]
        ds_name = args.dataset or payload.get("dataset") or a.get("dataset")
        print(f"eval_ckpt ckpt={args.ckpt} dataset={ds_name} device={device}", flush=True)
        ds = load_npz(ds_name)
        n_ent, n_rel, K = ds["n_ent"], ds["n_rel"], ds["K"]
        ns = SimpleNamespace(**{k: a[k] if k in a else getattr(args, k, None) for k in [
            "d", "dr", "chi", "q", "m", "hidden", "split_cut", "model"
        ]})
        for k, default in [("d", 32), ("dr", 16), ("chi", 8), ("q", 2), ("m", 1), ("hidden", 64), ("split_cut", 0)]:
            if getattr(ns, k, None) is None:
                setattr(ns, k, default)
        kind = payload.get("kind") or a.get("model")
        ns.model = kind
        model = make_model(kind, n_ent, n_rel, K, ns)
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        print(f"n_params={count_params(model)} kind={kind}", flush=True)
        train, valid, test = ds["train"], ds["valid"], ds["test"]
        if args.quick:
            valid = valid[:32]
            test = test[:32]
        all_facts = np.concatenate([ds["train"], ds["valid"], ds["test"]], axis=0)
        filt = build_filter(all_facts, K)
        result = {
            "dataset": ds_name,
            "model": kind,
            "ckpt": args.ckpt,
            "n_params": count_params(model),
            "hparams": {
                "d": ns.d, "dr": ns.dr, "chi": ns.chi, "q": ns.q, "m": ns.m,
                "hidden": ns.hidden, "lr": a.get("lr"), "loss": a.get("loss"),
                "tau": a.get("tau"), "ls": a.get("ls"), "seed": a.get("seed"),
                "split_cut": ns.split_cut,
            },
            "best_valid": payload.get("best_valid", {}),
            "train_seconds": None,
        }
        if not args.no_valid:
            va = evaluate(model, valid, filt, device, batch_size=args.eval_batch, chunk=args.chunk)
            result["valid"] = va
            print(f"VALID MRR={va['mrr']:.4f} H1={va['hits1']:.4f} H3={va['hits3']:.4f} H10={va['hits10']:.4f}", flush=True)
        te = evaluate(model, test, filt, device, batch_size=args.eval_batch, per_rel=True, chunk=args.chunk)
        result["test"] = {k: te[k] for k in te if k != "per_rel"}
        result["test_per_rel"] = te.get("per_rel", {})
        print(
            f"TEST MRR={te['mrr']:.4f} H1={te['hits1']:.4f} H3={te['hits3']:.4f} H10={te['hits10']:.4f}",
            flush=True,
        )
        out = args.out_json or os.path.join("results", f"eval_{ds_name}_{kind}.json")
        dump_json(out, result)
        print(f"wrote {out}", flush=True)
        print_cuda_mem()


if __name__ == "__main__":
    main()
