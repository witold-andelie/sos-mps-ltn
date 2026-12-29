"""Train and evaluate one KG model configuration. Saves ckpt + JSON."""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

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
    seed_all,
)
from kg_models import NCP  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", required=True, choices=["forms", "formn", "ncp", "mlp", "split"])
    p.add_argument("--d", type=int, default=32)
    p.add_argument("--dr", type=int, default=16)
    p.add_argument("--chi", type=int, default=8)
    p.add_argument("--q", type=int, default=2)
    p.add_argument("--m", type=int, default=1)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--loss", choices=["l1", "l2"], default="l2")
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--ls", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--eval_batch", type=int, default=64)
    p.add_argument("--eval_every", type=int, default=2)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--max_minutes", type=float, default=22.0)
    p.add_argument("--split_cut", type=int, default=0)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--no_test", action="store_true")
    p.add_argument("--ckpt", default="")
    p.add_argument("--out_json", default="")
    p.add_argument("--log", default="")
    p.add_argument("--prep_dir", default="prep")
    p.add_argument("--chunk", type=int, default=4096)
    return p.parse_args(argv)


def tag_of(args) -> str:
    parts = [
        args.model,
        args.dataset,
        f"d{args.d}",
        f"chi{args.chi}",
        f"m{args.m}",
        f"lr{args.lr:g}",
        args.loss,
        f"t{args.tau:g}",
        f"s{args.seed}",
    ]
    if args.model == "split":
        parts.append(f"c{args.split_cut}")
    if args.quick:
        parts.append("quick")
    return "_".join(parts)


def fill_multilabel(rel, ents, pos, index, n_ent, ls, device):
    B = rel.shape[0]
    K = ents.shape[1]
    Y = torch.zeros(B, n_ent, device=device, dtype=torch.float32)
    rel_l = rel.detach().cpu().tolist()
    ents_l = ents.detach().cpu().tolist()
    for i in range(B):
        key = (int(rel_l[i]),) + tuple(int(ents_l[i][k]) for k in range(K) if k != pos)
        for e in index[pos][key]:
            Y[i, e] = 1.0
    if ls > 0:
        Y = Y * (1.0 - ls) + ls / float(n_ent)
    return Y


def loss_from_scores(model, scores, rel, ents, pos, train_index, n_ent, args):
    bounded = bool(getattr(model, "bounded", True))
    if args.loss == "l1":
        Y = fill_multilabel(rel, ents, pos, train_index, n_ent, args.ls, scores.device)
        if bounded:
            g = scores.clamp(1e-6, 1.0 - 1e-6)
            return F.binary_cross_entropy(g, Y)
        return F.binary_cross_entropy_with_logits(scores, Y)
    target = ents[:, pos]
    return F.cross_entropy(scores / args.tau, target)


def batch_loss(model, rel, ents, pos, train_index, n_ent, args):
    scores = model.score_all_pos(rel, ents, pos, chunk=args.chunk)
    return loss_from_scores(model, scores, rel, ents, pos, train_index, n_ent, args)


def run_training(args) -> dict:
    seed_all(args.seed)
    ds = load_npz(args.dataset, args.prep_dir)
    train, valid, test = ds["train"], ds["valid"], ds["test"]
    n_ent, n_rel, K = ds["n_ent"], ds["n_rel"], ds["K"]
    if args.quick:
        args.epochs = min(args.epochs, 2)
        args.batch = min(args.batch, 16)
        args.eval_batch = min(args.eval_batch, 8)
        args.eval_every = 1
        args.patience = 2
        args.max_minutes = min(args.max_minutes, 4.0)
        train = train[:128]
        valid = valid[:32]
        test = test[:32]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(
        f"dataset={args.dataset} model={args.model} n_ent={n_ent} n_rel={n_rel} K={K} "
        f"train={len(train)} valid={len(valid)} test={len(test)} device={device}",
        flush=True,
    )
    print(
        f"hparams d={args.d} dr={args.dr} chi={args.chi} q={args.q} m={args.m} "
        f"lr={args.lr} loss={args.loss} tau={args.tau} ls={args.ls} seed={args.seed} "
        f"split_cut={args.split_cut}",
        flush=True,
    )
    model = make_model(args.model, n_ent, n_rel, K, args).to(device)
    n_params = count_params(model)
    print(f"n_params={n_params}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    all_facts = np.concatenate([ds["train"], ds["valid"], ds["test"]], axis=0)
    train_index = build_filter(train, K)
    eval_index = build_filter(all_facts if not args.quick else np.concatenate([train, valid, test], 0), K)
    t0 = time.perf_counter()
    best = {"mrr": -1.0}
    best_state = None
    bad = 0
    hist = []
    n_train = train.shape[0]
    deadline = t0 + args.max_minutes * 60.0
    stopped = "max_epochs"
    for epoch in range(1, args.epochs + 1):
        if time.perf_counter() > deadline:
            stopped = "time_limit"
            print(f"epoch {epoch}: hitting time limit, stop", flush=True)
            break
        model.train()
        perm = np.random.permutation(n_train)
        total_loss = 0.0
        n_batches = 0
        for s in range(0, n_train, args.batch):
            idx = perm[s : s + args.batch]
            batch = train[idx]
            rel = torch.as_tensor(batch[:, 0], dtype=torch.int64, device=device)
            ents = torch.as_tensor(batch[:, 1:], dtype=torch.int64, device=device)
            opt.zero_grad(set_to_none=True)
            loss = rel.new_zeros((), dtype=torch.float32)
            if hasattr(model, "score_all_positions") and args.model in ("forms", "ncp", "formn", "mlp", "split"):
                pos_scores = model.score_all_positions(rel, ents, chunk=args.chunk)
                for pos in range(K):
                    loss = loss + loss_from_scores(
                        model, pos_scores[pos], rel, ents, pos, train_index, n_ent, args
                    )
            else:
                for pos in range(K):
                    loss = loss + batch_loss(model, rel, ents, pos, train_index, n_ent, args)
            loss = loss / float(K)
            loss.backward()
            opt.step()
            total_loss += float(loss.detach())
            n_batches += 1
        dt = time.perf_counter() - t0
        mean_loss = total_loss / max(n_batches, 1)
        do_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs)
        rec = {"epoch": epoch, "loss": mean_loss, "seconds": dt}
        print(
            f"epoch {epoch}/{args.epochs}  loss={mean_loss:.5f}  elapsed={dt:.1f}s",
            flush=True,
        )
        if do_eval:
            va = evaluate(
                model, valid, eval_index, device, batch_size=args.eval_batch, chunk=args.chunk
            )
            rec["valid"] = va
            print(
                f"  valid MRR={va['mrr']:.4f} H1={va['hits1']:.4f} H3={va['hits3']:.4f} "
                f"H10={va['hits10']:.4f}",
                flush=True,
            )
            if va["mrr"] > best["mrr"] + 1e-6:
                best = dict(va)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
                print("  new best valid MRR", flush=True)
            else:
                bad += 1
                if bad >= args.patience:
                    stopped = "early_stop"
                    print(f"  early stop patience={args.patience}", flush=True)
                    hist.append(rec)
                    break
        hist.append(rec)
        if time.perf_counter() > deadline:
            stopped = "time_limit"
            break
    train_seconds = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    ckpt_path = args.ckpt
    if not ckpt_path:
        ckpt_path = os.path.join("ckpt", tag_of(args) + ".pt")
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "args": vars(args),
        "n_params": n_params,
        "best_valid": best,
        "dataset": args.dataset,
        "kind": args.model,
        "n_ent": n_ent,
        "n_rel": n_rel,
        "K": K,
    }
    torch.save(payload, ckpt_path)
    print(f"wrote {ckpt_path}", flush=True)
    result = {
        "dataset": args.dataset,
        "model": args.model,
        "n_params": n_params,
        "train_seconds": train_seconds,
        "stopped": stopped,
        "best_valid": best,
        "hparams": {
            "d": args.d,
            "dr": args.dr,
            "chi": args.chi,
            "q": args.q,
            "m": args.m,
            "hidden": args.hidden,
            "lr": args.lr,
            "loss": args.loss,
            "tau": args.tau,
            "ls": args.ls,
            "seed": args.seed,
            "split_cut": args.split_cut,
            "epochs": args.epochs,
            "batch": args.batch,
        },
        "ckpt": ckpt_path,
        "hist": hist,
    }
    if not args.no_test:
        te = evaluate(
            model, test, eval_index, device, batch_size=args.eval_batch, per_rel=True, chunk=args.chunk
        )
        result["test"] = {k: te[k] for k in te if k != "per_rel"}
        result["test_per_rel"] = te.get("per_rel", {})
        print(
            f"TEST MRR={te['mrr']:.4f} H1={te['hits1']:.4f} H3={te['hits3']:.4f} "
            f"H10={te['hits10']:.4f}",
            flush=True,
        )
    out_json = args.out_json
    if not out_json:
        out_json = os.path.join("results", tag_of(args) + ".json")
    dump_json(out_json, result)
    print(f"wrote {out_json}", flush=True)
    print_cuda_mem()
    return result


def main():
    args = parse_args()
    log = args.log or os.path.join("logs", tag_of(args) + ".log")
    os.makedirs(os.path.dirname(log) or ".", exist_ok=True)
    with Tee(log):
        print("train_kg.py", vars(args), flush=True)
        run_training(args)


if __name__ == "__main__":
    main()
