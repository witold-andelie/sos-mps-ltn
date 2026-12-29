import argparse
import gc
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from aml_walks import TemporalWalkIndex, count_walks, forward_backward
from aml_baselines import TeeLogger, eval_test_metrics, find_best_f1_threshold
from g4a2_common import (
    D_DEFAULT,
    K_DEFAULT,
    WalkClassifier,
    WalkSampler,
    compute_sampled_ab_for_chunk,
    load_aml_npz,
    predict_split_exact,
    predict_split_sampled,
    set_all_seeds,
)


def make_batch_indices(
    train_pos_idx: torch.Tensor,
    train_neg_idx: torch.Tensor,
    n_neg_draw: int,
    seed: int,
    step: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Draw all training positives + n_neg_draw training negatives fresh at `step`,
    deterministic given (seed, step) and identical across all modes.
    """
    g = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + step)
    n_neg_avail = train_neg_idx.shape[0]
    if n_neg_avail <= n_neg_draw:
        neg_pick = train_neg_idx
    else:
        perm = torch.randperm(n_neg_avail, generator=g)[:n_neg_draw]
        neg_pick = train_neg_idx[perm]
    batch_idx = torch.cat([train_pos_idx, neg_pick], dim=0).to(device)
    y_batch = torch.cat(
        [
            torch.ones(train_pos_idx.shape[0], dtype=torch.float32),
            torch.zeros(neg_pick.shape[0], dtype=torch.float32),
        ],
        dim=0,
    ).to(device)
    return batch_idx, y_batch


def param_ssq(params) -> float:
    total = 0.0
    for p in params:
        q = p.detach().reshape(-1).double().cpu()
        total += float(torch.dot(q, q))
    return total


def result_stem(mode: str, S: int, seed: int, quick: bool) -> str:
    body = f"{mode}_S{S}" if mode == "sampled" else mode
    prefix = "quick_" if quick else ""
    return f"{prefix}{body}_seed{seed}"


def bce_pos_weight_from_probs(p: np.ndarray, y: np.ndarray, pos_weight: float) -> float:
    p64 = np.clip(p.astype(np.float64), 1e-12, 1.0 - 1e-12)
    y64 = y.astype(np.float64)
    loss = pos_weight * y64 * (-np.log(p64)) + (1.0 - y64) * (-np.log(1.0 - p64))
    return float(loss.mean())


def save_checkpoint(ckpt_path: str, payload: dict) -> None:
    dirname = os.path.dirname(ckpt_path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    torch.save(payload, ckpt_path)


def run_training_session(
    data: dict,
    mode: str,
    S: int,
    seed: int,
    pos_weight_val: float,
    max_steps: int,
    ckpt_path: str | None,
    device: torch.device,
    eval_every: int = 10,
    patience: int = 100,
    lr: float = 1e-2,
    n_neg_draw: int = 100_000,
    chunk_edges_sampled: int = 32_768,
    quick: bool = False,
):
    set_all_seeds(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    E = data["E"]
    n_train = data["n_train"]
    n_val = data["n_val"]
    src, dst, t = data["src"], data["dst"], data["t"]
    label = data["label"]
    pat_type = data["pat_type"]
    pat_type_names = data["pat_type_names"]
    feat_dim = data["X_edge"].shape[1]

    print(
        f"\n[Run] mode={mode}, S={S}, seed={seed}, pos_weight={pos_weight_val}, "
        f"max_steps={max_steps}, eval_every={eval_every}, patience={patience}, lr={lr}, "
        f"E={E:,} (train={n_train:,}, val={n_val-n_train:,}, test={E-n_val:,})"
    )

    # Initialise encoder + FormS + walk-mode head BEFORE any mode-specific random
    # draw. Exact and sampled therefore share bit-identical initial parameters;
    # norule consumes the same encoder/predicate initialisers then builds its head.
    shared = WalkClassifier(feat_dim=feat_dim, mode="exact", K=K_DEFAULT)
    init_hash = param_ssq(shared.parameters())
    encoder_pred_hash = param_ssq(
        list(shared.encoder.parameters()) + list(shared.W.parameters())
    )
    print(f"  init_hash={init_hash:.12e} encoder_pred_hash={encoder_pred_hash:.12e}")

    if mode == "norule":
        model = WalkClassifier(feat_dim=feat_dim, mode="norule", K=K_DEFAULT)
        del shared
    else:
        model = shared
        model.mode = mode
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    pos_weight_t = torch.tensor(pos_weight_val, dtype=torch.float32, device=device)

    X_gpu = torch.from_numpy(data["X_edge"]).to(device)
    y_train_np = label[:n_train]
    y_val_np = label[n_train:n_val]
    y_test_np = label[n_val:]
    pat_type_test = pat_type[n_val:]

    train_pos_idx = torch.from_numpy(np.flatnonzero(y_train_np == 1).astype(np.int64))
    train_neg_idx = torch.from_numpy(np.flatnonzero(y_train_np == 0).astype(np.int64))
    print(f"  Train positives={len(train_pos_idx):,}, negatives={len(train_neg_idx):,}")

    t_idx0 = time.perf_counter()
    idx_train = TemporalWalkIndex(src[:n_train], dst[:n_train], t[:n_train], D_DEFAULT, device=device)
    idx_val = TemporalWalkIndex(src[:n_val], dst[:n_val], t[:n_val], D_DEFAULT, device=device)
    index_construction_s = time.perf_counter() - t_idx0

    t_cnt0 = time.perf_counter()
    c_train = count_walks(idx_train, K_DEFAULT)  # (3, n_train) float64 on GPU
    n_train_feat = torch.log1p(c_train).T.to(torch.float32)
    c_val = count_walks(idx_val, K_DEFAULT)[:, n_train:n_val]  # (3, n_val-n_train)
    n_val_feat = torch.log1p(c_val).T.to(torch.float32)
    walk_counts_s = time.perf_counter() - t_cnt0

    t_samp0 = time.perf_counter()
    sampler_train = WalkSampler(idx_train, K=K_DEFAULT) if mode == "sampled" else None
    sampler_val = WalkSampler(idx_val, K=K_DEFAULT) if mode == "sampled" else None
    sampler_construction_s = time.perf_counter() - t_samp0 if mode == "sampled" else 0.0
    print(
        f"  Prepared G_train & G_val indices={index_construction_s:.2f}s, "
        f"counts={walk_counts_s:.2f}s, sampler={sampler_construction_s:.2f}s"
    )

    best_val_pr_auc = -1.0
    best_step = 0
    best_state = None
    train_curve = []
    val_curve = []
    step_times = []
    eval_times = []
    stop_reason = "max_steps"

    t_loop0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_s0 = time.perf_counter()

        batch_idx, y_batch = make_batch_indices(
            train_pos_idx, train_neg_idx, n_neg_draw, seed, step, device
        )
        optimizer.zero_grad()

        if mode == "norule":
            logits = model.head_logits(X_gpu[batch_idx], n_train_feat[batch_idx])
            loss = F.binary_cross_entropy_with_logits(logits, y_batch, pos_weight=pos_weight_t)
            loss.backward()
            loss_val = float(loss.detach())
        elif mode == "exact":
            U = model.encode_all(X_gpu[:n_train])
            _, marginals = forward_backward(model.W, U, idx_train)
            a_b, b_b = model.ab_from_marginals(marginals[:, batch_idx], c_train[:, batch_idx])
            logits = model.head_logits(X_gpu[batch_idx], n_train_feat[batch_idx], a_b, b_b)
            loss = F.binary_cross_entropy_with_logits(logits, y_batch, pos_weight=pos_weight_t)
            loss.backward()
            loss_val = float(loss.detach())
        else:
            # sampled mode: accumulate exact batch loss over chunks to bound VRAM
            walk_gen = torch.Generator(device=device).manual_seed(seed * 2_000_003 + step)
            B_tot = batch_idx.shape[0]
            loss_val = 0.0
            for cs in range(0, B_tot, chunk_edges_sampled):
                ce = min(cs + chunk_edges_sampled, B_tot)
                sub_idx = batch_idx[cs:ce]
                sub_y = y_batch[cs:ce]
                a_c, b_c = compute_sampled_ab_for_chunk(
                    model,
                    X_gpu[:n_train],
                    sub_idx,
                    c_train[:, sub_idx],
                    sampler_train,
                    S,
                    walk_gen,
                    U_precomputed=None,
                )
                logits = model.head_logits(X_gpu[sub_idx], n_train_feat[sub_idx], a_c, b_c)
                loss_sum = F.binary_cross_entropy_with_logits(
                    logits, sub_y, pos_weight=pos_weight_t, reduction="sum"
                )
                loss_scaled = loss_sum / B_tot
                loss_scaled.backward()
                loss_val += float(loss_scaled.detach())

        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_step = time.perf_counter() - t_s0
        step_times.append(dt_step)
        train_curve.append({"step": step, "loss": loss_val, "step_s": dt_step})

        do_eval = (step % eval_every == 0) or (step == max_steps)
        if do_eval:
            t_e0 = time.perf_counter()
            if mode == "sampled":
                val_gen = torch.Generator(device=device).manual_seed(seed * 999_001 + 17)
                p_val, _, _ = predict_split_sampled(
                    model, X_gpu[:n_val], sampler_val, c_val, n_val_feat, n_train, n_val, S, val_gen
                )
            else:
                p_val, _, _ = predict_split_exact(
                    model, X_gpu[:n_val], idx_val, c_val, n_val_feat, n_train, n_val
                )
            val_pr = float(average_precision_score(y_val_np, p_val))
            _, val_f1 = find_best_f1_threshold(y_val_np, p_val)
            val_loss = bce_pos_weight_from_probs(p_val, y_val_np, pos_weight_val)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_eval = time.perf_counter() - t_e0
            eval_times.append(dt_eval)
            val_curve.append(
                {
                    "step": step,
                    "val_loss": val_loss,
                    "val_pr_auc": val_pr,
                    "val_f1": float(val_f1),
                    "eval_s": dt_eval,
                    "train_loss": loss_val,
                }
            )
            improved = val_pr > best_val_pr_auc
            if improved:
                best_val_pr_auc = val_pr
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " *BEST*" if improved else ""
            print(
                f"  step {step:3d}/{max_steps}: loss={loss_val:.5f}, val_loss={val_loss:.5f}, "
                f"val_PR-AUC={val_pr:.5f}, val_F1={val_f1:.5f}, "
                f"step_s={dt_step:.2f}s, eval_s={dt_eval:.2f}s{mark}"
            )
            if (step - best_step) >= patience:
                stop_reason = "patience"
                break
        else:
            print(f"  step {step:3d}/{max_steps}: loss={loss_val:.5f}, step_s={dt_step:.2f}s")

    train_loop_s = time.perf_counter() - t_loop0
    steps_run = len(step_times)

    # Restore best checkpoint
    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    if ckpt_path is not None:
        save_checkpoint(
            ckpt_path,
            {
                "state_dict": best_state,
                "mode": mode,
                "S": S,
                "seed": seed,
                "feat_dim": feat_dim,
                "pos_weight": pos_weight_val,
                "best_step": best_step,
                "best_val_pr_auc": best_val_pr_auc,
                "max_steps": max_steps,
                "stop_reason": stop_reason,
                "init_hash": init_hash,
                "encoder_pred_hash": encoder_pred_hash,
            },
        )
        print(f"  Saved best checkpoint (step={best_step}, val_PR-AUC={best_val_pr_auc:.5f}) to {ckpt_path}")

    # Evaluate on validation at best checkpoint before freeing idx_val
    if mode == "sampled":
        val_gen_s = torch.Generator(device=device).manual_seed(seed * 999_001 + 17)
        p_val_sampled, _, _ = predict_split_sampled(
            model, X_gpu[:n_val], sampler_val, c_val, n_val_feat, n_train, n_val, S, val_gen_s
        )
        p_val_exact, _, _ = predict_split_exact(
            model, X_gpu[:n_val], idx_val, c_val, n_val_feat, n_train, n_val
        )
    else:
        p_val_main, _, _ = predict_split_exact(
            model, X_gpu[:n_val], idx_val, c_val, n_val_feat, n_train, n_val
        )

    # Free train & val walk structures before building G_test index
    del idx_train, c_train, n_train_feat, sampler_train
    del idx_val, c_val, n_val_feat, sampler_val
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    # Build G_test index and evaluate test
    t_test0 = time.perf_counter()
    idx_test = TemporalWalkIndex(src, dst, t, D_DEFAULT, device=device)
    t_test_idx = time.perf_counter()
    c_test = count_walks(idx_test, K_DEFAULT)[:, n_val:]
    n_test_feat = torch.log1p(c_test).T.to(torch.float32)
    t_test_cnt = time.perf_counter()
    test_index_s = t_test_idx - t_test0
    test_walk_counts_s = t_test_cnt - t_test_idx

    if mode == "sampled":
        sampler_test = WalkSampler(idx_test, K=K_DEFAULT)
        test_gen_s = torch.Generator(device=device).manual_seed(seed * 888_001 + 29)
        p_test_sampled, _, _ = predict_split_sampled(
            model, X_gpu, sampler_test, c_test, n_test_feat, n_val, E, S, test_gen_s
        )
        metrics_sampled = eval_test_metrics(
            y_val_np, p_val_sampled, y_test_np, p_test_sampled, pat_type_test, pat_type_names
        )
        del sampler_test

        p_test_exact, _, _ = predict_split_exact(
            model, X_gpu, idx_test, c_test, n_test_feat, n_val, E
        )
        metrics_exact_inf = eval_test_metrics(
            y_val_np, p_val_exact, y_test_np, p_test_exact, pat_type_test, pat_type_names
        )
        test_metrics = {
            "sampled_eval": metrics_sampled,
            "exact_eval": metrics_exact_inf,
        }
        print(
            f"  Test (sampled eval, S={S}): F1={metrics_sampled['f1']:.4f}, "
            f"P={metrics_sampled['precision']:.4f}, R={metrics_sampled['recall']:.4f}, "
            f"PR-AUC={metrics_sampled['pr_auc']:.4f}, ROC-AUC={metrics_sampled['roc_auc']:.4f}"
        )
        print(
            f"  Test (exact eval):        F1={metrics_exact_inf['f1']:.4f}, "
            f"P={metrics_exact_inf['precision']:.4f}, R={metrics_exact_inf['recall']:.4f}, "
            f"PR-AUC={metrics_exact_inf['pr_auc']:.4f}, ROC-AUC={metrics_exact_inf['roc_auc']:.4f}"
        )
    else:
        p_test_main, _, _ = predict_split_exact(
            model, X_gpu, idx_test, c_test, n_test_feat, n_val, E
        )
        test_metrics = eval_test_metrics(
            y_val_np, p_val_main, y_test_np, p_test_main, pat_type_test, pat_type_names
        )
        print(
            f"  Test ({mode}): F1={test_metrics['f1']:.4f}, "
            f"P={test_metrics['precision']:.4f}, R={test_metrics['recall']:.4f}, "
            f"PR-AUC={test_metrics['pr_auc']:.4f}, ROC-AUC={test_metrics['roc_auc']:.4f}"
        )

    test_eval_s = time.perf_counter() - t_test0
    del idx_test, c_test, n_test_feat, X_gpu, model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    if len(step_times) > 1:
        mean_step_s = float(np.mean(step_times[1:]))
        std_step_s = float(np.std(step_times[1:], ddof=1)) if len(step_times) > 2 else 0.0
    else:
        mean_step_s = float(step_times[0]) if step_times else 0.0
        std_step_s = 0.0
    total_eval_s = float(sum(eval_times))
    peak_gpu = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
    print(
        f"  Mean step wall time (excl. step 1): {mean_step_s:.3f}s; "
        f"test eval in {test_eval_s:.2f}s; stop={stop_reason}"
    )

    return {
        "mode": mode,
        "S": int(S) if mode == "sampled" else None,
        "seed": int(seed),
        "quick": bool(quick),
        "pos_weight": float(pos_weight_val),
        "lr": float(lr),
        "max_steps": int(max_steps),
        "eval_every": int(eval_every),
        "patience": int(patience),
        "steps_run": int(steps_run),
        "best_step": int(best_step),
        "best_val_pr_auc": float(best_val_pr_auc),
        "stop_reason": stop_reason,
        "init_hash": float(init_hash),
        "encoder_pred_hash": float(encoder_pred_hash),
        "mean_step_time_s": mean_step_s,
        "std_step_time_s": std_step_s,
        "train_loop_time_s": float(train_loop_s),
        "total_eval_time_s": total_eval_s,
        "peak_gpu_memory_bytes": peak_gpu,
        "one_off": {
            "index_construction_s": float(index_construction_s),
            "walk_counts_s": float(walk_counts_s),
            "sampler_construction_s": float(sampler_construction_s),
            "test_index_s": float(test_index_s),
            "test_walk_counts_s": float(test_walk_counts_s),
            "test_eval_s": float(test_eval_s),
        },
        "train_curve": train_curve,
        "val_curve": val_curve,
        "test_metrics": test_metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--mode", choices=["exact", "sampled", "norule"], default="exact")
    parser.add_argument("--S", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--pos-weight", type=float, default=100.0)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--ckpt", type=str, default=None)
    args = parser.parse_args()

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    max_steps = args.max_steps
    eval_every = args.eval_every
    patience = args.patience
    cap = None
    if args.quick:
        cap = 600_000
        max_steps = 60
        eval_every = 5
        patience = 20

    stem = result_stem(args.mode, args.S, args.seed, args.quick)
    out_path = args.out or f"results_g6_{stem}.json"
    ckpt_path = args.ckpt or f"ckpt/best_g6_{stem}.pt"
    log_name = f"g6_train_{stem}.log"

    logger = TeeLogger(log_name)
    sys.stdout = logger

    try:
        t_all0 = time.perf_counter()
        print(f"Device: {device} | args={vars(args)}")
        print(
            f"effective: cap={cap}, max_steps={max_steps}, eval_every={eval_every}, "
            f"patience={patience}, lr={args.lr}, pos_weight={args.pos_weight}"
        )

        data = load_aml_npz(cap=cap)
        res = run_training_session(
            data=data,
            mode=args.mode,
            S=args.S,
            seed=args.seed,
            pos_weight_val=args.pos_weight,
            max_steps=max_steps,
            ckpt_path=ckpt_path,
            device=device,
            eval_every=eval_every,
            patience=patience,
            lr=args.lr,
            quick=args.quick,
        )
        res["total_time_s"] = float(time.perf_counter() - t_all0)
        res["out_path"] = out_path
        res["ckpt_path"] = ckpt_path
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"Saved {out_path} in {res['total_time_s']:.2f}s.")
        print(f"torch.cuda.max_memory_allocated() = {res['peak_gpu_memory_bytes']}")

    finally:
        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    main()
