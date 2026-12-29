import argparse
import gc
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from aml_walks import TemporalWalkIndex, count_walks, forward_backward
from aml_baselines import TeeLogger, eval_test_metrics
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


def run_training_session(
    data: dict,
    mode: str,
    S: int,
    seed: int,
    pos_weight_val: float,
    num_steps: int,
    ckpt_path: str | None,
    device: torch.device,
    eval_every: int = 5,
    n_neg_draw: int = 100_000,
    chunk_edges_sampled: int = 32_768,
):
    set_all_seeds(seed)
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
        f"num_steps={num_steps}, E={E:,} (train={n_train:,}, val={n_val-n_train:,}, test={E-n_val:,})"
    )

    X_gpu = torch.from_numpy(data["X_edge"]).to(device)
    y_train_np = label[:n_train]
    y_val_np = label[n_train:n_val]
    y_test_np = label[n_val:]
    pat_type_test = pat_type[n_val:]

    train_pos_idx = torch.from_numpy(np.flatnonzero(y_train_np == 1).astype(np.int64))
    train_neg_idx = torch.from_numpy(np.flatnonzero(y_train_np == 0).astype(np.int64))
    print(f"  Train positives={len(train_pos_idx):,}, negatives={len(train_neg_idx):,}")

    # Build train & val walk indices and counts
    t_prep0 = time.perf_counter()
    idx_train = TemporalWalkIndex(src[:n_train], dst[:n_train], t[:n_train], D_DEFAULT, device=device)
    c_train = count_walks(idx_train, K_DEFAULT)  # (3, n_train) float64 on GPU
    n_train_feat = torch.log1p(c_train).T.to(torch.float32)
    sampler_train = WalkSampler(idx_train, K=K_DEFAULT) if mode == "sampled" else None

    idx_val = TemporalWalkIndex(src[:n_val], dst[:n_val], t[:n_val], D_DEFAULT, device=device)
    c_val = count_walks(idx_val, K_DEFAULT)[:, n_train:n_val]  # (3, n_val-n_train)
    n_val_feat = torch.log1p(c_val).T.to(torch.float32)
    sampler_val = WalkSampler(idx_val, K=K_DEFAULT) if mode == "sampled" else None
    print(f"  Prepared G_train & G_val indices/counts in {time.perf_counter() - t_prep0:.2f}s")

    model = WalkClassifier(feat_dim=feat_dim, mode=mode, K=K_DEFAULT).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    pos_weight_t = torch.tensor(pos_weight_val, dtype=torch.float32, device=device)

    best_val_pr_auc = -1.0
    best_step = 0
    best_state = None
    val_curve = []
    step_times = []

    for step in range(1, num_steps + 1):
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

        if step % eval_every == 0 or step == num_steps:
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
            dt_eval = time.perf_counter() - t_e0
            val_curve.append({"step": step, "val_pr_auc": val_pr, "loss": loss_val, "eval_s": dt_eval})
            improved = val_pr > best_val_pr_auc
            if improved:
                best_val_pr_auc = val_pr
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " *BEST*" if improved else ""
            print(
                f"  step {step:3d}/{num_steps}: loss={loss_val:.5f}, val_PR-AUC={val_pr:.5f}, "
                f"step_s={dt_step:.2f}s, eval_s={dt_eval:.2f}s{mark}"
            )
        elif step == 1 or step % 10 == 0:
            print(f"  step {step:3d}/{num_steps}: loss={loss_val:.5f}, step_s={dt_step:.2f}s")

    # Restore best checkpoint
    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    if ckpt_path is not None:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(
            {
                "state_dict": best_state,
                "mode": mode,
                "S": S,
                "seed": seed,
                "feat_dim": feat_dim,
                "pos_weight": pos_weight_val,
                "best_step": best_step,
                "best_val_pr_auc": best_val_pr_auc,
                "num_steps": num_steps,
            },
            ckpt_path,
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
    c_test = count_walks(idx_test, K_DEFAULT)[:, n_val:]
    n_test_feat = torch.log1p(c_test).T.to(torch.float32)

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

    del idx_test, c_test, n_test_feat, X_gpu, model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    mean_step_s = float(np.mean(step_times))
    print(f"  Mean step wall time: {mean_step_s:.3f}s; test eval in {time.perf_counter() - t_test0:.2f}s")

    return {
        "mode": mode,
        "S": int(S) if mode == "sampled" else None,
        "seed": int(seed),
        "pos_weight": float(pos_weight_val),
        "num_steps": int(num_steps),
        "best_step": int(best_step),
        "best_val_pr_auc": float(best_val_pr_auc),
        "mean_step_time_s": mean_step_s,
        "std_step_time_s": float(np.std(step_times, ddof=1)) if len(step_times) > 1 else 0.0,
        "val_curve": val_curve,
        "test_metrics": test_metrics,
    }


def benchmark_full_exact_step_time(data: dict, pos_weight_val: float, device: torch.device, n_bench: int = 5):
    """Measure exact-mode seconds/step and seconds/val-eval on the full dataset."""
    print(f"\n=== Timing probe on full dataset (E={data['E']:,}, {n_bench} steps) ===")
    set_all_seeds(0)
    n_train = data["n_train"]
    n_val = data["n_val"]
    src, dst, t = data["src"], data["dst"], data["t"]
    label = data["label"]
    feat_dim = data["X_edge"].shape[1]

    X_gpu = torch.from_numpy(data["X_edge"]).to(device)
    train_pos_idx = torch.from_numpy(np.flatnonzero(label[:n_train] == 1).astype(np.int64))
    train_neg_idx = torch.from_numpy(np.flatnonzero(label[:n_train] == 0).astype(np.int64))

    idx_train = TemporalWalkIndex(src[:n_train], dst[:n_train], t[:n_train], D_DEFAULT, device=device)
    c_train = count_walks(idx_train, K_DEFAULT)
    n_train_feat = torch.log1p(c_train).T.to(torch.float32)

    idx_val = TemporalWalkIndex(src[:n_val], dst[:n_val], t[:n_val], D_DEFAULT, device=device)
    c_val = count_walks(idx_val, K_DEFAULT)[:, n_train:n_val]
    n_val_feat = torch.log1p(c_val).T.to(torch.float32)

    model = WalkClassifier(feat_dim=feat_dim, mode="exact", K=K_DEFAULT).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    pos_weight_t = torch.tensor(pos_weight_val, dtype=torch.float32, device=device)

    step_times = []
    for step in range(1, n_bench + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        batch_idx, y_batch = make_batch_indices(train_pos_idx, train_neg_idx, 100_000, 0, step, device)
        optimizer.zero_grad()
        U = model.encode_all(X_gpu[:n_train])
        _, marginals = forward_backward(model.W, U, idx_train)
        a_b, b_b = model.ab_from_marginals(marginals[:, batch_idx], c_train[:, batch_idx])
        logits = model.head_logits(X_gpu[batch_idx], n_train_feat[batch_idx], a_b, b_b)
        loss = F.binary_cross_entropy_with_logits(logits, y_batch, pos_weight=pos_weight_t)
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        step_times.append(dt)
        print(f"  bench step {step}/{n_bench}: {dt:.3f}s (loss={float(loss.detach()):.4f})")

    t_e0 = time.perf_counter()
    _ = predict_split_exact(model, X_gpu[:n_val], idx_val, c_val, n_val_feat, n_train, n_val)
    if device.type == "cuda":
        torch.cuda.synchronize()
    eval_time = time.perf_counter() - t_e0
    # Drop step 1 warmup if >= 3 steps
    steady_step_time = float(np.mean(step_times[1:])) if len(step_times) >= 3 else float(np.mean(step_times))
    print(f"  Full exact steady step_s={steady_step_time:.3f}s, val_eval_s={eval_time:.3f}s")

    del idx_train, c_train, n_train_feat, idx_val, c_val, n_val_feat, X_gpu, model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return steady_step_time, float(eval_time)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--mode", choices=["exact", "sampled", "norule"], default="exact")
    parser.add_argument("--S", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.quick:
        log_name = "g4a2_train_quick.log"
    elif args.mode == "sampled":
        log_name = f"g4a2_train_sampled_S{args.S}_seed{args.seed}.log"
    else:
        log_name = f"g4a2_train_{args.mode}_seed{args.seed}.log"

    logger = TeeLogger(log_name)
    sys.stdout = logger

    try:
        t_all0 = time.perf_counter()
        print(f"Device: {device} | args={vars(args)}")

        if args.quick:
            # Choose pos_weight from {10, 100} on a representative prefix (600k edges)
            quick_cap = 600_000
            data_q = load_aml_npz(cap=quick_cap)
            pw_results = {}
            for pw in (10.0, 100.0):
                res = run_training_session(
                    data=data_q,
                    mode="exact",
                    S=8,
                    seed=0,
                    pos_weight_val=pw,
                    num_steps=40,
                    ckpt_path=None,
                    device=device,
                    eval_every=5,
                )
                pw_results[str(int(pw))] = res
            del data_q
            gc.collect()

            pr10 = pw_results["10"]["best_val_pr_auc"]
            pr100 = pw_results["100"]["best_val_pr_auc"]
            best_pw = 10.0 if pr10 >= pr100 else 100.0
            print(
                f"\n[Quick pos_weight selection] pw=10 val_PR-AUC={pr10:.5f}, "
                f"pw=100 val_PR-AUC={pr100:.5f} -> chosen pos_weight={best_pw}"
            )

            # Time exact mode on the full dataset to pick num_steps (target <= ~10 min, fit <22 min, >=30 steps)
            data_full = load_aml_npz(cap=None)
            step_s, eval_s = benchmark_full_exact_step_time(data_full, best_pw, device, n_bench=5)
            del data_full
            gc.collect()

            cost_per_5 = 5.0 * step_s + eval_s
            # Target ~500s for exact mode (leaves huge headroom under 22 min = 1320s even if sampled is slower)
            n_blocks = max(6, min(40, int(500.0 / max(cost_per_5, 1.0))))
            rec_steps = n_blocks * 5
            est_exact_s = n_blocks * cost_per_5 + 20.0
            print(
                f"[Step budget] cost_per_5_steps={cost_per_5:.2f}s -> "
                f"recommended num_steps={rec_steps} (est exact runtime ~{est_exact_s:.1f}s)"
            )

            quick_out = {
                "quick_cap": quick_cap,
                "pos_weight_candidates": pw_results,
                "best_pos_weight": best_pw,
                "full_exact_step_s": step_s,
                "full_exact_val_eval_s": eval_s,
                "recommended_num_steps": rec_steps,
                "total_time_s": float(time.perf_counter() - t_all0),
            }
            with open("results_quick.json", "w", encoding="utf-8") as f:
                json.dump(quick_out, f, indent=2)
            print(f"Saved results_quick.json in {quick_out['total_time_s']:.2f}s.")

        else:
            if not os.path.exists("results_quick.json"):
                raise FileNotFoundError("results_quick.json not found; run --quick first.")
            with open("results_quick.json", "r", encoding="utf-8") as f:
                qcfg = json.load(f)
            pos_weight_val = float(qcfg["best_pos_weight"])
            num_steps = int(qcfg["recommended_num_steps"])

            data = load_aml_npz(cap=None)
            if args.mode == "sampled":
                ckpt_name = f"ckpt/best_sampled_S{args.S}_seed{args.seed}.pt"
                json_name = f"results_train_sampled_S{args.S}_seed{args.seed}.json"
            else:
                ckpt_name = f"ckpt/best_{args.mode}_seed{args.seed}.pt"
                json_name = f"results_train_{args.mode}_seed{args.seed}.json"

            res = run_training_session(
                data=data,
                mode=args.mode,
                S=args.S,
                seed=args.seed,
                pos_weight_val=pos_weight_val,
                num_steps=num_steps,
                ckpt_path=ckpt_name,
                device=device,
                eval_every=5,
            )
            res["total_time_s"] = float(time.perf_counter() - t_all0)
            with open(json_name, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
            print(f"Saved {json_name} in {res['total_time_s']:.2f}s.")

        max_mem = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        print(f"torch.cuda.max_memory_allocated() = {max_mem}")

    finally:
        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    main()
