import gc
import json
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

from aml_walks import TemporalWalkIndex, count_walks, forward_backward
from aml_baselines import TeeLogger
from g4a2_common import (
    D_DEFAULT,
    K_DEFAULT,
    WalkClassifier,
    WalkSampler,
    compute_sampled_ab_for_chunk,
    load_aml_npz,
    set_all_seeds,
)
from g4a2_train import make_batch_indices


def extract_group_grads(model: WalkClassifier) -> dict[str, torch.Tensor]:
    groups = {
        "W": torch.cat([p.grad.detach().to(torch.float64).reshape(-1) for p in model.W.parameters()]),
        "encoder": torch.cat([p.grad.detach().to(torch.float64).reshape(-1) for p in model.encoder.parameters()]),
        "head": torch.cat([p.grad.detach().to(torch.float64).reshape(-1) for p in model.head.parameters()]),
    }
    groups["all"] = torch.cat([groups["W"], groups["encoder"], groups["head"]])
    return groups


def eval_grad_state(
    state_name: str,
    model: WalkClassifier,
    X_train: torch.Tensor,
    idx_train: TemporalWalkIndex,
    c_train: torch.Tensor,
    n_train_feat: torch.Tensor,
    sampler_train: WalkSampler,
    batch_idx: torch.Tensor,
    y_batch: torch.Tensor,
    pos_weight_t: torch.Tensor,
    device: torch.device,
    n_trials: int = 20,
):
    print(f"\n=== Gradient quality at state: {state_name} ===")
    model.train()

    # Exact gradient
    model.zero_grad(set_to_none=True)
    t0 = time.perf_counter()
    U = model.encode_all(X_train)
    _, marginals = forward_backward(model.W, U, idx_train)
    a_b, b_b = model.ab_from_marginals(marginals[:, batch_idx], c_train[:, batch_idx])
    logits = model.head_logits(X_train[batch_idx], n_train_feat[batch_idx], a_b, b_b)
    exact_loss = F.binary_cross_entropy_with_logits(logits, y_batch, pos_weight=pos_weight_t)
    exact_loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    exact_s = time.perf_counter() - t0
    g_exact = extract_group_grads(model)
    exact_norms = {g: float(torch.linalg.norm(v).item()) for g, v in g_exact.items()}
    print(f"  Exact loss={float(exact_loss.detach()):.5f} ({exact_s:.2f}s), exact grad norms={exact_norms}")
    del U, marginals, a_b, b_b, logits, exact_loss

    state_res = {
        "exact_norms": exact_norms,
        "exact_time_s": float(exact_s),
        "by_S": {},
    }

    B_tot = batch_idx.shape[0]
    for S in (1, 8, 64):
        chunk_edges = 32_768 if S <= 8 else 8_192
        cos_hist = {g: [] for g in ("W", "encoder", "head", "all")}
        rel_hist = {g: [] for g in ("W", "encoder", "head", "all")}
        t_s0 = time.perf_counter()

        for trial in range(n_trials):
            model.zero_grad(set_to_none=True)
            walk_gen = torch.Generator(device=device).manual_seed(700_000 + S * 1000 + trial)
            for cs in range(0, B_tot, chunk_edges):
                ce = min(cs + chunk_edges, B_tot)
                sub_idx = batch_idx[cs:ce]
                sub_y = y_batch[cs:ce]
                a_c, b_c = compute_sampled_ab_for_chunk(
                    model,
                    X_train,
                    sub_idx,
                    c_train[:, sub_idx],
                    sampler_train,
                    S,
                    walk_gen,
                    U_precomputed=None,
                )
                logits_c = model.head_logits(X_train[sub_idx], n_train_feat[sub_idx], a_c, b_c)
                loss_sum = F.binary_cross_entropy_with_logits(
                    logits_c, sub_y, pos_weight=pos_weight_t, reduction="sum"
                )
                (loss_sum / B_tot).backward()

            g_samp = extract_group_grads(model)
            for g in ("W", "encoder", "head", "all"):
                ge = g_exact[g]
                gs = g_samp[g]
                ne = torch.linalg.norm(ge).clamp_min(1e-30)
                ns = torch.linalg.norm(gs).clamp_min(1e-30)
                cos = float((torch.dot(ge, gs) / (ne * ns)).item())
                rel = float((torch.linalg.norm(gs - ge) / ne).item())
                cos_hist[g].append(cos)
                rel_hist[g].append(rel)

        dt_s = time.perf_counter() - t_s0
        s_summary = {"time_s": float(dt_s), "groups": {}}
        print(f"  S={S:2d} ({n_trials} trials in {dt_s:.2f}s):")
        for g in ("W", "encoder", "head", "all"):
            c_arr = np.array(cos_hist[g], dtype=np.float64)
            r_arr = np.array(rel_hist[g], dtype=np.float64)
            s_summary["groups"][g] = {
                "cos_mean": float(c_arr.mean()),
                "cos_min": float(c_arr.min()),
                "cos_std": float(c_arr.std(ddof=1)),
                "rel_norm_err_mean": float(r_arr.mean()),
                "rel_norm_err_std": float(r_arr.std(ddof=1)),
            }
            print(
                f"    {g:8s}: cos_mean={c_arr.mean():.4f}, cos_min={c_arr.min():.4f}, "
                f"rel_norm_err={r_arr.mean():.4f}+/-{r_arr.std(ddof=1):.4f}"
            )
        state_res["by_S"][str(S)] = s_summary

    return state_res


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = TeeLogger("g4a2_grad.log")
    sys.stdout = logger

    try:
        t0 = time.perf_counter()
        with open("results_quick.json", "r", encoding="utf-8") as f:
            qcfg = json.load(f)
        pos_weight_val = float(qcfg["best_pos_weight"])

        data = load_aml_npz(cap=None)
        n_train = data["n_train"]
        feat_dim = data["X_edge"].shape[1]
        X_train = torch.from_numpy(data["X_edge"][:n_train]).to(device)
        y_train_np = data["label"][:n_train]
        train_pos_idx = torch.from_numpy(np.flatnonzero(y_train_np == 1).astype(np.int64))
        train_neg_idx = torch.from_numpy(np.flatnonzero(y_train_np == 0).astype(np.int64))

        idx_train = TemporalWalkIndex(
            data["src"][:n_train], data["dst"][:n_train], data["t"][:n_train], D_DEFAULT, device=device
        )
        c_train = count_walks(idx_train, K_DEFAULT)
        n_train_feat = torch.log1p(c_train).T.to(torch.float32)
        sampler_train = WalkSampler(idx_train, K=K_DEFAULT)

        # Positive coverage c_k(e) > 0
        pos_gpu = train_pos_idx.to(device)
        neg_gpu = train_neg_idx.to(device)
        pos_cov = {}
        all_cov = {}
        print("=== Fraction of training edges with c_k(e) > 0 ===")
        for k in range(K_DEFAULT):
            fp = float((c_train[k, pos_gpu] > 0).to(torch.float64).mean().item())
            fn = float((c_train[k, neg_gpu] > 0).to(torch.float64).mean().item())
            fa = float((c_train[k] > 0).to(torch.float64).mean().item())
            pos_cov[f"k{k+1}"] = fp
            all_cov[f"k{k+1}"] = fa
            print(f"  k={k+1}: positives={fp:.4f}, negatives={fn:.4f}, all_train={fa:.4f}")

        del data
        gc.collect()

        batch_idx, y_batch = make_batch_indices(train_pos_idx, train_neg_idx, 100_000, 0, 1, device)
        pos_weight_t = torch.tensor(pos_weight_val, dtype=torch.float32, device=device)

        # State 1: initial parameters (seed 0)
        set_all_seeds(0)
        model_init = WalkClassifier(feat_dim=feat_dim, mode="exact", K=K_DEFAULT).to(device)
        res_init = eval_grad_state(
            "initial_seed0",
            model_init,
            X_train,
            idx_train,
            c_train,
            n_train_feat,
            sampler_train,
            batch_idx,
            y_batch,
            pos_weight_t,
            device,
            n_trials=20,
        )
        del model_init

        # State 2: best exact seed 0 checkpoint
        ckpt = torch.load("ckpt/best_exact_seed0.pt", map_location=device, weights_only=True)
        model_best = WalkClassifier(feat_dim=feat_dim, mode="exact", K=K_DEFAULT).to(device)
        model_best.load_state_dict({k: v.to(device) for k, v in ckpt["state_dict"].items()})
        res_best = eval_grad_state(
            f"best_exact_seed0 (step={ckpt['best_step']})",
            model_best,
            X_train,
            idx_train,
            c_train,
            n_train_feat,
            sampler_train,
            batch_idx,
            y_batch,
            pos_weight_t,
            device,
            n_trials=20,
        )
        del model_best

        out = {
            "pos_weight": pos_weight_val,
            "train_pos_coverage": pos_cov,
            "train_all_coverage": all_cov,
            "initial": res_init,
            "best_exact_seed0": res_best,
            "best_exact_seed0_step": int(ckpt["best_step"]),
            "total_time_s": float(time.perf_counter() - t0),
        }
        with open("results_grad.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved results_grad.json in {out['total_time_s']:.2f}s.")
        max_mem = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        print(f"torch.cuda.max_memory_allocated() = {max_mem}")

    finally:
        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    main()
