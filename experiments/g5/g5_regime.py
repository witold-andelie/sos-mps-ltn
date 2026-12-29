import argparse
import gc
import json
import math
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

from aml_baselines import TeeLogger
from aml_walks import TemporalWalkIndex, count_walks, forward_backward
from g4a2_common import WalkClassifier, WalkSampler, load_aml_npz, set_all_seeds
from ref_g1_models import FormS


def sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def eval_q1_st(
    sampler: WalkSampler,
    cdf0: torch.Tensor,
    N_walks: float,
    W: FormS,
    U: torch.Tensor,
    N: int,
    gen: torch.Generator,
    chunk_size: int = 100_000,
):
    device = U.device
    K = W.K
    E = U.shape[0]
    if N_walks == 0.0 or N <= 0:
        return 0.0, torch.zeros(sum(p.numel() for p in W.parameters()), device=device)

    W.zero_grad(set_to_none=True)
    z_sum = 0.0
    total_cdf = cdf0[-1]
    upper = torch.nextafter(total_cdf, torch.tensor(0.0, dtype=torch.float64, device=device))

    for s in range(0, N, chunk_size):
        b = min(chunk_size, N - s)
        u0 = torch.rand(b, dtype=torch.float64, device=device, generator=gen)
        val0 = torch.minimum(u0 * total_cdf, upper)
        e0 = torch.searchsorted(cdf0, val0, side="right") - 1
        e0 = torch.clamp(e0, 0, E - 1)
        walks = sampler.sample_walks(e0, k=0, S=1, generator=gen).squeeze(1)
        g_b = W([U[walks[:, j]] for j in range(K)])
        z_sum += float(g_b.detach().to(torch.float64).sum().item())
        loss_b = g_b.sum() / float(N)
        loss_b.backward()

    z_hat = N_walks * (z_sum / float(N))
    grad_hat = torch.cat([p.grad.detach().clone().reshape(-1) for p in W.parameters()])
    return z_hat, grad_hat


def eval_q1_kn(
    index: TemporalWalkIndex,
    succ_deg: torch.Tensor,
    W: FormS,
    U: torch.Tensor,
    N: int,
    gen: torch.Generator,
    chunk_size: int = 250_000,
):
    device = U.device
    K = W.K
    E = index.E
    W.zero_grad(set_to_none=True)
    z_sum = 0.0
    n_surv_total = 0
    inv_NE = 1.0 / (float(N) * float(E))

    for s in range(0, N, chunk_size):
        b = min(chunk_size, N - s)
        cur = torch.randint(0, E, (b,), device=device, generator=gen, dtype=torch.int64)
        walks = torch.empty((b, K), dtype=torch.int64, device=device)
        walks[:, 0] = cur
        alive = torch.ones(b, dtype=torch.bool, device=device)
        weights = torch.full((b,), float(E), dtype=torch.float64, device=device)

        for pos in range(1, K):
            deg = succ_deg[cur]
            alive &= deg > 0
            weights = torch.where(alive, weights * deg.to(torch.float64), 0.0)
            u = torch.rand(b, dtype=torch.float64, device=device, generator=gen)
            offset = torch.floor(u * deg.clamp_min(1).to(torch.float64)).to(torch.int64)
            offset = torch.minimum(offset, (deg - 1).clamp_min(0))
            nxt = index.ord_src[torch.clamp(index.succ_lo[cur] + offset, max=E - 1)]
            cur = torch.where(alive, nxt, cur)
            walks[:, pos] = cur

        surv_idx = alive.nonzero(as_tuple=False).squeeze(1)
        n_surv = int(surv_idx.numel())
        n_surv_total += n_surv
        if n_surv > 0:
            w_surv = walks[surv_idx]
            g_surv = W([U[w_surv[:, j]] for j in range(K)])
            wt_surv = weights[surv_idx]
            z_sum += float((wt_surv * g_surv.detach().to(torch.float64)).sum().item())
            # Scale by 1 / (N * E) so backward stays in float32 range; cosine is scale-invariant
            wt_scaled = (wt_surv * inv_NE).to(torch.float32)
            loss_b = (wt_scaled * g_surv).sum()
            loss_b.backward()

    z_hat = z_sum / float(N)
    if n_surv_total > 0:
        grad_hat = torch.cat([p.grad.detach().clone().reshape(-1) for p in W.parameters()])
    else:
        grad_hat = torch.zeros(sum(p.numel() for p in W.parameters()), device=device)
    return z_hat, grad_hat, n_surv_total / float(N)


def eval_q1_ct(
    src_t: torch.Tensor,
    dst_t: torch.Tensor,
    t_t: torch.Tensor,
    d_int: int,
    W: FormS,
    U: torch.Tensor,
    N: int,
    gen: torch.Generator,
    chunk_size: int = 5_000_000,
):
    device = U.device
    K = W.K
    E = src_t.shape[0]
    scale = float(E) ** K
    W.zero_grad(set_to_none=True)
    z_sum = 0.0
    n_valid_total = 0

    for s in range(0, N, chunk_size):
        b = min(chunk_size, N - s)
        walks = torch.randint(0, E, (b, K), device=device, generator=gen, dtype=torch.int64)
        valid = torch.ones(b, dtype=torch.bool, device=device)
        for j in range(K - 1):
            e0 = walks[:, j]
            e1 = walks[:, j + 1]
            dt = t_t[e1] - t_t[e0]
            valid &= (dst_t[e0] == src_t[e1]) & (dt > 0) & (dt <= d_int)

        v_idx = valid.nonzero(as_tuple=False).squeeze(1)
        nv = int(v_idx.numel())
        n_valid_total += nv
        if nv > 0:
            w_val = walks[v_idx]
            # Chunk g_val if many valid tuples
            for vs in range(0, nv, 100_000):
                ve = min(vs + 100_000, nv)
                wv = w_val[vs:ve]
                g_val = W([U[wv[:, j]] for j in range(K)])
                z_sum += scale * float(g_val.detach().to(torch.float64).sum().item())
                loss_b = g_val.sum() / float(N)
                loss_b.backward()

    z_hat = z_sum / float(N)
    if n_valid_total > 0:
        grad_hat = torch.cat([p.grad.detach().clone().reshape(-1) for p in W.parameters()])
    else:
        grad_hat = torch.zeros(sum(p.numel() for p in W.parameters()), device=device)
    return z_hat, grad_hat, n_valid_total / float(N)


@torch.no_grad()
def eval_q2_st(
    sampler: WalkSampler,
    act_ids_per_k: list[torch.Tensor],
    act_counts_per_k: list[torch.Tensor],
    W: FormS,
    U: torch.Tensor,
    S: int,
    gen: torch.Generator,
    walk_chunk: int = 200_000,
):
    device = U.device
    K = W.K
    E = U.shape[0]
    M_hat = torch.zeros((K, E), dtype=torch.float32, device=device)
    edge_chunk = max(1, walk_chunk // S)

    for k in range(K):
        ids_k = act_ids_per_k[k]
        c_k = act_counts_per_k[k]
        n_act = int(ids_k.shape[0])
        for s in range(0, n_act, edge_chunk):
            e = min(s + edge_chunk, n_act)
            b = e - s
            walks = sampler.sample_walks(ids_k[s:e], k=k, S=S, generator=gen)
            w_flat = walks.reshape(-1, K)
            g_flat = W([U[w_flat[:, j]] for j in range(K)])
            g_mean = g_flat.view(b, S).mean(dim=1)
            M_hat[k, ids_k[s:e]] = c_k[s:e].to(torch.float32) * g_mean

    return M_hat


@torch.no_grad()
def eval_q2_kn(
    index: TemporalWalkIndex,
    pred_deg: torch.Tensor,
    succ_deg: torch.Tensor,
    cand_ids_per_k: list[torch.Tensor],
    W: FormS,
    U: torch.Tensor,
    S: int,
    gen: torch.Generator,
    walk_chunk: int = 200_000,
):
    device = U.device
    K = W.K
    E = index.E
    M_hat = torch.zeros((K, E), dtype=torch.float32, device=device)
    edge_chunk = max(1, walk_chunk // S)

    for k in range(K):
        ids_k = cand_ids_per_k[k]
        n_cand = int(ids_k.shape[0])
        for s in range(0, n_cand, edge_chunk):
            e = min(s + edge_chunk, n_cand)
            b = e - s
            m_c = b * S
            start_ids = ids_k[s:e].unsqueeze(1).expand(b, S).reshape(m_c)
            walks = torch.empty((m_c, K), dtype=torch.int64, device=device)
            walks[:, k] = start_ids
            alive = torch.ones(m_c, dtype=torch.bool, device=device)
            weights = torch.ones(m_c, dtype=torch.float64, device=device)

            cur = start_ids
            for pos in range(k - 1, -1, -1):
                deg = pred_deg[cur]
                alive &= deg > 0
                weights = torch.where(alive, weights * deg.to(torch.float64), 0.0)
                u = torch.rand(m_c, dtype=torch.float64, device=device, generator=gen)
                offset = torch.floor(u * deg.clamp_min(1).to(torch.float64)).to(torch.int64)
                offset = torch.minimum(offset, (deg - 1).clamp_min(0))
                nxt = index.ord_dst[torch.clamp(index.pred_lo[cur] + offset, max=E - 1)]
                cur = torch.where(alive, nxt, cur)
                walks[:, pos] = cur

            cur = start_ids
            for pos in range(k + 1, K):
                deg = succ_deg[cur]
                alive &= deg > 0
                weights = torch.where(alive, weights * deg.to(torch.float64), 0.0)
                u = torch.rand(m_c, dtype=torch.float64, device=device, generator=gen)
                offset = torch.floor(u * deg.clamp_min(1).to(torch.float64)).to(torch.int64)
                offset = torch.minimum(offset, (deg - 1).clamp_min(0))
                nxt = index.ord_src[torch.clamp(index.succ_lo[cur] + offset, max=E - 1)]
                cur = torch.where(alive, nxt, cur)
                walks[:, pos] = cur

            vals = torch.zeros(m_c, dtype=torch.float64, device=device)
            surv_idx = alive.nonzero(as_tuple=False).squeeze(1)
            if surv_idx.numel() > 0:
                w_surv = walks[surv_idx]
                g_surv = W([U[w_surv[:, j]] for j in range(K)])
                vals[surv_idx] = weights[surv_idx] * g_surv.to(torch.float64)
            M_hat[k, ids_k[s:e]] = vals.view(b, S).mean(dim=1).to(torch.float32)

    return M_hat


def calibrate_q1_sample_size(fn_run, init_N: int, target_s: float, device: torch.device, max_N: int = 200_000_000):
    # Warmup
    fn_run(min(init_N, 5_000))
    sync(device)

    n_probe = init_N
    for _ in range(3):
        t0 = time.perf_counter()
        fn_run(n_probe)
        sync(device)
        dt = time.perf_counter() - t0
        if dt >= 0.05 or n_probe >= max_N:
            break
        n_probe = min(max_N, n_probe * 5)

    dt = max(dt, 1e-5)
    n_est = int(max(100, min(max_N, round(n_probe * (target_s / dt)))))

    # One verification probe and refinement
    t0 = time.perf_counter()
    fn_run(n_est)
    sync(device)
    dt2 = max(time.perf_counter() - t0, 1e-5)
    if dt2 < 0.7 * target_s or dt2 > 1.4 * target_s:
        n_est = int(max(100, min(max_N, round(n_est * (target_s / dt2)))))
        dt2 = target_s
    return n_est, dt2


def calibrate_q2_sample_size(fn_run, target_s: float, device: torch.device, max_S: int = 5000):
    _ = fn_run(1)
    sync(device)
    t0 = time.perf_counter()
    _ = fn_run(1)
    sync(device)
    dt1 = max(time.perf_counter() - t0, 1e-5)
    if dt1 >= target_s:
        return 1, dt1

    if dt1 < 0.02:
        s_probe = 16
        t0 = time.perf_counter()
        _ = fn_run(s_probe)
        sync(device)
        dt_p = max(time.perf_counter() - t0, 1e-5)
        if dt_p >= target_s:
            s_est = max(1, min(max_S, int(round(s_probe * (target_s / dt_p)))))
            return s_est, dt_p * (s_est / s_probe)
        slope = max((dt_p - dt1) / (s_probe - 1), (dt_p / s_probe) * 0.25)
        s_est = max(1, min(max_S, int(round(1 + (target_s - dt1) / slope))))
    else:
        s_est = max(1, min(max_S, int(round(target_s / dt1))))

    t0 = time.perf_counter()
    _ = fn_run(s_est)
    sync(device)
    dt2 = max(time.perf_counter() - t0, 1e-5)
    if dt2 < 0.7 * target_s or dt2 > 1.4 * target_s:
        s_est = max(1, min(max_S, int(round(s_est * (target_s / dt2)))))
        dt2 = target_s
    return s_est, dt2


def summarize_q1_repeats(
    z_hats: list[float],
    grad_hats: list[torch.Tensor],
    z_exact: float,
    grad_exact: torch.Tensor,
    times_s: list[float],
    extra_fracs: list[float] | None = None,
):
    arr = np.asarray(z_hats, dtype=np.float64)
    rel_errs = (arr - z_exact) / z_exact if z_exact != 0 else np.zeros_like(arr)
    rel_bias = float(rel_errs.mean())
    rel_rmse = float(np.sqrt(np.mean(rel_errs ** 2)))
    rel_std = float(rel_errs.std(ddof=1)) if len(rel_errs) > 1 else 0.0

    cos_list = []
    n_zero_grad = 0
    g_ex_f64 = grad_exact.to(torch.float64)
    for g in grad_hats:
        gn = float(torch.linalg.norm(g.to(torch.float64)).item())
        if gn == 0.0:
            cos_list.append(0.0)
            n_zero_grad += 1
        else:
            c = float(F.cosine_similarity(g.to(torch.float64).unsqueeze(0), g_ex_f64.unsqueeze(0)).item())
            cos_list.append(c)

    cos_arr = np.asarray(cos_list, dtype=np.float64)
    t_arr = np.asarray(times_s, dtype=np.float64)
    out = {
        "repeats": len(z_hats),
        "mean_time_s": float(t_arr.mean()),
        "std_time_s": float(t_arr.std(ddof=1)) if len(t_arr) > 1 else 0.0,
        "mean_z_hat": float(arr.mean()),
        "rel_bias": rel_bias,
        "rel_rmse": rel_rmse,
        "rel_std": rel_std,
        "grad_cos_mean": float(cos_arr.mean()),
        "grad_cos_std": float(cos_arr.std(ddof=1)) if len(cos_arr) > 1 else 0.0,
        "grad_cos_median": float(np.median(cos_arr)),
        "n_zero_grad": n_zero_grad,
    }
    if extra_fracs is not None:
        ef = np.asarray(extra_fracs, dtype=np.float64)
        out["extra_frac_mean"] = float(ef.mean())
        out["extra_frac_min"] = float(ef.min())
        out["extra_frac_max"] = float(ef.max())
    return out


def compute_q2_errors_single(
    M_hat: torch.Tensor,
    M_exact_active: torch.Tensor,
    active_mask: torch.Tensor,
    laund_active_mask: torch.Tensor,
):
    m_h = M_hat[active_mask].detach().cpu().numpy().astype(np.float64)
    m_e = M_exact_active.cpu().numpy().astype(np.float64)
    # Guard any tiny zero exact marginals
    valid = m_e > 0.0
    rel_err = np.abs(m_h[valid] - m_e[valid]) / m_e[valid]
    all_p50 = float(np.median(rel_err)) if rel_err.size > 0 else 0.0
    all_p90 = float(np.quantile(rel_err, 0.90)) if rel_err.size > 0 else 0.0

    l_mask_flat = laund_active_mask[active_mask].cpu().numpy()[valid]
    l_err = rel_err[l_mask_flat]
    if l_err.size > 0:
        l_p50 = float(np.median(l_err))
        l_p90 = float(np.quantile(l_err, 0.90))
        l_gt05 = float(np.mean(l_err > 0.5))
    else:
        l_p50, l_p90, l_gt05 = 0.0, 0.0, 0.0

    return all_p50, all_p90, l_p50, l_p90, l_gt05


def summarize_q2_repeats(metrics_list: list[tuple], times_s: list[float]):
    arr = np.asarray(metrics_list, dtype=np.float64)  # (R, 5)
    t_arr = np.asarray(times_s, dtype=np.float64)
    names = ["all_p50", "all_p90", "laund_p50", "laund_p90", "laund_gt05"]
    out = {
        "repeats": len(metrics_list),
        "mean_time_s": float(t_arr.mean()),
        "std_time_s": float(t_arr.std(ddof=1)) if len(t_arr) > 1 else 0.0,
    }
    for i, name in enumerate(names):
        out[f"{name}_mean"] = float(arr[:, i].mean())
        out[f"{name}_std"] = float(arr[:, i].std(ddof=1)) if len(metrics_list) > 1 else 0.0
    return out


def choose_repeats(est_repeat_s: float, max_repeats: int, rem_stage_budget_s: float):
    if est_repeat_s <= 0.0:
        return max_repeats
    if max_repeats * est_repeat_s <= rem_stage_budget_s:
        return max_repeats
    return max(3, min(max_repeats, int(rem_stage_budget_s / est_repeat_s)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--K", type=int, default=3, choices=[3, 4])
    parser.add_argument("--part", type=int, default=1, choices=[1, 2])
    args = parser.parse_args()

    t_total0 = time.perf_counter()
    torch.set_num_threads(4)
    set_all_seeds(2026)

    if args.quick:
        K = 3
        D_list = [60, 1440]
        max_repeats = 3
        log_name = "g5_regime_quick.log"
        json_name = "results_quick.json"
        cap = 200_000
    else:
        K = args.K
        D_list = [60, 360, 1440] if args.part == 1 else [4320, 10080]
        max_repeats = 20
        log_name = f"g5_regime_K{K}_part{args.part}.log"
        json_name = f"results_K{K}_part{args.part}.json"
        cap = None

    logger = TeeLogger(log_name)
    sys.stdout = logger

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"g5_regime.py starting: quick={args.quick}, K={K}, D_list={D_list}, max_repeats={max_repeats}, device={device}")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        # Load data & keep only G_train (first 60% in time order)
        t0 = time.perf_counter()
        data = load_aml_npz(cap=cap)
        n_train = data["n_train"]
        src = data["src"][:n_train].copy()
        dst = data["dst"][:n_train].copy()
        t = data["t"][:n_train].copy()
        label_np = data["label"][:n_train].copy()
        X_edge = data["X_edge"][:n_train].copy()
        del data
        gc.collect()
        E_train = len(src)
        n_laund = int((label_np == 1).sum())
        print(f"Loaded G_train: E={E_train:,}, laundering={n_laund:,} ({100.0 * n_laund / E_train:.3f}%) in {time.perf_counter() - t0:.2f}s")

        src_t = torch.from_numpy(src.astype(np.int64)).to(device)
        dst_t = torch.from_numpy(dst.astype(np.int64)).to(device)
        t_t = torch.from_numpy(t.astype(np.int64)).to(device)
        label_t = torch.from_numpy((label_np == 1)).to(device)

        # Load encoder & predicate
        t0 = time.perf_counter()
        ckpt = torch.load("ckpt/best_exact_seed0.pt", map_location="cpu", weights_only=False)
        feat_dim = int(ckpt["feat_dim"])
        clf = WalkClassifier(feat_dim=feat_dim, mode="exact", K=3)
        clf.load_state_dict(ckpt["state_dict"])
        clf.to(device).eval()

        U_parts = []
        with torch.no_grad():
            for s in range(0, E_train, 250_000):
                e = min(s + 250_000, E_train)
                xb = torch.from_numpy(X_edge[s:e]).to(device)
                U_parts.append(clf.encode_slice(xb))
                del xb
        U = torch.cat(U_parts, dim=0).detach()
        del U_parts, X_edge, ckpt

        if K == 3:
            W = clf.W
            predicate_note = "trained WalkClassifier.W from ckpt/best_exact_seed0.pt"
        else:
            torch.manual_seed(0)
            W = FormS(K=4, d=8, chi_list=[1, 4, 4, 4, 4], q=2, m=2).to(device)
            predicate_note = "random FormS(K=4, d=8, chi_list=[1,4,4,4,4], q=2, m=2) with torch.manual_seed(0)"
        del clf
        W.eval()
        for p in W.parameters():
            p.requires_grad_(True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"Prepared U ({tuple(U.shape)}) and W ({predicate_note}) in {time.perf_counter() - t0:.2f}s")

        # Hard command cap is 1500s (25 min); target soft cap 1100s
        soft_cap_s = 1100.0
        results = {
            "quick": bool(args.quick),
            "K": K,
            "part": args.part if not args.quick else None,
            "D_list": D_list,
            "E_train": E_train,
            "n_laund": n_laund,
            "predicate_note": predicate_note,
            "regimes": {},
        }

        n_timed_ex = 1

        for d_idx, D in enumerate(D_list):
            t_d0 = time.perf_counter()
            print(f"\n============================================================")
            print(f"REGIME K={K}, D={D} minutes ({d_idx + 1}/{len(D_list)})")
            print(f"============================================================")

            # 1. Build TemporalWalkIndex
            t0 = time.perf_counter()
            index = TemporalWalkIndex(src, dst, t, float(D), device=device)
            sync(device)
            t_index = time.perf_counter() - t0
            print(f"[Stage] TemporalWalkIndex built in {t_index:.3f}s")

            # 2. Time count_walks
            _ = count_walks(index, K)
            sync(device)
            cw_times = []
            for _ in range(3):
                t0 = time.perf_counter()
                counts = count_walks(index, K)
                sync(device)
                cw_times.append(time.perf_counter() - t0)
            t_count_walks = float(np.median(cw_times))
            counts_np = counts.cpu().numpy()
            N_walks = float(counts_np[0].sum())
            print(f"[Stage] count_walks: {t_count_walks:.4f}s (times={[round(x, 4) for x in cw_times]}), N_walks={N_walks:,.0f}")

            # 3. Time EX without grad
            with torch.no_grad():
                _, _ = forward_backward(W, U, index)
                sync(device)
                ex_ng_times = []
                for _ in range(n_timed_ex):
                    t0 = time.perf_counter()
                    Z_ng, M_exact = forward_backward(W, U, index)
                    sync(device)
                    ex_ng_times.append(time.perf_counter() - t0)
            t_EX_nograd = float(np.median(ex_ng_times))
            Z_exact = float(Z_ng.item())
            del Z_ng
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"[Stage] EX (no grad): {t_EX_nograd:.4f}s (times={[round(x, 4) for x in ex_ng_times]}), Z={Z_exact:.6e}, Z/N={Z_exact / max(N_walks, 1.0):.6f}")

            # 4. Time EX with grad
            W.zero_grad(set_to_none=True)
            z_w, m_w = forward_backward(W, U, index)
            z_w.backward()
            sync(device)
            del z_w, m_w
            if device.type == "cuda":
                torch.cuda.empty_cache()

            ex_g_times = []
            grad_exact = None
            for r in range(n_timed_ex):
                W.zero_grad(set_to_none=True)
                t0 = time.perf_counter()
                z_g, m_g = forward_backward(W, U, index)
                z_g.backward()
                sync(device)
                ex_g_times.append(time.perf_counter() - t0)
                if r == n_timed_ex - 1:
                    grad_exact = torch.cat([p.grad.detach().clone().reshape(-1) for p in W.parameters()])
                del z_g, m_g
            t_EX_grad = float(np.median(ex_g_times))
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"[Stage] EX (with grad): {t_EX_grad:.4f}s (times={[round(x, 4) for x in ex_g_times]}), ||grad||={float(torch.linalg.norm(grad_exact).item()):.6e}")

            # 5. WalkSampler init & Walk Statistics
            t0 = time.perf_counter()
            sampler = WalkSampler(index, K=K)
            sync(device)
            t_sampler_init = time.perf_counter() - t0
            print(f"[Stage] WalkSampler init: {t_sampler_init:.4f}s")

            c_pos = counts_np[counts_np > 0]
            c_quantiles = {
                "p50": float(np.quantile(c_pos, 0.50)) if c_pos.size > 0 else 0.0,
                "p90": float(np.quantile(c_pos, 0.90)) if c_pos.size > 0 else 0.0,
                "p99": float(np.quantile(c_pos, 0.99)) if c_pos.size > 0 else 0.0,
                "p999": float(np.quantile(c_pos, 0.999)) if c_pos.size > 0 else 0.0,
                "max": float(c_pos.max()) if c_pos.size > 0 else 0.0,
            }
            c_quantiles_per_k = {}
            for k_i in range(K):
                ck_pos = counts_np[k_i][counts_np[k_i] > 0]
                c_quantiles_per_k[str(k_i)] = {
                    "n_active": int(ck_pos.size),
                    "p50": float(np.quantile(ck_pos, 0.50)) if ck_pos.size > 0 else 0.0,
                    "p90": float(np.quantile(ck_pos, 0.90)) if ck_pos.size > 0 else 0.0,
                    "p99": float(np.quantile(ck_pos, 0.99)) if ck_pos.size > 0 else 0.0,
                    "p999": float(np.quantile(ck_pos, 0.999)) if ck_pos.size > 0 else 0.0,
                    "max": float(ck_pos.max()) if ck_pos.size > 0 else 0.0,
                }

            any_walk_edge = counts_np.sum(axis=0) > 0
            share_edges_any = float(any_walk_edge.mean())
            laund_mask_np = label_np == 1
            share_laund_any = float(any_walk_edge[laund_mask_np].mean()) if laund_mask_np.any() else 0.0

            active_mask = counts > 0
            M_exact_active = M_exact[active_mask]
            n_zero_M_active = int((M_exact_active <= 0.0).sum().item())
            laund_active_mask = active_mask & label_t.unsqueeze(0).expand(K, E_train)
            del M_exact

            # Variance and max/mean of G across walks via large uniform ST sample
            c0 = counts[0]
            cdf0 = torch.empty(E_train + 1, dtype=torch.float64, device=device)
            cdf0[0] = 0.0
            torch.cumsum(c0, dim=0, out=cdf0[1:])
            stat_gen = torch.Generator(device=device)
            stat_gen.manual_seed(9000 + d_idx)
            N_stat = 200_000 if args.quick else 1_000_000
            g_stat_parts = []
            total_cdf = cdf0[-1]
            upper = torch.nextafter(total_cdf, torch.tensor(0.0, dtype=torch.float64, device=device))
            with torch.no_grad():
                for s in range(0, N_stat, 250_000):
                    b = min(250_000, N_stat - s)
                    u0 = torch.rand(b, dtype=torch.float64, device=device, generator=stat_gen)
                    val0 = torch.minimum(u0 * total_cdf, upper)
                    e0 = torch.clamp(torch.searchsorted(cdf0, val0, side="right") - 1, 0, E_train - 1)
                    walks = sampler.sample_walks(e0, k=0, S=1, generator=stat_gen).squeeze(1)
                    g_stat_parts.append(W([U[walks[:, j]] for j in range(K)]).to(torch.float64))
            g_stat = torch.cat(g_stat_parts, dim=0)
            mean_G_exact = Z_exact / N_walks if N_walks > 0 else 0.0
            var_G = float(g_stat.var(unbiased=True).item())
            max_G_stat = float(g_stat.max().item())
            max_over_mean_G = max_G_stat / mean_G_exact if mean_G_exact > 0 else 0.0
            del g_stat, g_stat_parts

            print(
                f"  Stats: c_k quantiles={c_quantiles}, share_edges={share_edges_any:.4f}, "
                f"share_laund={share_laund_any:.4f}, mean_G={mean_G_exact:.6f}, "
                f"var_G={var_G:.6e}, max_G/mean_G={max_over_mean_G:.3f}, n_zero_M_active={n_zero_M_active}"
            )

            # Precompute auxiliary structures for ST Q2 and KN Q1/Q2
            act_ids_per_k = [(counts[k_i] > 0).nonzero(as_tuple=False).squeeze(1) for k_i in range(K)]
            act_counts_per_k = [counts[k_i, act_ids_per_k[k_i]] for k_i in range(K)]
            pred_deg = index.pred_degrees()
            succ_deg = index.succ_degrees()
            cand_ids_per_k = []
            for k_i in range(K):
                m_loc = torch.ones(E_train, dtype=torch.bool, device=device)
                if k_i > 0:
                    m_loc &= pred_deg > 0
                if k_i < K - 1:
                    m_loc &= succ_deg > 0
                cand_ids_per_k.append(m_loc.nonzero(as_tuple=False).squeeze(1))

            d_int = int(math.floor(float(D)))
            gen = torch.Generator(device=device)

            d_deadline = t_d0 + max(120.0, (soft_cap_s - (t_d0 - t_total0)) / (len(D_list) - d_idx))
            # Slot weights across the 10 (estimator, budget) stages: 0.1x=0.25, 1x=1.0
            slot_weights = [0.25, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25, 1.0]
            slot_cursor = [0]

            def next_slot_repeats(est_dt: float):
                idx_s = slot_cursor[0]
                slot_cursor[0] += 1
                rem_w = sum(slot_weights[idx_s:])
                w_cur = slot_weights[idx_s]
                rem_t = max(10.0, d_deadline - time.perf_counter())
                slot_budget = rem_t * (w_cur / max(rem_w, 1e-6))
                if est_dt <= 0.0:
                    return max_repeats
                n_rep = int(slot_budget / est_dt)
                return max(2, min(max_repeats, n_rep))

            # ----------------------------------------------------------------
            # 6. Q1 Estimators: ST_Q1, KN_Q1, CT_Q1
            # ----------------------------------------------------------------
            q1_results = {}

            # --- ST Q1 ---
            t_st_01x_target = 0.1 * t_EX_grad
            t_st_1x_target = max(0.15 * t_EX_grad, t_EX_grad - t_count_walks)
            cal_gen = torch.Generator(device=device)
            cal_gen.manual_seed(1111 + d_idx)
            N_st_01x, dt_st_01x = calibrate_q1_sample_size(
                lambda n: eval_q1_st(sampler, cdf0, N_walks, W, U, n, cal_gen),
                init_N=5_000, target_s=t_st_01x_target, device=device, max_N=20_000_000
            )
            N_st_1x = int(max(100, min(100_000_000, round(N_st_01x * (t_st_1x_target / max(dt_st_01x, 1e-5))))))
            dt_st_1x = dt_st_01x * (N_st_1x / max(N_st_01x, 1))
            q1_results["ST"] = {}
            for b_label, N_b, est_dt in [("0.1x", N_st_01x, dt_st_01x), ("1x", N_st_1x, dt_st_1x)]:
                n_rep = next_slot_repeats(est_dt)
                z_hats, g_hats, times = [], [], []
                for r in range(n_rep):
                    gen.manual_seed(10_000 + d_idx * 1000 + (0 if b_label == "0.1x" else 100) + r)
                    t0 = time.perf_counter()
                    zh, gh = eval_q1_st(sampler, cdf0, N_walks, W, U, N_b, gen)
                    sync(device)
                    times.append(time.perf_counter() - t0)
                    z_hats.append(zh)
                    g_hats.append(gh)
                s_res = summarize_q1_repeats(z_hats, g_hats, Z_exact, grad_exact, times)
                s_res["N"] = N_b
                s_res["mean_time_with_cw_s"] = s_res["mean_time_s"] + t_count_walks
                s_res["ratio_EX_grad_no_cw"] = s_res["mean_time_s"] / t_EX_grad
                s_res["ratio_EX_grad_with_cw"] = s_res["mean_time_with_cw_s"] / t_EX_grad
                q1_results["ST"][b_label] = s_res
                print(
                    f"  [ST Q1 {b_label}] N={N_b:,}, rep={n_rep}, t={s_res['mean_time_s']:.4f}s "
                    f"(+cw={s_res['mean_time_with_cw_s']:.4f}s, {s_res['ratio_EX_grad_with_cw']:.2f}x), "
                    f"rel_RMSE={s_res['rel_rmse']:.5f}, rel_bias={s_res['rel_bias']:+.5f}, grad_cos={s_res['grad_cos_mean']:.5f}"
                )

            # --- KN Q1 ---
            N_kn_01x, dt_kn_01x = calibrate_q1_sample_size(
                lambda n: eval_q1_kn(index, succ_deg, W, U, n, cal_gen),
                init_N=10_000, target_s=0.1 * t_EX_grad, device=device, max_N=200_000_000
            )
            N_kn_1x = int(max(100, min(1_500_000_000, round(N_kn_01x * ((1.0 * t_EX_grad) / max(dt_kn_01x, 1e-5))))))
            dt_kn_1x = dt_kn_01x * (N_kn_1x / max(N_kn_01x, 1))
            q1_results["KN"] = {}
            for b_label, N_b, est_dt in [("0.1x", N_kn_01x, dt_kn_01x), ("1x", N_kn_1x, dt_kn_1x)]:
                n_rep = next_slot_repeats(est_dt)
                z_hats, g_hats, times, survs = [], [], [], []
                for r in range(n_rep):
                    gen.manual_seed(20_000 + d_idx * 1000 + (0 if b_label == "0.1x" else 100) + r)
                    t0 = time.perf_counter()
                    zh, gh, sf = eval_q1_kn(index, succ_deg, W, U, N_b, gen)
                    sync(device)
                    times.append(time.perf_counter() - t0)
                    z_hats.append(zh)
                    g_hats.append(gh)
                    survs.append(sf)
                s_res = summarize_q1_repeats(z_hats, g_hats, Z_exact, grad_exact, times, survs)
                s_res["N"] = N_b
                s_res["ratio_EX_grad"] = s_res["mean_time_s"] / t_EX_grad
                q1_results["KN"][b_label] = s_res
                print(
                    f"  [KN Q1 {b_label}] N={N_b:,}, rep={n_rep}, t={s_res['mean_time_s']:.4f}s "
                    f"({s_res['ratio_EX_grad']:.2f}x), surv={s_res['extra_frac_mean']:.5f}, "
                    f"rel_RMSE={s_res['rel_rmse']:.5f}, rel_bias={s_res['rel_bias']:+.5f}, grad_cos={s_res['grad_cos_mean']:.5f}"
                )

            # --- CT Q1 ---
            N_ct_01x, dt_ct_01x = calibrate_q1_sample_size(
                lambda n: eval_q1_ct(src_t, dst_t, t_t, d_int, W, U, n, cal_gen),
                init_N=1_000_000, target_s=0.1 * t_EX_grad, device=device, max_N=2_000_000_000
            )
            N_ct_1x = int(max(100, min(15_000_000_000, round(N_ct_01x * ((1.0 * t_EX_grad) / max(dt_ct_01x, 1e-5))))))
            dt_ct_1x = dt_ct_01x * (N_ct_1x / max(N_ct_01x, 1))
            q1_results["CT"] = {}
            for b_label, N_b, est_dt in [("0.1x", N_ct_01x, dt_ct_01x), ("1x", N_ct_1x, dt_ct_1x)]:
                n_rep = next_slot_repeats(est_dt)
                z_hats, g_hats, times, vfracs = [], [], [], []
                for r in range(n_rep):
                    gen.manual_seed(30_000 + d_idx * 1000 + (0 if b_label == "0.1x" else 100) + r)
                    t0 = time.perf_counter()
                    zh, gh, vf = eval_q1_ct(src_t, dst_t, t_t, d_int, W, U, N_b, gen)
                    sync(device)
                    times.append(time.perf_counter() - t0)
                    z_hats.append(zh)
                    g_hats.append(gh)
                    vfracs.append(vf)
                s_res = summarize_q1_repeats(z_hats, g_hats, Z_exact, grad_exact, times, vfracs)
                s_res["N"] = N_b
                s_res["ratio_EX_grad"] = s_res["mean_time_s"] / t_EX_grad
                q1_results["CT"][b_label] = s_res
                print(
                    f"  [CT Q1 {b_label}] N={N_b:,}, rep={n_rep}, t={s_res['mean_time_s']:.4f}s "
                    f"({s_res['ratio_EX_grad']:.2f}x), valid_frac={s_res['extra_frac_mean']:.3e}, "
                    f"rel_RMSE={s_res['rel_rmse']:.5f}, rel_bias={s_res['rel_bias']:+.5f}, grad_cos={s_res['grad_cos_mean']:.5f}"
                )

            # ----------------------------------------------------------------
            # 7. Q2 Estimators: ST_Q2, KN_Q2
            # ----------------------------------------------------------------
            q2_results = {}

            # --- ST Q2 ---
            S_st_01x, est_dt_st_01x = calibrate_q2_sample_size(
                lambda s_val: eval_q2_st(sampler, act_ids_per_k, act_counts_per_k, W, U, s_val, cal_gen),
                target_s=0.1 * t_EX_grad, device=device
            )
            t_st_q2_1x_target = max(0.1 * t_EX_grad, t_EX_grad - t_count_walks)
            if S_st_01x > 1 or est_dt_st_01x >= 0.05:
                S_st_1x = max(1, min(5000, int(round(S_st_01x * (t_st_q2_1x_target / max(est_dt_st_01x, 1e-5))))))
                est_dt_st_1x = est_dt_st_01x * (S_st_1x / S_st_01x)
            else:
                S_st_1x, est_dt_st_1x = calibrate_q2_sample_size(
                    lambda s_val: eval_q2_st(sampler, act_ids_per_k, act_counts_per_k, W, U, s_val, cal_gen),
                    target_s=t_st_q2_1x_target, device=device
                )
            q2_results["ST"] = {}
            st_q2_cache = {}
            for b_label, S_b, est_dt in [("0.1x", S_st_01x, est_dt_st_01x), ("1x", S_st_1x, est_dt_st_1x)]:
                if S_b in st_q2_cache:
                    slot_cursor[0] += 1
                    q2_results["ST"][b_label] = dict(st_q2_cache[S_b])
                    print(f"  [ST Q2 {b_label}] S={S_b} (reused from S={S_b} run)")
                    continue
                n_rep = next_slot_repeats(est_dt)
                mets, times = [], []
                for r in range(n_rep):
                    gen.manual_seed(40_000 + d_idx * 1000 + S_b * 100 + r)
                    t0 = time.perf_counter()
                    mh = eval_q2_st(sampler, act_ids_per_k, act_counts_per_k, W, U, S_b, gen)
                    sync(device)
                    times.append(time.perf_counter() - t0)
                    mets.append(compute_q2_errors_single(mh, M_exact_active, active_mask, laund_active_mask))
                    del mh
                s_res = summarize_q2_repeats(mets, times)
                s_res["S"] = S_b
                s_res["mean_time_with_cw_s"] = s_res["mean_time_s"] + t_count_walks
                s_res["ratio_EX_grad_no_cw"] = s_res["mean_time_s"] / t_EX_grad
                s_res["ratio_EX_grad_with_cw"] = s_res["mean_time_with_cw_s"] / t_EX_grad
                st_q2_cache[S_b] = s_res
                q2_results["ST"][b_label] = s_res
                print(
                    f"  [ST Q2 {b_label}] S={S_b}, rep={n_rep}, t={s_res['mean_time_s']:.4f}s "
                    f"(+cw={s_res['mean_time_with_cw_s']:.4f}s, {s_res['ratio_EX_grad_with_cw']:.2f}x), "
                    f"all(p50={s_res['all_p50_mean']:.4f}, p90={s_res['all_p90_mean']:.4f}), "
                    f"laund(p50={s_res['laund_p50_mean']:.4f}, p90={s_res['laund_p90_mean']:.4f}, >0.5={s_res['laund_gt05_mean']:.4f})"
                )

            # --- KN Q2 ---
            S_kn_01x, est_dt_kn_01x = calibrate_q2_sample_size(
                lambda s_val: eval_q2_kn(index, pred_deg, succ_deg, cand_ids_per_k, W, U, s_val, cal_gen),
                target_s=0.1 * t_EX_grad, device=device
            )
            if S_kn_01x > 1 or est_dt_kn_01x >= 0.05:
                S_kn_1x = max(1, min(5000, int(round(S_kn_01x * ((1.0 * t_EX_grad) / max(est_dt_kn_01x, 1e-5))))))
                est_dt_kn_1x = est_dt_kn_01x * (S_kn_1x / S_kn_01x)
            else:
                S_kn_1x, est_dt_kn_1x = calibrate_q2_sample_size(
                    lambda s_val: eval_q2_kn(index, pred_deg, succ_deg, cand_ids_per_k, W, U, s_val, cal_gen),
                    target_s=1.0 * t_EX_grad, device=device
                )
            q2_results["KN"] = {}
            kn_q2_cache = {}
            for b_label, S_b, est_dt in [("0.1x", S_kn_01x, est_dt_kn_01x), ("1x", S_kn_1x, est_dt_kn_1x)]:
                if S_b in kn_q2_cache:
                    slot_cursor[0] += 1
                    q2_results["KN"][b_label] = dict(kn_q2_cache[S_b])
                    print(f"  [KN Q2 {b_label}] S={S_b} (reused from S={S_b} run)")
                    continue
                n_rep = next_slot_repeats(est_dt)
                mets, times = [], []
                for r in range(n_rep):
                    gen.manual_seed(50_000 + d_idx * 1000 + S_b * 100 + r)
                    t0 = time.perf_counter()
                    mh = eval_q2_kn(index, pred_deg, succ_deg, cand_ids_per_k, W, U, S_b, gen)
                    sync(device)
                    times.append(time.perf_counter() - t0)
                    mets.append(compute_q2_errors_single(mh, M_exact_active, active_mask, laund_active_mask))
                    del mh
                s_res = summarize_q2_repeats(mets, times)
                s_res["S"] = S_b
                s_res["ratio_EX_grad"] = s_res["mean_time_s"] / t_EX_grad
                kn_q2_cache[S_b] = s_res
                q2_results["KN"][b_label] = s_res
                print(
                    f"  [KN Q2 {b_label}] S={S_b}, rep={n_rep}, t={s_res['mean_time_s']:.4f}s "
                    f"({s_res['ratio_EX_grad']:.2f}x), "
                    f"all(p50={s_res['all_p50_mean']:.4f}, p90={s_res['all_p90_mean']:.4f}), "
                    f"laund(p50={s_res['laund_p50_mean']:.4f}, p90={s_res['laund_p90_mean']:.4f}, >0.5={s_res['laund_gt05_mean']:.4f})"
                )

            d_elapsed = time.perf_counter() - t_d0
            print(f"[Regime Done] K={K}, D={D} elapsed={d_elapsed:.2f}s (total={time.perf_counter() - t_total0:.2f}s)")

            results["regimes"][str(D)] = {
                "D": D,
                "elapsed_s": d_elapsed,
                "timings": {
                    "index_s": t_index,
                    "count_walks_s": t_count_walks,
                    "sampler_init_s": t_sampler_init,
                    "EX_nograd_s": t_EX_nograd,
                    "EX_grad_s": t_EX_grad,
                },
                "stats": {
                    "N_walks": N_walks,
                    "Z_exact": Z_exact,
                    "Z_over_N_walks": mean_G_exact,
                    "grad_exact_norm": float(torch.linalg.norm(grad_exact).item()),
                    "c_quantiles": c_quantiles,
                    "c_quantiles_per_k": c_quantiles_per_k,
                    "share_edges_any_walk": share_edges_any,
                    "share_laund_any_walk": share_laund_any,
                    "n_active_pairs": int(active_mask.sum().item()),
                    "n_active_laund_pairs": int(laund_active_mask.sum().item()),
                    "n_zero_M_active": n_zero_M_active,
                    "var_G": var_G,
                    "max_G_sample": max_G_stat,
                    "max_over_mean_G": max_over_mean_G,
                    "N_stat": N_stat,
                },
                "Q1": q1_results,
                "Q2": q2_results,
            }

            # Free per-D objects
            del index, counts, counts_np, sampler, grad_exact, active_mask, M_exact_active
            del laund_active_mask, cdf0, act_ids_per_k, act_counts_per_k, pred_deg, succ_deg, cand_ids_per_k
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        max_mem = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
        total_elapsed = time.perf_counter() - t_total0
        results["total_elapsed_s"] = total_elapsed
        results["cuda_max_memory_allocated"] = max_mem

        with open(json_name, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        print(f"\nSaved {json_name}. Total elapsed: {total_elapsed:.2f}s")
        print(f"torch.cuda.max_memory_allocated() = {max_mem} ({max_mem / (1024**2):.2f} MB)")
    finally:
        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    main()
