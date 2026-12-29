import itertools
import json
import math
import sys
import time
import numpy as np
import torch
from scipy.stats import chi2 as scipy_chi2

from aml_baselines import TeeLogger
from aml_walks import TemporalWalkIndex, count_walks, forward_backward
from g4a2_common import WalkSampler, set_all_seeds
from ref_g1_models import FormS, normalize_rows


def make_random_temporal_graph(seed: int, E: int, V: int, t_max: int):
    rng = np.random.default_rng(seed)
    src = rng.integers(0, V, size=E, dtype=np.int64)
    dst = rng.integers(0, V, size=E, dtype=np.int64)
    t = np.sort(rng.integers(0, t_max + 1, size=E, dtype=np.int64))
    return src, dst, t


def enumerate_walks_bruteforce(src: np.ndarray, dst: np.ndarray, t: np.ndarray, D: float, K: int):
    E = len(src)
    d_int = int(math.floor(D))
    adj = [[] for _ in range(E)]
    for e in range(E):
        for ep in range(E):
            if dst[e] == src[ep] and t[e] < t[ep] <= t[e] + d_int:
                adj[e].append(ep)

    walks = []

    def dfs(path):
        if len(path) == K:
            walks.append(tuple(path))
            return
        last = path[-1]
        for nxt in adj[last]:
            path.append(nxt)
            dfs(path)
            path.pop()

    for e0 in range(E):
        dfs([e0])

    return walks


def kn_q1_sample(
    index: TemporalWalkIndex,
    K: int,
    N: int,
    W: FormS,
    U: torch.Tensor,
    gen: torch.Generator,
    chunk_size: int = 50_000,
):
    device = index.device
    E = index.E
    succ_deg = index.succ_degrees()
    all_vals = []

    for s in range(0, N, chunk_size):
        b = min(chunk_size, N - s)
        cur = torch.randint(0, E, (b,), device=device, generator=gen, dtype=torch.int64)
        walks = torch.empty((b, K), dtype=torch.int64, device=device)
        walks[:, 0] = cur
        alive = torch.ones(b, dtype=torch.bool, device=device)
        weights = torch.full((b,), float(E), dtype=torch.float64, device=device)

        for pos in range(1, K):
            deg = succ_deg[cur]
            step_alive = deg > 0
            alive &= step_alive
            weights = torch.where(alive, weights * deg.to(torch.float64), 0.0)
            u = torch.rand(b, dtype=torch.float64, device=device, generator=gen)
            offset = torch.floor(u * deg.clamp_min(1).to(torch.float64)).to(torch.int64)
            offset = torch.minimum(offset, (deg - 1).clamp_min(0))
            nxt = index.ord_src[torch.clamp(index.succ_lo[cur] + offset, max=index.E - 1)]
            cur = torch.where(alive, nxt, cur)
            walks[:, pos] = cur

        vals = torch.zeros(b, dtype=torch.float64, device=device)
        surv_idx = alive.nonzero(as_tuple=False).squeeze(1)
        if surv_idx.numel() > 0:
            w_surv = walks[surv_idx]
            with torch.no_grad():
                g_surv = W([U[w_surv[:, j]] for j in range(K)])
            vals[surv_idx] = weights[surv_idx] * g_surv.to(torch.float64)
        all_vals.append(vals)

    return torch.cat(all_vals, dim=0)


def ct_q1_sample(
    src_t: torch.Tensor,
    dst_t: torch.Tensor,
    t_t: torch.Tensor,
    D: float,
    K: int,
    N: int,
    W: FormS,
    U: torch.Tensor,
    gen: torch.Generator,
    chunk_size: int = 50_000,
):
    device = src_t.device
    E = src_t.shape[0]
    d_int = int(math.floor(D))
    scale = float(E) ** K
    all_vals = []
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

        vals = torch.zeros(b, dtype=torch.float64, device=device)
        v_idx = valid.nonzero(as_tuple=False).squeeze(1)
        n_valid_total += int(v_idx.numel())
        if v_idx.numel() > 0:
            w_val = walks[v_idx]
            with torch.no_grad():
                g_val = W([U[w_val[:, j]] for j in range(K)])
            vals[v_idx] = scale * g_val.to(torch.float64)
        all_vals.append(vals)

    return torch.cat(all_vals, dim=0), n_valid_total / float(N)


def kn_q2_sample_edge(
    index: TemporalWalkIndex,
    K: int,
    edge_id: int,
    k_pos: int,
    N: int,
    W: FormS,
    U: torch.Tensor,
    gen: torch.Generator,
    chunk_size: int = 50_000,
):
    device = index.device
    pred_deg = index.pred_degrees()
    succ_deg = index.succ_degrees()
    all_vals = []

    for s in range(0, N, chunk_size):
        b = min(chunk_size, N - s)
        walks = torch.empty((b, K), dtype=torch.int64, device=device)
        walks[:, k_pos] = edge_id
        alive = torch.ones(b, dtype=torch.bool, device=device)
        weights = torch.ones(b, dtype=torch.float64, device=device)

        cur = torch.full((b,), edge_id, dtype=torch.int64, device=device)
        for pos in range(k_pos - 1, -1, -1):
            deg = pred_deg[cur]
            alive &= deg > 0
            weights = torch.where(alive, weights * deg.to(torch.float64), 0.0)
            u = torch.rand(b, dtype=torch.float64, device=device, generator=gen)
            offset = torch.floor(u * deg.clamp_min(1).to(torch.float64)).to(torch.int64)
            offset = torch.minimum(offset, (deg - 1).clamp_min(0))
            nxt = index.ord_dst[torch.clamp(index.pred_lo[cur] + offset, max=index.E - 1)]
            cur = torch.where(alive, nxt, cur)
            walks[:, pos] = cur

        cur = torch.full((b,), edge_id, dtype=torch.int64, device=device)
        for pos in range(k_pos + 1, K):
            deg = succ_deg[cur]
            alive &= deg > 0
            weights = torch.where(alive, weights * deg.to(torch.float64), 0.0)
            u = torch.rand(b, dtype=torch.float64, device=device, generator=gen)
            offset = torch.floor(u * deg.clamp_min(1).to(torch.float64)).to(torch.int64)
            offset = torch.minimum(offset, (deg - 1).clamp_min(0))
            nxt = index.ord_src[torch.clamp(index.succ_lo[cur] + offset, max=index.E - 1)]
            cur = torch.where(alive, nxt, cur)
            walks[:, pos] = cur

        vals = torch.zeros(b, dtype=torch.float64, device=device)
        surv_idx = alive.nonzero(as_tuple=False).squeeze(1)
        if surv_idx.numel() > 0:
            w_surv = walks[surv_idx]
            with torch.no_grad():
                g_surv = W([U[w_surv[:, j]] for j in range(K)])
            vals[surv_idx] = weights[surv_idx] * g_surv.to(torch.float64)
        all_vals.append(vals)

    return torch.cat(all_vals, dim=0)


def main():
    t0_all = time.perf_counter()
    torch.set_num_threads(4)
    set_all_seeds(2026)

    logger = TeeLogger("g5_test.log")
    sys.stdout = logger

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"g5_test.py starting on device={device}")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        # 6 random temporal graphs: (seed, E, V, t_max, D_for_K3, D_for_K4)
        graph_configs = [
            (101, 32, 4, 100, 30.0, 22.0),
            (102, 40, 5, 100, 35.0, 26.0),
            (103, 48, 5, 120, 32.0, 38.0),
            (104, 58, 6, 120, 34.0, 40.0),
            (105, 68, 6, 140, 30.0, 46.0),
            (106, 78, 7, 150, 32.0, 52.0),
        ]

        N_draws = 200_000
        all_passed = True
        report_cases = []

        gen = torch.Generator(device=device)
        gen.manual_seed(12345)

        for gid, (gseed, E, V, t_max, D3, D4) in enumerate(graph_configs):
            src, dst, t = make_random_temporal_graph(gseed, E, V, t_max)
            src_t = torch.from_numpy(src).to(device)
            dst_t = torch.from_numpy(dst).to(device)
            t_t = torch.from_numpy(t).to(device)

            rng_u = np.random.default_rng(gseed + 999)
            U_raw = torch.from_numpy(rng_u.normal(size=(E, 8)).astype(np.float32)).to(device)
            U = normalize_rows(U_raw)

            for K, D in [(3, D3), (4, D4)]:
                print(f"\n=== Graph {gid} (seed={gseed}, E={E}, V={V}), K={K}, D={D} ===")
                walks_bf = enumerate_walks_bruteforce(src, dst, t, D, K)
                n_walks_bf = len(walks_bf)
                print(f"  Brute-force N_walks = {n_walks_bf}")
                assert n_walks_bf >= 10, f"Too few walks ({n_walks_bf}) for test case!"

                torch.manual_seed(700 + gid * 10 + K)
                W = FormS(K=K, d=8, chi_list=[1] + [4] * K, q=2, m=2).to(device)
                W.eval()

                # Brute-force Z, M_k(e), grad_Z
                walks_bf_t = torch.tensor(walks_bf, dtype=torch.int64, device=device)
                W.zero_grad(set_to_none=True)
                g_bf = W([U[walks_bf_t[:, j]] for j in range(K)])
                g_bf_idx = W.forward_indexed([U] * K, [walks_bf_t[:, j] for j in range(K)])
                max_fwd_diff = float((g_bf - g_bf_idx).abs().max().item())
                Z_bf_t = g_bf.sum()
                Z_bf_t.backward()
                grad_bf = torch.cat([p.grad.detach().clone().reshape(-1) for p in W.parameters()])
                Z_bf = float(Z_bf_t.item())

                with torch.no_grad():
                    c_bf = np.zeros((K, E), dtype=np.float64)
                    M_bf = np.zeros((K, E), dtype=np.float64)
                    g_bf_np = g_bf.detach().cpu().numpy().astype(np.float64)
                    for idx_w, w in enumerate(walks_bf):
                        for k_pos in range(K):
                            c_bf[k_pos, w[k_pos]] += 1.0
                            M_bf[k_pos, w[k_pos]] += g_bf_np[idx_w]

                # Exact forward_backward and count_walks verification
                index = TemporalWalkIndex(src, dst, t, D, device=device)
                counts_ex = count_walks(index, K).cpu().numpy()
                c_err = float(np.abs(counts_ex - c_bf).max())

                with torch.no_grad():
                    Z_fb_ng, M_fb_ng = forward_backward(W, U, index)
                W.zero_grad(set_to_none=True)
                Z_fb_g, M_fb_g = forward_backward(W, U, index)
                Z_fb_g.backward()
                grad_fb = torch.cat([p.grad.detach().clone().reshape(-1) for p in W.parameters()])

                z_fb_err = abs(float(Z_fb_ng.item()) - Z_bf) / max(Z_bf, 1e-12)
                m_fb_err = float(np.abs(M_fb_ng.cpu().numpy() - M_bf).max()) / max(Z_bf, 1e-12)
                grad_cos_fb = float(
                    torch.nn.functional.cosine_similarity(grad_fb.unsqueeze(0), grad_bf.unsqueeze(0)).item()
                )
                exact_ok = (max_fwd_diff < 1e-5) and (c_err == 0.0) and (z_fb_err < 1e-4) and (m_fb_err < 1e-4) and (grad_cos_fb > 0.9999)
                print(
                    f"  [Exact Check] fwd_diff={max_fwd_diff:.2e}, count_err={c_err:.1f}, "
                    f"Z_bf={Z_bf:.6f}, Z_fb={float(Z_fb_ng.item()):.6f} (rel_err={z_fb_err:.2e}), "
                    f"M_rel_err={m_fb_err:.2e}, grad_cos={grad_cos_fb:.6f} -> {'PASS' if exact_ok else 'FAIL'}"
                )
                if not exact_ok:
                    all_passed = False

                # (a) ST uniformity check
                sampler = WalkSampler(index, K=K)
                c0 = sampler.counts[0]
                cdf0 = torch.empty(E + 1, dtype=torch.float64, device=device)
                cdf0[0] = 0.0
                torch.cumsum(c0, dim=0, out=cdf0[1:])
                u0 = torch.rand(N_draws, dtype=torch.float64, device=device, generator=gen)
                val0 = torch.minimum(u0 * cdf0[-1], torch.nextafter(cdf0[-1], torch.tensor(0.0, dtype=torch.float64, device=device)))
                e0_ids = torch.searchsorted(cdf0, val0, side="right") - 1
                e0_ids = torch.clamp(e0_ids, 0, E - 1)
                st_walks = sampler.sample_walks(e0_ids, k=0, S=1, generator=gen).squeeze(1).cpu().numpy()

                walk_to_idx = {w: i for i, w in enumerate(walks_bf)}
                obs_counts = np.zeros(n_walks_bf, dtype=np.int64)
                n_invalid_st = 0
                for row in st_walks:
                    tup = (int(row[0]), int(row[1]), int(row[2])) if K == 3 else (int(row[0]), int(row[1]), int(row[2]), int(row[3]))
                    wi = walk_to_idx.get(tup, -1)
                    if wi < 0:
                        n_invalid_st += 1
                    else:
                        obs_counts[wi] += 1

                exp_count = N_draws / float(n_walks_bf)
                chi2_stat = float(np.sum(((obs_counts - exp_count) ** 2) / exp_count))
                df = n_walks_bf - 1
                p_val = float(scipy_chi2.sf(chi2_stat, df)) if df > 0 else 1.0
                st_ok = (n_invalid_st == 0) and (p_val > 1e-4)
                print(
                    f"  [(a) ST Uniformity] N_draws={N_draws}, N_walks={n_walks_bf}, "
                    f"exp={exp_count:.2f}, min_obs={int(obs_counts.min())}, max_obs={int(obs_counts.max())}, "
                    f"invalid={n_invalid_st}, chi2={chi2_stat:.2f}, df={df}, p={p_val:.6f} -> {'PASS' if st_ok else 'FAIL'}"
                )
                if not st_ok:
                    all_passed = False

                # (b) KN & CT unbiasedness for Z over 200,000 draws
                kn_vals = kn_q1_sample(index, K, N_draws, W, U, gen)
                kn_mean = float(kn_vals.mean().item())
                kn_se = float(kn_vals.std(unbiased=True).item() / math.sqrt(N_draws))
                kn_z = abs(kn_mean - Z_bf) / kn_se if kn_se > 0 else (0.0 if abs(kn_mean - Z_bf) < 1e-5 else math.inf)
                kn_ok = kn_z <= 4.0
                print(
                    f"  [(b) KN Q1] Z_bf={Z_bf:.6f}, mean={kn_mean:.6f}, SE={kn_se:.6f}, "
                    f"|diff|/SE={kn_z:.4f} -> {'PASS' if kn_ok else 'FAIL'}"
                )
                if not kn_ok:
                    all_passed = False

                ct_vals, ct_vfrac = ct_q1_sample(src_t, dst_t, t_t, D, K, N_draws, W, U, gen)
                ct_mean = float(ct_vals.mean().item())
                ct_se = float(ct_vals.std(unbiased=True).item() / math.sqrt(N_draws))
                ct_z = abs(ct_mean - Z_bf) / ct_se if ct_se > 0 else (0.0 if abs(ct_mean - Z_bf) < 1e-5 else math.inf)
                ct_ok = (ct_vfrac > 0.0) and (ct_z <= 4.0)
                print(
                    f"  [(b) CT Q1] Z_bf={Z_bf:.6f}, mean={ct_mean:.6f}, SE={ct_se:.6f}, "
                    f"valid_frac={ct_vfrac:.6f} (n_valid={int(round(ct_vfrac * N_draws))}), "
                    f"|diff|/SE={ct_z:.4f} -> {'PASS' if ct_ok else 'FAIL'}"
                )
                if not ct_ok:
                    all_passed = False

                # (c) KN Q2 unbiasedness for M_k(e)
                q2_checks = []
                q2_all_ok = True
                for k_pos in range(K):
                    active_edges = np.where(c_bf[k_pos] > 0)[0]
                    # Pick up to 3 active edges per k (prefer edges with c_k > 1 when available, plus 1st active)
                    multi = [int(e) for e in active_edges if c_bf[k_pos, e] > 1]
                    chosen = []
                    if multi:
                        chosen.extend(multi[:2])
                    for e in active_edges:
                        if int(e) not in chosen:
                            chosen.append(int(e))
                        if len(chosen) >= 3:
                            break
                    for e_id in chosen:
                        q2_vals = kn_q2_sample_edge(index, K, e_id, k_pos, N_draws, W, U, gen)
                        q2_mean = float(q2_vals.mean().item())
                        q2_se = float(q2_vals.std(unbiased=True).item() / math.sqrt(N_draws))
                        m_true = float(M_bf[k_pos, e_id])
                        q2_z = abs(q2_mean - m_true) / q2_se if q2_se > 0 else (0.0 if abs(q2_mean - m_true) < 1e-4 else math.inf)
                        e_ok = q2_z <= 4.0
                        if not e_ok:
                            q2_all_ok = False
                        print(
                            f"    [(c) KN Q2] k={k_pos}, e={e_id:2d}, c_k={int(c_bf[k_pos, e_id]):3d}, "
                            f"M_bf={m_true:.6f}, mean={q2_mean:.6f}, SE={q2_se:.6f}, |diff|/SE={q2_z:.4f} -> {'PASS' if e_ok else 'FAIL'}"
                        )
                        q2_checks.append({
                            "k": k_pos, "e": e_id, "c_k": int(c_bf[k_pos, e_id]),
                            "M_bf": m_true, "mean": q2_mean, "se": q2_se, "z": q2_z, "pass": e_ok,
                        })
                if not q2_all_ok:
                    all_passed = False

                report_cases.append({
                    "graph_id": gid, "seed": gseed, "E": E, "V": V, "K": K, "D": D,
                    "N_walks": n_walks_bf, "Z_bf": Z_bf,
                    "exact_ok": exact_ok,
                    "st": {"chi2": chi2_stat, "df": df, "p_value": p_val, "invalid": n_invalid_st, "pass": st_ok},
                    "kn_q1": {"mean": kn_mean, "se": kn_se, "z": kn_z, "pass": kn_ok},
                    "ct_q1": {"mean": ct_mean, "se": ct_se, "z": ct_z, "valid_frac": ct_vfrac, "pass": ct_ok},
                    "kn_q2": {"all_pass": q2_all_ok, "checks": q2_checks},
                })

        max_mem = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
        elapsed = time.perf_counter() - t0_all
        print(f"\n=== SUMMARY ===")
        print(f"All tests passed: {all_passed}")
        print(f"Elapsed: {elapsed:.2f}s")
        print(f"torch.cuda.max_memory_allocated() = {max_mem} ({max_mem / (1024**2):.2f} MB)")

        out = {
            "all_passed": all_passed,
            "elapsed_s": elapsed,
            "cuda_max_memory_allocated": max_mem,
            "cases": report_cases,
        }
        with open("results_g5_test.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

        if not all_passed:
            sys.exit(1)
    finally:
        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    main()
