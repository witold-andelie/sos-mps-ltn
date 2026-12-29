from bisect import bisect_right
import json
import math
import time
import numpy as np
from scipy.stats import chisquare
import torch

from aml_walks import TemporalWalkIndex, count_walks
from p2_walks import enumerate_temporal_walks
from ref_g1_models import FormS, normalize_rows
from g4a2_common import load_aml_npz
from axw_core import (
    D_DEFAULT,
    EPS,
    K_DEFAULT,
    EdgePrefix,
    StratifiedWalkSampler,
    UniformWalkSampler,
    edge_scores,
    enumerate_S,
    exact_axioms,
)


def rel_err(val: float, ref: float) -> float:
    # Coordinator change (2026-11-16): values below 1e-6 in magnitude are judged by absolute error. In the
    # two degenerate cases with G = 1 on every walk, A2 = 1 - sqrt(1 + 1e-9) = -5e-10 and a 4.4e-16 rounding
    # difference gave a meaningless relative error of 8.9e-7 (see REPORT.md, section 3).
    denom = abs(ref) if abs(ref) > 1e-6 else 1.0
    return abs(val - ref) / denom


def grad_rel_err(g: torch.Tensor, g_ref: torch.Tensor) -> float:
    diff = (g - g_ref).abs().max().item()
    scale = g_ref.abs().max().item()
    denom = scale if scale > 1e-12 else 1.0
    return diff / denom


def make_random_temporal_graph(
    rng: np.random.Generator,
    E: int,
    D: float,
    pos_frac: float,
    K: int = 3,
    min_walks: int = 10,
    max_walks: int | None = None,
):
    """Generate a random temporal graph with >= min_walks, |S| > 0, and |M| > 0."""
    V = max(4, int(round(math.sqrt(E))))
    t_max = 12 if math.isinf(D) else max(8, int(D * 3))

    for _ in range(500):
        src = rng.integers(0, V, size=E, dtype=np.int64)
        dst = rng.integers(0, V, size=E, dtype=np.int64)
        t = rng.integers(0, t_max, size=E, dtype=np.int64)
        order = np.argsort(t, kind="mergesort")
        src, dst, t = src[order], dst[order], t[order]

        walks_np = enumerate_temporal_walks(src, dst, t, D, K)
        N_w = int(walks_np.shape[0])
        if N_w < min_walks:
            continue
        if max_walks is not None and N_w > max_walks:
            continue

        n_pos = max(1, int(round(pos_frac * E)))
        label = np.zeros(E, dtype=np.int64)
        label[rng.choice(E, size=n_pos, replace=False)] = 1

        in_S = np.any(label[walks_np] > 0, axis=1)
        n_S = int(in_S.sum())
        if n_S > 0 and n_S < N_w:
            return src, dst, t, label, walks_np

    raise RuntimeError(f"Failed to sample valid random temporal graph for E={E}, D={D}")


def run_exact_case(case_id: int, cfg: dict, rng: np.random.Generator) -> dict:
    E = cfg["E"]
    D = cfg["D"]
    pos_frac = cfg["pos_frac"]
    chi = cfg["chi"]
    q = cfg["q"]
    d = cfg["d"]
    m = cfg["m"]
    K = K_DEFAULT

    src, dst, t, label, walks_np = make_random_temporal_graph(rng, E, D, pos_frac, K=K, min_walks=6)
    N_w = int(walks_np.shape[0])

    torch.manual_seed(1000 + case_id)
    U_raw = torch.randn((E, d), dtype=torch.float64)
    U_init = normalize_rows(U_raw)

    model_bf = FormS(K=K, d=d, chi_list=[1] + [chi] * K, q=q, m=m).double()
    model_axw = FormS(K=K, d=d, chi_list=[1] + [chi] * K, q=q, m=m).double()
    model_axw.load_state_dict(model_bf.state_dict())

    U_bf = U_init.clone().detach().requires_grad_(True)
    U_axw = U_init.clone().detach().requires_grad_(True)

    # Brute force
    walks_t = torch.from_numpy(walks_np).to(dtype=torch.int64)
    in_S_np = np.any(label[walks_np] > 0, axis=1)
    bf_n_S = int(in_S_np.sum())
    in_S_t = torch.from_numpy(in_S_np)

    g_all = model_bf([U_bf[walks_t[:, k]] for k in range(K)])
    g_S_bf = g_all[in_S_t]
    g_M_bf = g_all[~in_S_t]
    r1_bf = ((1.0 - g_S_bf) ** 2).mean()
    r2_bf = (g_M_bf ** 2).mean()
    A1_bf = 1.0 - torch.sqrt(r1_bf + EPS)
    A2_bf = 1.0 - torch.sqrt(r2_bf + EPS)
    Sat_bf = 0.5 * (A1_bf + A2_bf)
    Sat_bf.backward()

    # axw_core
    index = TemporalWalkIndex(src, dst, t, D, device="cpu")
    S_walks = enumerate_S(index, label, K=K)
    counts = count_walks(index, K=K)
    N_w_axw = int(round(counts[0].sum().item()))
    res = exact_axioms(model_axw, U_axw, index, S_walks, N_w=N_w_axw, chunk_size=128, eps=EPS)
    res["Sat"].backward()

    # Check scalar quantities
    errs = {
        "r1": rel_err(res["r1"].item(), r1_bf.item()),
        "r2": rel_err(res["r2"].item(), r2_bf.item()),
        "A1": rel_err(res["A1"].item(), A1_bf.item()),
        "A2": rel_err(res["A2"].item(), A2_bf.item()),
        "Sat": rel_err(res["Sat"].item(), Sat_bf.item()),
    }
    max_val_err = max(errs.values())

    # Check gradients w.r.t. U and every parameter
    grad_errs = [grad_rel_err(U_axw.grad, U_bf.grad)]
    for p_axw, p_bf in zip(model_axw.parameters(), model_bf.parameters()):
        grad_errs.append(grad_rel_err(p_axw.grad, p_bf.grad))
    max_grad_err = max(grad_errs)

    # Also verify edge_scores against brute force M_k(e) / c_k(e)
    with torch.no_grad():
        prefix = EdgePrefix(E=E, X=None, U=U_init, index=index, counts=counts, N_w=N_w_axw, K=K)
        scores_axw = edge_scores(model_axw, prefix).numpy()
        g_det = g_all.detach().numpy()
        M_bf = np.zeros((K, E), dtype=np.float64)
        c_bf = np.zeros((K, E), dtype=np.float64)
        for k in range(K):
            np.add.at(M_bf[k], walks_np[:, k], g_det)
            np.add.at(c_bf[k], walks_np[:, k], 1.0)
        scores_bf = np.zeros(E, dtype=np.float64)
        for e in range(E):
            pos = c_bf[:, e] > 0
            if pos.any():
                scores_bf[e] = (M_bf[pos, e] / c_bf[pos, e]).mean()
        score_err = max(rel_err(float(scores_axw[e]), float(scores_bf[e])) for e in range(E))

    ok = (
        (N_w_axw == N_w)
        and (int(S_walks.shape[0]) == bf_n_S)
        and (max_val_err < 1e-10)
        and (max_grad_err < 1e-8)
        and (score_err < 1e-10)
    )
    status = "PASS" if ok else "FAIL"
    print(
        f"[{status}] exact_case_{case_id:02d} E={E} D={D} chi={chi} q={q} d={d} m={m} "
        f"Nw={N_w} |S|={bf_n_S} val_rel={max_val_err:.2e} grad_rel={max_grad_err:.2e} score_rel={score_err:.2e}"
    )
    return {
        "name": f"exact_case_{case_id:02d}",
        "pass": ok,
        "E": E,
        "D": "inf" if math.isinf(D) else D,
        "pos_frac": pos_frac,
        "chi": chi,
        "q": q,
        "d": d,
        "m": m,
        "N_w": N_w,
        "S_bf": bf_n_S,
        "S_axw": int(S_walks.shape[0]),
        "val_rel_err": max_val_err,
        "grad_rel_err": max_grad_err,
        "score_rel_err": score_err,
    }


def run_sampler_case(case_id: int, cfg: dict, rng: np.random.Generator) -> dict:
    E = cfg["E"]
    D = cfg["D"]
    pos_frac = cfg["pos_frac"]
    K = K_DEFAULT
    n_draws = 200_000

    src, dst, t, label, walks_np = make_random_temporal_graph(
        rng, E, D, pos_frac, K=K, min_walks=20, max_walks=250
    )
    N_w = int(walks_np.shape[0])
    walk_to_idx = {tuple(w.tolist()): i for i, w in enumerate(walks_np)}
    in_S_np = np.any(label[walks_np] > 0, axis=1)
    S_set = {tuple(walks_np[i].tolist()) for i in range(N_w) if in_S_np[i]}
    M_set = {tuple(walks_np[i].tolist()) for i in range(N_w) if not in_S_np[i]}

    index = TemporalWalkIndex(src, dst, t, D, device="cpu")
    S_walks = enumerate_S(index, label, K=K)

    uni = UniformWalkSampler(index, K=K)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(5000 + case_id)

    drawn = uni.sample(n_draws, gen).numpy()
    drawn_idx = np.array([walk_to_idx[tuple(w.tolist())] for w in drawn], dtype=np.int64)
    counts_emp = np.bincount(drawn_idx, minlength=N_w)
    chi2_stat, p_val = chisquare(counts_emp)

    strat = StratifiedWalkSampler(uni, S_walks, label)
    B_strat = 4000
    w_S, w_M = strat.sample(B_strat, gen)
    w_S_np = w_S.numpy()
    w_M_np = w_M.numpy()

    s_half_all_in_S = (w_S_np.shape[0] == B_strat // 2) and all(
        tuple(w.tolist()) in S_set for w in w_S_np
    )
    m_half_all_in_M = (w_M_np.shape[0] == B_strat - B_strat // 2) and all(
        tuple(w.tolist()) in M_set for w in w_M_np
    )

    ok = (p_val > 0.001) and s_half_all_in_S and m_half_all_in_M
    status = "PASS" if ok else "FAIL"
    print(
        f"[{status}] sampler_case_{case_id:02d} E={E} D={D} Nw={N_w} |S|={len(S_set)} "
        f"chi2={chi2_stat:.2f} p={p_val:.4f} S_half_ok={s_half_all_in_S} M_half_ok={m_half_all_in_M}"
    )
    return {
        "name": f"sampler_case_{case_id:02d}",
        "pass": ok,
        "E": E,
        "D": "inf" if math.isinf(D) else D,
        "N_w": N_w,
        "n_S": len(S_set),
        "n_draws": n_draws,
        "chi2": float(chi2_stat),
        "p_value": float(p_val),
        "s_half_all_in_S": s_half_all_in_S,
        "m_half_all_in_M": m_half_all_in_M,
    }


def brute_force_prefix_counts(src: np.ndarray, dst: np.ndarray, t: np.ndarray, label: np.ndarray, D: float):
    """
    Independent brute-force enumeration of all temporal 3-walks on (src, dst, t) with window D
    using plain adjacency lists (does not touch TemporalWalkIndex).
    Returns (N_w, |S|).
    """
    E = len(src)
    d_int = int(math.floor(D))
    adj_t = {}
    adj_lbl_pref = {}

    order = np.lexsort((t, src))
    src_s = src[order]
    t_s = t[order]
    lbl_s = (label[order] > 0).astype(np.int64)

    # Group contiguous slices by src_s
    if E > 0:
        changes = np.flatnonzero(src_s[1:] != src_s[:-1]) + 1
        starts = np.concatenate(([0], changes))
        ends = np.concatenate((changes, [E]))
        for s_i, e_i in zip(starts.tolist(), ends.tolist()):
            u = int(src_s[s_i])
            t_list = t_s[s_i:e_i].tolist()
            e_list = order[s_i:e_i].tolist()
            pref = [0]
            acc = 0
            for v in lbl_s[s_i:e_i].tolist():
                acc += v
                pref.append(acc)
            adj_t[u] = (t_list, e_list)
            adj_lbl_pref[u] = pref

    dst_l = dst.tolist()
    t_l = t.tolist()
    lbl_l = (label > 0).tolist()

    total_walks = 0
    total_S = 0

    for e1 in range(E):
        u1 = dst_l[e1]
        if u1 not in adj_t:
            continue
        t1 = t_l[e1]
        lbl1 = lbl_l[e1]
        t_list2, e_list2 = adj_t[u1]
        lo2 = bisect_right(t_list2, t1)
        hi2 = bisect_right(t_list2, t1 + d_int)
        for j2 in range(lo2, hi2):
            e2 = e_list2[j2]
            u2 = dst_l[e2]
            if u2 not in adj_t:
                continue
            t2 = t_list2[j2]
            t_list3, _ = adj_t[u2]
            lo3 = bisect_right(t_list3, t2)
            hi3 = bisect_right(t_list3, t2 + d_int)
            cnt3 = hi3 - lo3
            if cnt3 <= 0:
                continue
            total_walks += cnt3
            if lbl1 or lbl_l[e2]:
                total_S += cnt3
            else:
                pref3 = adj_lbl_pref[u2]
                total_S += pref3[hi3] - pref3[lo3]

    return total_walks, total_S


def main():
    torch.set_num_threads(4)
    t0 = time.perf_counter()

    rng = np.random.default_rng(20261116)

    # 12+ small random temporal graph test cases covering all parameter sets
    exact_configs = [
        {"E": 20, "D": 2.0, "pos_frac": 0.15, "chi": 1, "q": 1, "d": 2, "m": 1},
        {"E": 20, "D": 5.0, "pos_frac": 0.25, "chi": 2, "q": 2, "d": 3, "m": 1},
        {"E": 20, "D": math.inf, "pos_frac": 0.30, "chi": 3, "q": 1, "d": 2, "m": 2},
        {"E": 40, "D": 2.0, "pos_frac": 0.10, "chi": 2, "q": 1, "d": 3, "m": 2},
        {"E": 40, "D": 5.0, "pos_frac": 0.20, "chi": 3, "q": 2, "d": 2, "m": 1},
        {"E": 40, "D": math.inf, "pos_frac": 0.15, "chi": 1, "q": 2, "d": 3, "m": 1},
        {"E": 80, "D": 2.0, "pos_frac": 0.25, "chi": 3, "q": 1, "d": 3, "m": 2},
        {"E": 80, "D": 5.0, "pos_frac": 0.12, "chi": 1, "q": 1, "d": 2, "m": 1},
        {"E": 80, "D": math.inf, "pos_frac": 0.28, "chi": 2, "q": 2, "d": 2, "m": 2},
        {"E": 20, "D": 5.0, "pos_frac": 0.18, "chi": 3, "q": 2, "d": 3, "m": 2},
        {"E": 40, "D": 2.0, "pos_frac": 0.22, "chi": 1, "q": 2, "d": 2, "m": 1},
        {"E": 80, "D": 5.0, "pos_frac": 0.30, "chi": 2, "q": 1, "d": 3, "m": 1},
        {"E": 40, "D": math.inf, "pos_frac": 0.10, "chi": 3, "q": 2, "d": 3, "m": 2},
        {"E": 80, "D": 2.0, "pos_frac": 0.15, "chi": 2, "q": 2, "d": 3, "m": 2},
    ]

    exact_results = [run_exact_case(i + 1, cfg, rng) for i, cfg in enumerate(exact_configs)]

    sampler_configs = [
        {"E": 25, "D": 2.0, "pos_frac": 0.20},
        {"E": 35, "D": 5.0, "pos_frac": 0.15},
        {"E": 40, "D": math.inf, "pos_frac": 0.25},
    ]
    sampler_results = [run_sampler_case(i + 1, cfg, rng) for i, cfg in enumerate(sampler_configs)]

    # Real data checks
    data = load_aml_npz()
    src, dst, t, label = data["src"], data["dst"], data["t"], data["label"]
    n_train = data["n_train"]

    # 300,000-edge prefix
    cap = 300_000
    bf_Nw_300k, bf_S_300k = brute_force_prefix_counts(
        src[:cap], dst[:cap], t[:cap], label[:cap], D_DEFAULT
    )
    idx_300k = TemporalWalkIndex(src[:cap], dst[:cap], t[:cap], D_DEFAULT, device="cpu")
    counts_300k = count_walks(idx_300k, K_DEFAULT)
    axw_Nw_300k = int(round(counts_300k[0].sum().item()))
    S_300k = enumerate_S(idx_300k, label[:cap], K=K_DEFAULT)
    axw_S_300k = int(S_300k.shape[0])
    ok_300k = (axw_Nw_300k == bf_Nw_300k) and (axw_S_300k == bf_S_300k)
    print(
        f"[{'PASS' if ok_300k else 'FAIL'}] real_prefix_300k Nw_axw={axw_Nw_300k} Nw_bf={bf_Nw_300k} "
        f"|S|_axw={axw_S_300k} |S|_bf={bf_S_300k}"
    )
    del idx_300k, counts_300k, S_300k

    # Full G_train (n_train edges)
    idx_train = TemporalWalkIndex(src[:n_train], dst[:n_train], t[:n_train], D_DEFAULT, device="cpu")
    counts_train = count_walks(idx_train, K_DEFAULT)
    axw_Nw_train = int(round(counts_train[0].sum().item()))
    S_train = enumerate_S(idx_train, label[:n_train], K=K_DEFAULT)
    axw_S_train = int(S_train.shape[0])
    ok_train = (axw_Nw_train == 27_440_166) and (axw_S_train == 40_376)
    print(
        f"[{'PASS' if ok_train else 'FAIL'}] real_G_train n_train={n_train} "
        f"Nw={axw_Nw_train} (expected 27440166) |S|={axw_S_train} (expected 40376)"
    )

    real_results = [
        {
            "name": "real_prefix_300k",
            "pass": ok_300k,
            "E": cap,
            "N_w_axw": axw_Nw_300k,
            "N_w_bf": bf_Nw_300k,
            "S_axw": axw_S_300k,
            "S_bf": bf_S_300k,
        },
        {
            "name": "real_G_train",
            "pass": ok_train,
            "n_train": n_train,
            "N_w": axw_Nw_train,
            "S": axw_S_train,
            "expected_N_w": 27_440_166,
            "expected_S": 40_376,
        },
    ]

    all_cases = exact_results + sampler_results + real_results
    n_pass = sum(1 for c in all_cases if c["pass"])
    n_fail = len(all_cases) - n_pass
    elapsed = time.perf_counter() - t0
    print(f"SUMMARY: PASS={n_pass} FAIL={n_fail} TOTAL={len(all_cases)} ({elapsed:.2f}s)")

    out = {
        "n_pass": n_pass,
        "n_fail": n_fail,
        "elapsed_s": elapsed,
        "exact_cases": exact_results,
        "sampler_cases": sampler_results,
        "real_cases": real_results,
    }
    with open("results_test.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
