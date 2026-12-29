import json
import math
import sys
import time
import numpy as np
import torch
from scipy.stats import chisquare

from aml_walks import TemporalWalkIndex, count_walks, forward_backward
from aml_baselines import TeeLogger
from ref_g1_models import FormS, normalize_rows
from g4a2_common import WalkSampler, set_all_seeds


def check_walks_valid(walks: torch.Tensor, target_edges: torch.Tensor, k: int, src, dst, t, D: float):
    """Assert every walk (B, S, 3) is a valid temporal walk with edge e at position k."""
    w = walks.cpu().numpy()
    e_np = target_edges.cpu().numpy()
    if w.shape[0] == 0:
        return 0
    assert np.all(w[:, :, k] == e_np[:, None]), f"Position {k} mismatch"
    w0, w1, w2 = w[:, :, 0], w[:, :, 1], w[:, :, 2]
    assert np.all(dst[w0] == src[w1]), "Broken connectivity 0->1"
    assert np.all(dst[w1] == src[w2]), "Broken connectivity 1->2"
    dt01 = t[w1] - t[w0]
    dt12 = t[w2] - t[w1]
    assert np.all((dt01 > 0) & (dt01 <= D)), f"Invalid dt01 range [{dt01.min()}, {dt01.max()}]"
    assert np.all((dt12 > 0) & (dt12 <= D)), f"Invalid dt12 range [{dt12.min()}, {dt12.max()}]"
    return int(w.shape[0] * w.shape[1])


def test_graph_validity_and_unbiasedness(
    name: str,
    src_np: np.ndarray,
    dst_np: np.ndarray,
    t_np: np.ndarray,
    D: float,
    seed: int,
    n_draws: int = 4000,
    batch_draws: int = 200,
):
    print(f"\n--- Testing {name} (E={len(src_np)}, D={D}) ---")
    t0 = time.perf_counter()
    set_all_seeds(seed)
    E = len(src_np)
    K = 3
    idx = TemporalWalkIndex(src_np, dst_np, t_np, D, device="cpu")
    sampler = WalkSampler(idx, K=K)

    exact_c = count_walks(idx, K)
    assert torch.equal(sampler.counts, exact_c), "WalkSampler counts != count_walks"

    U = normalize_rows(torch.randn(E, 8, dtype=torch.float64))
    W = FormS(K=K, d=8, chi_list=[1, 4, 4, 4], q=2, m=2).double()
    W.eval()
    with torch.no_grad():
        _, exact_M = forward_backward(W, U, idx)

    gen = torch.Generator(device="cpu").manual_seed(seed + 101)

    total_checked = 0
    max_z = 0.0
    max_z_info = None
    max_const_err = 0.0
    n_pairs_active = 0
    n_pairs_var = 0

    for k in range(K):
        act_mask = exact_c[k] > 0
        act_edges = torch.nonzero(act_mask, as_tuple=False).squeeze(-1)
        B = act_edges.shape[0]
        n_pairs_active += B
        if B == 0:
            continue

        # 1) Validity on 20 draws per active edge
        w_val = sampler.sample_walks(act_edges, k, 20, gen)
        total_checked += check_walks_valid(w_val, act_edges, k, src_np, dst_np, t_np, D)

        # 2) Unbiasedness over n_draws independent S=1 estimates
        sum_x = torch.zeros(B, dtype=torch.float64)
        sum_x2 = torch.zeros(B, dtype=torch.float64)
        c_act = exact_c[k, act_edges]

        with torch.no_grad():
            for done in range(0, n_draws, batch_draws):
                m_draws = min(batch_draws, n_draws - done)
                w_b = sampler.sample_walks(act_edges, k, m_draws, gen)  # (B, m_draws, 3)
                w_flat = w_b.reshape(-1, K)
                g_vals = W.forward_indexed([U] * K, [w_flat[:, j] for j in range(K)])
                est = g_vals.view(B, m_draws) * c_act.unsqueeze(1)
                sum_x += est.sum(dim=1)
                sum_x2 += (est * est).sum(dim=1)

        mean_est = sum_x / n_draws
        var_est = (sum_x2 / n_draws - mean_est * mean_est).clamp_min(0.0) * (n_draws / (n_draws - 1))
        se = torch.sqrt(var_est / n_draws)
        diff = torch.abs(mean_est - exact_M[k, act_edges])

        for i in range(B):
            if se[i].item() <= 1e-13:
                err = diff[i].item()
                if err > max_const_err:
                    max_const_err = err
                assert err < 1e-10, f"Constant-walk error too large: {err}"
            else:
                n_pairs_var += 1
                z = (diff[i] / se[i]).item()
                if z > max_z:
                    max_z = z
                    max_z_info = {
                        "k": k + 1,
                        "edge": int(act_edges[i].item()),
                        "c_k": float(c_act[i].item()),
                        "exact_M": float(exact_M[k, act_edges[i]].item()),
                        "mean_est": float(mean_est[i].item()),
                        "se": float(se[i].item()),
                        "z": float(z),
                    }

    elapsed = time.perf_counter() - t0
    print(
        f"  Validity: {total_checked} walks valid. Active (e,k)={n_pairs_active}, "
        f"variable={n_pairs_var}, max_const_err={max_const_err:.2e}, "
        f"max_z={max_z:.4f} ({elapsed:.2f}s)"
    )
    if max_z_info is not None:
        print(f"  Largest z details: {max_z_info}")
    assert max_z < 4.0, f"max_z={max_z:.4f} >= 4.0 on {name}"

    return {
        "name": name,
        "E": int(E),
        "D": float(D),
        "walks_checked": total_checked,
        "active_pairs": int(n_pairs_active),
        "variable_pairs": int(n_pairs_var),
        "max_const_err": float(max_const_err),
        "max_z": float(max_z),
        "max_z_info": max_z_info,
        "passed_validity": True,
        "passed_unbiased": bool(max_z < 4.0),
        "time_s": float(elapsed),
    }


def test_uniformity_chi_square(seed: int = 0):
    """
    Construct a small multigraph with non-uniform intermediate branching factors,
    enumerate all temporal 3-walks, verify forward_backward == brute force,
    and run chi-square uniformity test at k=0, 1, 2.
    """
    print("\n--- Testing Uniformity (chi-square) on small enumerable graph ---")
    set_all_seeds(seed)
    # Edges designed so that:
    # - From e0=(0->1, t=1): two successors e1=(1->2, t=2) and e2=(1->2, t=3),
    #   where e1 has 3 successors (e3,e4,e5 at t=4,5,6) and e2 has 1 successor (e6 at t=7).
    #   Plus another branch e7=(0->1, t=0) -> e1 -> ... so e1 has 2 predecessors (e0, e7)
    #   and e2 has 2 predecessors (e0, e7).
    # Let's make branching uneven in BOTH forward and backward directions!
    edges = [
        (0, 1, 1),   # 0
        (0, 1, 2),   # 1
        (1, 2, 3),   # 2: preds {0, 1} (2), succs {4, 5, 6} (3)
        (1, 2, 4),   # 3: preds {0, 1} (2), succs {6} (1)
        (2, 3, 5),   # 4: preds {2} (1)
        (2, 3, 6),   # 5: preds {2} (1)
        (2, 3, 7),   # 6: preds {2, 3} (2)
        (1, 2, 8),   # 7: preds {0, 1} (2), succs {8, 9} (2)
        (2, 3, 9),   # 8: preds {2, 3, 7} (3)
        (2, 3, 10),  # 9: preds {2, 3, 7} (3)
    ]
    src_np = np.array([e[0] for e in edges], dtype=np.int64)
    dst_np = np.array([e[1] for e in edges], dtype=np.int64)
    t_np = np.array([e[2] for e in edges], dtype=np.int64)
    D = 10.0
    E = len(edges)
    K = 3

    # Enumerate all valid temporal 3-walks by brute force
    all_walks = []
    for e0 in range(E):
        for e1 in range(E):
            if dst_np[e0] == src_np[e1] and 0 < t_np[e1] - t_np[e0] <= D:
                for e2 in range(E):
                    if dst_np[e1] == src_np[e2] and 0 < t_np[e2] - t_np[e1] <= D:
                        all_walks.append((e0, e1, e2))
    print(f"  Enumerated {len(all_walks)} total 3-walks on {E}-edge graph.")

    idx = TemporalWalkIndex(src_np, dst_np, t_np, D, device="cpu")
    sampler = WalkSampler(idx, K=K)

    # Check forward_backward vs brute-force sum
    U = normalize_rows(torch.randn(E, 8, dtype=torch.float64))
    W = FormS(K=K, d=8, chi_list=[1, 4, 4, 4], q=2, m=2).double()
    W.eval()
    with torch.no_grad():
        Z_fb, M_fb = forward_backward(W, U, idx)
        w_t = torch.tensor(all_walks, dtype=torch.int64)
        G_all = W.forward_indexed([U] * K, [w_t[:, 0], w_t[:, 1], w_t[:, 2]])
        M_bf = torch.zeros((K, E), dtype=torch.float64)
        for j, (e0, e1, e2) in enumerate(all_walks):
            M_bf[0, e0] += G_all[j]
            M_bf[1, e1] += G_all[j]
            M_bf[2, e2] += G_all[j]
        max_fb_err = float(torch.max(torch.abs(M_fb - M_bf)).item())
    print(f"  Brute-force vs forward_backward max |diff| = {max_fb_err:.2e}")
    assert max_fb_err < 1e-12

    # Choose (e, k) with non-uniform intermediate branching for k=0, 1, 2
    choices = [
        (0, 0),  # k=0, edge 0: succs 2 (3 walks), 3 (1 walk? wait: t=4->5,6,7,9,10), 7 (2 walks) -> uneven!
        (2, 1),  # k=1, edge 2
        (8, 2),  # k=2, edge 8: preds 2 (2 preds), 3 (2 preds), 7 (2 preds) - let's check edge 6 or 8
    ]
    # Pick edge with largest count >= 4 at each k
    choices = []
    for k in range(K):
        best_e = int(torch.argmax(sampler.counts[k]).item())
        choices.append((best_e, k))

    gen = torch.Generator(device="cpu").manual_seed(seed + 555)
    n_samples = 20_000
    chi_results = []
    for target_e, k in choices:
        enum_k = [w for w in all_walks if w[k] == target_e]
        walk_to_idx = {w: i for i, w in enumerate(enum_k)}
        m = len(enum_k)
        assert m == int(sampler.counts[k, target_e].item()) and m >= 4

        sampled = sampler.sample_walks(torch.tensor([target_e], dtype=torch.int64), k, n_samples, gen)
        sampled_np = sampled[0].numpy()
        obs = np.zeros(m, dtype=np.int64)
        for row in sampled_np:
            key = (int(row[0]), int(row[1]), int(row[2]))
            assert key in walk_to_idx, f"Sampled invalid walk {key}"
            obs[walk_to_idx[key]] += 1

        exp = np.full(m, n_samples / m, dtype=np.float64)
        stat, pval = chisquare(obs, f_exp=exp)
        print(
            f"  k={k+1}, edge={target_e}: {m} distinct walks, {n_samples} draws, "
            f"chi2={stat:.4f}, p={pval:.4f}, obs=[{obs.min()}..{obs.max()}] (exp={n_samples/m:.1f})"
        )
        assert pval > 0.01, f"Uniformity test failed: p={pval}"
        chi_results.append({
            "k": k + 1,
            "edge": target_e,
            "num_walks": m,
            "n_samples": n_samples,
            "chi2": float(stat),
            "p_value": float(pval),
            "obs_min": int(obs.min()),
            "obs_max": int(obs.max()),
            "passed": bool(pval > 0.01),
        })

    return {"max_fb_err": max_fb_err, "chi_square_tests": chi_results}


def main():
    torch.set_num_threads(4)
    logger = TeeLogger("g4a2_test.log")
    sys.stdout = logger
    results = {}

    try:
        t0 = time.perf_counter()
        rng = np.random.default_rng(0)

        # Random multigraphs: 30 accounts, 250 edges, times 0..60
        rand_results = []
        for gi, D_val in enumerate([20.0, 60.0]):
            src_r = rng.integers(0, 30, size=250, dtype=np.int64)
            dst_r = rng.integers(0, 30, size=250, dtype=np.int64)
            t_r = np.sort(rng.integers(0, 61, size=250, dtype=np.int64))
            res = test_graph_validity_and_unbiasedness(
                f"random_multigraph_{gi}_D{int(D_val)}",
                src_r, dst_r, t_r, D=D_val, seed=10 + gi, n_draws=4000
            )
            rand_results.append(res)

        # Real graph slice: 1500 edges from prep/aml.npz
        with np.load("prep/aml.npz", allow_pickle=False) as data:
            E_full = len(data["src"])
            n_pos_full = int(data["label"].sum())
            # Use first 1500 edges if it has active walks; check and also inspect dataset stats
            src_real = data["src"][:1500].copy()
            dst_real = data["dst"][:1500].copy()
            t_real = data["t"][:1500].copy()
            # If first 1500 is too sparse, try mid slice
            idx_chk = TemporalWalkIndex(src_real, dst_real, t_real, 1440.0, device="cpu")
            c_chk = count_walks(idx_chk, 3)
            active_0 = int((c_chk > 0).sum().item())
            if active_0 < 100:
                start = E_full // 2
                src_real = data["src"][start : start + 1500].copy()
                dst_real = data["dst"][start : start + 1500].copy()
                t_real = data["t"][start : start + 1500].copy()
                slice_label = f"real_slice_{start}_{start+1500}"
            else:
                slice_label = "real_slice_0_1500"
            print(f"\nDataset summary: E_full={E_full:,}, total_positives={n_pos_full:,}")

        real_res = test_graph_validity_and_unbiasedness(
            slice_label, src_real, dst_real, t_real, D=1440.0, seed=42, n_draws=4000
        )

        unif_res = test_uniformity_chi_square(seed=0)

        results["random_multigraphs"] = rand_results
        results["real_slice"] = real_res
        results["uniformity"] = unif_res
        results["dataset_E_full"] = int(E_full)
        results["dataset_positives"] = int(n_pos_full)
        results["all_passed"] = (
            all(r["passed_validity"] and r["passed_unbiased"] for r in rand_results)
            and real_res["passed_validity"]
            and real_res["passed_unbiased"]
            and all(c["passed"] for c in unif_res["chi_square_tests"])
        )
        results["total_time_s"] = float(time.perf_counter() - t0)

        with open("results_test.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        max_mem = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        print(f"\nALL TESTS PASSED: {results['all_passed']} in {results['total_time_s']:.2f}s")
        print(f"torch.cuda.max_memory_allocated() = {max_mem}")

    finally:
        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    main()
