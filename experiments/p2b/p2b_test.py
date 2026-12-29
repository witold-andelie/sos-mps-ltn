import json
import math
import time
import torch

from p2b_core import (
    CONFIGS,
    EPS,
    DomainSamplerInfo,
    TeeLogger,
    brute_force_stats,
    compute_roc_auc_binary,
    embedding_cosine_stats,
    eval_stratified,
    exact_guarded,
    exact_mu,
    exact_nu,
    generate_class_data,
    get_device,
    make_form_s,
    max_cuda_memory_bytes,
    sample_stratified,
    sample_uniform_masked,
    setup_runtime,
)


def rel_err(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-12)


def make_brute_force_cases() -> list[dict]:
    """Build >= 30 diverse test cases covering all parameter choices with N^K <= 30,000."""
    # Hand-crafted grid ensuring every N, C, K, chi, q, d, m appears, with m <= chi and N^K <= 30,000,
    # including both equal and unequal class counts.
    specs = [
        # (N, C, K, chi, q, d, m, class_counts)
        (6, 2, 2, 1, 1, 2, 1, None),
        (6, 2, 2, 2, 1, 3, 1, [2, 4]),
        (6, 2, 2, 2, 2, 4, 2, None),
        (6, 2, 3, 1, 2, 3, 1, None),
        (6, 2, 3, 2, 1, 3, 2, [1, 5]),
        (6, 2, 3, 3, 2, 4, 2, None),
        (6, 2, 4, 1, 1, 2, 1, None),
        (6, 2, 4, 2, 2, 3, 2, [2, 4]),
        (6, 2, 4, 3, 1, 4, 1, None),
        (6, 3, 2, 1, 1, 2, 1, None),
        (6, 3, 2, 2, 2, 3, 2, [1, 2, 3]),
        (6, 3, 3, 2, 1, 4, 1, None),
        (6, 3, 3, 3, 2, 2, 2, None),
        (6, 3, 4, 2, 1, 3, 2, [1, 2, 3]),
        (6, 3, 4, 3, 2, 4, 1, None),
        (8, 2, 2, 1, 2, 3, 1, None),
        (8, 2, 2, 3, 1, 2, 2, [3, 5]),
        (8, 2, 3, 2, 2, 4, 2, None),
        (8, 2, 3, 3, 1, 3, 1, [2, 6]),
        (8, 2, 4, 1, 1, 4, 1, None),
        (8, 2, 4, 2, 2, 2, 2, None),
        (8, 2, 4, 3, 2, 3, 2, [3, 5]),
        (8, 3, 2, 2, 1, 2, 2, [2, 3, 3]),
        (8, 3, 3, 1, 2, 3, 1, [2, 3, 3]),
        (8, 3, 3, 3, 2, 4, 2, [1, 3, 4]),
        (8, 3, 4, 2, 1, 2, 1, [2, 3, 3]),
        (8, 3, 4, 3, 2, 4, 2, [2, 2, 4]),
        (12, 2, 2, 1, 1, 2, 1, None),
        (12, 2, 2, 2, 2, 3, 2, [4, 8]),
        (12, 2, 2, 3, 2, 4, 2, None),
        (12, 2, 3, 1, 2, 3, 1, None),
        (12, 2, 3, 2, 1, 4, 2, [5, 7]),
        (12, 2, 3, 3, 2, 2, 2, None),
        (12, 3, 2, 2, 2, 3, 2, None),
        (12, 3, 3, 2, 1, 2, 1, [3, 4, 5]),
        (12, 3, 3, 3, 2, 4, 2, None),
    ]
    cases = []
    for idx, (N, C, K, chi, q, d, m, cc) in enumerate(specs):
        assert N ** K <= 30_000
        assert m <= chi
        cases.append(
            {
                "case_id": idx,
                "N": N,
                "C": C,
                "K": K,
                "chi": chi,
                "q": q,
                "d": d,
                "m": m,
                "class_counts": cc,
                "data_seed": 5000 + idx,
                "model_seed": 6000 + idx,
            }
        )
    return cases


def all_tuples_idx_list(N: int, K: int, device: torch.device) -> list[torch.Tensor]:
    total = N ** K
    rem = torch.arange(total, dtype=torch.int64, device=device)
    idx_list = []
    for _ in range(K):
        idx_list.append(rem % N)
        rem = rem // N
    idx_list.reverse()
    return idx_list


def run_brute_force_tests(cases: list[dict]) -> list[dict]:
    print("=== Suite 1: Exact vs Brute-Force Values (float64, CPU) ===")
    results = []
    cpu = torch.device("cpu")
    for c in cases:
        U, labels = generate_class_data(
            c["N"], c["C"], c["d"], seed=c["data_seed"],
            class_counts=c["class_counts"], dtype=torch.float64, device=cpu,
        )
        chi_list = [1] + [c["chi"]] * c["K"]
        model = make_form_s(
            c["K"], c["d"], chi_list, c["q"], c["m"],
            seed=c["model_seed"], dtype=torch.float64, device=cpu,
        )
        with torch.no_grad():
            mu_ex = float(exact_mu(model, U).item())
            nu_ex = float(exact_nu(model, U).item())
            r1_ex, r2_ex, A1_ex, A2_ex, Sat_ex = [
                float(x.item()) for x in exact_guarded(model, U, labels, c["C"])
            ]
        bf = brute_force_stats(model, U, labels, chunk_size=32768, compute_auc=False)

        errs = {
            "mu": rel_err(mu_ex, bf["mu_all"]),
            "nu": rel_err(nu_ex, bf["nu_all"]),
            "r1": rel_err(r1_ex, bf["r1"]),
            "r2": rel_err(r2_ex, bf["r2"]),
            "A1": rel_err(A1_ex, bf["A1"]),
            "A2": rel_err(A2_ex, bf["A2"]),
            "Sat": rel_err(Sat_ex, bf["Sat"]),
        }
        max_err = max(errs.values())
        passed = max_err < 1e-10
        status = "PASS" if passed else "FAIL"
        cc_str = "eq" if c["class_counts"] is None else str(c["class_counts"])
        print(
            f"[BF {c['case_id']:02d}] N={c['N']:2d} C={c['C']} K={c['K']} "
            f"chi={c['chi']} q={c['q']} d={c['d']} m={c['m']} cc={cc_str} "
            f"max_rel_err={max_err:.3e} -> {status}"
        )
        results.append(
            {
                **c,
                "max_rel_err": max_err,
                "errors": errs,
                "passed": passed,
            }
        )
    return results


def run_gradient_tests(cases: list[dict]) -> list[dict]:
    print("\n=== Suite 2: Exact vs Brute-Force Gradients (float64, CPU) ===")
    grad_cases = [c for c in cases if (c["N"] ** c["K"]) <= 4096][:12]
    results = []
    cpu = torch.device("cpu")
    for c in grad_cases:
        U, labels = generate_class_data(
            c["N"], c["C"], c["d"], seed=c["data_seed"],
            class_counts=c["class_counts"], dtype=torch.float64, device=cpu,
        )
        chi_list = [1] + [c["chi"]] * c["K"]
        model = make_form_s(
            c["K"], c["d"], chi_list, c["q"], c["m"],
            seed=c["model_seed"], dtype=torch.float64, device=cpu,
        )

        _, _, _, _, Sat_ex = exact_guarded(model, U, labels, c["C"])
        grads_ex = torch.autograd.grad(Sat_ex, list(model.parameters()))

        idx_list = all_tuples_idx_list(c["N"], c["K"], cpu)
        G = model.forward_indexed([U] * c["K"], idx_list)
        y0 = labels[idx_list[0]]
        is_S = torch.ones_like(y0, dtype=torch.bool)
        for k in range(1, c["K"]):
            is_S &= labels[idx_list[k]] == y0
        r1_bf = ((1.0 - G[is_S]) ** 2).mean()
        r2_bf = (G[~is_S] ** 2).mean()
        A1_bf = 1.0 - torch.sqrt(r1_bf + EPS)
        A2_bf = 1.0 - torch.sqrt(r2_bf + EPS)
        Sat_bf = 0.5 * (A1_bf + A2_bf)
        grads_bf = torch.autograd.grad(Sat_bf, list(model.parameters()))

        per_param_err = []
        for ge, gb in zip(grads_ex, grads_bf):
            denom = max(float(torch.linalg.norm(gb).item()), 1e-12)
            err = float(torch.linalg.norm(ge - gb).item()) / denom
            per_param_err.append(err)
        max_err = max(per_param_err)
        passed = max_err < 1e-8
        status = "PASS" if passed else "FAIL"
        print(
            f"[GRAD {c['case_id']:02d}] N={c['N']:2d} C={c['C']} K={c['K']} "
            f"chi={c['chi']} q={c['q']} d={c['d']} m={c['m']} "
            f"max_grad_rel_err={max_err:.3e} -> {status}"
        )
        results.append(
            {
                "case_id": c["case_id"],
                "N": c["N"],
                "C": c["C"],
                "K": c["K"],
                "per_param_rel_err": per_param_err,
                "max_grad_rel_err": max_err,
                "passed": passed,
            }
        )
    return results


def run_sampler_tests() -> list[dict]:
    print("\n=== Suite 3: Sampler Unbiasedness (20,000 batches, B=16, float64, CPU) ===")
    sampler_specs = [
        {"case_id": 0, "N": 6, "C": 2, "K": 2, "chi": 2, "q": 2, "d": 3, "m": 2, "class_counts": None},
        {"case_id": 1, "N": 8, "C": 2, "K": 3, "chi": 2, "q": 1, "d": 3, "m": 1, "class_counts": [3, 5]},
        {"case_id": 2, "N": 9, "C": 3, "K": 2, "chi": 3, "q": 2, "d": 4, "m": 2, "class_counts": [2, 3, 4]},
    ]
    R = 20_000
    B = 16
    cpu = torch.device("cpu")
    results = []

    for c in sampler_specs:
        U, labels = generate_class_data(
            c["N"], c["C"], c["d"], seed=7000 + c["case_id"],
            class_counts=c["class_counts"], dtype=torch.float64, device=cpu,
        )
        chi_list = [1] + [c["chi"]] * c["K"]
        model = make_form_s(
            c["K"], c["d"], chi_list, c["q"], c["m"],
            seed=8000 + c["case_id"], dtype=torch.float64, device=cpu,
        )
        with torch.no_grad():
            r1_ex, r2_ex, _, _, _ = [float(x.item()) for x in exact_guarded(model, U, labels, c["C"])]

        info = DomainSamplerInfo(labels, c["C"], c["K"])
        p_true = info.S_size / info.N_K

        gen_strat = torch.Generator(device="cpu").manual_seed(9100 + c["case_id"])
        gen_unif = torch.Generator(device="cpu").manual_seed(9200 + c["case_id"])

        r1_vals = torch.empty(R, dtype=torch.float64)
        r2_vals = torch.empty(R, dtype=torch.float64)
        cnt_S_total = 0

        with torch.no_grad():
            for i in range(R):
                idx_s, b_half = sample_stratified(info, B, gen_strat)
                r1_h, r2_h, _, _, _, _ = eval_stratified(model, U, idx_s, b_half)
                r1_vals[i] = r1_h.item()
                r2_vals[i] = r2_h.item()

                _, mask_S = sample_uniform_masked(info, B, gen_unif)
                cnt_S_total += int(mask_S.sum().item())

        mean_r1 = float(r1_vals.mean().item())
        se_r1 = float(r1_vals.std(unbiased=True).item()) / math.sqrt(R)
        z_r1 = abs(mean_r1 - r1_ex) / max(se_r1, 1e-15)

        mean_r2 = float(r2_vals.mean().item())
        se_r2 = float(r2_vals.std(unbiased=True).item()) / math.sqrt(R)
        z_r2 = abs(mean_r2 - r2_ex) / max(se_r2, 1e-15)

        total_draws = R * B
        p_hat = cnt_S_total / total_draws
        se_p = math.sqrt(p_true * (1.0 - p_true) / total_draws)
        z_p = abs(p_hat - p_true) / max(se_p, 1e-15)

        passed = (z_r1 < 4.0) and (z_r2 < 4.0) and (z_p < 4.0)
        status = "PASS" if passed else "FAIL"
        print(
            f"[SAMP {c['case_id']}] z_r1={z_r1:.2f} (r1={r1_ex:.5f}, mean={mean_r1:.5f}), "
            f"z_r2={z_r2:.2f} (r2={r2_ex:.5f}, mean={mean_r2:.5f}), "
            f"z_p={z_p:.2f} (p={p_true:.5f}, p_hat={p_hat:.5f}) -> {status}"
        )
        results.append(
            {
                **c,
                "R": R,
                "B": B,
                "r1_exact": r1_ex,
                "r1_mean": mean_r1,
                "r1_se": se_r1,
                "z_r1": z_r1,
                "r2_exact": r2_ex,
                "r2_mean": mean_r2,
                "r2_se": se_r2,
                "z_r2": z_r2,
                "p_true": p_true,
                "p_hat": p_hat,
                "p_se": se_p,
                "z_p": z_p,
                "passed": passed,
            }
        )
    return results


def run_auc_sanity_check() -> dict:
    print("\n=== Suite 3b: Tie-aware ROC-AUC Sanity Check ===")
    gen = torch.Generator(device="cpu").manual_seed(42)
    scores = torch.tensor([0.1, 0.4, 0.4, 0.8, 0.2, 0.8, 0.9, 0.1], dtype=torch.float32)
    is_pos = torch.tensor([False, True, False, True, False, False, True, True])
    # Brute-force O(n^2) Mann-Whitney
    pos_idx = torch.nonzero(is_pos, as_tuple=False).squeeze(-1)
    neg_idx = torch.nonzero(~is_pos, as_tuple=False).squeeze(-1)
    wins = 0.0
    for pi in pos_idx.tolist():
        for ni in neg_idx.tolist():
            if scores[pi] > scores[ni]:
                wins += 1.0
            elif scores[pi] == scores[ni]:
                wins += 0.5
    auc_naive = wins / (len(pos_idx) * len(neg_idx))
    auc_fast = compute_roc_auc_binary(scores, is_pos)
    err = abs(auc_fast - auc_naive)
    passed = err < 1e-12
    print(f"[AUC] naive={auc_naive:.8f} fast={auc_fast:.8f} abs_err={err:.3e} -> {'PASS' if passed else 'FAIL'}")
    return {"auc_naive": auc_naive, "auc_fast": auc_fast, "abs_err": err, "passed": passed}


def run_config_gpu_tests() -> list[dict]:
    print("\n=== Suite 4: Experiment Configurations Exact vs GPU Brute Force (float64) ===")
    device = get_device()
    print(f"Using device: {device}")
    results = []
    for cfg_idx, (cfg_name, cfg) in enumerate(CONFIGS.items()):
        U, labels = generate_class_data(
            cfg["N"], cfg["C"], cfg["d"], seed=cfg["data_seed"],
            dtype=torch.float64, device=device,
        )
        within_cos, between_cos = embedding_cosine_stats(U, labels)
        model = make_form_s(
            cfg["K"], cfg["d"], cfg["chi_list"], cfg["q"], cfg["m"],
            seed=10_000 + cfg_idx * 1000, dtype=torch.float64, device=device,
        )
        t0 = time.perf_counter()
        with torch.no_grad():
            r1_ex, r2_ex, A1_ex, A2_ex, Sat_ex = [
                float(x.item()) for x in exact_guarded(model, U, labels, cfg["C"])
            ]
        t_ex = time.perf_counter() - t0

        t1 = time.perf_counter()
        bf = brute_force_stats(model, U, labels, chunk_size=262_144, compute_auc=False)
        t_bf = time.perf_counter() - t1

        err_r1 = rel_err(r1_ex, bf["r1"])
        err_r2 = rel_err(r2_ex, bf["r2"])
        passed = (err_r1 < 1e-9) and (err_r2 < 1e-9)
        status = "PASS" if passed else "FAIL"
        print(
            f"[{cfg_name}] within_cos={within_cos:.5f}, between_cos={between_cos:.5f} | "
            f"r1_err={err_r1:.3e}, r2_err={err_r2:.3e} "
            f"(t_ex={t_ex:.3f}s, t_bf={t_bf:.2f}s) -> {status}"
        )
        results.append(
            {
                "cfg": cfg_name,
                "N_pow_K": cfg["N"] ** cfg["K"],
                "within_cos": within_cos,
                "between_cos": between_cos,
                "r1_exact": r1_ex,
                "r1_bf": bf["r1"],
                "rel_err_r1": err_r1,
                "r2_exact": r2_ex,
                "r2_bf": bf["r2"],
                "rel_err_r2": err_r2,
                "A1_exact": A1_ex,
                "A2_exact": A2_ex,
                "Sat_exact": Sat_ex,
                "t_exact_s": t_ex,
                "t_bf_s": t_bf,
                "passed": passed,
            }
        )
    return results


def main():
    setup_runtime()
    with TeeLogger("p2b_test.log"):
        t_start = time.perf_counter()
        bf_cases = make_brute_force_cases()
        res_bf = run_brute_force_tests(bf_cases)
        res_grad = run_gradient_tests(bf_cases)
        res_samp = run_sampler_tests()
        res_auc = run_auc_sanity_check()
        res_cfg = run_config_gpu_tests()

        all_items = res_bf + res_grad + res_samp + [res_auc] + res_cfg
        n_pass = sum(1 for x in all_items if x["passed"])
        n_fail = len(all_items) - n_pass
        elapsed = time.perf_counter() - t_start
        max_mem = max_cuda_memory_bytes()

        print(f"\n=== Summary: PASS={n_pass}, FAIL={n_fail} (total={len(all_items)}) in {elapsed:.2f}s ===")
        print(f"torch.cuda.max_memory_allocated() = {max_mem}")

        out = {
            "summary": {
                "pass": n_pass,
                "fail": n_fail,
                "total": len(all_items),
                "elapsed_s": elapsed,
                "max_cuda_memory_bytes": max_mem,
            },
            "brute_force": res_bf,
            "gradients": res_grad,
            "samplers": res_samp,
            "auc_check": res_auc,
            "configs_gpu": res_cfg,
        }
        with open("results_test.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
