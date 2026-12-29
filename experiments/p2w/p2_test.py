import json
import math
import time
import numpy as np
import torch

from aml_walks import TemporalWalkIndex, forward_backward
from p2_walks import (
    brute_force_graph,
    brute_force_temporal,
    forall2,
    forall2_graph,
    forward_p1_graph,
    forward_p2,
    forward_p2_graph,
)
from ref_g1_models import FormS, normalize_rows

torch.set_num_threads(4)


def rel_err_scalar(a: float, b: float) -> float:
    if math.isnan(a) and math.isnan(b):
        return 0.0
    if math.isnan(a) or math.isnan(b):
        return float("inf")
    return abs(a - b) / max(abs(b), 1e-15)


def rel_err_tensor(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = torch.linalg.norm((a - b).reshape(-1)).item()
    denom = max(torch.linalg.norm(b.reshape(-1)).item(), 1e-15)
    return diff / denom


def make_temporal_graph(seed: int, E: int, V: int, t_max: int):
    rng = np.random.default_rng(seed)
    src = rng.integers(0, V, size=E, dtype=np.int64)
    dst = rng.integers(0, V, size=E, dtype=np.int64)
    # Random timestamps with ties (since t_max < E, ties are guaranteed)
    t = np.sort(rng.integers(0, t_max, size=E, dtype=np.int64))
    return src, dst, t


def make_zero_walk_temporal_graph(seed: int, E: int):
    rng = np.random.default_rng(seed)
    # All timestamps identical -> no strictly increasing temporal walks for K >= 2
    src = rng.integers(0, 4, size=E, dtype=np.int64)
    dst = rng.integers(0, 4, size=E, dtype=np.int64)
    t = np.full(E, 5, dtype=np.int64)
    return src, dst, t


def build_temporal_cases():
    """
    Build >= 44 temporal test cases covering:
      |E| in {12, 30, 60}, D in {2, 5, inf}, K in {2, 3, 4},
      chi in {1, 2, 3}, q in {1, 2}, d in {2, 3, 4}, m in {1, 2},
      including N_w = 0 cases, trivial predicate (chi=1, G=1) cases, and >= 14 grad cases.
    """
    cases = []

    # 36 systematic grid cases cycling over all parameter values
    E_vals = [12, 30, 60]
    D_vals = [2.0, 5.0, math.inf]
    K_vals = [2, 3, 4]
    chi_vals = [1, 2, 3]
    q_vals = [1, 2]
    d_vals = [2, 3, 4]
    m_vals = [1, 2]

    for i in range(36):
        E = E_vals[i % len(E_vals)]
        D = D_vals[(i // 3) % len(D_vals)]
        K = K_vals[(i // 9) % len(K_vals)]
        chi = chi_vals[i % len(chi_vals)]
        q = q_vals[(i // 2) % len(q_vals)]
        d = d_vals[(i // 4) % len(d_vals)]
        m_raw = m_vals[(i // 6) % len(m_vals)]
        m = min(m_raw, chi)
        # Ensure non-trivial predicate (0 < G < 1) when testing gradients:
        # if m == chi and chi * q >= d and q >= d, G is identically 1.
        is_trivial_G1 = (m == chi) and (chi * q >= d) and (q >= d)
        check_grad = (i < 18) and (not is_trivial_G1)
        # Use small chunk_size on some cases to test chunked execution
        chunk_size = 11 if (i % 5 == 0) else 250_000
        cases.append(
            {
                "name": f"temp_grid_{i:02d}",
                "seed": 1000 + i,
                "E": E,
                "V": 5 if E == 12 else (7 if E == 30 else 9),
                "t_max": max(4, E // 2),
                "D": D,
                "K": K,
                "chi": chi,
                "q": q,
                "d": d,
                "m": m,
                "zero_walks": False,
                "trivial_g1": is_trivial_G1,
                "check_grad": check_grad,
                "chunk_size": chunk_size,
            }
        )

    # Explicit N_w = 0 cases (for E in {12, 30, 60} and K in {2, 3, 4})
    for j, (E, K, D, chi, q, d, m) in enumerate(
        [
            (12, 2, 2.0, 2, 1, 3, 1),
            (30, 3, 5.0, 3, 2, 4, 2),
            (60, 4, 2.0, 2, 2, 2, 1),
        ]
    ):
        cases.append(
            {
                "name": f"temp_zero_nw_{j:02d}",
                "seed": 2000 + j,
                "E": E,
                "V": 5,
                "t_max": 5,
                "D": D,
                "K": K,
                "chi": chi,
                "q": q,
                "d": d,
                "m": m,
                "zero_walks": True,
                "trivial_g1": False,
                "check_grad": False,
                "chunk_size": 250_000,
            }
        )

    # Explicit trivial predicate (chi = 1, m = 1, q = d => T_k orthogonal => G(w) = 1 => Z2 = Z = N_w)
    for j, (E, K, D, q_d) in enumerate(
        [
            (12, 2, 5.0, 2),
            (30, 3, math.inf, 2),
            (60, 4, 5.0, 2),
        ]
    ):
        cases.append(
            {
                "name": f"temp_trivial_g1_{j:02d}",
                "seed": 3000 + j,
                "E": E,
                "V": 6,
                "t_max": max(5, E // 2),
                "D": D,
                "K": K,
                "chi": 1,
                "q": q_d,
                "d": q_d,
                "m": 1,
                "zero_walks": False,
                "trivial_g1": True,
                "check_grad": False,
                "chunk_size": 15,
            }
        )

    # Additional explicit gradient cases to guarantee >= 15 gradient cases with N_w > 0
    for j, (E, D, K, chi, q, d, m) in enumerate(
        [
            (12, 5.0, 2, 2, 1, 3, 1),
            (30, 5.0, 3, 3, 2, 4, 2),
            (60, math.inf, 4, 2, 2, 3, 1),
            (30, 2.0, 3, 1, 1, 4, 1),
        ]
    ):
        cases.append(
            {
                "name": f"temp_grad_extra_{j:02d}",
                "seed": 4000 + j,
                "E": E,
                "V": 5,
                "t_max": max(6, E // 3),
                "D": D,
                "K": K,
                "chi": chi,
                "q": q,
                "d": d,
                "m": m,
                "zero_walks": False,
                "trivial_g1": False,
                "check_grad": True,
                "chunk_size": 13,
            }
        )

    return cases


def build_static_graph_cases():
    """Build 12 static directed graph walk test cases (values, consistency, and gradients)."""
    specs = [
        # (V, num_arcs, K, chi, q, d, m, zero_walks, trivial_g1, check_grad)
        (6, 12, 2, 1, 1, 2, 1, False, False, True),
        (7, 16, 2, 2, 1, 3, 1, False, False, True),
        (8, 20, 3, 2, 2, 3, 1, False, False, True),
        (8, 22, 3, 3, 1, 4, 2, False, False, True),
        (9, 24, 3, 3, 2, 4, 2, False, False, True),
        (7, 15, 4, 2, 1, 2, 1, False, False, True),
        (8, 18, 4, 2, 2, 4, 2, False, False, True),
        (6, 14, 4, 3, 2, 3, 1, False, False, True),
        (10, 25, 2, 3, 1, 3, 2, False, False, True),
        (9, 20, 3, 1, 1, 4, 1, False, False, True),
        (7, 16, 3, 1, 2, 2, 1, False, True, False),   # trivial G=1 on static graph
        (6, 0, 3, 2, 2, 3, 1, True, False, False),     # N_w = 0 on static graph
    ]
    cases = []
    for i, (V, A, K, chi, q, d, m, zw, tg1, cg) in enumerate(specs):
        cases.append(
            {
                "name": f"static_graph_{i:02d}",
                "seed": 5000 + i,
                "V": V,
                "num_arcs": A,
                "K": K,
                "chi": chi,
                "q": q,
                "d": d,
                "m": m,
                "zero_walks": zw,
                "trivial_g1": tg1,
                "check_grad": cg,
            }
        )
    return cases


def run_temporal_case(cfg: dict) -> dict:
    seed = cfg["seed"]
    E = cfg["E"]
    V = cfg["V"]
    t_max = cfg["t_max"]
    D = cfg["D"]
    K = cfg["K"]
    chi = cfg["chi"]
    q = cfg["q"]
    d = cfg["d"]
    m = cfg["m"]
    chunk_size = cfg["chunk_size"]

    if cfg["zero_walks"]:
        src, dst, t = make_zero_walk_temporal_graph(seed, E)
    else:
        src, dst, t = make_temporal_graph(seed, E, V, t_max)

    torch.manual_seed(seed + 100)
    U = normalize_rows(torch.randn(E, d, dtype=torch.float64))
    chi_list = [1] + [chi] * K
    model = FormS(K=K, d=d, chi_list=chi_list, q=q, m=m).to(dtype=torch.float64)

    index = TemporalWalkIndex(src, dst, t, D, device="cpu")

    with torch.no_grad():
        Z_rec, _ = forward_backward(model, U, index, chunk_size=chunk_size)
        Z2_rec, N_w_rec = forward_p2(model, U, index, chunk_size=chunk_size)
        f2_rec = forall2(model, U, index, chunk_size=chunk_size)
        Z_bf, Z2_bf, N_w_bf, f2_bf = brute_force_temporal(model, U, src, dst, t, D)

    z_rec_val = float(Z_rec.item())
    z2_rec_val = float(Z2_rec.item())
    f2_rec_val = float(f2_rec.item())
    z_bf_val = float(Z_bf.item())
    z2_bf_val = float(Z2_bf.item())
    f2_bf_val = float(f2_bf.item())

    err_z = rel_err_scalar(z_rec_val, z_bf_val)
    err_z2 = rel_err_scalar(z2_rec_val, z2_bf_val)
    err_f2 = rel_err_scalar(f2_rec_val, f2_bf_val)

    # Consistency checks
    nw_match = N_w_rec == N_w_bf
    c_z2_le_z = z2_rec_val <= z_rec_val + 1e-12 * max(1.0, abs(z_rec_val))
    c_cauchy = (z_rec_val * z_rec_val) <= (
        N_w_rec * z2_rec_val + 1e-11 * max(1.0, N_w_rec * z2_rec_val)
    )
    c_trivial = True
    err_trivial = 0.0
    if cfg["trivial_g1"] and N_w_rec > 0:
        err_trivial = abs(z2_rec_val - N_w_rec) / float(N_w_rec)
        c_trivial = err_trivial < 1e-10

    val_ok = (
        nw_match
        and (err_z2 < 1e-10)
        and (err_f2 < 1e-10)
        and c_z2_le_z
        and c_cauchy
        and c_trivial
    )

    grad_tested = False
    max_grad_theta_err = None
    grad_u_err = None
    grad_ok = True

    if cfg["check_grad"] and N_w_rec > 0 and not cfg["trivial_g1"]:
        grad_tested = True
        # Recursion autograd
        U_rec = U.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        out_rec = forall2(model, U_rec, index, chunk_size=chunk_size)
        out_rec.backward()
        g_theta_rec = [p.grad.detach().clone() for p in model.Theta]
        g_u_rec = U_rec.grad.detach().clone()

        # Brute-force autograd
        U_bf = U.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        _, _, _, out_bf = brute_force_temporal(model, U_bf, src, dst, t, D)
        out_bf.backward()
        g_theta_bf = [p.grad.detach().clone() for p in model.Theta]
        g_u_bf = U_bf.grad.detach().clone()

        theta_errs = [
            rel_err_tensor(gr, gb) for gr, gb in zip(g_theta_rec, g_theta_bf)
        ]
        max_grad_theta_err = float(max(theta_errs))
        grad_u_err = float(rel_err_tensor(g_u_rec, g_u_bf))
        grad_ok = (max_grad_theta_err < 1e-8) and (grad_u_err < 1e-8)

    passed = bool(val_ok and grad_ok)
    return {
        "name": cfg["name"],
        "domain": "temporal",
        "E": E,
        "D": "inf" if math.isinf(D) else D,
        "K": K,
        "chi": chi,
        "q": q,
        "d": d,
        "m": m,
        "N_w": N_w_rec,
        "Z_rec": z_rec_val,
        "Z2_rec": z2_rec_val,
        "forall2_rec": None if math.isnan(f2_rec_val) else f2_rec_val,
        "forall2_undefined": math.isnan(f2_rec_val),
        "rel_err_Z": err_z,
        "rel_err_Z2": err_z2,
        "rel_err_forall2": err_f2,
        "consistency_Z2_le_Z": c_z2_le_z,
        "consistency_cauchy_schwarz": c_cauchy,
        "trivial_g1": cfg["trivial_g1"],
        "rel_err_trivial_Z2_eq_Nw": err_trivial if cfg["trivial_g1"] else None,
        "grad_tested": grad_tested,
        "rel_err_grad_Theta_max": max_grad_theta_err,
        "rel_err_grad_U": grad_u_err,
        "passed": passed,
    }


def run_static_graph_case(cfg: dict) -> dict:
    seed = cfg["seed"]
    V = cfg["V"]
    num_arcs = cfg["num_arcs"]
    K = cfg["K"]
    chi = cfg["chi"]
    q = cfg["q"]
    d = cfg["d"]
    m = cfg["m"]

    rng = np.random.default_rng(seed)
    if cfg["zero_walks"] or num_arcs == 0:
        src = np.zeros(0, dtype=np.int64)
        dst = np.zeros(0, dtype=np.int64)
    else:
        all_pairs = [(u, v) for u in range(V) for v in range(V) if u != v]
        chosen = rng.choice(len(all_pairs), size=min(num_arcs, len(all_pairs)), replace=False)
        src = np.array([all_pairs[idx][0] for idx in chosen], dtype=np.int64)
        dst = np.array([all_pairs[idx][1] for idx in chosen], dtype=np.int64)

    torch.manual_seed(seed + 100)
    U = normalize_rows(torch.randn(V, d, dtype=torch.float64))
    chi_list = [1] + [chi] * K
    model = FormS(K=K, d=d, chi_list=chi_list, q=q, m=m).to(dtype=torch.float64)

    with torch.no_grad():
        Z_rec, _ = forward_p1_graph(model, U, src, dst)
        Z2_rec, N_w_rec = forward_p2_graph(model, U, src, dst)
        f2_rec = forall2_graph(model, U, src, dst)
        Z_bf, Z2_bf, N_w_bf, f2_bf = brute_force_graph(model, U, src, dst)

    z_rec_val = float(Z_rec.item())
    z2_rec_val = float(Z2_rec.item())
    f2_rec_val = float(f2_rec.item())
    z_bf_val = float(Z_bf.item())
    z2_bf_val = float(Z2_bf.item())
    f2_bf_val = float(f2_bf.item())

    err_z = rel_err_scalar(z_rec_val, z_bf_val)
    err_z2 = rel_err_scalar(z2_rec_val, z2_bf_val)
    err_f2 = rel_err_scalar(f2_rec_val, f2_bf_val)

    nw_match = N_w_rec == N_w_bf
    c_z2_le_z = z2_rec_val <= z_rec_val + 1e-12 * max(1.0, abs(z_rec_val))
    c_cauchy = (z_rec_val * z_rec_val) <= (
        N_w_rec * z2_rec_val + 1e-11 * max(1.0, N_w_rec * z2_rec_val)
    )
    c_trivial = True
    err_trivial = 0.0
    if cfg["trivial_g1"] and N_w_rec > 0:
        err_trivial = abs(z2_rec_val - N_w_rec) / float(N_w_rec)
        c_trivial = err_trivial < 1e-10

    val_ok = (
        nw_match
        and (err_z2 < 1e-10)
        and (err_f2 < 1e-10)
        and c_z2_le_z
        and c_cauchy
        and c_trivial
    )

    grad_tested = False
    max_grad_theta_err = None
    grad_u_err = None
    grad_ok = True

    if cfg["check_grad"] and N_w_rec > 0 and not cfg["trivial_g1"]:
        grad_tested = True
        U_rec = U.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        out_rec = forall2_graph(model, U_rec, src, dst)
        out_rec.backward()
        g_theta_rec = [p.grad.detach().clone() for p in model.Theta]
        g_u_rec = U_rec.grad.detach().clone()

        U_bf = U.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        _, _, _, out_bf = brute_force_graph(model, U_bf, src, dst)
        out_bf.backward()
        g_theta_bf = [p.grad.detach().clone() for p in model.Theta]
        g_u_bf = U_bf.grad.detach().clone()

        theta_errs = [
            rel_err_tensor(gr, gb) for gr, gb in zip(g_theta_rec, g_theta_bf)
        ]
        max_grad_theta_err = float(max(theta_errs))
        grad_u_err = float(rel_err_tensor(g_u_rec, g_u_bf))
        grad_ok = (max_grad_theta_err < 1e-8) and (grad_u_err < 1e-8)

    passed = bool(val_ok and grad_ok)
    return {
        "name": cfg["name"],
        "domain": "static_graph",
        "V": V,
        "num_arcs": int(len(src)),
        "K": K,
        "chi": chi,
        "q": q,
        "d": d,
        "m": m,
        "N_w": N_w_rec,
        "Z_rec": z_rec_val,
        "Z2_rec": z2_rec_val,
        "forall2_rec": None if math.isnan(f2_rec_val) else f2_rec_val,
        "forall2_undefined": math.isnan(f2_rec_val),
        "rel_err_Z": err_z,
        "rel_err_Z2": err_z2,
        "rel_err_forall2": err_f2,
        "consistency_Z2_le_Z": c_z2_le_z,
        "consistency_cauchy_schwarz": c_cauchy,
        "trivial_g1": cfg["trivial_g1"],
        "rel_err_trivial_Z2_eq_Nw": err_trivial if cfg["trivial_g1"] else None,
        "grad_tested": grad_tested,
        "rel_err_grad_Theta_max": max_grad_theta_err,
        "rel_err_grad_U": grad_u_err,
        "passed": passed,
    }


def main():
    t0 = time.perf_counter()
    log_lines = []

    def log(msg: str):
        print(msg, flush=True)
        log_lines.append(msg)

    temporal_cfgs = build_temporal_cases()
    static_cfgs = build_static_graph_cases()

    results = []
    pass_count = 0
    fail_count = 0

    for cfg in temporal_cfgs:
        res = run_temporal_case(cfg)
        results.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        if res["passed"]:
            pass_count += 1
        else:
            fail_count += 1
        f2_str = (
            "undefined(N_w=0)"
            if res["forall2_undefined"]
            else f"{res['forall2_rec']:.6e}"
        )
        grad_str = (
            f"grad_Theta={res['rel_err_grad_Theta_max']:.2e} grad_U={res['rel_err_grad_U']:.2e}"
            if res["grad_tested"]
            else "grad=skip"
        )
        log(
            f"[{status}] {res['name']} | E={res['E']} D={res['D']} K={res['K']} "
            f"chi={res['chi']} q={res['q']} d={res['d']} m={res['m']} | "
            f"N_w={res['N_w']} Z2={res['Z2_rec']:.6e} forall2={f2_str} | "
            f"err_Z2={res['rel_err_Z2']:.2e} err_f2={res['rel_err_forall2']:.2e} | {grad_str}"
        )

    for cfg in static_cfgs:
        res = run_static_graph_case(cfg)
        results.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        if res["passed"]:
            pass_count += 1
        else:
            fail_count += 1
        f2_str = (
            "undefined(N_w=0)"
            if res["forall2_undefined"]
            else f"{res['forall2_rec']:.6e}"
        )
        grad_str = (
            f"grad_Theta={res['rel_err_grad_Theta_max']:.2e} grad_U={res['rel_err_grad_U']:.2e}"
            if res["grad_tested"]
            else "grad=skip"
        )
        log(
            f"[{status}] {res['name']} | V={res['V']} A={res['num_arcs']} K={res['K']} "
            f"chi={res['chi']} q={res['q']} d={res['d']} m={res['m']} | "
            f"N_w={res['N_w']} Z2={res['Z2_rec']:.6e} forall2={f2_str} | "
            f"err_Z2={res['rel_err_Z2']:.2e} err_f2={res['rel_err_forall2']:.2e} | {grad_str}"
        )

    temp_results = [r for r in results if r["domain"] == "temporal"]
    stat_results = [r for r in results if r["domain"] == "static_graph"]

    max_err_z2_temp = max(r["rel_err_Z2"] for r in temp_results)
    max_err_f2_temp = max(r["rel_err_forall2"] for r in temp_results)
    max_err_g_theta_temp = max(
        r["rel_err_grad_Theta_max"] for r in temp_results if r["grad_tested"]
    )
    max_err_g_u_temp = max(
        r["rel_err_grad_U"] for r in temp_results if r["grad_tested"]
    )

    max_err_z2_stat = max(r["rel_err_Z2"] for r in stat_results)
    max_err_f2_stat = max(r["rel_err_forall2"] for r in stat_results)
    max_err_g_theta_stat = max(
        r["rel_err_grad_Theta_max"] for r in stat_results if r["grad_tested"]
    )
    max_err_g_u_stat = max(
        r["rel_err_grad_U"] for r in stat_results if r["grad_tested"]
    )

    elapsed = time.perf_counter() - t0
    max_cuda_mem = (
        int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    )

    log("-" * 80)
    log(
        f"Temporal cases: {len(temp_results)} (grad cases: {sum(1 for r in temp_results if r['grad_tested'])}, "
        f"zero-walk cases: {sum(1 for r in temp_results if r['N_w'] == 0)}, "
        f"trivial G=1 cases: {sum(1 for r in temp_results if r['trivial_g1'])})"
    )
    log(
        f"Temporal max rel errors: Z2={max_err_z2_temp:.3e}, forall2={max_err_f2_temp:.3e}, "
        f"grad_Theta={max_err_g_theta_temp:.3e}, grad_U={max_err_g_u_temp:.3e}"
    )
    log(
        f"Static graph cases: {len(stat_results)} (grad cases: {sum(1 for r in stat_results if r['grad_tested'])})"
    )
    log(
        f"Static graph max rel errors: Z2={max_err_z2_stat:.3e}, forall2={max_err_f2_stat:.3e}, "
        f"grad_Theta={max_err_g_theta_stat:.3e}, grad_U={max_err_g_u_stat:.3e}"
    )
    log(f"Final count: PASS={pass_count} FAIL={fail_count} TOTAL={len(results)} time={elapsed:.2f}s")
    log(f"torch.cuda.max_memory_allocated(): {max_cuda_mem}")

    summary = {
        "pass_count": pass_count,
        "fail_count": fail_count,
        "total_cases": len(results),
        "temporal_cases_count": len(temp_results),
        "temporal_grad_cases_count": sum(1 for r in temp_results if r["grad_tested"]),
        "temporal_zero_nw_cases_count": sum(1 for r in temp_results if r["N_w"] == 0),
        "temporal_trivial_g1_cases_count": sum(1 for r in temp_results if r["trivial_g1"]),
        "static_graph_cases_count": len(stat_results),
        "static_graph_grad_cases_count": sum(1 for r in stat_results if r["grad_tested"]),
        "max_rel_err_Z2_temporal": max_err_z2_temp,
        "max_rel_err_forall2_temporal": max_err_f2_temp,
        "max_rel_err_grad_Theta_temporal": max_err_g_theta_temp,
        "max_rel_err_grad_U_temporal": max_err_g_u_temp,
        "max_rel_err_Z2_static": max_err_z2_stat,
        "max_rel_err_forall2_static": max_err_f2_stat,
        "max_rel_err_grad_Theta_static": max_err_g_theta_stat,
        "max_rel_err_grad_U_static": max_err_g_u_stat,
        "elapsed_sec": elapsed,
        "max_cuda_memory_allocated_bytes": max_cuda_mem,
        "cases": results,
    }

    with open("results_test.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open("p2_test.log", "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
