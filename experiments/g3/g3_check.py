"""G3 checks: dense E vs FormS.forward, product operator, purity formula."""

from __future__ import annotations

import g3_common as C

C.torch.set_num_threads(2)
C.torch.set_default_dtype(C.torch.float64)

import torch
from g3_common import (
    FormS,
    build_E_from_model,
    chi_list_for,
    fold_operator,
    G_from_E,
    make_form_s,
    parse_quick,
    purity_from_svd_s,
    purity_from_unfold,
    seed_all,
    setup_script,
    spectrum_at_cut,
    unfold_operator,
)


def random_units(B: int, K: int, d: int) -> list[torch.Tensor]:
    out = []
    for _ in range(K):
        x = torch.randn(B, d, dtype=torch.float64)
        out.append(x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12))
    return out


def check_dense_E_agrees_with_forward(quick: bool) -> dict:
    print("=== 1. Dense E vs FormS.forward ===", flush=True)
    seed_all(0)
    K, d, chi, q, m = 4, 4, 4, 2, 2
    model = make_form_s(K, d, chi, q, m)
    E = build_E_from_model(model)
    B = 8 if quick else 32
    u_list = random_units(B, K, d)
    with torch.no_grad():
        G_model = model.forward(u_list)
        G_E = G_from_E(E, u_list)
        G_lit = model.forward_literal(u_list)
    diff_e = float((G_model - G_E).abs().max())
    diff_lit = float((G_model - G_lit).abs().max())
    print(f"K={K} d={d} chi={chi} q={q} m={m} B={B}", flush=True)
    print(f"max_abs(FormS.forward - wTEw) = {diff_e:.16e}", flush=True)
    print(f"max_abs(FormS.forward - forward_literal) = {diff_lit:.16e}", flush=True)
    print(f"E shape={tuple(E.shape)}  E_fro={float(E.detach().norm()):.12e}  "
          f"E_sym={float((E-E.T).abs().max()):.16e}", flush=True)
    print(f"G_model[:5]={G_model[:5].tolist()}", flush=True)
    print(f"G_E[:5]={G_E[:5].tolist()}", flush=True)
    ok = diff_e < 1e-10
    print(f"PASS={ok}  (need max abs < 1e-10)", flush=True)
    return {"max_abs_E_vs_forward": diff_e, "max_abs_forward_vs_literal": diff_lit, "pass": ok}


def check_unfold_fold() -> dict:
    print("=== unfold/fold identity ===", flush=True)
    seed_all(1)
    K, d = 4, 4
    D = d ** K
    E = torch.randn(D, D, dtype=torch.float64)
    E = 0.5 * (E + E.T)
    maxes = {}
    for cut in range(1, K):
        M = unfold_operator(E, K, d, cut)
        E2 = fold_operator(M, K, d, cut)
        err = float((E - E2).abs().max())
        maxes[cut] = err
        print(f"cut {cut}: unfold+fold max_abs={err:.16e}  M.shape={tuple(M.shape)}", flush=True)
    return maxes


def check_product_operator(quick: bool) -> dict:
    print("=== 2. Product operator E = E_A x E_B ===", flush=True)
    seed_all(2)
    d, chi, q, m = 4, 4, 2, 2
    model_A = FormS(2, d, chi_list_for(2, chi), q, m)
    model_B = FormS(2, d, chi_list_for(2, chi), q, m)
    E_A = build_E_from_model(model_A)
    E_B = build_E_from_model(model_B)
    E = torch.kron(E_A, E_B)
    spec2 = spectrum_at_cut(E, K=4, d=d, cut=2)
    S2 = float(spec2["S"])
    p1 = float(spec2["p1"])
    print(f"entropy S_2 = {S2:.16e}", flush=True)
    print(f"leading p_1 = {p1:.16e}", flush=True)
    print(f"purity_svd={float(spec2['purity_svd']):.16e}  "
          f"purity_nosvd={float(spec2['purity_nosvd']):.16e}", flush=True)
    B = 8 if quick else 32
    u_list = random_units(B, 4, d)
    with torch.no_grad():
        G_A = model_A.forward(u_list[:2])
        G_B = model_B.forward(u_list[2:])
        G_prod = G_A * G_B
        G_E = G_from_E(E, u_list)
    diff = float((G_E - G_prod).abs().max())
    print(f"max_abs(wTEw - G_A*G_B) = {diff:.16e}", flush=True)
    print(f"G_prod[:5]={G_prod[:5].tolist()}", flush=True)
    print(f"G_E[:5]={G_E[:5].tolist()}", flush=True)
    ok_S = S2 < 1e-10
    ok_G = diff < 1e-10
    print(f"PASS_entropy={ok_S}  PASS_G={ok_G}", flush=True)
    return {
        "S2": S2,
        "p1": p1,
        "max_abs_G_vs_product": diff,
        "pass_entropy": ok_S,
        "pass_G": ok_G,
    }


def check_purity_and_grad(quick: bool) -> dict:
    print("=== 3. Purity without SVD + autograd vs finite differences ===", flush=True)
    seed_all(3)
    K, d, chi, q, m = 2, 2, 2, 2, 1
    model = make_form_s(K, d, chi, q, m)
    E = build_E_from_model(model)
    M = unfold_operator(E, K, d, cut=1)
    s = torch.linalg.svdvals(M)
    pur_ns = purity_from_unfold(M)
    pur_s = purity_from_svd_s(s)
    diff_pur = float((pur_ns - pur_s).abs())
    print(f"K={K} d={d} chi={chi} q={q} m={m} cut=1", flush=True)
    print(f"purity_nosvd = {float(pur_ns):.16e}", flush=True)
    print(f"purity_svd    = {float(pur_s):.16e}", flush=True)
    print(f"max_abs(purity_nosvd - purity_svd) = {diff_pur:.16e}", flush=True)

    theta0 = model.Theta[0]
    loss = pur_ns
    g_auto = torch.autograd.grad(loss, theta0, retain_graph=True)[0]
    print(f"autograd grad shape={tuple(g_auto.shape)}  "
          f"grad_fro={float(g_auto.norm()):.12e}", flush=True)

    eps = 1e-7
    flat_auto = g_auto.reshape(-1)
    n = flat_auto.numel()
    n_fd = min(6, n) if quick else min(12, n)
    fd = torch.zeros(n_fd, dtype=torch.float64)
    auto_slice = torch.zeros(n_fd, dtype=torch.float64)
    with torch.no_grad():
        base = theta0.detach().clone()
        for i in range(n_fd):
            e = torch.zeros_like(base).reshape(-1)
            e[i] = eps
            e = e.view_as(base)
            model.Theta[0].copy_(base + e)
            Ep = build_E_from_model(model)
            Mp = unfold_operator(Ep, K, d, cut=1)
            pp = purity_from_unfold(Mp)
            model.Theta[0].copy_(base - e)
            Em = build_E_from_model(model)
            Mm = unfold_operator(Em, K, d, cut=1)
            pm = purity_from_unfold(Mm)
            fd[i] = (pp - pm) / (2.0 * eps)
            auto_slice[i] = flat_auto[i]
            model.Theta[0].copy_(base)
    abs_err = (fd - auto_slice).abs()
    rel = abs_err / auto_slice.abs().clamp_min(1e-16)
    print(f"finite-diff eps={eps}  n_checked={n_fd}", flush=True)
    print(f"fd     = {fd.tolist()}", flush=True)
    print(f"autograd={auto_slice.tolist()}", flush=True)
    print(f"max_abs(fd-auto)={float(abs_err.max()):.16e}", flush=True)
    print(f"median_rel={float(rel.median()):.16e}  max_rel={float(rel.max()):.16e}", flush=True)
    cos = float(
        (fd * auto_slice).sum()
        / (fd.norm().clamp_min(1e-30) * auto_slice.norm().clamp_min(1e-30))
    )
    print(f"cosine(fd, auto) = {cos:.16e}", flush=True)
    ok_pur = diff_pur < 1e-10
    ok_grad = float(abs_err.max()) < 1e-6 or cos > 0.999
    print(f"PASS_purity={ok_pur}  PASS_grad={ok_grad}", flush=True)
    return {
        "purity_nosvd": float(pur_ns),
        "purity_svd": float(pur_s),
        "purity_diff": diff_pur,
        "fd_max_abs": float(abs_err.max()),
        "fd_max_rel": float(rel.max()),
        "fd_cosine": cos,
        "pass_purity": ok_pur,
        "pass_grad": ok_grad,
    }


def main():
    quick = parse_quick()
    log = "g3_check_quick.log" if quick else "g3_check.log"
    with setup_script(log):
        print(f"g3_check.py  quick={quick}", flush=True)
        r1 = check_dense_E_agrees_with_forward(quick)
        uf = check_unfold_fold()
        r2 = check_product_operator(quick)
        r3 = check_purity_and_grad(quick)
        out = {"dense_E": r1, "unfold_fold": uf, "product": r2, "purity": r3}
        C.dump_json("g3_check_results.json", out)
        print("wrote g3_check_results.json", flush=True)
        all_ok = (
            r1["pass"]
            and r2["pass_entropy"]
            and r2["pass_G"]
            and r3["pass_purity"]
            and r3["pass_grad"]
        )
        print(f"ALL_CHECKS_PASS={all_ok}", flush=True)


if __name__ == "__main__":
    main()
