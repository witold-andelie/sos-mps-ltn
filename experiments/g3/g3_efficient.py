"""Optional: operator Schmidt spectra from Gram matrices, no dense E."""

from __future__ import annotations

import time

import torch

import g3_common as C
from g3_common import (
    build_E_from_model,
    efficient_spectrum_at_cut,
    make_form_s,
    parse_quick,
    seed_all,
    setup_script,
    spectrum_at_cut,
    weight_operator,
)


def pad_p(p: torch.Tensor, n: int) -> torch.Tensor:
    p = p.detach().reshape(-1)
    if p.numel() >= n:
        return p[:n]
    z = torch.zeros(n, dtype=torch.float64)
    z[: p.numel()] = p
    return z


def compare_dense_vs_gram(quick: bool) -> dict:
    print("=== dense vs Gram p_j ===", flush=True)
    seed_all(11)
    K, d, chi, q, m = 4, 4, 4, 2, 2
    model = make_form_s(K, d, chi, q, m)
    model.eval()
    with torch.no_grad():
        E = build_E_from_model(model)
        U = torch.randn(30, d, dtype=torch.float64)
        U = U / U.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        rho = (U.T @ U) / U.shape[0]
        rhos = [rho for _ in range(K)]
        Et = weight_operator(E, rhos)
    out = {"unweighted": {}, "weighted": {}}
    for tag, Ed, rho_arg in (
        ("unweighted", E, None),
        ("weighted", Et, rhos),
    ):
        print(f"-- {tag} --", flush=True)
        for cut in range(1, K):
            with torch.no_grad():
                dense = spectrum_at_cut(Ed, K, d, cut)
                gram = efficient_spectrum_at_cut(model, cut, rhos=rho_arg)
            n = min(int(dense["p"].numel()), int(gram["p"].numel()))
            pd = pad_p(dense["p"], n)
            pg = pad_p(gram["p"], n)
            diff = float((pd - pg).abs().max())
            # remaining mass on whichever is longer
            extra_d = float(dense["p"][n:].abs().sum()) if dense["p"].numel() > n else 0.0
            extra_g = float(gram["p"][n:].abs().sum()) if gram["p"].numel() > n else 0.0
            rec = {
                "max_abs_p": diff,
                "extra_dense": extra_d,
                "extra_gram": extra_g,
                "S_dense": float(dense["S"]),
                "S_gram": float(gram["S"]),
                "p1_dense": float(dense["p1"]),
                "p1_gram": float(gram["p1"]),
                "purity_dense": float(dense["purity_nosvd"]),
                "purity_gram": float(gram["purity"]),
            }
            out[tag][cut] = rec
            print(
                f"  cut {cut}: max|dp_j|={diff:.16e}  extra_d={extra_d:.3e} extra_g={extra_g:.3e}  "
                f"S_d={rec['S_dense']:.10f} S_g={rec['S_gram']:.10f}  "
                f"p1_d={rec['p1_dense']:.10f} p1_g={rec['p1_gram']:.10f}",
                flush=True,
            )
    return out


def time_k8(quick: bool) -> dict:
    print("=== timing K=8 d=8 chi=4 q=2 (Gram only) ===", flush=True)
    seed_all(12)
    K, d, chi, q, m = (4, 4, 4, 2, 2) if quick else (8, 8, 4, 2, 2)
    model = make_form_s(K, d, chi, q, m)
    model.eval()
    with torch.no_grad():
        _ = efficient_spectrum_at_cut(model, 1)
        t0 = time.perf_counter()
        specs = []
        nrep = 1 if quick else 3
        for _ in range(nrep):
            specs = [efficient_spectrum_at_cut(model, cut) for cut in range(1, K)]
        dt = (time.perf_counter() - t0) / nrep
    print(f"K={K} d={d} chi={chi} q={q} m={m}", flush=True)
    print(f"seconds_all_cuts (mean of {nrep}) = {dt:.6f}", flush=True)
    for cut, sp in zip(range(1, K), specs):
        print(
            f"  cut {cut}: S={float(sp['S'].detach()):.8f} p1={float(sp['p1'].detach()):.8f} "
            f"purity={float(sp['purity'].detach()):.8f} n_p={int(sp['p'].numel())}",
            flush=True,
        )
    return {
        "K": K,
        "d": d,
        "seconds_all_cuts": dt,
        "S": [float(sp["S"]) for sp in specs],
        "p1": [float(sp["p1"]) for sp in specs],
    }


def main():
    quick = parse_quick()
    log = "g3_efficient_quick.log" if quick else "g3_efficient.log"
    with setup_script(log):
        print(f"g3_efficient.py  quick={quick}", flush=True)
        cmp = compare_dense_vs_gram(quick)
        tim = time_k8(quick)
        maxps = []
        for tag in cmp:
            for cut, rec in cmp[tag].items():
                maxps.append(rec["max_abs_p"])
        print(f"GLOBAL max_abs p_j difference (dense vs Gram) = {max(maxps):.16e}", flush=True)
        out = {"compare": cmp, "timing": tim, "max_abs_p_global": max(maxps)}
        C.dump_json("g3_efficient_quick_results.json" if quick else "g3_efficient_results.json", out)
        print("wrote efficient results json", flush=True)


if __name__ == "__main__":
    main()
