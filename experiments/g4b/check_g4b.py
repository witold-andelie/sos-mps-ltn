"""Correctness checks: FormS vs ref, quadratic 1-vs-all, Gram vs dense."""
from __future__ import annotations

import argparse
import os
import sys

import torch

torch.set_num_threads(4)

from kg_common import (  # noqa: E402
    Tee,
    build_E_from_T4,
    efficient_spectrum_at_cut_T4,
    print_cuda_mem,
    seed_all,
    spectrum_from_unfold,
    unfold_operator,
    weight_operator,
)
from kg_models import FormN, FormS, NCP, SplitFormS, chi_list_sites, normalize_rows  # noqa: E402
from ref_g1_models import FormS as RefFormS  # noqa: E402


def _unit(B, d, device, dtype):
    x = torch.randn(B, d, device=device, dtype=dtype)
    return normalize_rows(x)


def check_ref_forward(device, dtype):
    seed_all(0)
    K, d, chi, q, m = 3, 4, 4, 2, 2
    chi_list = [1, chi, chi, chi]
    ref = RefFormS(K, d, chi_list, q, m).to(device=device, dtype=dtype)
    ours = FormS(K, [d] * K, chi_list, q, m).to(device=device, dtype=dtype)
    with torch.no_grad():
        for p, qth in zip(ours.Theta, ref.Theta):
            p.copy_(qth)
    u_list = [_unit(7, d, device, dtype) for _ in range(K)]
    with torch.no_grad():
        g_ref = ref.forward(u_list)
        g_ours = ours.forward(u_list)
    err = (g_ref - g_ours).abs().max().item()
    print(f"ref FormS.forward vs ours: maxabs={err:.3e}  Gmean={g_ours.mean().item():.4f}")
    assert err < 1e-6, err
    return err


def check_quadratic(device, dtype, n_sites=4, d_rel=4, d=4):
    seed_all(1)
    chi, q, m = 4, 2, 2
    d_list = [d_rel] + [d] * (n_sites - 1)
    model = FormS(n_sites, d_list, chi_list_sites(n_sites, chi), q, m).to(device=device, dtype=dtype)
    B = 5
    u_list = [_unit(B, d_list[k], device, dtype) for k in range(n_sites)]
    with torch.no_grad():
        g_fwd = model.forward(u_list)
        T4s = model.get_T4_list()
        maxerr = 0.0
        for site in range(n_sites):
            cand = u_list[site]
            # pad to a fake table containing the batch vectors plus random extras
            extra = _unit(8, d_list[site], device, dtype)
            table = torch.cat([cand, extra], dim=0)
            scores = model.score_all_site_from_T4(T4s, u_list, site, table)
            g_quad = scores[torch.arange(B, device=device), torch.arange(B, device=device)]
            err = (g_fwd - g_quad).abs().max().item()
            maxerr = max(maxerr, err)
            # also a replaced vector
            u2 = [u.clone() for u in u_list]
            u2[site] = extra[:B]
            g2 = model.forward_from_T4(T4s, u2)
            g2q = scores[torch.arange(B, device=device), B + torch.arange(B, device=device)]
            err2 = (g2 - g2q).abs().max().item()
            maxerr = max(maxerr, err2)
            print(f"  site {site}: fwd-vs-quad maxabs={err:.3e} replaced={err2:.3e}")
    print(f"quadratic vs forward n_sites={n_sites} maxabs={maxerr:.3e}")
    assert maxerr < 1e-5, maxerr
    return maxerr


def check_gram_dense(device):
    seed_all(2)
    dtype = torch.float64
    K, d, chi, q, m = 3, 4, 3, 2, 2
    model = FormS(K, [d] * K, chi_list_sites(K, chi), q, m).to(device=device, dtype=dtype)
    T4s = [t.detach() for t in model.get_T4_list()]
    E = build_E_from_T4(T4s)
    v = _unit(1, d, device, dtype)[0]
    rho0 = torch.outer(v, v)
    I = torch.eye(d, dtype=dtype, device=device)
    print("dense E shape", tuple(E.shape), "fro", float(E.norm()))
    for cut in range(1, K):
        Md = unfold_operator(E, K, d, cut)
        sd = spectrum_from_unfold(Md)
        sg = efficient_spectrum_at_cut_T4(T4s, cut, rhos=None)
        eS = abs(float(sd["S"] - sg["S"]))
        e2 = abs(float(sd["renyi2"] - sg["renyi2"]))
        print(f"  unweighted cut={cut} dS={eS:.3e} dS2={e2:.3e} S={float(sg['S']):.6f} S2={float(sg['renyi2']):.6f}")
        assert eS < 1e-8 and e2 < 1e-8, (eS, e2)
        rhos_g = [rho0 if k == 0 else None for k in range(K)]
        rhos_d = [rho0 if k == 0 else I for k in range(K)]
        Ew = weight_operator(E, rhos_d)
        sdw = spectrum_from_unfold(unfold_operator(Ew, K, d, cut))
        sgw = efficient_spectrum_at_cut_T4(T4s, cut, rhos=rhos_g)
        eS = abs(float(sdw["S"] - sgw["S"]))
        e2 = abs(float(sdw["renyi2"] - sgw["renyi2"]))
        print(f"  weighted  cut={cut} dS={eS:.3e} dS2={e2:.3e} S={float(sgw['S']):.6f} S2={float(sgw['renyi2']):.6f}")
        assert eS < 1e-8 and e2 < 1e-8, (eS, e2)
    print("gram vs dense: ok")


def check_formn_ncp_split(device, dtype):
    seed_all(3)
    n_sites, d, chi = 4, 6, 5
    fn = FormN(n_sites, [d] * n_sites, chi).to(device=device, dtype=dtype)
    B = 4
    u_list = [_unit(B, d, device, dtype) for _ in range(n_sites)]
    with torch.no_grad():
        g = fn.forward(u_list)
        for site in range(n_sites):
            table = torch.cat([u_list[site], _unit(3, d, device, dtype)], dim=0)
            sc = fn.score_all_site(u_list, site, table)
            gq = sc[torch.arange(B, device=device), torch.arange(B, device=device)]
            err = (g - gq).abs().max().item()
            print(f"  FormN site {site} fwd-vs-all maxabs={err:.3e}")
            assert err < 1e-5, err
    ncp = NCP(n_ent=11, n_rel=3, K=3, rank=8).to(device=device, dtype=dtype)
    rel = torch.randint(0, 3, (B,), device=device)
    ents = torch.randint(0, 11, (B, 3), device=device)
    with torch.no_grad():
        gt = ncp.score_true(rel, ents)
        for pos in range(3):
            sc = ncp.score_all_pos(rel, ents, pos)
            gq = sc[torch.arange(B, device=device), ents[:, pos]]
            err = (gt - gq).abs().max().item()
            print(f"  n-CP pos {pos} true-vs-all maxabs={err:.3e}")
            assert err < 1e-5, err
    spl = SplitFormS(n_ent=9, n_rel=3, K=3, d=5, d_r=4, chi=4, q=2, m=2, cut=1).to(
        device=device, dtype=dtype
    )
    rel = torch.randint(0, 3, (B,), device=device)
    ents = torch.randint(0, 9, (B, 3), device=device)
    with torch.no_grad():
        gt = spl.score_true(rel, ents)
        for pos in range(3):
            sc = spl.score_all_pos(rel, ents, pos)
            gq = sc[torch.arange(B, device=device), ents[:, pos]]
            err = (gt - gq).abs().max().item()
            print(f"  split pos {pos} true-vs-all maxabs={err:.3e}")
            assert err < 1e-5, err
    print("FormN / n-CP / split: ok")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    log = "check_g4b_quick.log" if args.quick else "check_g4b.log"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with Tee(log):
        print(f"check_g4b device={device} quick={args.quick}")
        check_ref_forward(device, torch.float32)
        check_ref_forward(torch.device("cpu"), torch.float64)
        check_quadratic(device, torch.float32, n_sites=3, d_rel=4, d=4)
        check_quadratic(device, torch.float32, n_sites=4, d_rel=16, d=8)
        check_gram_dense(torch.device("cpu"))
        check_formn_ncp_split(device, torch.float32)
        print("ALL CHECKS PASSED")
        print_cuda_mem()


if __name__ == "__main__":
    main()
