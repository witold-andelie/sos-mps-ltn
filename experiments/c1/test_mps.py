"""Brute-force check that Z, the joint, and p(y|x) are exact for G-MPS and N-MPS.

Chain of 6 sites, local dimension 3, random tensors. Prints PASS/FAIL
and the maximum error.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import torch

from mps_core import MPSCore, insert_y
from util import Tee, print_resource_end, set_seed, setup_device

N_SITES = 6
D = 3
CHI = 4
TOL = 1e-8


def brute_psi_np(tensors: list[np.ndarray], s: tuple[int, ...]) -> float:
    v = tensors[0][0, s[0], :]
    for i in range(1, len(tensors)):
        v = v @ tensors[i][:, s[i], :]
    return float(v.reshape(()))


def all_configs(n: int, d: int):
    return itertools.product(range(d), repeat=n)


def check_kind(kind: str, y_site: int, device: torch.device) -> dict:
    set_seed(0)
    dims = [D] * N_SITES
    # For this test every site has d=3, including y.
    model = MPSCore(dims, chi=CHI, kind=kind, y_site=y_site, dtype=torch.float64)
    model.to(device)
    A = [t.detach().cpu().numpy() for t in model.tensors()]

    configs = list(all_configs(N_SITES, D))
    psi = np.array([brute_psi_np(A, s) for s in configs], dtype=np.float64)
    if kind == "born":
        unnorm = psi**2
    else:
        unnorm = psi  # non-negative
        if np.any(unnorm < -1e-15):
            raise RuntimeError("N-MPS amplitude went negative")
    z_brute = float(unnorm.sum())
    joint_brute = unnorm / z_brute

    # Model Z
    logz = model.log_z().detach().cpu().double().item()
    z_model = float(np.exp(logz))
    z_err = abs(z_model - z_brute) / max(z_brute, 1e-30)

    # Joint on a subset (all configs, batched)
    s_t = torch.tensor(configs, dtype=torch.int64, device=device)
    nll = model.joint_nll(s_t).detach().cpu().numpy()
    joint_model = np.exp(-nll)
    joint_err = float(np.max(np.abs(joint_model - joint_brute)))

    # Conditional p(y|x): x = all sites except y_site
    # Group configs
    max_cond = 0.0
    # Check every x
    x_sites = [i for i in range(N_SITES) if i != y_site]
    x_configs = list(all_configs(N_SITES - 1, D))
    x_t = torch.tensor(x_configs, dtype=torch.int64, device=device)
    p_model = model.cond_probs(x_t).detach().cpu().numpy()  # (n_x, D)

    # Brute conditional
    # Map full config -> index
    def idx_of(s):
        k = 0
        for v in s:
            k = k * D + v
        return k

    p_brute = np.zeros((len(x_configs), D), dtype=np.float64)
    for xi, x in enumerate(x_configs):
        uns = []
        for yv in range(D):
            full = list(x)
            full.insert(y_site, yv)
            uns.append(unnorm[idx_of(tuple(full))])
        uns = np.array(uns)
        p_brute[xi] = uns / uns.sum()
    max_cond = float(np.max(np.abs(p_model - p_brute)))

    # Also check amplitudes vs brute psi for a few random x
    amp = model.amplitudes_y(x_t).detach().cpu().numpy()
    amp_err = 0.0
    for xi, x in enumerate(x_configs):
        for yv in range(D):
            full = list(x)
            full.insert(y_site, yv)
            brute = brute_psi_np(A, tuple(full))
            amp_err = max(amp_err, abs(amp[xi, yv] - brute))

    result = {
        "kind": kind,
        "y_site": y_site,
        "z_brute": z_brute,
        "z_model": z_model,
        "z_rel_err": z_err,
        "joint_max_abs_err": joint_err,
        "cond_max_abs_err": max_cond,
        "amp_max_abs_err": float(amp_err),
    }
    result["max_err"] = max(
        z_err, joint_err, max_cond, float(amp_err)
    )
    result["pass"] = result["max_err"] < TOL
    return result


def main() -> int:
    device = setup_device()
    results = []
    overall_pass = True
    max_err = 0.0
    for kind in ("born", "nn"):
        for y_site in (N_SITES - 1, N_SITES // 2):
            r = check_kind(kind, y_site, device)
            results.append(r)
            tag = "PASS" if r["pass"] else "FAIL"
            print(
                f"{tag}  kind={kind:4s} y_site={y_site}  "
                f"Z_rel={r['z_rel_err']:.3e}  joint={r['joint_max_abs_err']:.3e}  "
                f"cond={r['cond_max_abs_err']:.3e}  amp={r['amp_max_abs_err']:.3e}  "
                f"max={r['max_err']:.3e}"
            )
            overall_pass = overall_pass and r["pass"]
            max_err = max(max_err, r["max_err"])

    print(f"Z_brute (last born/end) reference printed above")
    print(f"OVERALL {'PASS' if overall_pass else 'FAIL'}  max_err={max_err:.3e}  tol={TOL}")
    resources = print_resource_end()
    from util import save_json

    save_json(
        "results/test_mps.json",
        {
            "overall_pass": overall_pass,
            "max_err": max_err,
            "tol": TOL,
            "n_sites": N_SITES,
            "d": D,
            "chi": CHI,
            "cases": results,
            "resources": resources,
        },
    )
    return 0 if overall_pass else 1


if __name__ == "__main__":
    Path("results").mkdir(parents=True, exist_ok=True)
    with Tee("results/test_mps.log"):
        sys.exit(main())
