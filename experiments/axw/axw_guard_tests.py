"""Coordinator tests (round E, 2026-11-17) of the recursion-only guarded axioms (paper Remark "Guarded quantifiers
over walks"): values and gradients against brute-force walk enumeration, in float64 and float32.

Recursion-only route: with marked edges E_g (here the laundering edges), the walks outside S are the walks of the
graph without E_g. From the walk count N, Z1 = sum G (forward-backward) and Z2 = sum G^2 (two-copy recursion) on the
full graph and on the graph without E_g:
    r2 = Z2_M / N_M,   r1 = [(N - 2 Z1 + Z2) - (N_M - 2 Z1_M + Z2_M)] / (N - N_M),   A = 1 - sqrt(r + EPS).
r1 is a difference of two large sums when S is a small share of the walks; float32 loses accuracy there.

Part A: random small temporal graphs, random Form S predicate, values and gradients (U and all parameters) against
        brute force, float64 and float32.
Part B: first 800,000 AML training edges, checkpoint runs/exact_s0, values and gradients of Sat w.r.t. the predicate
        parameters and the edge embeddings, float32 and float64 recursion against float64 enumeration of S
        (axw_core.exact_axioms).
Part C: full AML training graph, the five exact checkpoints, float32 values against the brute-force values of
        verify_bf.json (float64 values were checked in axw_guard_recursion.out).
Run from experiments/axw (GPU for B, C): python axw_guard_tests.py [A] [B] [C]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from aml_walks import TemporalWalkIndex, forward_backward
from axw_core import D_DEFAULT, EPS, K_DEFAULT, enumerate_S, exact_axioms
from axw_test import grad_rel_err, make_random_temporal_graph, rel_err
from g4a2_common import WalkClassifier, load_aml_npz
from p2_walks import forward_p2
from ref_g1_models import FormS, normalize_rows

K = K_DEFAULT
results = {}


def guarded_by_recursion(model, U, src, dst, t, label, D, device, chunk=100_000):
    """A1, A2, Sat, r1, r2 by recursions on the full graph and on the graph without marked edges (differentiable)."""
    keep = np.flatnonzero(label == 0)
    idx_all = TemporalWalkIndex(src, dst, t, D, device=device)
    idx_M = TemporalWalkIndex(src[keep], dst[keep], t[keep], D, device=device)
    Z2, N = forward_p2(model, U, idx_all, chunk_size=chunk)
    Z1, _ = forward_backward(model, U, idx_all, chunk_size=chunk)
    U_M = U[torch.as_tensor(keep, device=U.device)]
    Z2m, Nm = forward_p2(model, U_M, idx_M, chunk_size=chunk)
    Z1m, _ = forward_backward(model, U_M, idx_M, chunk_size=chunk)
    N, Nm = int(N), int(Nm)
    r1 = ((N - 2 * Z1 + Z2) - (Nm - 2 * Z1m + Z2m)) / (N - Nm)
    r2 = Z2m / Nm
    A1 = 1 - torch.sqrt(r1.clamp_min(0) + EPS)
    A2 = 1 - torch.sqrt(r2.clamp_min(0) + EPS)
    return {"r1": r1, "r2": r2, "A1": A1, "A2": A2, "Sat": (A1 + A2) / 2, "N": N, "N_M": Nm}


def part_a():
    print("Part A: random small graphs, recursion-only vs brute force", flush=True)
    rng = np.random.default_rng(20261117)
    cfgs = [dict(E=E, D=D, pos_frac=pf, chi=chi, q=q, d=4, m=m)
            for E, D, pf in ((40, 3.0, 0.1), (80, 5.0, 0.05), (120, math.inf, 0.05), (200, 4.0, 0.02),
                             (300, 6.0, 0.01), (400, 3.0, 0.005))
            for chi, q, m in ((2, 1, 1), (3, 2, 2))]
    rows = []
    for i, c in enumerate(cfgs):
        src, dst, t, label, walks_np = make_random_temporal_graph(rng, c["E"], c["D"], c["pos_frac"], K=K, min_walks=6)
        torch.manual_seed(500 + i)
        U0 = normalize_rows(torch.randn((c["E"], c["d"]), dtype=torch.float64))
        base = FormS(K=K, d=c["d"], chi_list=[1] + [c["chi"]] * K, q=c["q"], m=c["m"]).double()
        # brute force, float64
        m_bf = FormS(K=K, d=c["d"], chi_list=[1] + [c["chi"]] * K, q=c["q"], m=c["m"]).double()
        m_bf.load_state_dict(base.state_dict())
        U_bf = U0.clone().requires_grad_(True)
        w = torch.from_numpy(walks_np)
        inS = torch.from_numpy(np.any(label[walks_np] > 0, axis=1))
        g = m_bf([U_bf[w[:, k]] for k in range(K)])
        A1b = 1 - torch.sqrt(((1 - g[inS]) ** 2).mean() + EPS)
        A2b = 1 - torch.sqrt((g[~inS] ** 2).mean() + EPS)
        Satb = (A1b + A2b) / 2
        Satb.backward()
        ref = {"A1": A1b.item(), "A2": A2b.item(), "Sat": Satb.item()}
        row = {"case": i, **{k: (str(v) if isinstance(v, float) and math.isinf(v) else v) for k, v in c.items()},
               "N_w": int(walks_np.shape[0]), "n_S": int(inS.sum())}
        for dtype, tag in ((torch.float64, "f64"), (torch.float32, "f32")):
            m_r = FormS(K=K, d=c["d"], chi_list=[1] + [c["chi"]] * K, q=c["q"], m=c["m"]).double()
            m_r.load_state_dict(base.state_dict())
            m_r = m_r.to(dtype)
            U_r = U0.clone().to(dtype).requires_grad_(True)
            res = guarded_by_recursion(m_r, U_r, src, dst, t, label, c["D"], "cpu", chunk=64)
            res["Sat"].backward()
            row[f"{tag}_val_err"] = max(rel_err(res[k].item(), ref[k]) for k in ("A1", "A2", "Sat"))
            ge = [grad_rel_err(U_r.grad.double(), U_bf.grad)]
            ge += [grad_rel_err(p.grad.double(), pb.grad) for p, pb in zip(m_r.parameters(), m_bf.parameters())]
            row[f"{tag}_grad_err"] = max(ge)
            row["counts_ok"] = res["N"] == row["N_w"] and res["N"] - res["N_M"] == row["n_S"]
        ok = row["counts_ok"] and row["f64_val_err"] < 1e-10 and row["f64_grad_err"] < 1e-8
        row["pass_f64"] = ok
        rows.append(row)
        print(f"  [{'PASS' if ok else 'FAIL'}] case {i:02d} E={c['E']} D={c['D']} share_S={row['n_S'] / row['N_w']:.3f} "
              f"chi={c['chi']} q={c['q']}  f64 val {row['f64_val_err']:.1e} grad {row['f64_grad_err']:.1e} | "
              f"f32 val {row['f32_val_err']:.1e} grad {row['f32_grad_err']:.1e}", flush=True)
    results["A"] = rows
    print(f"Part A: {sum(r['pass_f64'] for r in rows)}/{len(rows)} PASS (float64: values < 1e-10, gradients < 1e-8); "
          f"float32 worst value {max(r['f32_val_err'] for r in rows):.1e}, gradient {max(r['f32_grad_err'] for r in rows):.1e}",
          flush=True)


def load_model(name, dev, feat_dim):
    ck = torch.load(f"runs/{name}/ckpt.pt", map_location=dev, weights_only=False)
    model = WalkClassifier(feat_dim=feat_dim, mode="exact", K=K).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def part_b(n_edges=800_000):
    print(f"Part B: first {n_edges:,} AML training edges, checkpoint exact_s0", flush=True)
    dev = torch.device("cuda")
    data = load_aml_npz()
    src, dst, t, lab = (data[k][:n_edges] for k in ("src", "dst", "t", "label"))
    X = torch.from_numpy(data["X_edge"][:n_edges]).to(dev, torch.float32)
    model = load_model("exact_s0", dev, X.shape[1])
    with torch.no_grad():
        U0 = model.encode_all(X, chunk_size=500_000).to(torch.float64)
    W64 = model.W.to(torch.float64)
    sd = {k: v.clone() for k, v in W64.state_dict().items()}
    # reference: enumeration of S (axw_core.exact_axioms), float64
    W64.load_state_dict(sd)
    U_ref = U0.clone().requires_grad_(True)
    idx = TemporalWalkIndex(src, dst, t, D_DEFAULT, device=dev)
    S = enumerate_S(idx, lab, K=K)
    ref = exact_axioms(W64, U_ref, idx, S, chunk_size=100_000)
    W64.zero_grad()
    ref["Sat"].backward()
    g_ref = [U_ref.grad.clone()] + [p.grad.clone() for p in W64.parameters()]
    vals_ref = {k: ref[k].item() for k in ("A1", "A2", "Sat")}
    out = {"edges": n_edges, "N_w": int(ref["N_w"]), "n_S": int(ref["n_S"]), "ref": vals_ref}
    for dtype, tag in ((torch.float64, "f64"), (torch.float32, "f32")):
        Wd = model.W.to(dtype)
        Wd.load_state_dict({k: v.to(dtype) for k, v in sd.items()})
        Wd.zero_grad()
        U_r = U0.clone().to(dtype).requires_grad_(True)
        res = guarded_by_recursion(Wd, U_r, src, dst, t, lab, D_DEFAULT, dev)
        res["Sat"].backward()
        g = [U_r.grad.double()] + [p.grad.double() for p in Wd.parameters()]
        out[tag] = {"val_abs_err": max(abs(res[k].item() - vals_ref[k]) for k in vals_ref),
                    "grad_rel_err": max(grad_rel_err(a, b) for a, b in zip(g, g_ref)),
                    "n_S_by_difference": res["N"] - res["N_M"]}
        print(f"  {tag}: N_w={res['N']:,} |S| by difference={res['N'] - res['N_M']:,} (enumeration {out['n_S']:,})  "
              f"max |value error| {out[tag]['val_abs_err']:.1e}  max gradient rel. error {out[tag]['grad_rel_err']:.1e}",
              flush=True)
        torch.cuda.empty_cache()
    results["B"] = out


def part_c():
    print("Part C: full training graph, float32 recursion-only values vs brute force (verify_bf.json)", flush=True)
    dev = torch.device("cuda")
    data = load_aml_npz()
    n = data["n_train"]
    src, dst, t, lab = (data[k][:n] for k in ("src", "dst", "t", "label"))
    X = torch.from_numpy(data["X_edge"][:n]).to(dev, torch.float32)
    bf = json.load(open("verify_bf.json"))["runs"]
    out = {}
    for s in range(5):
        name = f"exact_s{s}"
        model = load_model(name, dev, X.shape[1])
        with torch.no_grad():
            U = model.encode_all(X, chunk_size=500_000)
            res = guarded_by_recursion(model.W, U, src, dst, t, lab, D_DEFAULT, dev)
        err = {k: abs(res[k].item() - bf[name][k]) for k in ("A1", "A2", "Sat")}
        out[name] = err
        print(f"  {name} float32: |error| A1 {err['A1']:.1e}  A2 {err['A2']:.1e}  Sat {err['Sat']:.1e}", flush=True)
        del model, U
        torch.cuda.empty_cache()
    results["C"] = out


if __name__ == "__main__":
    parts = sys.argv[1:] or ["A", "B", "C"]
    for p in parts:
        {"A": part_a, "B": part_b, "C": part_c}[p]()
    prev = json.load(open("guard_tests.json")) if Path("guard_tests.json").exists() else {}
    prev.update(results)   # parts not rerun are kept
    with open("guard_tests.json", "w", encoding="utf-8") as f:
        json.dump(prev, f, indent=1, default=str)
