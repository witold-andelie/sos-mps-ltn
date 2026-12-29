"""G3 Parts B and C: split error of rank-1 cuts, and truncation criteria."""

from __future__ import annotations

import os
import time

import numpy as np
import torch

import g3_common as C
from g3_common import (
    G_from_E_indexed,
    RULE_NAMES_HARD,
    SEPARABLE_CUTS,
    accuracy_from_G,
    build_E_from_model,
    cfg_full,
    cfg_quick,
    ckpt_path,
    dump_json,
    eval_G,
    evaluate_trained,
    fold_operator,
    load_ckpt,
    make_dataset,
    parse_quick,
    rank1_approx_E,
    save_ckpt,
    setup_script,
    train_model,
    truncate_E_rank,
    truncate_unfold,
    unfold_operator,
    unweight_truncated,
    weight_operator,
)


def ensure_ckpt(cfg, rule, beta, dseed, mseed, retrain_if_missing=True):
    path = ckpt_path(cfg, rule, beta, dseed, mseed)
    if os.path.isfile(path):
        return load_ckpt(path)
    if not retrain_if_missing:
        raise FileNotFoundError(path)
    print(f"  missing {path}, retraining", flush=True)
    ds = make_dataset(
        rule,
        dseed,
        n_ent=cfg.n_ent,
        d=cfg.d,
        n_classes=cfg.n_classes,
        per_class=cfg.per_class,
        noise=cfg.noise,
        n_pos=cfg.n_pos,
        n_neg=cfg.n_neg,
        n_test_pos=cfg.n_test_pos,
        n_test_neg=cfg.n_test_neg,
        K=cfg.K,
    )
    model, hist = train_model(ds, beta, mseed, cfg, verbose=True)
    metrics = evaluate_trained(model, ds, cfg)
    save_ckpt(path, model, ds, beta, mseed, cfg, metrics, hist)
    return load_ckpt(path)


def part_b_one(model, ds, cfg, beta, mseed) -> list[dict]:
    U = ds["U"]
    idx = ds["test_idx"]
    y = ds["test_y"]
    K, d = cfg.K, cfg.d
    with torch.no_grad():
        E = build_E_from_model(model)
        G = eval_G(model, U, idx)
        acc0 = accuracy_from_G(G, y)
        fro = float(E.norm())
        recs = []
        for cut in range(1, K):
            E1, spec = rank1_approx_E(E, K, d, cut)
            Gp = G_from_E_indexed(E1, U, idx)
            err = (Gp - G).abs()
            mean_err = float(err.mean())
            max_err = float(err.max())
            acc1 = accuracy_from_G(Gp, y)
            p1 = float(spec["p1"])
            bound = fro * float(np.sqrt(max(1.0 - p1, 0.0)))
            drop = acc0 - acc1
            viol = max_err > bound + 1e-10
            rec = {
                "rule": ds["rule"],
                "beta": float(beta),
                "data_seed": ds["data_seed"],
                "model_seed": int(mseed),
                "cut": cut,
                "mean_abs": mean_err,
                "max_abs": max_err,
                "acc_before": acc0,
                "acc_after": acc1,
                "acc_drop": drop,
                "p1": p1,
                "S": float(spec["S"]),
                "fro_E": fro,
                "bound": bound,
                "violate": bool(viol),
                "separable": cut in SEPARABLE_CUTS.get(ds["rule"], set()),
                "is_soft": bool(ds["is_soft"]),
            }
            recs.append(rec)
            print(
                f"  {ds['rule']:5s} beta={beta:g} d{ds['data_seed']} m{mseed} cut={cut}  "
                f"mean|dG|={mean_err:.6e}  max|dG|={max_err:.6e}  bound={bound:.6e}  "
                f"viol={viol}  acc {acc0:.4f}->{acc1:.4f} drop={drop:.4f}  "
                f"p1={p1:.6f} sep={rec['separable']}",
                flush=True,
            )
        return recs


def part_c_one(model, ds, cfg, beta, mseed) -> list[dict]:
    if ds["rule"] not in ("R2", "R4"):
        return []
    U = ds["U"]
    idx = ds["test_idx"]
    K, d = cfg.K, cfg.d
    cut = 2
    recs = []
    with torch.no_grad():
        E = build_E_from_model(model)
        G = eval_G(model, U, idx)
        rhos = [ds["rho"] for _ in range(K)]
        Et = weight_operator(E, rhos)
        for r in (1, 2, 4):
            Eu = truncate_E_rank(E, K, d, cut, r)
            Gu = G_from_E_indexed(Eu, U, idx)
            err_u = (Gu - G).abs()
            Mt = unfold_operator(Et, K, d, cut)
            Mt_r = truncate_unfold(Mt, r)
            Et_r = fold_operator(Mt_r, K, d, cut)
            Ew = unweight_truncated(Et_r, rhos, eps=1e-6)
            Gw = G_from_E_indexed(Ew, U, idx)
            err_w = (Gw - G).abs()
            rec = {
                "rule": ds["rule"],
                "beta": float(beta),
                "data_seed": ds["data_seed"],
                "model_seed": int(mseed),
                "cut": cut,
                "r": r,
                "unw_mean_abs": float(err_u.mean()),
                "unw_max_abs": float(err_u.max()),
                "w_mean_abs": float(err_w.mean()),
                "w_max_abs": float(err_w.max()),
                "w_better_mean": float(err_w.mean()) < float(err_u.mean()),
            }
            recs.append(rec)
            print(
                f"  C {ds['rule']} beta={beta:g} d{ds['data_seed']} m{mseed} r={r}  "
                f"unw mean={rec['unw_mean_abs']:.6e} max={rec['unw_max_abs']:.6e}  "
                f"w mean={rec['w_mean_abs']:.6e} max={rec['w_max_abs']:.6e}  "
                f"w_better={rec['w_better_mean']}",
                flush=True,
            )
    return recs


def main():
    quick = parse_quick()
    cfg = cfg_quick() if quick else cfg_full()
    log = "g3_split_quick.log" if quick else "g3_split.log"
    with setup_script(log):
        print("g3_split.py Parts B and C", flush=True)
        print(f"quick={quick} ckpt_dir={cfg.ckpt_dir}", flush=True)
        t0 = time.perf_counter()
        b_rows = []
        c_rows = []
        n_cond = (
            len(cfg.rules) * len(cfg.betas) * len(cfg.data_seeds) * len(cfg.model_seeds)
        )
        done = 0
        for rule in cfg.rules:
            for beta in cfg.betas:
                for dseed in cfg.data_seeds:
                    for mseed in cfg.model_seeds:
                        done += 1
                        print(
                            f"\n[{done}/{n_cond}] {rule} beta={float(beta):g} "
                            f"dseed={dseed} mseed={mseed}",
                            flush=True,
                        )
                        model, ds, meta = ensure_ckpt(
                            cfg, rule, float(beta), int(dseed), int(mseed)
                        )
                        b_rows.extend(part_b_one(model, ds, cfg, float(beta), int(mseed)))
                        c_rows.extend(part_c_one(model, ds, cfg, float(beta), int(mseed)))

        n_b = len(b_rows)
        n_viol = sum(1 for r in b_rows if r["violate"])
        print("\n========== PART B SUMMARY ==========", flush=True)
        print(f"n_(model,cut)={n_b}  n_violate={n_viol}", flush=True)

        sep_drops = [r["acc_drop"] for r in b_rows if r["separable"] and not r["is_soft"]]
        if sep_drops:
            print(
                f"separable-cut acc_drop: n={len(sep_drops)}  "
                f"mean={float(np.mean(sep_drops)):.6f}  "
                f"max={float(np.max(sep_drops)):.6f}  "
                f"n_drop>0.02={int(np.sum(np.array(sep_drops) > 0.02))}",
                flush=True,
            )
            for r in b_rows:
                if r["separable"] and not r["is_soft"]:
                    print(
                        f"  sep {r['rule']} beta={r['beta']:g} cut={r['cut']} "
                        f"d{r['data_seed']} m{r['model_seed']}  "
                        f"drop={r['acc_drop']:.6f}  acc {r['acc_before']:.4f}->{r['acc_after']:.4f}  "
                        f"max|dG|={r['max_abs']:.4e} p1={r['p1']:.6f}",
                        flush=True,
                    )
        else:
            print("no separable-cut hard-rule cases in this run", flush=True)

        print("\n========== PART C SUMMARY (mean over seeds) ==========", flush=True)
        from collections import defaultdict

        grp = defaultdict(list)
        for r in c_rows:
            grp[(r["rule"], r["r"], r["beta"])].append(r)
        c_agg = []
        n_w_better = 0
        n_cases = 0
        for key in sorted(grp.keys(), key=lambda x: (x[0], x[2], x[1])):
            recs = grp[key]
            rule, rnk, beta = key
            unw_m = float(np.mean([x["unw_mean_abs"] for x in recs]))
            w_m = float(np.mean([x["w_mean_abs"] for x in recs]))
            unw_max = float(np.max([x["unw_max_abs"] for x in recs]))
            w_max = float(np.max([x["w_max_abs"] for x in recs]))
            better = w_m < unw_m
            n_cases += 1
            n_w_better += int(better)
            agg = {
                "rule": rule,
                "r": rnk,
                "beta": beta,
                "unw_mean_abs": unw_m,
                "w_mean_abs": w_m,
                "unw_max_abs": unw_max,
                "w_max_abs": w_max,
                "w_better": better,
                "n": len(recs),
            }
            c_agg.append(agg)
            print(
                f"  {rule} r={rnk} beta={beta:g}  "
                f"unw_mean|dG|={unw_m:.6e}  w_mean|dG|={w_m:.6e}  "
                f"unw_max={unw_max:.6e}  w_max={w_max:.6e}  w_better={better} n={len(recs)}",
                flush=True,
            )
        print(
            f"Part C: data-weighted lower mean|dG| in {n_w_better}/{n_cases} (rule,r,beta) cases",
            flush=True,
        )

        dt = time.perf_counter() - t0
        print(f"\nTOTAL_SECONDS={dt:.2f}", flush=True)
        out = {
            "quick": quick,
            "part_b": b_rows,
            "n_model_cut": n_b,
            "n_violate": n_viol,
            "sep_drops": sep_drops,
            "part_c": c_rows,
            "part_c_agg": c_agg,
            "part_c_n_w_better": n_w_better,
            "part_c_n_cases": n_cases,
            "total_seconds": dt,
        }
        dump_json("g3_split_quick_results.json" if quick else "g3_split_results.json", out)
        print("wrote split results json", flush=True)


if __name__ == "__main__":
    main()
