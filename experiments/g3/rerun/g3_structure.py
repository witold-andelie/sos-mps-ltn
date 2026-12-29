"""G3 Part A: operator Schmidt spectrum vs planted rule structure."""

from __future__ import annotations

import time

import numpy as np
import torch

import g3_common as C
from g3_common import (
    ALL_RULES,
    LAMBDAS,
    RULE_NAMES_HARD,
    SEPARABLE_CUTS,
    auc_score,
    cfg_full,
    cfg_quick,
    ckpt_path,
    dump_json,
    evaluate_trained,
    make_dataset,
    parse_quick,
    save_ckpt,
    setup_script,
    train_model,
)


def condition_iter(cfg):
    for rule in cfg.rules:
        for beta in cfg.betas:
            for ds in cfg.data_seeds:
                for ms in cfg.model_seeds:
                    yield rule, float(beta), int(ds), int(ms)


def print_row(rec: dict) -> None:
    cuts = rec["cuts"]
    bits = [
        f"{rec['rule']:5s}",
        f"beta={rec['beta']:g}",
        f"dseed={rec['data_seed']}",
        f"mseed={rec['model_seed']}",
    ]
    if rec["is_soft"]:
        bits.append(f"mae={rec['test_mae']:.6f}")
    else:
        bits.append(f"acc={rec['test_acc']:.4f}")
        bits.append(f"Gpos={rec['mean_G_pos']:.4f}")
        bits.append(f"Gneg={rec['mean_G_neg']:.4f}")
    print("  ".join(bits), flush=True)
    for k in sorted(cuts):
        c = cuts[k]
        print(
            f"    cut {k}:  S={c['S']:.6f}  p1={c['p1']:.6f}  "
            f"S_w={c['S_w']:.6f}  p1_w={c['p1_w']:.6f}",
            flush=True,
        )


def detector_auc(rows: list[dict], beta: float, weighted: bool) -> dict:
    y = []
    s = []
    keys = []
    for rec in rows:
        if abs(rec["beta"] - beta) > 1e-15:
            continue
        if rec["rule"] not in RULE_NAMES_HARD:
            continue
        for k, c in rec["cuts"].items():
            k = int(k)
            y.append(1 if k in SEPARABLE_CUTS[rec["rule"]] else 0)
            ent = c["S_w"] if weighted else c["S"]
            s.append(-float(ent))
            keys.append((rec["rule"], k, rec["data_seed"], rec["model_seed"]))
    auc = auc_score(np.array(y), np.array(s))
    n_pos = int(np.sum(y))
    n = len(y)
    return {
        "beta": beta,
        "weighted": weighted,
        "auc": auc,
        "n": n,
        "n_pos": n_pos,
        "n_neg": n - n_pos,
        "mean_score_pos": float(np.mean([s[i] for i in range(n) if y[i] == 1])) if n_pos else float("nan"),
        "mean_score_neg": float(np.mean([s[i] for i in range(n) if y[i] == 0])) if n > n_pos else float("nan"),
        "mean_S_pos": float(np.mean([-s[i] for i in range(n) if y[i] == 1])) if n_pos else float("nan"),
        "mean_S_neg": float(np.mean([-s[i] for i in range(n) if y[i] == 0])) if n > n_pos else float("nan"),
    }


def mean_S2_by_lam(rows: list[dict]) -> dict:
    table = {}
    variants = [
        (0.0, False, "beta0_unw"),
        (0.0, True, "beta0_w"),
        (0.03, False, "beta003_unw"),
        (0.03, True, "beta003_w"),
    ]
    lam_rules = [("R1", 0.0), ("L0.25", 0.25), ("L0.5", 0.5), ("L0.75", 0.75), ("R2", 1.0)]
    for beta, weighted, name in variants:
        table[name] = {}
        for rule, lam in lam_rules:
            vals = []
            for rec in rows:
                if rec["rule"] != rule or abs(rec["beta"] - beta) > 1e-15:
                    continue
                c2 = rec["cuts"][2] if 2 in rec["cuts"] else rec["cuts"]["2"]
                vals.append(c2["S_w"] if weighted else c2["S"])
            table[name][str(lam)] = {
                "mean": float(np.mean(vals)) if vals else float("nan"),
                "std": float(np.std(vals)) if vals else float("nan"),
                "n": len(vals),
                "vals": [float(v) for v in vals],
            }
    return table


def mean_S_by_rule_cut(rows: list[dict], beta: float, weighted: bool) -> dict:
    acc: dict = {}
    for rec in rows:
        if rec["rule"] not in RULE_NAMES_HARD:
            continue
        if abs(rec["beta"] - beta) > 1e-15:
            continue
        for k, c in rec["cuts"].items():
            k = int(k)
            key = (rec["rule"], k)
            acc.setdefault(key, [])
            acc[key].append(c["S_w"] if weighted else c["S"])
    out = {}
    for (rule, k), vals in sorted(acc.items()):
        out[f"{rule}_cut{k}"] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "n": len(vals),
        }
    return out


def r4_vs_separable_statement(rows: list[dict], beta: float, weighted: bool) -> dict:
    def mean_of(rule, cut):
        vals = []
        for rec in rows:
            if rec["rule"] != rule or abs(rec["beta"] - beta) > 1e-15:
                continue
            c = rec["cuts"][cut] if cut in rec["cuts"] else rec["cuts"][str(cut)]
            vals.append(c["S_w"] if weighted else c["S"])
        return float(np.mean(vals)) if vals else float("nan"), vals

    sep = {
        "R1_cut2": mean_of("R1", 2),
        "R3_cut1": mean_of("R3", 1),
        "R4p_cut2": mean_of("R4p", 2),
    }
    sep_means = {k: v[0] for k, v in sep.items()}
    smallest_sep = min(sep_means.values())
    r4 = {f"cut{k}": mean_of("R4", k) for k in (1, 2, 3)}
    r4_means = {k: v[0] for k, v in r4.items()}
    r4_all_above = all(m > smallest_sep for m in r4_means.values())
    r4p_cut2 = sep_means["R4p_cut2"]
    return {
        "beta": beta,
        "weighted": weighted,
        "separable_means": sep_means,
        "smallest_separable_mean_S": smallest_sep,
        "R4_means": r4_means,
        "R4_all_cuts_above_smallest_sep": r4_all_above,
        "R4p_cut2_mean_S": r4p_cut2,
        "R4p_cut2_below_smallest_sep_or_near": r4p_cut2 <= smallest_sep + 1e-12,
    }


def main():
    quick = parse_quick()
    cfg = cfg_quick() if quick else cfg_full()
    log = "g3_structure_quick.log" if quick else "g3_structure.log"
    with setup_script(log):
        print("g3_structure.py Part A", flush=True)
        print(f"quick={quick}", flush=True)
        print(
            f"K={cfg.K} d={cfg.d} chi={cfg.chi} q={cfg.q} m={cfg.m} "
            f"steps={cfg.steps} lr={cfg.lr} n_pos={cfg.n_pos} n_test={cfg.n_test_pos}",
            flush=True,
        )
        print(f"rules={list(cfg.rules)}", flush=True)
        print(f"betas={list(cfg.betas)} data_seeds={list(cfg.data_seeds)} "
              f"model_seeds={list(cfg.model_seeds)}", flush=True)
        t_all = time.perf_counter()
        rows = []
        n_cond = sum(1 for _ in condition_iter(cfg))
        done = 0
        for rule, beta, dseed, mseed in condition_iter(cfg):
            done += 1
            print(
                f"\n[{done}/{n_cond}] train rule={rule} beta={beta:g} "
                f"data_seed={dseed} model_seed={mseed}",
                flush=True,
            )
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
            n_hi = int((ds["train_y"] >= 0.5).sum())
            print(
                f"  train N={ds['train_idx'].shape[0]}  n_target>=0.5={n_hi}  "
                f"ymean={float(ds['train_y'].mean()):.4f}",
                flush=True,
            )
            model, hist = train_model(ds, beta, mseed, cfg, verbose=True)
            metrics = evaluate_trained(model, ds, cfg)
            rec = {
                "rule": rule,
                "beta": beta,
                "data_seed": dseed,
                "model_seed": mseed,
                **metrics,
                "train_seconds": hist["train_seconds"],
                "final_loss": hist["final_loss"],
            }
            rec["cuts"] = {int(k): v for k, v in metrics["cuts"].items()}
            print_row(rec)
            print(
                f"    E_agree={metrics['E_agree_maxabs']:.3e}  "
                f"train_s={hist['train_seconds']:.2f}  froE={metrics['fro_E']:.4f}",
                flush=True,
            )
            path = ckpt_path(cfg, rule, beta, dseed, mseed)
            save_ckpt(path, model, ds, beta, mseed, cfg, metrics, hist)
            print(f"    saved {path}", flush=True)
            rows.append(rec)

        print("\n========== DETECTOR AUC (-S_k vs separable cut) ==========", flush=True)
        aucs = []
        for beta in cfg.betas:
            for weighted in (False, True):
                a = detector_auc(rows, float(beta), weighted)
                aucs.append(a)
                tag = "data-weighted" if weighted else "unweighted"
                print(
                    f"beta={beta:g}  {tag:14s}  AUC={a['auc']:.6f}  "
                    f"n={a['n']} pos={a['n_pos']} neg={a['n_neg']}  "
                    f"meanS_sep={a['mean_S_pos']:.6f}  meanS_non={a['mean_S_neg']:.6f}",
                    flush=True,
                )

        print("\n========== mean S_2 vs lam (R1=0, R2=1) ==========", flush=True)
        s2tab = mean_S2_by_lam(rows)
        for name, bylam in s2tab.items():
            print(f"{name}:", flush=True)
            for lam in ["0.0", "0.25", "0.5", "0.75", "1.0"]:
                cell = bylam[lam]
                print(
                    f"  lam={lam:4s}  meanS2={cell['mean']:.6f}  std={cell['std']:.6f}  n={cell['n']}",
                    flush=True,
                )

        print("\n========== mean S_k by rule/cut (hard rules) ==========", flush=True)
        bycut = {}
        for beta in cfg.betas:
            for weighted in (False, True):
                tag = f"beta{beta:g}_{'w' if weighted else 'unw'}"
                bycut[tag] = mean_S_by_rule_cut(rows, float(beta), weighted)
                print(f"{tag}:", flush=True)
                for k, v in bycut[tag].items():
                    print(f"  {k:12s}  meanS={v['mean']:.6f}  std={v['std']:.6f}", flush=True)

        print("\n========== R4 vs separable-cut means ==========", flush=True)
        r4st = []
        for beta in cfg.betas:
            for weighted in (False, True):
                st = r4_vs_separable_statement(rows, float(beta), weighted)
                r4st.append(st)
                tag = "data-weighted" if weighted else "unweighted"
                print(
                    f"beta={beta:g} {tag}: smallest_sep={st['smallest_separable_mean_S']:.6f}  "
                    f"sep={st['separable_means']}  R4={st['R4_means']}  "
                    f"R4_all_above={st['R4_all_cuts_above_smallest_sep']}  "
                    f"R4p_cut2={st['R4p_cut2_mean_S']:.6f}",
                    flush=True,
                )

        dt = time.perf_counter() - t_all
        print(f"\nTOTAL_SECONDS={dt:.2f}", flush=True)
        out = {
            "quick": quick,
            "rows": rows,
            "aucs": aucs,
            "S2_vs_lam": s2tab,
            "mean_S_by_rule_cut": bycut,
            "r4_statements": r4st,
            "total_seconds": dt,
        }
        dump_json("g3_structure_quick_results.json" if quick else "g3_structure_results.json", out)
        print("wrote structure results json", flush=True)


if __name__ == "__main__":
    main()
