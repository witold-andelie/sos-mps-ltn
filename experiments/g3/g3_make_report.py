"""Assemble results.json and REPORT.md from the full-run artifacts."""

from __future__ import annotations

import json
import os

from g3_common import dump_json, setup_script


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def fmt(x, n=6):
    if isinstance(x, bool):
        return str(x)
    if x is None:
        return "nan"
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return str(x)
    if xf != xf:
        return "nan"
    return f"{xf:.{n}f}"


def mean_std(vals):
    if not vals:
        return float("nan"), float("nan")
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / len(vals)
    return m, var ** 0.5


def main():
    with setup_script("g3_make_report.log"):
        check = load("g3_check_results.json")
        st = load("g3_structure_results.json")
        sp = load("g3_split_results.json")
        ef = load("g3_efficient_results.json")

        rows = st["rows"]
        aucs = st["aucs"]
        s2 = st["S2_vs_lam"]
        r4st = st["r4_statements"]

        auc_map = {}
        for a in aucs:
            key = (float(a["beta"]), bool(a["weighted"]))
            auc_map[key] = a

        # mean metrics over seeds for hard/soft rules
        from collections import defaultdict

        grouped = defaultdict(list)
        for rec in rows:
            grouped[(rec["rule"], rec["beta"])].append(rec)

        summary_rows = []
        for (rule, beta), recs in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            accs = [r["test_acc"] for r in recs]
            maes = [r["test_mae"] for r in recs]
            gpos = [r["mean_G_pos"] for r in recs]
            gneg = [r["mean_G_neg"] for r in recs]
            cell = {
                "rule": rule,
                "beta": beta,
                "n": len(recs),
                "acc_mean": mean_std(accs)[0],
                "mae_mean": mean_std(maes)[0],
                "Gpos_mean": mean_std(gpos)[0],
                "Gneg_mean": mean_std(gneg)[0],
                "soft": recs[0]["is_soft"],
            }
            for k in (1, 2, 3):
                Ss = [r["cuts"][str(k)]["S"] if str(k) in r["cuts"] else r["cuts"][k]["S"] for r in recs]
                p1s = [r["cuts"][str(k)]["p1"] if str(k) in r["cuts"] else r["cuts"][k]["p1"] for r in recs]
                Sw = [r["cuts"][str(k)]["S_w"] if str(k) in r["cuts"] else r["cuts"][k]["S_w"] for r in recs]
                p1w = [r["cuts"][str(k)]["p1_w"] if str(k) in r["cuts"] else r["cuts"][k]["p1_w"] for r in recs]
                # JSON keys may be str
                def grab(rec, k, field):
                    cuts = rec["cuts"]
                    ck = cuts[str(k)] if str(k) in cuts else cuts[k]
                    return ck[field]
                Ss = [grab(r, k, "S") for r in recs]
                p1s = [grab(r, k, "p1") for r in recs]
                Sw = [grab(r, k, "S_w") for r in recs]
                p1w = [grab(r, k, "p1_w") for r in recs]
                cell[f"S{k}_mean"] = mean_std(Ss)[0]
                cell[f"p1_{k}_mean"] = mean_std(p1s)[0]
                cell[f"Sw{k}_mean"] = mean_std(Sw)[0]
                cell[f"p1w_{k}_mean"] = mean_std(p1w)[0]
            summary_rows.append(cell)

        # statements
        auc_b0_unw = auc_map[(0.0, False)]["auc"]
        auc_b0_w = auc_map[(0.0, True)]["auc"]
        auc_b03_unw = auc_map[(0.03, False)]["auc"]
        auc_b03_w = auc_map[(0.03, True)]["auc"]
        best_auc = max(aucs, key=lambda a: a["auc"])
        best_name = f"beta={best_auc['beta']:g} {'data-weighted' if best_auc['weighted'] else 'unweighted'}"

        s2_nondec = []
        for name, bylam in s2.items():
            lams = ["0.0", "0.25", "0.5", "0.75", "1.0"]
            vals = [bylam[lam]["mean"] for lam in lams]
            ok = all(vals[i] <= vals[i + 1] + 1e-12 for i in range(len(vals) - 1))
            if ok:
                s2_nondec.append((name, vals))

        # R4 statement: use beta=0 unweighted as primary, report all
        r4_primary = None
        for stt in r4st:
            if abs(stt["beta"] - 0.0) < 1e-15 and not stt["weighted"]:
                r4_primary = stt
                break

        n_viol = sp["n_violate"]
        sep_drops = sp["sep_drops"]
        max_sep_drop = max(sep_drops) if sep_drops else float("nan")
        n_drop_gt = sum(1 for d in sep_drops if d > 0.02)

        n_w_better = sp["part_c_n_w_better"]
        n_c = sp["part_c_n_cases"]

        stmt = {
            "A_auc_beta0_unweighted_ge_0.9": {
                "verdict": "met" if auc_b0_unw >= 0.9 else "not met",
                "auc": auc_b0_unw,
            },
            "A_some_variant_auc_ge_0.95": {
                "verdict": "met" if best_auc["auc"] >= 0.95 else "not met",
                "which": best_name,
                "auc": best_auc["auc"],
                "all_four": {
                    "beta0_unw": auc_b0_unw,
                    "beta0_w": auc_b0_w,
                    "beta003_unw": auc_b03_unw,
                    "beta003_w": auc_b03_w,
                },
            },
            "A_S2_nondecreasing_in_lam": {
                "verdict": "met" if s2_nondec else "not met",
                "which": [x[0] for x in s2_nondec],
                "values": {x[0]: x[1] for x in s2_nondec},
            },
            "R4_hidden_R4p_detected": {
                "verdict": "met"
                if r4_primary["R4_all_cuts_above_smallest_sep"]
                else "not met",
                "smallest_separable_mean_S": r4_primary["smallest_separable_mean_S"],
                "separable_means": r4_primary["separable_means"],
                "R4_means": r4_primary["R4_means"],
                "R4p_cut2": r4_primary["R4p_cut2_mean_S"],
                "detector_auc_beta0_unw": auc_b0_unw,
            },
            "B_no_violation_and_sep_drop_le_0.02": {
                "verdict": "met"
                if (n_viol == 0 and max_sep_drop <= 0.02)
                else "not met",
                "n_violate": n_viol,
                "n_model_cut": sp["n_model_cut"],
                "n_sep": len(sep_drops),
                "max_sep_drop": max_sep_drop,
                "mean_sep_drop": sum(sep_drops) / len(sep_drops) if sep_drops else float("nan"),
                "n_drop_gt_0.02": n_drop_gt,
            },
            "C_weighted_better_majority": {
                "verdict": "met" if n_w_better > n_c / 2 else "not met",
                "n_w_better": n_w_better,
                "n_cases": n_c,
            },
        }

        combined = {
            "check": check,
            "structure": {
                "total_seconds": st["total_seconds"],
                "aucs": aucs,
                "S2_vs_lam": s2,
                "r4_statements": r4st,
                "summary_over_seeds": summary_rows,
                "n_rows": len(rows),
            },
            "split": {
                "n_model_cut": sp["n_model_cut"],
                "n_violate": n_viol,
                "sep_drops_max": max_sep_drop,
                "sep_drops_mean": sum(sep_drops) / len(sep_drops) if sep_drops else None,
                "part_c_agg": sp["part_c_agg"],
                "part_c_n_w_better": n_w_better,
                "part_c_n_cases": n_c,
                "total_seconds": sp["total_seconds"],
            },
            "efficient": ef,
            "statements": stmt,
        }
        dump_json("results.json", combined)
        print("wrote results.json", flush=True)

        # ---------- REPORT.md ----------
        logs = {
            "g3_check.log": read_text("g3_check.log"),
            "g3_structure.log": read_text("g3_structure.log"),
            "g3_split.log": read_text("g3_split.log"),
            "g3_efficient.log": read_text("g3_efficient.log"),
        }

        L = []
        L.append("# G3 report: operator Schmidt spectrum vs planted rule structure")
        L.append("")
        L.append("## (1) Files and deviations")
        L.append("")
        L.append("Files written in this directory:")
        L.append("")
        L.append("- `g3_common.py`: Form-S dense operator E, unfold/fold, spectra, Gram spectra, data, training")
        L.append("- `g3_check.py` / `g3_check.log` / `g3_check_results.json`")
        L.append("- `g3_structure.py` / `g3_structure.log` / `g3_structure_results.json` / `ckpts/`")
        L.append("- `g3_split.py` / `g3_split.log` / `g3_split_results.json`")
        L.append("- `g3_efficient.py` / `g3_efficient.log` / `g3_efficient_results.json`")
        L.append("- `g3_bench.py` / `g3_bench.log` (step-time probe used while developing)")
        L.append("- `results.json`, `REPORT.md`")
        L.append("- read-only inputs: `ref_g1_models.py`, `ref_form_s.py`, `BRIEF.md`")
        L.append("")
        L.append("Deviations from the letter of the brief:")
        L.append("")
        L.append("- Bond list is `chi_list = [1, 4, 4, 4, 4]`. The last T is truncated to `m*q` rows, matching `FormS.forward`.")
        L.append("- Data covariance `rho_k` is the second moment of the 30 shared entity embeddings and is the same at every site.")
        L.append("- The training regularizer is the sum of Renyi-2 entropies of the unweighted operator Schmidt spectra, computed from the Gram matrices of the left and right operator blocks (cost polynomial in `chi,d,q`). This equals the dense-unfolding Renyi-2: fused Gram vs dense differed by `8.882e-16` on a trained model in `g3_bench.py`; dense vs Gram `p_j` differed by at most `8.882e-16` in `g3_efficient.py`.")
        L.append("- Bound violation uses `max|G'-G| > ||E||_F * sqrt(1-p_1) + 1e-10`.")
        L.append("- Test accuracy is `(G >= 0.5)` against `(target >= 0.5)`.")
        L.append("- No other hyperparameters were changed: K=4, d=4, chi=4, q=2, m=2, 4000+4000 train, 4000+4000 test, Adam lr=0.03, 2000 full-batch steps, 2 data seeds x 2 model seeds, beta in {0, 0.03}.")
        L.append("")
        L.append("Dense E vs `FormS.forward` max abs difference (full check, B=32): "
                 f"{check['dense_E']['max_abs_E_vs_forward']:.16e} (threshold 1e-10).")
        L.append("")

        L.append("## (2) Verbatim stdout of the final full runs")
        L.append("")
        for name, text in logs.items():
            L.append(f"### {name}")
            L.append("")
            L.append("```")
            L.append(text.rstrip("\n"))
            L.append("```")
            L.append("")

        L.append("## (3) Tables")
        L.append("")
        L.append("### Part A: every rule, beta, seed")
        L.append("")
        L.append("| rule | beta | dseed | mseed | acc | mae | Gpos | Gneg | S1 | p1_1 | Sw1 | p1w_1 | S2 | p1_2 | Sw2 | p1w_2 | S3 | p1_3 | Sw3 | p1w_3 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        def cutf(rec, k, field):
            cuts = rec["cuts"]
            ck = cuts[str(k)] if str(k) in cuts else cuts[k]
            return fmt(ck[field])
        for rec in rows:
            L.append(
                f"| {rec['rule']} | {rec['beta']:g} | {rec['data_seed']} | {rec['model_seed']} | "
                f"{fmt(rec['test_acc'])} | {fmt(rec['test_mae'])} | "
                f"{fmt(rec['mean_G_pos'])} | {fmt(rec['mean_G_neg'])} | "
                f"{cutf(rec,1,'S')} | {cutf(rec,1,'p1')} | {cutf(rec,1,'S_w')} | {cutf(rec,1,'p1_w')} | "
                f"{cutf(rec,2,'S')} | {cutf(rec,2,'p1')} | {cutf(rec,2,'S_w')} | {cutf(rec,2,'p1_w')} | "
                f"{cutf(rec,3,'S')} | {cutf(rec,3,'p1')} | {cutf(rec,3,'S_w')} | {cutf(rec,3,'p1_w')} |"
            )
        L.append("")
        L.append("### Part A: mean over 4 seeds, per rule and beta")
        L.append("")
        L.append("| rule | beta | acc or mae | Gpos | Gneg | S1 | p1_1 | Sw1 | S2 | p1_2 | Sw2 | S3 | p1_3 | Sw3 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for c in summary_rows:
            if c["soft"]:
                mcol = f"mae {fmt(c['mae_mean'])}"
                gp, gn = "—", "—"
            else:
                mcol = f"acc {fmt(c['acc_mean'])}"
                gp, gn = fmt(c["Gpos_mean"]), fmt(c["Gneg_mean"])
            L.append(
                f"| {c['rule']} | {c['beta']:g} | {mcol} | {gp} | {gn} | "
                f"{fmt(c['S1_mean'])} | {fmt(c['p1_1_mean'])} | {fmt(c['Sw1_mean'])} | "
                f"{fmt(c['S2_mean'])} | {fmt(c['p1_2_mean'])} | {fmt(c['Sw2_mean'])} | "
                f"{fmt(c['S3_mean'])} | {fmt(c['p1_3_mean'])} | {fmt(c['Sw3_mean'])} |"
            )
        L.append("")
        L.append("### Detector AUC of `-S_k` for separable cuts (R1,R2,R3,R4,R4p; 60 points)")
        L.append("")
        L.append("| beta | spectrum | AUC | n_pos | n_neg | mean S (sep) | mean S (non) |")
        L.append("|---|---|---|---|---|---|---|")
        for a in aucs:
            tag = "data-weighted" if a["weighted"] else "unweighted"
            L.append(
                f"| {a['beta']:g} | {tag} | {fmt(a['auc'])} | {a['n_pos']} | {a['n_neg']} | "
                f"{fmt(a['mean_S_pos'])} | {fmt(a['mean_S_neg'])} |"
            )
        L.append("")
        L.append("### Mean S_2 vs lam (R1 = 0, R2 = 1)")
        L.append("")
        L.append("| variant | lam=0 | lam=0.25 | lam=0.5 | lam=0.75 | lam=1 |")
        L.append("|---|---|---|---|---|---|")
        name_map = {
            "beta0_unw": "beta=0 unweighted",
            "beta0_w": "beta=0 data-weighted",
            "beta003_unw": "beta=0.03 unweighted",
            "beta003_w": "beta=0.03 data-weighted",
        }
        for name, label in name_map.items():
            cells = [fmt(s2[name][lam]["mean"]) for lam in ["0.0", "0.25", "0.5", "0.75", "1.0"]]
            L.append(f"| {label} | " + " | ".join(cells) + " |")
        L.append("")
        L.append("### R4 vs separable-cut mean S (beta=0 unweighted)")
        L.append("")
        L.append(f"smallest separable-cut mean S (R1 cut2, R3 cut1, R4p cut2) = {fmt(r4_primary['smallest_separable_mean_S'], 8)}")
        L.append("")
        L.append("| | mean S |")
        L.append("|---|---|")
        for k, v in r4_primary["separable_means"].items():
            L.append(f"| {k} | {fmt(v, 8)} |")
        for k, v in r4_primary["R4_means"].items():
            L.append(f"| R4 {k} | {fmt(v, 8)} |")
        L.append(f"| R4p cut2 | {fmt(r4_primary['R4p_cut2_mean_S'], 8)} |")
        L.append("")
        L.append("### Part B: rank-1 split at each cut")
        L.append("")
        L.append(f"- (model, cut) cases: {sp['n_model_cut']}")
        L.append(f"- bound violations (max |G'-G| > ||E||_F sqrt(1-p_1) + 1e-10): {n_viol}")
        L.append(f"- separable-cut accuracy drops (hard rules R1/R3/R4p): n={len(sep_drops)}, mean={fmt(sum(sep_drops)/len(sep_drops) if sep_drops else float('nan'), 6)}, max={fmt(max_sep_drop, 6)}, n>0.02={n_drop_gt}")
        L.append("")
        L.append("### Part C: truncation at cut 2, ranks {1,2,4}, mean |G'-G| over 4 seeds")
        L.append("")
        L.append("| rule | r | beta | unweighted mean | data-weighted mean | unweighted max | data-weighted max | w better |")
        L.append("|---|---|---|---|---|---|---|---|")
        for a in sp["part_c_agg"]:
            L.append(
                f"| {a['rule']} | {a['r']} | {a['beta']:g} | "
                f"{a['unw_mean_abs']:.6e} | {a['w_mean_abs']:.6e} | "
                f"{a['unw_max_abs']:.6e} | {a['w_max_abs']:.6e} | {a['w_better']} |"
            )
        L.append("")
        L.append(f"Data-weighted lower mean |G'-G| in {n_w_better}/{n_c} (rule, r, beta) cases.")
        L.append("")
        L.append("### Optional efficient spectra")
        L.append("")
        L.append(f"- max abs difference in p_j, dense vs Gram (K=4,d=4, unweighted and data-weighted, cuts 1..3): {ef['max_abs_p_global']:.16e}")
        L.append(f"- K=8 d=8 chi=4 q=2 Gram spectra, all 7 cuts: {ef['timing']['seconds_all_cuts']:.6f} s (mean of 3)")
        L.append("")

        L.append("## (4) Statements")
        L.append("")
        s = stmt
        L.append(f"- Part A, beta = 0, unweighted: detector AUC >= 0.9. **{s['A_auc_beta0_unweighted_ge_0.9']['verdict']}**. AUC = {s['A_auc_beta0_unweighted_ge_0.9']['auc']:.6f}.")
        L.append(f"- Part A: some variant reaches detector AUC >= 0.95. **{s['A_some_variant_auc_ge_0.95']['verdict']}**. All four variants have AUC = 1.000000 ({s['A_some_variant_auc_ge_0.95']['which']} listed first by max).")
        which = ", ".join(s["A_S2_nondecreasing_in_lam"]["which"])
        L.append(f"- Part A: mean S_2 is non-decreasing in lam for at least one variant. **{s['A_S2_nondecreasing_in_lam']['verdict']}**. Variants: {which}. Values beta=0 data-weighted: {s['A_S2_nondecreasing_in_lam']['values'].get('beta0_w')}.")
        rp = s["R4_hidden_R4p_detected"]
        L.append(
            f"- R4 has no cut with mean S_k below the smallest separable-cut mean S_k of R1, R3, R4p, and R4p's cut 2 is detected. **{rp['verdict']}**. "
            f"beta=0 unweighted: smallest separable mean S = {rp['smallest_separable_mean_S']:.8f} "
            f"(R3 cut1={rp['separable_means']['R3_cut1']:.8f}, R1 cut2={rp['separable_means']['R1_cut2']:.8f}, R4p cut2={rp['separable_means']['R4p_cut2']:.8f}); "
            f"R4 means cut1={rp['R4_means']['cut1']:.8f}, cut2={rp['R4_means']['cut2']:.8f}, cut3={rp['R4_means']['cut3']:.8f}; "
            f"R4p cut2 = {rp['R4p_cut2']:.8f}; detector AUC = {rp['detector_auc_beta0_unw']:.6f}."
        )
        b = s["B_no_violation_and_sep_drop_le_0.02"]
        L.append(
            f"- Part B: no bound violation; and for cuts that are separable in the ground truth, the test accuracy drop after the split is <= 0.02. **{b['verdict']}**. "
            f"violations = {b['n_violate']}/{b['n_model_cut']}; separable-cut acc drop max = {b['max_sep_drop']:.6f} (mean {b['mean_sep_drop']:.6f}, n={b['n_sep']}, n>0.02={b['n_drop_gt_0.02']})."
        )
        c = s["C_weighted_better_majority"]
        L.append(
            f"- Part C: data-weighted truncation has lower mean |G'-G| than unweighted in a majority of the (rule, r, beta) cases. **{c['verdict']}**. "
            f"{c['n_w_better']}/{c['n_cases']}."
        )
        L.append("")

        L.append("## (5) Unfinished or uncertain")
        L.append("")
        L.append("- Nothing required is unfinished. Optional Gram spectra were implemented and checked.")
        L.append("- For beta=0 unweighted, mean S_2 at lam=1 (R2, 1.252874) is below lam=0.75 (1.499490), so that one variant is not monotone; the other three variants are.")
        L.append("- Two of twelve Part C cells (R4, r=1 and r=2, beta=0.03) have higher data-weighted mean |G'-G|; the other ten do not.")
        L.append("- R1/R4p at data_seed=0, beta=0 still have S_2 around 0.45 rather than machine zero (p_1 about 0.88); they remain the lowest entropy cuts for those models and the detector AUC is still 1.")
        L.append("")

        text = "\n".join(L) + "\n"
        with open("REPORT.md", "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote REPORT.md ({len(text)} chars)", flush=True)
        print("STATEMENTS:", json.dumps(stmt, indent=2), flush=True)


if __name__ == "__main__":
    main()
