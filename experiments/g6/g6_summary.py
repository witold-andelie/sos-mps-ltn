import argparse
import csv
import glob
import json
import os
import shutil
import sys

import numpy as np
from scipy.stats import t as student_t


def discover_result_files(quick: bool, directory: str = ".") -> list[str]:
    pattern = os.path.join(directory, "results_g6_*.json")
    files = sorted(glob.glob(pattern))
    if quick:
        return [f for f in files if os.path.basename(f).startswith("results_g6_quick_")]
    return [f for f in files if not os.path.basename(f).startswith("results_g6_quick_")]


def primary_test_metrics(res: dict) -> dict:
    tm = res["test_metrics"]
    if res.get("mode") == "sampled" and isinstance(tm, dict) and "exact_eval" in tm:
        return tm["exact_eval"]
    return tm


def sampled_eval_metrics(res: dict) -> dict | None:
    tm = res.get("test_metrics")
    if res.get("mode") == "sampled" and isinstance(tm, dict) and "sampled_eval" in tm:
        return tm["sampled_eval"]
    return None


def mean_sd(values: list[float]) -> dict:
    xs = np.asarray(values, dtype=np.float64)
    n = int(xs.size)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None}
    mean = float(xs.mean())
    sd = float(xs.std(ddof=1)) if n >= 2 else None
    return {"n": n, "mean": mean, "sd": sd}


def mean_sd_ci(values: list[float], confidence: float = 0.95) -> dict:
    out = mean_sd(values)
    n = out["n"]
    if n < 2 or out["sd"] is None:
        out["ci95"] = None
        return out
    sem = out["sd"] / np.sqrt(n)
    lo, hi = student_t.interval(confidence, n - 1, loc=out["mean"], scale=sem)
    out["ci95"] = [float(lo), float(hi)]
    return out


def load_results(files: list[str]) -> list[dict]:
    rows = []
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            res = json.load(f)
        res["_path"] = path
        rows.append(res)
    return rows


def mode_key(res: dict) -> str:
    if res.get("mode") == "sampled":
        s = res.get("S")
        return f"sampled_S{s}" if s is not None else "sampled"
    return str(res.get("mode"))


def summarise_mode(runs: list[dict]) -> dict:
    seeds = sorted(int(r["seed"]) for r in runs)
    f1s, prs, rocs, bests, step_times, train_times = [], [], [], [], [], []
    sampled_f1s, sampled_prs, sampled_rocs = [], [], []
    stop_reasons: dict[str, int] = {}
    stop_by_seed = {}
    per_seed = []
    for r in runs:
        tm = primary_test_metrics(r)
        sm = sampled_eval_metrics(r)
        seed = int(r["seed"])
        rec = {
            "seed": seed,
            "f1": float(tm["f1"]),
            "precision": float(tm["precision"]),
            "recall": float(tm["recall"]),
            "pr_auc": float(tm["pr_auc"]),
            "roc_auc": float(tm["roc_auc"]),
            "best_step": int(r["best_step"]),
            "stop_reason": r.get("stop_reason"),
            "mean_step_time_s": float(r.get("mean_step_time_s", 0.0)),
            "total_train_time_s": float(r.get("train_loop_time_s", r.get("total_time_s", 0.0))),
            "init_hash": r.get("init_hash"),
            "encoder_pred_hash": r.get("encoder_pred_hash"),
        }
        if sm is not None:
            rec["sampled_eval"] = {
                "f1": float(sm["f1"]),
                "precision": float(sm["precision"]),
                "recall": float(sm["recall"]),
                "pr_auc": float(sm["pr_auc"]),
                "roc_auc": float(sm["roc_auc"]),
            }
            sampled_f1s.append(float(sm["f1"]))
            sampled_prs.append(float(sm["pr_auc"]))
            sampled_rocs.append(float(sm["roc_auc"]))
        per_seed.append(rec)
        f1s.append(rec["f1"])
        prs.append(rec["pr_auc"])
        rocs.append(rec["roc_auc"])
        bests.append(float(rec["best_step"]))
        step_times.append(rec["mean_step_time_s"])
        train_times.append(rec["total_train_time_s"])
        reason = rec["stop_reason"] or "unknown"
        stop_reasons[reason] = stop_reasons.get(reason, 0) + 1
        stop_by_seed[str(seed)] = reason

    out = {
        "n_seeds": len(runs),
        "seeds": seeds,
        "f1": mean_sd(f1s),
        "pr_auc": mean_sd(prs),
        "roc_auc": mean_sd(rocs),
        "best_step": mean_sd(bests),
        "mean_step_time_s": mean_sd(step_times),
        "total_train_time_s": mean_sd(train_times),
        "stop_reasons": stop_reasons,
        "stop_reason_by_seed": stop_by_seed,
        "per_seed": per_seed,
    }
    if sampled_f1s:
        out["sampled_eval"] = {
            "f1": mean_sd(sampled_f1s),
            "pr_auc": mean_sd(sampled_prs),
            "roc_auc": mean_sd(sampled_rocs),
        }
    return out


def paired_exact_minus_sampled(by_mode: dict) -> dict:
    exact_runs = {int(p["seed"]): p for p in by_mode.get("exact", {}).get("per_seed", [])}
    sampled_key = None
    for key in by_mode:
        if key == "sampled" or key.startswith("sampled_"):
            sampled_key = key
            break
    if sampled_key is None:
        return {"n": 0, "seeds": [], "per_seed": [], "f1": mean_sd_ci([]), "pr_auc": mean_sd_ci([])}
    sampled_runs = {int(p["seed"]): p for p in by_mode[sampled_key]["per_seed"]}
    common = sorted(set(exact_runs) & set(sampled_runs))
    per_seed = []
    f1_diffs, pr_diffs = [], []
    f1_diffs_sampled_eval, pr_diffs_sampled_eval = [], []
    for seed in common:
        e = exact_runs[seed]
        s = sampled_runs[seed]
        f1_d = float(e["f1"] - s["f1"])
        pr_d = float(e["pr_auc"] - s["pr_auc"])
        rec = {
            "seed": seed,
            "f1_exact": e["f1"],
            "f1_sampled": s["f1"],
            "f1_diff": f1_d,
            "pr_auc_exact": e["pr_auc"],
            "pr_auc_sampled": s["pr_auc"],
            "pr_auc_diff": pr_d,
        }
        if "sampled_eval" in s:
            f1_ds = float(e["f1"] - s["sampled_eval"]["f1"])
            pr_ds = float(e["pr_auc"] - s["sampled_eval"]["pr_auc"])
            rec["f1_sampled_eval"] = s["sampled_eval"]["f1"]
            rec["f1_diff_sampled_eval"] = f1_ds
            rec["pr_auc_sampled_eval"] = s["sampled_eval"]["pr_auc"]
            rec["pr_auc_diff_sampled_eval"] = pr_ds
            f1_diffs_sampled_eval.append(f1_ds)
            pr_diffs_sampled_eval.append(pr_ds)
        per_seed.append(rec)
        f1_diffs.append(f1_d)
        pr_diffs.append(pr_d)
    out = {
        "n": len(common),
        "seeds": common,
        "sampled_mode_key": sampled_key,
        "note": "exact minus sampled; sampled test metrics are exact_eval unless noted",
        "per_seed": per_seed,
        "f1": mean_sd_ci(f1_diffs),
        "pr_auc": mean_sd_ci(pr_diffs),
    }
    if f1_diffs_sampled_eval:
        out["f1_sampled_eval"] = mean_sd_ci(f1_diffs_sampled_eval)
        out["pr_auc_sampled_eval"] = mean_sd_ci(pr_diffs_sampled_eval)
    return out


def write_curves_csv(runs: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "seed", "step", "train_loss", "val_pr_auc"])
        for r in sorted(runs, key=lambda x: (mode_key(x), int(x["seed"]))):
            mode = mode_key(r)
            seed = int(r["seed"])
            val_by_step = {}
            for row in r.get("val_curve") or []:
                val_by_step[int(row["step"])] = row.get("val_pr_auc")
            train_curve = r.get("train_curve") or []
            if train_curve:
                for row in train_curve:
                    step = int(row["step"])
                    val = val_by_step.get(step, "")
                    w.writerow([mode, seed, step, row.get("loss", ""), val])
            else:
                for row in r.get("val_curve") or []:
                    w.writerow(
                        [mode, seed, int(row["step"]), row.get("train_loss", ""), row.get("val_pr_auc", "")]
                    )


def fmt_mean_sd(stat: dict, digits: int = 6) -> str:
    if not stat or stat.get("mean") is None:
        return "n/a"
    mean = stat["mean"]
    sd = stat.get("sd")
    if sd is None:
        return f"{mean:.{digits}f} (n={stat['n']}, sd undefined)"
    return f"{mean:.{digits}f} ± {sd:.{digits}f} (n={stat['n']})"


def fmt_ci(stat: dict, digits: int = 6) -> str:
    if not stat or stat.get("ci95") is None:
        return "n/a"
    lo, hi = stat["ci95"]
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def write_markdown(summary: dict, path: str) -> None:
    lines = []
    lines.append("# G6 summary: exact vs count-weighted sampled walk marginals")
    lines.append("")
    lines.append("Primary sampled test metrics are **exact** test-time marginals (`exact_eval`).")
    lines.append("Native sampled test-time metrics are listed separately when present.")
    lines.append("")
    lines.append("## Per mode")
    lines.append("")
    for mode, block in summary["by_mode"].items():
        lines.append(f"### {mode}")
        lines.append("")
        lines.append(f"- n seeds: {block['n_seeds']} {block['seeds']}")
        lines.append(f"- test F1: {fmt_mean_sd(block['f1'])}")
        lines.append(f"- test PR-AUC: {fmt_mean_sd(block['pr_auc'])}")
        lines.append(f"- test ROC-AUC: {fmt_mean_sd(block['roc_auc'])}")
        lines.append(f"- best step: {fmt_mean_sd(block['best_step'], digits=2)}")
        lines.append(f"- stop reasons: {block['stop_reasons']}")
        lines.append(f"- mean step time (s): {fmt_mean_sd(block['mean_step_time_s'], digits=4)}")
        lines.append(f"- total train time (s): {fmt_mean_sd(block['total_train_time_s'], digits=4)}")
        if "sampled_eval" in block:
            se = block["sampled_eval"]
            lines.append(f"- sampled-eval test F1: {fmt_mean_sd(se['f1'])}")
            lines.append(f"- sampled-eval test PR-AUC: {fmt_mean_sd(se['pr_auc'])}")
            lines.append(f"- sampled-eval test ROC-AUC: {fmt_mean_sd(se['roc_auc'])}")
        lines.append("")
        lines.append("| seed | F1 | precision | recall | PR-AUC | ROC-AUC | best step | stop |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for p in block["per_seed"]:
            lines.append(
                f"| {p['seed']} | {p['f1']:.6f} | {p['precision']:.6f} | {p['recall']:.6f} | "
                f"{p['pr_auc']:.6f} | {p['roc_auc']:.6f} | {p['best_step']} | {p['stop_reason']} |"
            )
        lines.append("")
    paired = summary["paired_exact_minus_sampled"]
    lines.append("## Paired exact minus sampled")
    lines.append("")
    lines.append(f"- seeds present in both: {paired['seeds']}")
    lines.append(f"- F1 difference mean ± sd: {fmt_mean_sd(paired['f1'])}")
    lines.append(f"- F1 difference 95% t CI: {fmt_ci(paired['f1'])}")
    lines.append(f"- PR-AUC difference mean ± sd: {fmt_mean_sd(paired['pr_auc'])}")
    lines.append(f"- PR-AUC difference 95% t CI: {fmt_ci(paired['pr_auc'])}")
    if "f1_sampled_eval" in paired:
        lines.append(
            f"- F1 difference vs sampled-eval: {fmt_mean_sd(paired['f1_sampled_eval'])}, "
            f"CI {fmt_ci(paired['f1_sampled_eval'])}"
        )
        lines.append(
            f"- PR-AUC difference vs sampled-eval: {fmt_mean_sd(paired['pr_auc_sampled_eval'])}, "
            f"CI {fmt_ci(paired['pr_auc_sampled_eval'])}"
        )
    lines.append("")
    if paired["per_seed"]:
        lines.append("| seed | F1 exact | F1 sampled | F1 diff | PR-AUC exact | PR-AUC sampled | PR-AUC diff |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for p in paired["per_seed"]:
            lines.append(
                f"| {p['seed']} | {p['f1_exact']:.6f} | {p['f1_sampled']:.6f} | {p['f1_diff']:.6f} | "
                f"{p['pr_auc_exact']:.6f} | {p['pr_auc_sampled']:.6f} | {p['pr_auc_diff']:.6f} |"
            )
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def build_summary(runs: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for r in runs:
        grouped.setdefault(mode_key(r), []).append(r)
    by_mode = {k: summarise_mode(v) for k, v in sorted(grouped.items())}
    return {
        "n_files": len(runs),
        "by_mode": by_mode,
        "paired_exact_minus_sampled": paired_exact_minus_sampled(by_mode),
    }


def run_summary(files: list[str], out_json: str, out_md: str, out_csv: str) -> dict:
    runs = load_results(files)
    summary = build_summary(runs)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    write_markdown(summary, out_md)
    write_curves_csv(runs, out_csv)
    return summary


def _assert_close(name: str, got, expected, rtol=1e-12, atol=1e-12):
    if expected is None:
        if got is not None:
            raise AssertionError(f"{name}: expected None, got {got}")
        return
    if got is None:
        raise AssertionError(f"{name}: expected {expected}, got None")
    if not np.isclose(got, expected, rtol=rtol, atol=atol):
        raise AssertionError(f"{name}: got {got}, expected {expected}")


def _synth_run(mode, seed, f1, pr_auc, roc_auc, best_step, stop_reason, sampled_eval=None):
    tm = {
        "threshold": 0.5,
        "val_f1": 0.1,
        "f1": f1,
        "precision": f1 / 2.0,
        "recall": 0.25,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
    }
    if mode == "sampled":
        se = sampled_eval or tm
        test_metrics = {"sampled_eval": dict(se), "exact_eval": dict(tm)}
    else:
        test_metrics = tm
    return {
        "mode": mode,
        "S": 8 if mode == "sampled" else None,
        "seed": seed,
        "quick": False,
        "best_step": best_step,
        "stop_reason": stop_reason,
        "mean_step_time_s": 1.0 * (seed + 1),
        "train_loop_time_s": 10.0 * (seed + 1),
        "init_hash": 1.0,
        "encoder_pred_hash": 0.5,
        "train_curve": [
            {"step": 1, "loss": 2.0 - 0.1 * seed, "step_s": 0.1},
            {"step": 2, "loss": 1.5 - 0.1 * seed, "step_s": 0.1},
        ],
        "val_curve": [
            {"step": 2, "val_loss": 1.2, "val_pr_auc": pr_auc / 2.0, "val_f1": 0.05, "eval_s": 0.2}
        ],
        "test_metrics": test_metrics,
    }


def selftest() -> None:
    tmp = "._g6_selftest"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)

    # Hand-chosen values; expected statistics computed by hand below.
    exact0 = _synth_run("exact", 0, f1=0.40, pr_auc=0.30, roc_auc=0.80, best_step=10, stop_reason="patience")
    exact1 = _synth_run("exact", 1, f1=0.50, pr_auc=0.40, roc_auc=0.90, best_step=20, stop_reason="max_steps")
    samp0 = _synth_run(
        "sampled",
        0,
        f1=0.30,
        pr_auc=0.20,
        roc_auc=0.70,
        best_step=12,
        stop_reason="patience",
        sampled_eval={
            "threshold": 0.5,
            "val_f1": 0.1,
            "f1": 0.28,
            "precision": 0.14,
            "recall": 0.25,
            "pr_auc": 0.18,
            "roc_auc": 0.68,
        },
    )
    samp1 = _synth_run(
        "sampled",
        1,
        f1=0.44,
        pr_auc=0.36,
        roc_auc=0.88,
        best_step=18,
        stop_reason="max_steps",
        sampled_eval={
            "threshold": 0.5,
            "val_f1": 0.1,
            "f1": 0.42,
            "precision": 0.21,
            "recall": 0.25,
            "pr_auc": 0.34,
            "roc_auc": 0.86,
        },
    )
    norule0 = _synth_run("norule", 0, f1=0.22, pr_auc=0.11, roc_auc=0.60, best_step=8, stop_reason="patience")

    names = {
        "results_g6_exact_seed0.json": exact0,
        "results_g6_exact_seed1.json": exact1,
        "results_g6_sampled_S8_seed0.json": samp0,
        "results_g6_sampled_S8_seed1.json": samp1,
        "results_g6_norule_seed0.json": norule0,
    }
    paths = []
    for name, payload in names.items():
        p = os.path.join(tmp, name)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        paths.append(p)

    try:
        summary = run_summary(
            paths,
            os.path.join(tmp, "summary_g6.json"),
            os.path.join(tmp, "summary_g6.md"),
            os.path.join(tmp, "curves_g6.csv"),
        )
        exact = summary["by_mode"]["exact"]
        sampled = summary["by_mode"]["sampled_S8"]
        norule = summary["by_mode"]["norule"]
        paired = summary["paired_exact_minus_sampled"]

        # exact F1: 0.40, 0.50 -> mean 0.45, unbiased sd sqrt(0.005)
        _assert_close("exact.n", exact["n_seeds"], 2)
        _assert_close("exact.f1.mean", exact["f1"]["mean"], 0.45)
        _assert_close("exact.f1.sd", exact["f1"]["sd"], np.sqrt(0.005))
        _assert_close("exact.pr.mean", exact["pr_auc"]["mean"], 0.35)
        _assert_close("exact.pr.sd", exact["pr_auc"]["sd"], np.sqrt(0.005))
        _assert_close("exact.roc.mean", exact["roc_auc"]["mean"], 0.85)
        _assert_close("exact.roc.sd", exact["roc_auc"]["sd"], np.sqrt(0.005))
        _assert_close("exact.best.mean", exact["best_step"]["mean"], 15.0)
        _assert_close("exact.best.sd", exact["best_step"]["sd"], np.sqrt(50.0))
        assert exact["stop_reasons"] == {"patience": 1, "max_steps": 1}, exact["stop_reasons"]
        _assert_close("exact.step_time.mean", exact["mean_step_time_s"]["mean"], 1.5)
        _assert_close("exact.train_time.mean", exact["total_train_time_s"]["mean"], 15.0)

        # sampled exact_eval F1 0.30, 0.44 -> mean 0.37, sd sqrt(((0.30-0.37)^2+(0.44-0.37)^2)/1)=sqrt(0.0098)
        _assert_close("sampled.f1.mean", sampled["f1"]["mean"], 0.37)
        _assert_close("sampled.f1.sd", sampled["f1"]["sd"], np.sqrt(0.0098))
        _assert_close("sampled.pr.mean", sampled["pr_auc"]["mean"], 0.28)
        _assert_close("sampled.pr.sd", sampled["pr_auc"]["sd"], np.sqrt(0.0128))
        _assert_close("sampled.sampled_eval.f1.mean", sampled["sampled_eval"]["f1"]["mean"], 0.35)
        _assert_close("sampled.sampled_eval.f1.sd", sampled["sampled_eval"]["f1"]["sd"], np.sqrt(0.0098))

        # norule n=1: sd undefined
        _assert_close("norule.n", norule["n_seeds"], 1)
        _assert_close("norule.f1.mean", norule["f1"]["mean"], 0.22)
        _assert_close("norule.f1.sd", norule["f1"]["sd"], None)

        # paired exact - sampled exact_eval
        # F1 diffs: 0.40-0.30=0.10, 0.50-0.44=0.06 -> mean 0.08, sd sqrt(0.0008)
        _assert_close("paired.n", paired["n"], 2)
        _assert_close("paired.f1.mean", paired["f1"]["mean"], 0.08)
        _assert_close("paired.f1.sd", paired["f1"]["sd"], np.sqrt(0.0008))
        # PR diffs: 0.30-0.20=0.10, 0.40-0.36=0.04 -> mean 0.07, sd sqrt(0.0018)
        _assert_close("paired.pr.mean", paired["pr_auc"]["mean"], 0.07)
        _assert_close("paired.pr.sd", paired["pr_auc"]["sd"], np.sqrt(0.0018))

        tcrit = float(student_t.ppf(0.975, 1))  # 12.706204736432095...
        f1_half = tcrit * (np.sqrt(0.0008) / np.sqrt(2.0))
        pr_half = tcrit * (np.sqrt(0.0018) / np.sqrt(2.0))
        _assert_close("paired.f1.ci.lo", paired["f1"]["ci95"][0], 0.08 - f1_half)
        _assert_close("paired.f1.ci.hi", paired["f1"]["ci95"][1], 0.08 + f1_half)
        _assert_close("paired.pr.ci.lo", paired["pr_auc"]["ci95"][0], 0.07 - pr_half)
        _assert_close("paired.pr.ci.hi", paired["pr_auc"]["ci95"][1], 0.07 + pr_half)

        # paired vs sampled_eval: F1 0.40-0.28=0.12, 0.50-0.42=0.08 -> mean 0.10, sd sqrt(0.0008)
        _assert_close("paired.f1_se.mean", paired["f1_sampled_eval"]["mean"], 0.10)
        _assert_close("paired.f1_se.sd", paired["f1_sampled_eval"]["sd"], np.sqrt(0.0008))
        # PR 0.30-0.18=0.12, 0.40-0.34=0.06 -> mean 0.09, sd sqrt(0.0018)
        _assert_close("paired.pr_se.mean", paired["pr_auc_sampled_eval"]["mean"], 0.09)
        _assert_close("paired.pr_se.sd", paired["pr_auc_sampled_eval"]["sd"], np.sqrt(0.0018))

        csv_path = os.path.join(tmp, "curves_g6.csv")
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert rows[0] == ["mode", "seed", "step", "train_loss", "val_pr_auc"], rows[0]
        # 5 runs * 2 train steps + header
        assert len(rows) == 1 + 10, len(rows)

        print("selftest ok")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    if args.selftest:
        selftest()
        return

    files = discover_result_files(quick=args.quick, directory=".")
    if not files:
        kind = "quick " if args.quick else ""
        print(f"No {kind}results_g6_*.json files found.", file=sys.stderr)
        sys.exit(1)
    print("reading:")
    for p in files:
        print(f"  {p}")
    run_summary(files, "summary_g6.json", "summary_g6.md", "curves_g6.csv")
    print("wrote summary_g6.json, summary_g6.md, curves_g6.csv")


if __name__ == "__main__":
    main()
