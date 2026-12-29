import argparse
import gc
import json
import math
import sys
import time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from aml_walks import TemporalWalkIndex, count_walks


class TeeLogger:
    """Write stdout to both console and a log file."""

    def __init__(self, log_path: str):
        self.terminal = sys.stdout
        self.log = open(log_path, "w", encoding="utf-8")

    def write(self, message: str):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def build_edge_features(
    src, dst, t, amt_paid, amt_recv, cur_pay, cur_recv, fmt, same_bank,
    n_cur: int, n_fmt: int, n_train: int
) -> np.ndarray:
    """Build X_edge in float32, standardising log1p amounts with training stats."""
    E = len(src)
    # 2 + n_cur + n_cur + n_fmt + 2 + 3
    dim = 2 + n_cur + n_cur + n_fmt + 2 + 3
    X = np.zeros((E, dim), dtype=np.float32)

    lp = np.log1p(np.maximum(amt_paid, 0.0))
    lr = np.log1p(np.maximum(amt_recv, 0.0))
    lp_mean, lp_std = float(lp[:n_train].mean()), float(lp[:n_train].std())
    lr_mean, lr_std = float(lr[:n_train].mean()), float(lr[:n_train].std())
    lp_std = lp_std if lp_std > 1e-12 else 1.0
    lr_std = lr_std if lr_std > 1e-12 else 1.0

    X[:, 0] = ((lp - lp_mean) / lp_std).astype(np.float32)
    X[:, 1] = ((lr - lr_mean) / lr_std).astype(np.float32)

    col = 2
    rows_idx = np.arange(E)
    X[rows_idx, col + cur_pay.astype(np.int64)] = 1.0
    col += n_cur

    X[rows_idx, col + cur_recv.astype(np.int64)] = 1.0
    col += n_cur

    X[rows_idx, col + fmt.astype(np.int64)] = 1.0
    col += n_fmt

    angle = (2.0 * np.pi) * ((t % 1440).astype(np.float64) / 1440.0)
    X[:, col] = np.sin(angle).astype(np.float32)
    X[:, col + 1] = np.cos(angle).astype(np.float32)
    col += 2

    X[:, col] = (src == dst).astype(np.float32)
    X[:, col + 1] = same_bank.astype(np.float32)
    X[:, col + 2] = (cur_pay != cur_recv).astype(np.float32)
    return X


def build_count_features(src, dst, t) -> np.ndarray:
    """Build X_count: log1p(c_k(e)) for D in {240, 1440}, K in {2, 3}, all positions k."""
    E = len(src)
    cols = []
    for D in (240.0, 1440.0):
        t0 = time.perf_counter()
        idx = TemporalWalkIndex(src, dst, t, D, device="cpu")
        for K in (2, 3):
            c = count_walks(idx, K).numpy()  # (K, E) float64
            for k in range(K):
                cols.append(np.log1p(c[k]).astype(np.float32))
            del c
        del idx
        gc.collect()
        print(f"  Built count features for D={int(D)} in {time.perf_counter() - t0:.2f}s")
    return np.column_stack(cols).astype(np.float32)


def find_best_f1_threshold(y_val: np.ndarray, p_val: np.ndarray):
    precision, recall, thresholds = precision_recall_curve(y_val, p_val)
    if len(thresholds) == 0:
        return 0.5, 0.0
    p = precision[:-1]
    r = recall[:-1]
    denom = p + r
    f1s = np.divide(2.0 * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    best_i = int(np.argmax(f1s))
    return float(thresholds[best_i]), float(f1s[best_i])


def eval_test_metrics(
    y_val: np.ndarray,
    p_val: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    pat_type_test: np.ndarray | None = None,
    pat_type_names: list[str] | None = None,
):
    thr, val_f1 = find_best_f1_threshold(y_val, p_val)
    y_pred = (p_test >= thr).astype(np.int8)

    test_f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
    test_prec = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
    test_rec = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
    test_ap = float(average_precision_score(y_test, p_test))
    test_roc = float(roc_auc_score(y_test, p_test))

    out = {
        "threshold": thr,
        "val_f1": val_f1,
        "f1": test_f1,
        "precision": test_prec,
        "recall": test_rec,
        "pr_auc": test_ap,
        "roc_auc": test_roc,
    }

    if pat_type_test is not None and pat_type_names is not None:
        pat_recalls = {}
        for code, pname in enumerate(pat_type_names):
            m = (pat_type_test == code) & (y_test == 1)
            cnt = int(m.sum())
            pat_recalls[pname] = {
                "count": cnt,
                "recall": float(y_pred[m].mean()) if cnt > 0 else None,
            }
        m_no = (pat_type_test == -1) & (y_test == 1)
        cnt_no = int(m_no.sum())
        pat_recalls["NO_PATTERN"] = {
            "count": cnt_no,
            "recall": float(y_pred[m_no].mean()) if cnt_no > 0 else None,
        }
        out["pattern_recalls"] = pat_recalls

    return out


def fit_hgb_val_early_stop(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    max_iter: int = 300,
    learning_rate: float = 0.1,
    n_iter_no_change: int = 10,
    tol: float = 1e-7,
):
    """
    Fit HistGradientBoostingClassifier with early stopping evaluated on the external
    validation split (X_val, y_val).
    """
    clf = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=learning_rate,
        early_stopping=False,
        random_state=seed,
    )
    clf.fit(X_train, y_train)

    best_loss = math.inf
    best_iter = max_iter
    no_improve = 0
    best_p_val = None

    for it, p_val_2 in enumerate(clf.staged_predict_proba(X_val), start=1):
        p_val_1 = p_val_2[:, 1]
        p_clip = np.clip(p_val_1, 1e-15, 1.0 - 1e-15)
        val_l = -float(np.mean(np.where(y_val == 1, np.log(p_clip), np.log1p(-p_clip))))
        if val_l < best_loss - tol:
            best_loss = val_l
            best_iter = it
            best_p_val = p_val_1.copy()
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= n_iter_no_change:
                break

    # Truncate predictors to best_iter so predict_proba(X_test) uses the stopped model
    clf._predictors = clf._predictors[:best_iter]
    return clf, best_iter, best_loss, best_p_val


def summarize_seeds(seed_metrics: list[dict]) -> dict:
    keys = ["f1", "precision", "recall", "pr_auc", "roc_auc"]
    summary = {}
    for k in keys:
        vals = np.array([m[k] for m in seed_metrics], dtype=np.float64)
        summary[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        }
    if "pattern_recalls" in seed_metrics[0]:
        pat_summary = {}
        for pname in seed_metrics[0]["pattern_recalls"]:
            cnt = seed_metrics[0]["pattern_recalls"][pname]["count"]
            vals = [
                m["pattern_recalls"][pname]["recall"]
                for m in seed_metrics
                if m["pattern_recalls"][pname]["recall"] is not None
            ]
            if vals:
                arr = np.array(vals, dtype=np.float64)
                pat_summary[pname] = {
                    "count": cnt,
                    "mean": float(arr.mean()),
                    "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                }
            else:
                pat_summary[pname] = {"count": cnt, "mean": None, "std": None}
        summary["pattern_recalls"] = pat_summary
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run on a small prefix of the data")
    args = parser.parse_args()

    t_total0 = time.perf_counter()
    torch.set_num_threads(4)

    log_name = "aml_baselines_quick.log" if args.quick else "aml_baselines.log"
    logger = TeeLogger(log_name)
    sys.stdout = logger

    results = {"quick": bool(args.quick), "models": {}}
    try:
        print(f"Stage 1: Loading prep/aml.npz (quick={args.quick}) ...")
        with np.load("prep/aml.npz", allow_pickle=False) as data:
            src = data["src"]
            dst = data["dst"]
            t = data["t"]
            amt_paid = data["amt_paid"]
            amt_recv = data["amt_recv"]
            cur_pay = data["cur_pay"]
            cur_recv = data["cur_recv"]
            fmt = data["fmt"]
            same_bank = data["same_bank"]
            label = data["label"]
            pat_type = data["pat_type"]
            cur_names = list(data["cur_names"])
            fmt_names = list(data["fmt_names"])
            pat_type_names = list(data["pat_type_names"])

        if args.quick:
            cap = min(300_000, len(src))
            src = src[:cap].copy()
            dst = dst[:cap].copy()
            t = t[:cap].copy()
            amt_paid = amt_paid[:cap].copy()
            amt_recv = amt_recv[:cap].copy()
            cur_pay = cur_pay[:cap].copy()
            cur_recv = cur_recv[:cap].copy()
            fmt = fmt[:cap].copy()
            same_bank = same_bank[:cap].copy()
            label = label[:cap].copy()
            pat_type = pat_type[:cap].copy()

        E = len(src)
        n_train = int(0.6 * E)
        n_val = int(0.8 * E)
        print(
            f"  E={E:,}: train=[0:{n_train:,}] (pos={int(label[:n_train].sum())}), "
            f"val=[{n_train:,}:{n_val:,}] (pos={int(label[n_train:n_val].sum())}), "
            f"test=[{n_val:,}:{E:,}] (pos={int(label[n_val:].sum())})"
        )

        y_train = label[:n_train]
        y_val = label[n_train:n_val]
        y_test = label[n_val:]
        pat_type_test = pat_type[n_val:]

        print("Stage 2: Building X_edge ...")
        t0 = time.perf_counter()
        X_edge = build_edge_features(
            src, dst, t, amt_paid, amt_recv, cur_pay, cur_recv, fmt, same_bank,
            len(cur_names), len(fmt_names), n_train
        )
        del amt_paid, amt_recv, cur_pay, cur_recv, fmt, same_bank
        gc.collect()
        print(f"  X_edge shape={X_edge.shape}, mem={X_edge.nbytes / (1024**2):.1f} MB in {time.perf_counter() - t0:.2f}s")

        # ------------------------------------------------------------------
        # B1: Logistic regression on X_edge (class_weight='balanced')
        # ------------------------------------------------------------------
        print("\n=== B1: LogisticRegression on X_edge ===")
        t0 = time.perf_counter()
        lr = LogisticRegression(
            class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=42
        )
        lr.fit(X_edge[:n_train], y_train)
        p_val_b1 = lr.predict_proba(X_edge[n_train:n_val])[:, 1]
        p_test_b1 = lr.predict_proba(X_edge[n_val:])[:, 1]
        m_b1 = eval_test_metrics(y_val, p_val_b1, y_test, p_test_b1)
        m_b1["time_s"] = time.perf_counter() - t0
        print(
            f"  B1: F1={m_b1['f1']:.4f} (thr={m_b1['threshold']:.4f}), P={m_b1['precision']:.4f}, "
            f"R={m_b1['recall']:.4f}, PR-AUC={m_b1['pr_auc']:.4f}, ROC-AUC={m_b1['roc_auc']:.4f} "
            f"({m_b1['time_s']:.2f}s)"
        )
        results["models"]["B1"] = {"runs": [m_b1], "summary": summarize_seeds([m_b1])}
        del lr, p_val_b1, p_test_b1
        gc.collect()

        # ------------------------------------------------------------------
        # B2: HistGradientBoostingClassifier on X_edge (3 seeds)
        # ------------------------------------------------------------------
        seeds = [0, 1, 2]
        print("\n=== B2: HistGradientBoostingClassifier on X_edge (3 seeds) ===")
        b2_runs = []
        for sd in seeds:
            t0 = time.perf_counter()
            clf, best_it, best_vl, p_val = fit_hgb_val_early_stop(
                X_edge[:n_train], y_train, X_edge[n_train:n_val], y_val, seed=sd
            )
            p_test = clf.predict_proba(X_edge[n_val:])[:, 1]
            m = eval_test_metrics(
                y_val, p_val, y_test, p_test, pat_type_test, pat_type_names
            )
            m["seed"] = sd
            m["best_iter"] = best_it
            m["val_log_loss"] = best_vl
            m["time_s"] = time.perf_counter() - t0
            b2_runs.append(m)
            print(
                f"  B2 seed={sd} (best_iter={best_it}): F1={m['f1']:.4f}, P={m['precision']:.4f}, "
                f"R={m['recall']:.4f}, PR-AUC={m['pr_auc']:.4f}, ROC-AUC={m['roc_auc']:.4f} ({m['time_s']:.2f}s)"
            )
            del clf, p_val, p_test
            gc.collect()
        b2_sum = summarize_seeds(b2_runs)
        print(
            f"  B2 mean+/-std: F1={b2_sum['f1']['mean']:.4f}+/-{b2_sum['f1']['std']:.4f}, "
            f"PR-AUC={b2_sum['pr_auc']['mean']:.4f}+/-{b2_sum['pr_auc']['std']:.4f}, "
            f"ROC-AUC={b2_sum['roc_auc']['mean']:.4f}+/-{b2_sum['roc_auc']['std']:.4f}"
        )
        results["models"]["B2"] = {"runs": b2_runs, "summary": b2_sum}

        # ------------------------------------------------------------------
        # Stage 3: Build X_count and combine into X_both
        # ------------------------------------------------------------------
        print("\nStage 3: Building X_count ...")
        X_count = build_count_features(src, dst, t)
        del src, dst, t
        gc.collect()
        print(f"  X_count shape={X_count.shape}, mem={X_count.nbytes / (1024**2):.1f} MB")

        # ------------------------------------------------------------------
        # B4: HistGradientBoostingClassifier on X_count only (3 seeds)
        # ------------------------------------------------------------------
        print("\n=== B4: HistGradientBoostingClassifier on X_count only (3 seeds) ===")
        b4_runs = []
        for sd in seeds:
            t0 = time.perf_counter()
            clf, best_it, best_vl, p_val = fit_hgb_val_early_stop(
                X_count[:n_train], y_train, X_count[n_train:n_val], y_val, seed=sd
            )
            p_test = clf.predict_proba(X_count[n_val:])[:, 1]
            m = eval_test_metrics(y_val, p_val, y_test, p_test)
            m["seed"] = sd
            m["best_iter"] = best_it
            m["val_log_loss"] = best_vl
            m["time_s"] = time.perf_counter() - t0
            b4_runs.append(m)
            print(
                f"  B4 seed={sd} (best_iter={best_it}): F1={m['f1']:.4f}, P={m['precision']:.4f}, "
                f"R={m['recall']:.4f}, PR-AUC={m['pr_auc']:.4f}, ROC-AUC={m['roc_auc']:.4f} ({m['time_s']:.2f}s)"
            )
            del clf, p_val, p_test
            gc.collect()
        b4_sum = summarize_seeds(b4_runs)
        print(
            f"  B4 mean+/-std: F1={b4_sum['f1']['mean']:.4f}+/-{b4_sum['f1']['std']:.4f}, "
            f"PR-AUC={b4_sum['pr_auc']['mean']:.4f}+/-{b4_sum['pr_auc']['std']:.4f}, "
            f"ROC-AUC={b4_sum['roc_auc']['mean']:.4f}+/-{b4_sum['roc_auc']['std']:.4f}"
        )
        results["models"]["B4"] = {"runs": b4_runs, "summary": b4_sum}

        # Concatenate X_edge + X_count while freeing originals to keep RAM low
        X_both = np.empty((E, X_edge.shape[1] + X_count.shape[1]), dtype=np.float32)
        X_both[:, : X_edge.shape[1]] = X_edge
        X_both[:, X_edge.shape[1] :] = X_count
        del X_edge, X_count
        gc.collect()
        print(f"\n  X_both shape={X_both.shape}, mem={X_both.nbytes / (1024**2):.1f} MB")

        # ------------------------------------------------------------------
        # B3: HistGradientBoostingClassifier on X_edge + X_count (3 seeds)
        # ------------------------------------------------------------------
        print("\n=== B3: HistGradientBoostingClassifier on X_edge + X_count (3 seeds) ===")
        b3_runs = []
        for sd in seeds:
            t0 = time.perf_counter()
            clf, best_it, best_vl, p_val = fit_hgb_val_early_stop(
                X_both[:n_train], y_train, X_both[n_train:n_val], y_val, seed=sd
            )
            p_test = clf.predict_proba(X_both[n_val:])[:, 1]
            m = eval_test_metrics(
                y_val, p_val, y_test, p_test, pat_type_test, pat_type_names
            )
            m["seed"] = sd
            m["best_iter"] = best_it
            m["val_log_loss"] = best_vl
            m["time_s"] = time.perf_counter() - t0
            b3_runs.append(m)
            print(
                f"  B3 seed={sd} (best_iter={best_it}): F1={m['f1']:.4f}, P={m['precision']:.4f}, "
                f"R={m['recall']:.4f}, PR-AUC={m['pr_auc']:.4f}, ROC-AUC={m['roc_auc']:.4f} ({m['time_s']:.2f}s)"
            )
            del clf, p_val, p_test
            gc.collect()
        b3_sum = summarize_seeds(b3_runs)
        print(
            f"  B3 mean+/-std: F1={b3_sum['f1']['mean']:.4f}+/-{b3_sum['f1']['std']:.4f}, "
            f"PR-AUC={b3_sum['pr_auc']['mean']:.4f}+/-{b3_sum['pr_auc']['std']:.4f}, "
            f"ROC-AUC={b3_sum['roc_auc']['mean']:.4f}+/-{b3_sum['roc_auc']['std']:.4f}"
        )
        results["models"]["B3"] = {"runs": b3_runs, "summary": b3_sum}

        print("\n=== Pattern recall comparison (B2 vs B3, test set mean +/- std) ===")
        for pname in list(pat_type_names) + ["NO_PATTERN"]:
            p2 = b2_sum["pattern_recalls"][pname]
            p3 = b3_sum["pattern_recalls"][pname]
            r2_str = f"{p2['mean']:.4f}+/-{p2['std']:.4f}" if p2["mean"] is not None else "N/A"
            r3_str = f"{p3['mean']:.4f}+/-{p3['std']:.4f}" if p3["mean"] is not None else "N/A"
            print(f"  {pname:16s} (n={p2['count']:4d}): B2={r2_str}, B3={r3_str}")

        out_json = "results_baselines_quick.json" if args.quick else "results_baselines.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved {out_json}. Total time: {time.perf_counter() - t_total0:.2f}s.")
    finally:
        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    main()
