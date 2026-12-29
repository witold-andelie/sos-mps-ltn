"""G6-GBT sensitivity check: does the GBT stopping rule change the conclusions of g6_gbt.py?

Same 5 x 3 design, same features, same fitted boosters (300 trees, learning rate 0.1). Each booster is
fitted once and truncated by three stopping rules, all chosen before looking at their results:
  logloss : best validation log loss, patience 10 (the main protocol; must reproduce results_g6_gbt.json)
  prauc   : best validation PR-AUC (average precision), patience 10
  full    : no early stopping, all 300 trees
For each rule the decision threshold is again chosen by validation F1 (eval_test_metrics).
Output: results_g6_gbt_sens_<rule>.json (same layout as results_g6_gbt.json) and their summaries.

Run from this folder: python g6_gbt_sens.py ; then python g6_gbt_sens.py --summary
"""
import argparse
import gc
import json
import math
import os
import sys
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from aml_baselines import TeeLogger, eval_test_metrics, summarize_seeds
from g4a2_common import load_aml_npz
from g6_gbt import GBT_SEEDS, PRED_SEEDS, extract, summary

RULES = ("logloss", "prauc", "full")
MAX_ITER, LR, PATIENCE, TOL = 300, 0.1, 10, 1e-7


def out_path(rule):
    return f"results_g6_gbt_sens_{rule}.json"


def fit_three(X_tr, y_tr, X_va, y_va, seed):
    """Fit one booster (as fit_hgb_val_early_stop in aml_baselines.py) and return, per rule,
    (number of trees, validation probabilities)."""
    clf = HistGradientBoostingClassifier(max_iter=MAX_ITER, learning_rate=LR, early_stopping=False, random_state=seed)
    clf.fit(X_tr, y_tr)
    st = {"logloss": [math.inf, MAX_ITER, 0, None, True], "prauc": [-math.inf, MAX_ITER, 0, None, True]}
    p_last = None
    for it, p2 in enumerate(clf.staged_predict_proba(X_va), start=1):
        p = p2[:, 1]
        p_last = p
        if st["logloss"][4]:
            pc = np.clip(p, 1e-15, 1.0 - 1e-15)
            v = -float(np.mean(np.where(y_va == 1, np.log(pc), np.log1p(-pc))))
            s = st["logloss"]
            if v < s[0] - TOL:
                s[0], s[1], s[2], s[3] = v, it, 0, p.copy()
            else:
                s[2] += 1
                s[4] = s[2] < PATIENCE
        if st["prauc"][4]:
            v = float(average_precision_score(y_va, p))
            s = st["prauc"]
            if v > s[0] + TOL:
                s[0], s[1], s[2], s[3] = v, it, 0, p.copy()
            else:
                s[2] += 1
                s[4] = s[2] < PATIENCE
    n_full = len(clf._predictors)
    out = {"logloss": (st["logloss"][1], st["logloss"][3], st["logloss"][0]),
           "prauc": (st["prauc"][1], st["prauc"][3], st["prauc"][0]),
           "full": (n_full, p_last.copy(), float("nan"))}
    return clf, out


def run_block(name, X, y_tr, y_va, y_te, n_train, n_val, pat_te, pat_names):
    runs = {r: [] for r in RULES}
    for sd in GBT_SEEDS:
        t0 = time.perf_counter()
        clf, per = fit_three(X[:n_train], y_tr, X[n_train:n_val], y_va, sd)
        preds = clf._predictors
        msg = []
        for r in RULES:
            k, p_val, crit = per[r]
            clf._predictors = preds[:k]
            p_test = clf.predict_proba(X[n_val:])[:, 1]
            m = eval_test_metrics(y_va, p_val, y_te, p_test, pat_te, pat_names)
            m.update(seed=int(sd), best_iter=int(k), val_criterion=float(crit))
            runs[r].append(m)
            msg.append(f"{r}: it={k} F1={m['f1']:.4f} PR-AUC={m['pr_auc']:.4f}")
        clf._predictors = preds
        for r in RULES:
            runs[r][-1]["time_s"] = float(time.perf_counter() - t0)
        print(f"  {name} gbt seed={sd}: " + "; ".join(msg) + f" ({time.perf_counter() - t0:.1f}s)")
        del clf, preds
        gc.collect()
    return {r: {"runs": runs[r], "summary": summarize_seeds(runs[r])} for r in RULES}


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = TeeLogger("g6_gbt_sens.log" if not os.path.exists("g6_gbt_sens.log") else f"g6_gbt_sens_{int(time.time())}.log")
    sys.stdout = logger
    try:
        t_all = time.perf_counter()
        res = {}
        for r in RULES:
            res[r] = json.load(open(out_path(r), encoding="utf-8")) if os.path.exists(out_path(r)) else {
                "design": {"rule": r, "pred_seeds": list(PRED_SEEDS), "gbt_seeds": list(GBT_SEEDS),
                           "max_iter": MAX_ITER, "learning_rate": LR, "patience": PATIENCE},
                "B2": None, "B3": None, "B5": {}, "B6": {}}

        def save():
            for r in RULES:
                tmp = out_path(r) + ".tmp"
                json.dump(res[r], open(tmp, "w", encoding="utf-8"), indent=2)
                os.replace(tmp, out_path(r))

        def put(key, block, s=None):
            for r in RULES:
                if s is None:
                    res[r][key] = block[r]
                else:
                    res[r][key][str(s)] = block[r]

        data = load_aml_npz(cap=None)
        E, n_train, n_val = data["E"], data["n_train"], data["n_val"]
        label = data["label"]
        args = (label[:n_train], label[n_train:n_val], label[n_val:], n_train, n_val,
                data["pat_type"][n_val:], data["pat_type_names"])
        D_e = data["X_edge"].shape[1]
        X_buf = np.empty((E, D_e + 9), dtype=np.float32)
        X_buf[:, :D_e] = data["X_edge"]
        if res["full"]["B2"] is None:
            print("=== B2 ===")
            put("B2", run_block("B2", np.ascontiguousarray(X_buf[:, :D_e]), *args))
            save()
        for s in PRED_SEEDS:
            if str(s) in res["full"]["B6"] and res["full"]["B3"] is not None:
                print(f"skip predicate seed {s}")
                continue
            print(f"=== predicate seed {s}: feature extraction ===")
            n_all, ab_ex, ab_sa, _ = extract(data, device, s)
            X_buf[:, D_e:D_e + 3] = n_all
            if res["full"]["B3"] is None:
                print("=== B3 ===")
                put("B3", run_block("B3", np.ascontiguousarray(X_buf[:, :D_e + 3]), *args))
                save()
            X_buf[:, D_e + 3:] = ab_ex
            put("B5", run_block(f"B5[s{s}]", X_buf, *args), s)
            X_buf[:, D_e + 3:] = ab_sa
            put("B6", run_block(f"B6[s{s}]", X_buf, *args), s)
            save()
            del n_all, ab_ex, ab_sa
            gc.collect()
        for r in RULES:
            res[r]["total_time_s_last_session"] = float(time.perf_counter() - t_all)
        save()
        print(f"done in {time.perf_counter() - t_all:.1f}s")
    finally:
        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    if ap.parse_args().summary:
        for r in RULES:
            summary(out_path(r), f"summary_g6_gbt_sens_{r}", f"G6-GBT sensitivity, stopping rule '{r}'")
    else:
        main()
