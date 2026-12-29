"""G6-GBT: gradient-boosted trees with walk-marginal features from the converged G6 predicates.

Design 5 x 3: predicate seeds 0..4 (ckpt/best_g6_{exact,sampled_S8}_seed<s>.pt) x GBT seeds 0..2.
Feature sets as in ../g4a2/g4a2_gbt.py (same extraction code, same GBT, same sampled-feature RNG):
  B2 = edge features x_e
  B3 = x_e + log1p walk counts n
  B5 = x_e + n + exact rule marginals (a_1..a_3, b_1..b_3) of the exact predicate of seed s
  B6 = x_e + n + sampled (S = 8) rule marginals of the sampled predicate of seed s
B2 and B3 do not depend on the predicate, so they run once per GBT seed.
Results are written after every block to results_g6_gbt.json, and a finished block is skipped on restart.

Run from this folder: python g6_gbt.py ; then python g6_gbt.py --summary
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch
from scipy import stats

from aml_walks import TemporalWalkIndex, count_walks
from aml_baselines import TeeLogger, eval_test_metrics, fit_hgb_val_early_stop, summarize_seeds
from g4a2_common import (
    D_DEFAULT,
    K_DEFAULT,
    WalkClassifier,
    WalkSampler,
    load_aml_npz,
    predict_split_exact,
    predict_split_sampled,
)

PRED_SEEDS = (0, 1, 2, 3, 4)
GBT_SEEDS = (0, 1, 2)
OUT = "results_g6_gbt.json"
METRICS = ("f1", "precision", "recall", "pr_auc", "roc_auc")


def load_model(path, mode, feat_dim, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    m = WalkClassifier(feat_dim=feat_dim, mode=mode, K=K_DEFAULT).to(device)
    m.load_state_dict({k: v.to(device) for k, v in ck["state_dict"].items()})
    m.eval()
    return m, {k: ck[k] for k in ("seed", "best_step", "best_val_pr_auc", "stop_reason", "init_hash")}


def extract(data, device, pred_seed):
    """Walk counts n (E,3) and the exact / sampled marginals (E,6) of predicate seed `pred_seed`,
    computed on the protocol graphs G_train, G_val, G_test exactly as in g4a2_gbt.py."""
    E, n_train, n_val = data["E"], data["n_train"], data["n_val"]
    src, dst, t, X_edge = data["src"], data["dst"], data["t"], data["X_edge"]
    feat_dim = X_edge.shape[1]
    m_ex, info_ex = load_model(f"ckpt/best_g6_exact_seed{pred_seed}.pt", "exact", feat_dim, device)
    m_sa, info_sa = load_model(f"ckpt/best_g6_sampled_S8_seed{pred_seed}.pt", "sampled", feat_dim, device)
    n_all = np.empty((E, K_DEFAULT), dtype=np.float32)
    ab_ex = np.empty((E, 2 * K_DEFAULT), dtype=np.float32)
    ab_sa = np.empty((E, 2 * K_DEFAULT), dtype=np.float32)
    for s_name, s0, s1 in (("train", 0, n_train), ("val", n_train, n_val), ("test", n_val, E)):
        t0 = time.perf_counter()
        idx = TemporalWalkIndex(src[:s1], dst[:s1], t[:s1], D_DEFAULT, device=device)
        c_split = count_walks(idx, K_DEFAULT)[:, s0:s1]
        n_split = torch.log1p(c_split).T.to(torch.float32)
        n_all[s0:s1] = n_split.cpu().numpy()
        X_graph = torch.from_numpy(X_edge[:s1]).to(device)
        _, a, b = predict_split_exact(m_ex, X_graph, idx, c_split, n_split, s0, s1)
        ab_ex[s0:s1, :K_DEFAULT], ab_ex[s0:s1, K_DEFAULT:] = a, b
        sampler = WalkSampler(idx, K=K_DEFAULT)
        gen_s = torch.Generator(device=device).manual_seed(555_000 + s0)
        _, a, b = predict_split_sampled(m_sa, X_graph, sampler, c_split, n_split, s0, s1, S=8, walk_gen=gen_s)
        ab_sa[s0:s1, :K_DEFAULT], ab_sa[s0:s1, K_DEFAULT:] = a, b
        del idx, c_split, n_split, X_graph, sampler
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        print(f"  pred seed {pred_seed}: features for {s_name} [{s0:,}:{s1:,}] in {time.perf_counter() - t0:.2f}s")
    del m_ex, m_sa
    gc.collect()
    return n_all, ab_ex, ab_sa, {"exact": info_ex, "sampled": info_sa}


def run_hgb(name, X, y_tr, y_va, y_te, n_train, n_val, pat_te, pat_names):
    runs = []
    for sd in GBT_SEEDS:
        t0 = time.perf_counter()
        clf, best_it, best_vl, p_val = fit_hgb_val_early_stop(X[:n_train], y_tr, X[n_train:n_val], y_va, seed=sd)
        p_test = clf.predict_proba(X[n_val:])[:, 1]
        m = eval_test_metrics(y_va, p_val, y_te, p_test, pat_te, pat_names)
        m.update(seed=int(sd), best_iter=int(best_it), val_log_loss=float(best_vl), time_s=float(time.perf_counter() - t0))
        runs.append(m)
        print(f"  {name} gbt seed={sd} (best_iter={best_it}): F1={m['f1']:.4f}, PR-AUC={m['pr_auc']:.4f}, "
              f"ROC-AUC={m['roc_auc']:.4f} ({m['time_s']:.1f}s)")
        del clf, p_val, p_test
        gc.collect()
    return {"runs": runs, "summary": summarize_seeds(runs)}


def save(res):
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, OUT)


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = TeeLogger("g6_gbt.log" if not os.path.exists("g6_gbt.log") else f"g6_gbt_{int(time.time())}.log")
    sys.stdout = logger
    try:
        t_all = time.perf_counter()
        res = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {"design": {
            "pred_seeds": list(PRED_SEEDS), "gbt_seeds": list(GBT_SEEDS),
            "source": "ckpt/best_g6_{exact,sampled_S8}_seed<s>.pt; extraction and GBT as ../g4a2/g4a2_gbt.py"},
            "B2": None, "B3": None, "B5": {}, "B6": {}, "pred_info": {}}
        data = load_aml_npz(cap=None)
        E, n_train, n_val = data["E"], data["n_train"], data["n_val"]
        label = data["label"]
        y_tr, y_va, y_te = label[:n_train], label[n_train:n_val], label[n_val:]
        pat_te, pat_names = data["pat_type"][n_val:], data["pat_type_names"]
        D_e = data["X_edge"].shape[1]
        X_buf = np.empty((E, D_e + 9), dtype=np.float32)
        X_buf[:, :D_e] = data["X_edge"]
        args = (y_tr, y_va, y_te, n_train, n_val, pat_te, pat_names)

        if res["B2"] is None:
            print("=== B2 ===")
            res["B2"] = run_hgb("B2", np.ascontiguousarray(X_buf[:, :D_e]), *args)
            save(res)
        for s in PRED_SEEDS:
            if str(s) in res["B5"] and str(s) in res["B6"] and res["B3"] is not None:
                print(f"skip predicate seed {s}")
                continue
            print(f"=== predicate seed {s}: feature extraction ===")
            n_all, ab_ex, ab_sa, info = extract(data, device, s)
            res["pred_info"][str(s)] = info
            X_buf[:, D_e:D_e + 3] = n_all
            if res["B3"] is None:
                print("=== B3 ===")
                res["B3"] = run_hgb("B3", np.ascontiguousarray(X_buf[:, :D_e + 3]), *args)
                save(res)
            X_buf[:, D_e + 3:] = ab_ex
            print(f"=== B5 predicate seed {s} ===")
            res["B5"][str(s)] = run_hgb(f"B5[s{s}]", X_buf, *args)
            X_buf[:, D_e + 3:] = ab_sa
            print(f"=== B6 predicate seed {s} ===")
            res["B6"][str(s)] = run_hgb(f"B6[s{s}]", X_buf, *args)
            res["total_time_s_last_session"] = float(time.perf_counter() - t_all)
            save(res)
            del n_all, ab_ex, ab_sa
            gc.collect()
        res["peak_gpu_memory_bytes"] = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        res["total_time_s_last_session"] = float(time.perf_counter() - t_all)
        save(res)
        print(f"done in {res['total_time_s_last_session']:.1f}s")
    finally:
        sys.stdout = logger.terminal
        logger.close()


def tci(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    m, sd = float(x.mean()), float(x.std(ddof=1))
    h = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    return {"mean": m, "std": sd, "lo": m - h, "hi": m + h, "n": n}


def summary(inp=OUT, prefix="summary_g6_gbt", title="G6-GBT summary (5 predicate seeds x 3 GBT seeds)"):
    res = json.load(open(inp, encoding="utf-8"))
    out = {"note": ("per_pred_seed = mean over the 3 GBT seeds; mean_std_over_pred_seeds is over the 5 predicate "
                    "seeds; all_runs pools the 15 runs; paired differences: for each predicate seed s, the mean over "
                    "GBT seeds g of (X[s,g] - Y[s,g]) (B2/B3 do not depend on s), then a 95% t interval over s (n = 5)")}
    by = {}
    for k in ("B2", "B3"):
        by[k] = {g["seed"]: g for g in res[k]["runs"]}
    for k in ("B5", "B6"):
        by[k] = {int(s): {g["seed"]: g for g in v["runs"]} for s, v in res[k].items()}
    lines = [f"# {title}", ""]
    for met in METRICS:
        out[met] = {}
        for k in ("B2", "B3"):
            vals = [by[k][g][met] for g in GBT_SEEDS]
            out[met][k] = {"gbt_seeds": tci(vals)}
        for k in ("B5", "B6"):
            per = {s: float(np.mean([by[k][s][g][met] for g in GBT_SEEDS])) for s in PRED_SEEDS}
            pooled = [by[k][s][g][met] for s in PRED_SEEDS for g in GBT_SEEDS]
            out[met][k] = {"per_pred_seed": per, "mean_std_over_pred_seeds": tci(list(per.values())),
                           "all_runs": tci(pooled)}

        def ref(k, s, g):
            return by[k][g][met] if k in ("B2", "B3") else by[k][s][g][met]

        diffs = {}
        for a, b in (("B5", "B2"), ("B6", "B2"), ("B5", "B3"), ("B6", "B3"), ("B5", "B6"), ("B3", "B2")):
            d = [float(np.mean([ref(a, s, g) - ref(b, s, g) for g in GBT_SEEDS])) for s in PRED_SEEDS]
            diffs[f"{a}-{b}"] = tci(d) if (a, b) != ("B3", "B2") else tci(
                [by["B3"][g][met] - by["B2"][g][met] for g in GBT_SEEDS])
        out[met]["paired"] = diffs
        lines.append(f"## {met}")
        for k in ("B2", "B3"):
            r = out[met][k]["gbt_seeds"]
            lines.append(f"- {k}: {r['mean']:.4f} +/- {r['std']:.4f} (3 GBT seeds)")
        for k in ("B5", "B6"):
            r, p = out[met][k]["mean_std_over_pred_seeds"], out[met][k]["all_runs"]
            per = ", ".join(f"s{s}={v:.4f}" for s, v in out[met][k]["per_pred_seed"].items())
            lines.append(f"- {k}: {r['mean']:.4f} +/- {r['std']:.4f} over 5 predicate seeds; "
                         f"all 15 runs {p['mean']:.4f} +/- {p['std']:.4f}; per seed: {per}")
        for name, r in diffs.items():
            lines.append(f"- paired {name}: {r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] (n={r['n']})")
        lines.append("")
    json.dump(out, open(prefix + ".json", "w", encoding="utf-8"), indent=2)
    open(prefix + ".md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    if ap.parse_args().summary:
        summary()
    else:
        main()
