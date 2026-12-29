import gc
import json
import sys
import time
import numpy as np
import torch

from aml_walks import TemporalWalkIndex, count_walks
from aml_baselines import (
    TeeLogger,
    eval_test_metrics,
    fit_hgb_val_early_stop,
    summarize_seeds,
)
from g4a2_common import (
    D_DEFAULT,
    K_DEFAULT,
    WalkClassifier,
    WalkSampler,
    load_aml_npz,
    predict_split_exact,
    predict_split_sampled,
)


def extract_protocol_walk_features(data: dict, device: torch.device):
    """
    Compute protocol-graph features on G_train, G_val, G_test:
      - n_all: (E, 3) log1p(c_k(e))
      - ab_exact: (E, 6) a_1..a_3, b_1..b_3 from best exact model (seed 0)
      - ab_sampled: (E, 6) a_1..a_3, b_1..b_3 from best sampled S=8 model (seed 0, sampled features)
    """
    E = data["E"]
    n_train = data["n_train"]
    n_val = data["n_val"]
    src, dst, t = data["src"], data["dst"], data["t"]
    X_edge = data["X_edge"]
    feat_dim = X_edge.shape[1]

    ckpt_exact = torch.load("ckpt/best_exact_seed0.pt", map_location=device, weights_only=True)
    model_exact = WalkClassifier(feat_dim=feat_dim, mode="exact", K=K_DEFAULT).to(device)
    model_exact.load_state_dict({k: v.to(device) for k, v in ckpt_exact["state_dict"].items()})
    model_exact.eval()

    ckpt_samp = torch.load("ckpt/best_sampled_S8_seed0.pt", map_location=device, weights_only=True)
    model_samp = WalkClassifier(feat_dim=feat_dim, mode="sampled", K=K_DEFAULT).to(device)
    model_samp.load_state_dict({k: v.to(device) for k, v in ckpt_samp["state_dict"].items()})
    model_samp.eval()

    n_all = np.empty((E, K_DEFAULT), dtype=np.float32)
    ab_exact = np.empty((E, 2 * K_DEFAULT), dtype=np.float32)
    ab_sampled = np.empty((E, 2 * K_DEFAULT), dtype=np.float32)

    splits = [
        ("train", 0, n_train),
        ("val", n_train, n_val),
        ("test", n_val, E),
    ]
    for s_name, s0, s1 in splits:
        t0 = time.perf_counter()
        idx = TemporalWalkIndex(src[:s1], dst[:s1], t[:s1], D_DEFAULT, device=device)
        c_split = count_walks(idx, K_DEFAULT)[:, s0:s1]
        n_split = torch.log1p(c_split).T.to(torch.float32)
        n_all[s0:s1] = n_split.cpu().numpy()

        X_graph = torch.from_numpy(X_edge[:s1]).to(device)

        _, a_ex, b_ex = predict_split_exact(
            model_exact, X_graph, idx, c_split, n_split, s0, s1
        )
        ab_exact[s0:s1, :K_DEFAULT] = a_ex
        ab_exact[s0:s1, K_DEFAULT:] = b_ex

        sampler = WalkSampler(idx, K=K_DEFAULT)
        gen_s = torch.Generator(device=device).manual_seed(555_000 + s0)
        _, a_sa, b_sa = predict_split_sampled(
            model_samp, X_graph, sampler, c_split, n_split, s0, s1, S=8, walk_gen=gen_s
        )
        ab_sampled[s0:s1, :K_DEFAULT] = a_sa
        ab_sampled[s0:s1, K_DEFAULT:] = b_sa

        del idx, c_split, n_split, X_graph, sampler
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        print(f"  Extracted protocol walk features for {s_name} [{s0:,}:{s1:,}] in {time.perf_counter() - t0:.2f}s")

    del model_exact, model_samp
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return n_all, ab_exact, ab_sampled


def run_hgb_model(
    name: str,
    X_feat: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    n_train: int,
    n_val: int,
    pat_type_test: np.ndarray,
    pat_type_names: list[str],
    seeds=(0, 1, 2),
):
    print(f"\n=== {name}: HistGradientBoostingClassifier (dim={X_feat.shape[1]}, seeds={list(seeds)}) ===")
    runs = []
    for sd in seeds:
        t0 = time.perf_counter()
        clf, best_it, best_vl, p_val = fit_hgb_val_early_stop(
            X_feat[:n_train], y_train, X_feat[n_train:n_val], y_val, seed=sd
        )
        p_test = clf.predict_proba(X_feat[n_val:])[:, 1]
        m = eval_test_metrics(y_val, p_val, y_test, p_test, pat_type_test, pat_type_names)
        m["seed"] = int(sd)
        m["best_iter"] = int(best_it)
        m["val_log_loss"] = float(best_vl)
        m["time_s"] = float(time.perf_counter() - t0)
        runs.append(m)
        print(
            f"  {name} seed={sd} (best_iter={best_it}): F1={m['f1']:.4f}, P={m['precision']:.4f}, "
            f"R={m['recall']:.4f}, PR-AUC={m['pr_auc']:.4f}, ROC-AUC={m['roc_auc']:.4f} ({m['time_s']:.2f}s)"
        )
        del clf, p_val, p_test
        gc.collect()

    summary = summarize_seeds(runs)
    print(
        f"  {name} mean+/-std: F1={summary['f1']['mean']:.4f}+/-{summary['f1']['std']:.4f}, "
        f"P={summary['precision']['mean']:.4f}+/-{summary['precision']['std']:.4f}, "
        f"R={summary['recall']['mean']:.4f}+/-{summary['recall']['std']:.4f}, "
        f"PR-AUC={summary['pr_auc']['mean']:.4f}+/-{summary['pr_auc']['std']:.4f}, "
        f"ROC-AUC={summary['roc_auc']['mean']:.4f}+/-{summary['roc_auc']['std']:.4f}"
    )
    return {"runs": runs, "summary": summary}


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = TeeLogger("g4a2_gbt.log")
    sys.stdout = logger

    try:
        t_all0 = time.perf_counter()
        data = load_aml_npz(cap=None)
        E = data["E"]
        n_train = data["n_train"]
        n_val = data["n_val"]
        label = data["label"]
        y_train = label[:n_train]
        y_val = label[n_train:n_val]
        y_test = label[n_val:]
        pat_type_test = data["pat_type"][n_val:]
        pat_type_names = data["pat_type_names"]
        D_e = data["X_edge"].shape[1]

        print("Stage 1: Extracting protocol walk features for B3, B5, B6 ...")
        n_all, ab_exact, ab_sampled = extract_protocol_walk_features(data, device)

        X_edge = data["X_edge"]
        del data["src"], data["dst"], data["t"], data["label"], data["pat_type"]
        del data
        gc.collect()

        results = {"models": {}}

        # B2: x_e
        results["models"]["B2"] = run_hgb_model(
            "B2", X_edge, y_train, y_val, y_test, n_train, n_val, pat_type_test, pat_type_names
        )

        # Allocate shared buffer for B3, B5, B6 to keep host RAM < 3 GB
        X_buf = np.empty((E, D_e + 9), dtype=np.float32)
        X_buf[:, :D_e] = X_edge
        del X_edge
        gc.collect()
        X_buf[:, D_e : D_e + 3] = n_all
        del n_all
        gc.collect()

        # B3: x_e + n
        X_b3 = np.ascontiguousarray(X_buf[:, : D_e + 3])
        results["models"]["B3"] = run_hgb_model(
            "B3", X_b3, y_train, y_val, y_test, n_train, n_val, pat_type_test, pat_type_names
        )
        del X_b3
        gc.collect()

        # B5: x_e + n + a,b (exact seed 0)
        X_buf[:, D_e + 3 : D_e + 9] = ab_exact
        del ab_exact
        gc.collect()
        results["models"]["B5"] = run_hgb_model(
            "B5", X_buf, y_train, y_val, y_test, n_train, n_val, pat_type_test, pat_type_names
        )

        # B6: x_e + n + a,b (sampled S=8 seed 0)
        X_buf[:, D_e + 3 : D_e + 9] = ab_sampled
        del ab_sampled
        gc.collect()
        results["models"]["B6"] = run_hgb_model(
            "B6", X_buf, y_train, y_val, y_test, n_train, n_val, pat_type_test, pat_type_names
        )
        del X_buf
        gc.collect()

        # Pattern recall comparison table
        print("\n=== Pattern recall comparison (test set mean +/- std across 3 seeds) ===")
        for pname in list(pat_type_names) + ["NO_PATTERN"]:
            parts = []
            cnt = results["models"]["B2"]["summary"]["pattern_recalls"][pname]["count"]
            for mname in ("B2", "B3", "B5", "B6"):
                p = results["models"][mname]["summary"]["pattern_recalls"][pname]
                s = f"{p['mean']:.4f}+/-{p['std']:.4f}" if p["mean"] is not None else "N/A"
                parts.append(f"{mname}={s}")
            print(f"  {pname:16s} (n={cnt:4d}): " + ", ".join(parts))

        # Published Multi-GNN reference numbers (HI-Small, minority-class F1 %)
        published = {
            "LightGBM+GFs": 62.86,
            "XGBoost+GFs": 63.23,
            "Multi-GIN+EU": 64.79,
            "Multi-PNA+EU": 68.16,
        }
        results["published_multi_gnn_f1_pct"] = published
        print("\n=== Minority-class F1 (%) vs published Multi-GNN (HI-Small) ===")
        for mname in ("B2", "B3", "B5", "B6"):
            f1m = results["models"][mname]["summary"]["f1"]["mean"] * 100.0
            f1s = results["models"][mname]["summary"]["f1"]["std"] * 100.0
            print(f"  {mname:14s}: {f1m:.2f} +/- {f1s:.2f} %")
        for pname, pval in published.items():
            print(f"  {pname:14s}: {pval:.2f} % (published)")

        results["total_time_s"] = float(time.perf_counter() - t_all0)
        with open("results_gbt.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved results_gbt.json in {results['total_time_s']:.2f}s.")
        max_mem = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        print(f"torch.cuda.max_memory_allocated() = {max_mem}")

    finally:
        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    main()
