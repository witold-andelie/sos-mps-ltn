import argparse
import csv
import gc
import json
import math
import os
import random
import statistics
import sys
import time
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from aml_walks import TemporalWalkIndex, count_walks
from g4a2_common import WalkClassifier, load_aml_npz
from axw_core import (
    D_DEFAULT,
    EPS,
    K_DEFAULT,
    EdgePrefix,
    StratifiedWalkSampler,
    UniformWalkSampler,
    edge_scores,
    encode_all_stream,
    enumerate_S,
    exact_axioms,
    sampled_axioms_from_encoder,
)


class TeeLogger:
    """Write stdout to both console and a log file."""

    def __init__(self, log_path: str, append: bool = False):
        self.terminal = sys.stdout
        mode = "a" if append else "w"
        self.log = open(log_path, mode, encoding="utf-8")

    def write(self, message: str):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _atomic_torch_save(obj, path: str):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json_dump(obj, path: str):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _write_curve_csv(curve: list[dict], path: str):
    fieldnames = [
        "step",
        "loss",
        "A1_exact",
        "A2_exact",
        "Sat_exact",
        "r1_exact",
        "r2_exact",
        "step_time_s",
        "absent_frac_window",
        "absent_frac_cum",
    ]
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in curve:
            writer.writerow(row)
    os.replace(tmp, path)


@torch.no_grad()
def _eval_exact_on_prefix(
    model: WalkClassifier,
    X_prefix: torch.Tensor,
    index_prefix: TemporalWalkIndex,
    S_walks: torch.Tensor,
    N_w: int,
    chunk_size: int,
) -> dict:
    model.eval()
    U = model.encode_all(X_prefix, chunk_size=500_000)
    res = exact_axioms(
        model.W, U, index_prefix, S_walks, N_w=N_w, chunk_size=chunk_size, eps=EPS
    )
    del U
    return {
        "A1": float(res["A1"].item()),
        "A2": float(res["A2"].item()),
        "Sat": float(res["Sat"].item()),
        "r1": float(res["r1"].item()),
        "r2": float(res["r2"].item()),
    }


def _sync_device(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_training(
    method: str,
    B: int,
    seed: int,
    steps: int,
    prefix: int | None,
    out_dir: str,
    ckpt_every: int,
    device_arg: str,
    chunk_size: int,
    data: dict | None = None,
    stop_after_step: int | None = None,
) -> dict | None:
    result_path = os.path.join(out_dir, "result.json")
    if os.path.exists(result_path):
        print(f"Found existing {result_path}; exiting at once.")
        with open(result_path, "r", encoding="utf-8") as f:
            return json.load(f)

    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    resuming = os.path.exists(ckpt_path)
    logger = TeeLogger(os.path.join(out_dir, "log.txt"), append=resuming)
    old_stdout = sys.stdout
    sys.stdout = logger

    try:
        t_run0 = time.perf_counter()
        device = resolve_device(device_arg)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        if data is None:
            data = load_aml_npz()

        E_total = data["E"]
        n_train = data["n_train"]
        n_val = data["n_val"]
        src = data["src"]
        dst = data["dst"]
        t = data["t"]
        label = data["label"]
        X_edge = data["X_edge"]
        feat_dim = X_edge.shape[1]

        prefix_n = n_train if prefix is None else int(prefix)
        assert 1 <= prefix_n <= E_total, f"Invalid prefix {prefix_n} (E={E_total})"

        print(
            f"=== axw_train: method={method} B={B} seed={seed} steps={steps} "
            f"prefix={prefix_n} chunk_size={chunk_size} device={device} resuming={resuming} ==="
        )

        # Build training prefix structures
        index_train = TemporalWalkIndex(
            src[:prefix_n], dst[:prefix_n], t[:prefix_n], D_DEFAULT, device=device
        )
        counts_train = count_walks(index_train, K_DEFAULT)
        N_w_train = int(round(counts_train[0].sum().item()))
        del counts_train
        S_train = enumerate_S(index_train, label[:prefix_n], K=K_DEFAULT)
        n_S_train = int(S_train.shape[0])
        print(f"Training prefix: E={prefix_n:,}, N_w={N_w_train:,}, |S|={n_S_train:,}")

        label_train_bool = torch.as_tensor(label[:prefix_n], device=device) > 0
        X_train = torch.from_numpy(X_edge[:prefix_n]).to(device=device, dtype=torch.float32)

        uni_sampler = None
        strat_sampler = None
        if method in ("uniform", "stratified"):
            uni_sampler = UniformWalkSampler(index_train, K=K_DEFAULT)
        if method == "stratified":
            strat_sampler = StratifiedWalkSampler(uni_sampler, S_train, label[:prefix_n])

        # Protocol: WalkClassifier initialised from torch.manual_seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = WalkClassifier(feat_dim=feat_dim, mode="exact", K=K_DEFAULT).to(device)
        params = list(model.encoder.parameters()) + list(model.W.parameters())
        optimizer = torch.optim.Adam(params, lr=0.01)

        sample_gen = torch.Generator(device=device)
        sample_gen.manual_seed(seed + 1000)

        start_step = 0
        curve = []
        step_times = []
        absent_steps = 0
        absent_window = 0
        window_count = 0

        if resuming:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            start_step = int(ckpt["step"])
            curve = list(ckpt["curve"])
            step_times = list(ckpt["step_times"])
            absent_steps = int(ckpt["absent_steps"])
            absent_window = int(ckpt["absent_window"])
            window_count = int(ckpt["window_count"])
            sample_gen.set_state(ckpt["sample_gen_state"].cpu())
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
            if device.type == "cuda" and ckpt.get("cuda_rng_state") is not None:
                torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng_state"]])
            np.random.set_state(ckpt["np_rng_state"])
            random.setstate(ckpt["py_rng_state"])
            del ckpt
            print(f"Resumed from {ckpt_path} at step {start_step}")

        if start_step == 0:
            ex0 = _eval_exact_on_prefix(
                model, X_train, index_train, S_train, N_w_train, chunk_size
            )
            curve.append(
                {
                    "step": 0,
                    "loss": 1.0 - ex0["Sat"],
                    "A1_exact": ex0["A1"],
                    "A2_exact": ex0["A2"],
                    "Sat_exact": ex0["Sat"],
                    "r1_exact": ex0["r1"],
                    "r2_exact": ex0["r2"],
                    "step_time_s": 0.0,
                    "absent_frac_window": 0.0,
                    "absent_frac_cum": 0.0,
                }
            )
            print(
                f"  step=   0 A1={ex0['A1']:.6f} A2={ex0['A2']:.6f} Sat={ex0['Sat']:.6f}"
            )

        for step in range(start_step + 1, steps + 1):
            _sync_device(device)
            t_s = time.perf_counter()

            model.train()
            optimizer.zero_grad(set_to_none=True)

            if method == "exact":
                U = model.encode_all(X_train, chunk_size=500_000)
                res = exact_axioms(
                    model.W,
                    U,
                    index_train,
                    S_train,
                    N_w=N_w_train,
                    chunk_size=chunk_size,
                    eps=EPS,
                )
                loss = 1.0 - res["Sat"]
                absent = False
            elif method == "uniform":
                walks = uni_sampler.sample(B, sample_gen)
                in_S = label_train_bool[walks].any(dim=1)
                walks_S = walks[in_S]
                walks_M = walks[~in_S]
                res = sampled_axioms_from_encoder(
                    model, X_train, walks_S, walks_M, eps=EPS
                )
                loss = 1.0 - res["Sat"]
                absent = bool(res["absent"])
            elif method == "stratified":
                walks_S, walks_M = strat_sampler.sample(B, sample_gen)
                res = sampled_axioms_from_encoder(
                    model, X_train, walks_S, walks_M, eps=EPS
                )
                loss = 1.0 - res["Sat"]
                absent = bool(res["absent"])
            else:
                raise ValueError(f"Unknown method: {method}")

            loss.backward()
            optimizer.step()

            _sync_device(device)
            dt = time.perf_counter() - t_s
            step_times.append(dt)
            loss_val = float(loss.detach().item())

            if absent:
                absent_steps += 1
                absent_window += 1
            window_count += 1

            if (step % 10 == 0) or (step == steps):
                ex = _eval_exact_on_prefix(
                    model, X_train, index_train, S_train, N_w_train, chunk_size
                )
                abs_win = absent_window / max(window_count, 1)
                abs_cum = absent_steps / step
                curve.append(
                    {
                        "step": step,
                        "loss": loss_val,
                        "A1_exact": ex["A1"],
                        "A2_exact": ex["A2"],
                        "Sat_exact": ex["Sat"],
                        "r1_exact": ex["r1"],
                        "r2_exact": ex["r2"],
                        "step_time_s": dt,
                        "absent_frac_window": abs_win,
                        "absent_frac_cum": abs_cum,
                    }
                )
                absent_window = 0
                window_count = 0
                extra = f" absent_cum={abs_cum:.3f}" if method != "exact" else ""
                print(
                    f"  step={step:4d} loss={loss_val:.6f} A1={ex['A1']:.6f} A2={ex['A2']:.6f} "
                    f"Sat={ex['Sat']:.6f} dt={dt:.4f}s{extra}"
                )

            if (step % ckpt_every == 0) or (
                stop_after_step is not None and step == stop_after_step
            ):
                ckpt_obj = {
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "curve": curve,
                    "step_times": step_times,
                    "absent_steps": absent_steps,
                    "absent_window": absent_window,
                    "window_count": window_count,
                    "sample_gen_state": sample_gen.get_state().cpu(),
                    "torch_rng_state": torch.get_rng_state().cpu(),
                    "cuda_rng_state": (
                        [s.cpu() for s in torch.cuda.get_rng_state_all()]
                        if device.type == "cuda"
                        else None
                    ),
                    "np_rng_state": np.random.get_state(),
                    "py_rng_state": random.getstate(),
                }
                _atomic_torch_save(ckpt_obj, ckpt_path)
                _write_curve_csv(curve, os.path.join(out_dir, "curve.csv"))

            if stop_after_step is not None and step == stop_after_step:
                print(f"Stopped after step {step} as requested (checkpoint saved).")
                return None

        # Final exact evaluation on training prefix
        final_train = _eval_exact_on_prefix(
            model, X_train, index_train, S_train, N_w_train, chunk_size
        )

        # Free training prefix tensors before full val/test evaluation
        del X_train, index_train, S_train, label_train_bool, uni_sampler, strat_sampler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Validation prefix (first n_val edges), scored on [n_train:n_val]
        index_val = TemporalWalkIndex(
            src[:n_val], dst[:n_val], t[:n_val], D_DEFAULT, device=device
        )
        counts_val = count_walks(index_val, K_DEFAULT)
        U_val = encode_all_stream(model, torch.from_numpy(X_edge[:n_val]), device)
        val_prefix = EdgePrefix(
            E=n_val,
            X=None,
            U=U_val,
            index=index_val,
            counts=counts_val,
            N_w=0,
            K=K_DEFAULT,
        )
        scores_val_all = edge_scores(model, val_prefix, chunk_size=chunk_size).cpu().numpy()
        val_scores = scores_val_all[n_train:n_val]
        val_labels = label[n_train:n_val]
        val_pr_auc = float(average_precision_score(val_labels, val_scores))
        val_roc_auc = float(roc_auc_score(val_labels, val_scores))
        del index_val, counts_val, U_val, val_prefix, scores_val_all
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Test prefix (all edges), scored on [n_val:E_total]
        index_test = TemporalWalkIndex(src, dst, t, D_DEFAULT, device=device)
        counts_test = count_walks(index_test, K_DEFAULT)
        U_test = encode_all_stream(model, torch.from_numpy(X_edge), device)
        test_prefix = EdgePrefix(
            E=E_total,
            X=None,
            U=U_test,
            index=index_test,
            counts=counts_test,
            N_w=0,
            K=K_DEFAULT,
        )
        scores_test_all = edge_scores(model, test_prefix, chunk_size=chunk_size).cpu().numpy()
        test_scores = scores_test_all[n_val:E_total]
        test_labels = label[n_val:E_total]
        test_pr_auc = float(average_precision_score(test_labels, test_scores))
        test_roc_auc = float(roc_auc_score(test_labels, test_scores))
        del index_test, counts_test, U_test, test_prefix, scores_test_all
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        peak_mem_bytes = (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else 0
        )
        gpu_name = (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        )
        median_step_s = float(statistics.median(step_times)) if step_times else 0.0
        total_time_s = time.perf_counter() - t_run0

        print(f"torch.cuda.max_memory_allocated(): {peak_mem_bytes}")
        print(
            f"Final train: A1={final_train['A1']:.6f} A2={final_train['A2']:.6f} Sat={final_train['Sat']:.6f}"
        )
        print(
            f"Val  [n_train:n_val]: PR-AUC={val_pr_auc:.6f} ROC-AUC={val_roc_auc:.6f}"
        )
        print(
            f"Test [n_val:E]:       PR-AUC={test_pr_auc:.6f} ROC-AUC={test_roc_auc:.6f}"
        )
        print(
            f"GPU={gpu_name} torch={torch.__version__} peak_mem={peak_mem_bytes / (1024**2):.1f} MB "
            f"median_step={median_step_s:.4f}s total={total_time_s:.2f}s"
        )

        result = {
            "method": method,
            "B": B if method != "exact" else None,
            "seed": seed,
            "steps": steps,
            "prefix": prefix_n,
            "N_w_train": N_w_train,
            "n_S_train": n_S_train,
            "chunk_size": chunk_size,
            "device": str(device),
            "A1": final_train["A1"],
            "A2": final_train["A2"],
            "Sat": final_train["Sat"],
            "r1": final_train["r1"],
            "r2": final_train["r2"],
            "absent_axiom_steps": absent_steps if method != "exact" else 0,
            "absent_axiom_frac": (absent_steps / steps) if (method != "exact" and steps > 0) else 0.0,
            "val_pr_auc": val_pr_auc,
            "val_roc_auc": val_roc_auc,
            "test_pr_auc": test_pr_auc,
            "test_roc_auc": test_roc_auc,
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "peak_gpu_memory_bytes": peak_mem_bytes,
            "peak_gpu_memory_mb": peak_mem_bytes / (1024.0 ** 2),
            "median_step_time_s": median_step_s,
            "total_time_s": total_time_s,
        }
        _write_curve_csv(curve, os.path.join(out_dir, "curve.csv"))
        _atomic_json_dump(result, result_path)
        return result
    finally:
        sys.stdout = old_stdout
        logger.close()


def run_local_smoke(args):
    print("=== Running --local-smoke ===")
    data = load_aml_npz()
    smoke_prefix = 200_000
    smoke_steps = 20
    smoke_seed = 0
    smoke_B = 1024
    smoke_chunk = min(args.chunk_size, 100_000)

    r_exact = run_training(
        method="exact",
        B=smoke_B,
        seed=smoke_seed,
        steps=smoke_steps,
        prefix=smoke_prefix,
        out_dir="smoke/exact",
        ckpt_every=10,
        device_arg=args.device,
        chunk_size=smoke_chunk,
        data=data,
    )
    r_uni = run_training(
        method="uniform",
        B=smoke_B,
        seed=smoke_seed,
        steps=smoke_steps,
        prefix=smoke_prefix,
        out_dir="smoke/uniform",
        ckpt_every=10,
        device_arg=args.device,
        chunk_size=smoke_chunk,
        data=data,
    )
    r_strat = run_training(
        method="stratified",
        B=smoke_B,
        seed=smoke_seed,
        steps=smoke_steps,
        prefix=smoke_prefix,
        out_dir="smoke/stratified",
        ckpt_every=10,
        device_arg=args.device,
        chunk_size=smoke_chunk,
        data=data,
    )

    # Resume test: exact for 10 steps, stop, resume to 20 steps
    if not os.path.exists("smoke/exact_resume/result.json"):
        run_training(
            method="exact",
            B=smoke_B,
            seed=smoke_seed,
            steps=smoke_steps,
            prefix=smoke_prefix,
            out_dir="smoke/exact_resume",
            ckpt_every=10,
            device_arg=args.device,
            chunk_size=smoke_chunk,
            data=data,
            stop_after_step=10,
        )
    r_resume = run_training(
        method="exact",
        B=smoke_B,
        seed=smoke_seed,
        steps=smoke_steps,
        prefix=smoke_prefix,
        out_dir="smoke/exact_resume",
        ckpt_every=10,
        device_arg=args.device,
        chunk_size=smoke_chunk,
        data=data,
    )

    keys_to_check = [
        "A1",
        "A2",
        "Sat",
        "r1",
        "r2",
        "val_pr_auc",
        "val_roc_auc",
        "test_pr_auc",
        "test_roc_auc",
    ]
    def _val_diff(a: float, b: float) -> float:
        if math.isnan(a) and math.isnan(b):
            return 0.0
        if math.isnan(a) or math.isnan(b):
            return float("inf")
        return abs(a - b)

    max_diff = max(_val_diff(r_exact[k], r_resume[k]) for k in keys_to_check)

    with open("smoke/exact/curve.csv", "r", encoding="utf-8") as f1, open(
        "smoke/exact_resume/curve.csv", "r", encoding="utf-8"
    ) as f2:
        c1 = list(csv.DictReader(f1))
        c2 = list(csv.DictReader(f2))
    curve_match = (len(c1) == len(c2)) and all(
        _val_diff(float(a[k]), float(b[k])) <= 1e-7
        for a, b in zip(c1, c2)
        for k in ("A1_exact", "A2_exact", "Sat_exact", "loss")
    )

    resume_pass = (max_diff <= 1e-7) and curve_match
    print(
        f"SMOKE RESUME CHECK: {'PASS' if resume_pass else 'FAIL'} "
        f"(max_diff={max_diff:.2e}, curve_match={curve_match})"
    )

    summary = {
        "exact": r_exact,
        "uniform": r_uni,
        "stratified": r_strat,
        "exact_resume": r_resume,
        "resume_pass": resume_pass,
        "resume_max_diff": max_diff,
        "resume_curve_match": curve_match,
    }
    _atomic_json_dump(summary, "smoke/smoke_summary.json")


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method", choices=["exact", "uniform", "stratified"], default=None
    )
    parser.add_argument("--B", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--prefix", type=int, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--ckpt-every", type=int, default=10)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--local-smoke", action="store_true")
    args = parser.parse_args()

    if args.local_smoke:
        run_local_smoke(args)
        return

    if args.method is None or args.out is None:
        parser.error("--method and --out are required unless --local-smoke is set.")

    run_training(
        method=args.method,
        B=args.B,
        seed=args.seed,
        steps=args.steps,
        prefix=args.prefix,
        out_dir=args.out,
        ckpt_every=args.ckpt_every,
        device_arg=args.device,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()
