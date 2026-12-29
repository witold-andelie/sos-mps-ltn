import argparse
import gc
import json
import math
import sys
import time
import numpy as np
import torch

from ref_g1_models import FormS, normalize_rows
from aml_walks import TemporalWalkIndex, count_walks, forward_backward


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


def format_bytes(b: int) -> str:
    return f"{b / (1024 ** 3):.3f} GB ({b / (1024 ** 2):.1f} MB)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run on a small prefix of the data")
    args = parser.parse_args()

    t_total0 = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    log_name = "aml_scale_quick.log" if args.quick else "aml_scale.log"
    logger = TeeLogger(log_name)
    sys.stdout = logger

    results = {"quick": bool(args.quick), "cuda_available": torch.cuda.is_available()}
    try:
        print(f"Loading prep/aml.npz (quick={args.quick}) ...")
        with np.load("prep/aml.npz", allow_pickle=False) as data:
            src = data["src"]
            dst = data["dst"]
            t = data["t"]
            label = data["label"]
            num_accounts = int(data["num_accounts"])

        if args.quick:
            cap = min(200_000, len(src))
            src = src[:cap].copy()
            dst = dst[:cap].copy()
            t = t[:cap].copy()
            label = label[:cap].copy()
            num_accounts = int(max(src.max(), dst.max())) + 1

        E = len(src)
        print(f"Loaded E={E:,}, num_accounts={num_accounts:,}, positives={int(label.sum()):,}")
        results["E"] = E
        results["num_accounts"] = num_accounts

        # ------------------------------------------------------------------
        # Part 1: Counts
        # ------------------------------------------------------------------
        print("\n=== Part 1: Exact walk counts ===")
        t_p1_start = time.perf_counter()
        in_deg_max = int(np.bincount(dst, minlength=num_accounts).max())
        out_deg_max = int(np.bincount(src, minlength=num_accounts).max())
        print(f"Largest account in-degree = {in_deg_max:,}, out-degree = {out_deg_max:,}")

        is_laund = label == 1
        is_non_laund = ~is_laund
        n_laund = int(is_laund.sum())
        n_non_laund = int(is_non_laund.sum())

        mask_laund_t = torch.from_numpy(is_laund.astype(np.float64))
        mask_non_laund_t = torch.from_numpy(is_non_laund.astype(np.float64))
        is_laund_t = torch.from_numpy(is_laund)
        is_non_laund_t = torch.from_numpy(is_non_laund)

        counts_results = []
        for D in (240.0, 1440.0, math.inf):
            D_label = "inf" if math.isinf(D) else str(int(D))
            t_idx = time.perf_counter()
            idx_cpu = TemporalWalkIndex(src, dst, t, D, device="cpu")
            print(f"  Built CPU index for D={D_label} in {time.perf_counter() - t_idx:.2f}s")

            for K in (2, 3, 4, 5, 6):
                c_all = count_walks(idx_cpu, K, mask=None)
                N_K = float(c_all[0].sum().item())

                c_laund = count_walks(idx_cpu, K, mask=mask_laund_t)
                N_K_laund = float(c_laund[0].sum().item())

                c_non = count_walks(idx_cpu, K, mask=mask_non_laund_t)
                N_K_non = float(c_non[0].sum().item())
                N_K_any_laund = N_K - N_K_non

                entry = {
                    "D": D_label,
                    "K": K,
                    "N_K": N_K,
                    "N_K_all_laund": N_K_laund,
                    "N_K_non_laund": N_K_non,
                    "N_K_at_least_one_laund": N_K_any_laund,
                }

                if K in (2, 3, 4):
                    on_all_laund = c_laund.sum(dim=0) > 0
                    frac_laund_on_all_laund = (
                        float((on_all_laund & is_laund_t).sum().item()) / n_laund
                        if n_laund > 0
                        else 0.0
                    )
                    on_any_walk = c_all.sum(dim=0) > 0
                    frac_laund_on_any = (
                        float((on_any_walk & is_laund_t).sum().item()) / n_laund
                        if n_laund > 0
                        else 0.0
                    )
                    frac_non_on_any = (
                        float((on_any_walk & is_non_laund_t).sum().item()) / n_non_laund
                        if n_non_laund > 0
                        else 0.0
                    )
                    entry["frac_laund_edges_on_all_laund_walk"] = frac_laund_on_all_laund
                    entry["frac_laund_edges_on_any_walk"] = frac_laund_on_any
                    entry["frac_non_laund_edges_on_any_walk"] = frac_non_on_any
                    print(
                        f"    D={D_label:>4s} K={K}: N_K={N_K:.6e}, all_laund={N_K_laund:.6e}, "
                        f"any_laund={N_K_any_laund:.6e} | "
                        f"f_L(allL)={frac_laund_on_all_laund:.6f}, "
                        f"f_L(any)={frac_laund_on_any:.6f}, f_NL(any)={frac_non_on_any:.6f}"
                    )
                else:
                    print(
                        f"    D={D_label:>4s} K={K}: N_K={N_K:.6e}, all_laund={N_K_laund:.6e}, "
                        f"any_laund={N_K_any_laund:.6e}"
                    )
                counts_results.append(entry)
                del c_all, c_laund, c_non

            del idx_cpu
            gc.collect()

        t_p1 = time.perf_counter() - t_p1_start
        print(f"Part 1 completed in {t_p1:.2f}s.")
        results["part1_counts"] = {
            "max_in_degree": in_deg_max,
            "max_out_degree": out_deg_max,
            "time_s": t_p1,
            "rows": counts_results,
        }

        del mask_laund_t, mask_non_laund_t, is_laund_t, is_non_laund_t, label
        gc.collect()

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Parts 2 and 3.")

        device = torch.device("cuda")
        print(f"\nGPU device: {torch.cuda.get_device_name(device)}")

        # ------------------------------------------------------------------
        # Part 2: Forward-backward without gradients (GPU)
        # ------------------------------------------------------------------
        print("\n=== Part 2: GPU forward_backward without gradients ===")
        d, q, m = 8, 2, 2
        torch.manual_seed(42)
        U_cpu_f64 = normalize_rows(torch.randn(E, d, dtype=torch.float64))
        U_gpu_f32 = U_cpu_f64.to(device=device, dtype=torch.float32)

        part2_runs = []
        part2_f64_diffs = []

        for D in (1440.0, math.inf):
            D_label = "inf" if math.isinf(D) else str(int(D))
            t_idx = time.perf_counter()
            idx_gpu = TemporalWalkIndex(src, dst, t, D, device=device)
            print(f"  Built GPU index for D={D_label} in {time.perf_counter() - t_idx:.2f}s")

            for K in (3, 4, 5):
                for chi in (4, 8):
                    chi_list = [1] + [chi] * K
                    torch.manual_seed(100 + K * 10 + chi)
                    model_f32 = FormS(K, d, chi_list, q, m).to(device=device, dtype=torch.float32)

                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        Z_f32, marg_f32 = forward_backward(model_f32, U_gpu_f32, idx_gpu)
                    torch.cuda.synchronize(device)
                    dt = time.perf_counter() - t0
                    peak_mem = int(torch.cuda.max_memory_allocated(device))
                    Z_val = float(Z_f32.item())

                    print(
                        f"    [float32] D={D_label:>4s} K={K} chi={chi}: "
                        f"time={dt:.3f}s, peak_gpu={format_bytes(peak_mem)}, Z={Z_val:.6e}"
                    )
                    part2_runs.append({
                        "dtype": "float32",
                        "D": D_label,
                        "K": K,
                        "chi": chi,
                        "time_s": dt,
                        "peak_gpu_bytes": peak_mem,
                        "Z": Z_val,
                    })

                    if K == 3 and chi == 4:
                        marg_f32_cpu = marg_f32.detach().cpu().to(torch.float64)
                        del Z_f32, marg_f32

                        # Run float64 for K=3, chi=4
                        U_gpu_f64 = U_cpu_f64.to(device=device, dtype=torch.float64)
                        torch.manual_seed(100 + K * 10 + chi)
                        model_f64 = FormS(K, d, chi_list, q, m).to(device=device, dtype=torch.float64)

                        gc.collect()
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(device)
                        torch.cuda.synchronize(device)
                        t0_64 = time.perf_counter()
                        with torch.no_grad():
                            Z_f64, marg_f64 = forward_backward(model_f64, U_gpu_f64, idx_gpu)
                        torch.cuda.synchronize(device)
                        dt_64 = time.perf_counter() - t0_64
                        peak_mem_64 = int(torch.cuda.max_memory_allocated(device))
                        Z_val_64 = float(Z_f64.item())

                        marg_f64_cpu = marg_f64.detach().cpu()
                        diff_abs = (marg_f32_cpu - marg_f64_cpu).abs()
                        nz = marg_f64_cpu.abs() > 0
                        max_rel_nz = float((diff_abs[nz] / marg_f64_cpu.abs()[nz]).max().item()) if nz.any() else 0.0
                        denom_crit = torch.where(marg_f64_cpu.abs() < 1.0, torch.ones_like(marg_f64_cpu), marg_f64_cpu.abs())
                        max_crit_diff = float((diff_abs / denom_crit).max().item())
                        rel_Z = abs(Z_val - Z_val_64) / max(abs(Z_val_64), 1e-30)

                        print(
                            f"    [float64] D={D_label:>4s} K={K} chi={chi}: "
                            f"time={dt_64:.3f}s, peak_gpu={format_bytes(peak_mem_64)}, Z={Z_val_64:.6e} | "
                            f"max_rel_diff(nz)={max_rel_nz:.3e}, max_crit_diff={max_crit_diff:.3e}, rel_Z_diff={rel_Z:.3e}"
                        )
                        part2_runs.append({
                            "dtype": "float64",
                            "D": D_label,
                            "K": K,
                            "chi": chi,
                            "time_s": dt_64,
                            "peak_gpu_bytes": peak_mem_64,
                            "Z": Z_val_64,
                        })
                        part2_f64_diffs.append({
                            "D": D_label,
                            "K": K,
                            "chi": chi,
                            "max_rel_diff_nonzero": max_rel_nz,
                            "max_crit_diff": max_crit_diff,
                            "rel_Z_diff": rel_Z,
                        })
                        del U_gpu_f64, model_f64, Z_f64, marg_f64, marg_f32_cpu, marg_f64_cpu, diff_abs
                    else:
                        del Z_f32, marg_f32

                    del model_f32
                    gc.collect()
                    torch.cuda.empty_cache()

            del idx_gpu
            gc.collect()
            torch.cuda.empty_cache()

        del U_gpu_f32
        gc.collect()
        torch.cuda.empty_cache()
        results["part2_gpu_nograd"] = {"runs": part2_runs, "f32_vs_f64": part2_f64_diffs}

        # ------------------------------------------------------------------
        # Part 3: With gradients (Z.backward()), K=3, chi=4, D=1440, float32
        # ------------------------------------------------------------------
        print("\n=== Part 3: GPU forward_backward + Z.backward() (K=3, chi=4, D=1440, float32) ===")
        limit_5gb = 5 * (1024 ** 3)
        if args.quick:
            sizes = sorted(set([min(50_000, E), min(100_000, E), E]))
        else:
            sizes = [500_000, 1_000_000, 2_000_000, E]

        part3_runs = []
        stopped_at = None
        K3, chi3 = 3, 4
        chi_list3 = [1] + [chi3] * K3

        for n_edges in sizes:
            # Conservative pre-check if a prior smaller run already exceeded 5 GB
            if stopped_at is not None:
                break

            print(f"  Testing E_sub = {n_edges:,} ...")
            try:
                idx_sub = TemporalWalkIndex(src[:n_edges], dst[:n_edges], t[:n_edges], 1440.0, device=device)
                U_sub = U_cpu_f64[:n_edges].to(device=device, dtype=torch.float32)
                torch.manual_seed(134)
                model_grad = FormS(K3, d, chi_list3, q, m).to(device=device, dtype=torch.float32)

                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)

                t0 = time.perf_counter()
                Z_g, marg_g = forward_backward(model_grad, U_sub, idx_sub)
                Z_g.backward()
                torch.cuda.synchronize(device)
                dt = time.perf_counter() - t0
                peak_mem = int(torch.cuda.max_memory_allocated(device))
                Z_val = float(Z_g.item())
                grad_norm = float(sum(p.grad.detach().pow(2).sum().item() for p in model_grad.parameters()) ** 0.5)

                print(
                    f"    E_sub={n_edges:,}: time={dt:.3f}s, peak_gpu={format_bytes(peak_mem)}, "
                    f"Z={Z_val:.6e}, grad_norm={grad_norm:.6e}"
                )
                part3_runs.append({
                    "E_sub": n_edges,
                    "status": "ok",
                    "time_s": dt,
                    "peak_gpu_bytes": peak_mem,
                    "under_5gb": peak_mem < limit_5gb,
                    "Z": Z_val,
                    "grad_norm": grad_norm,
                })

                del idx_sub, U_sub, model_grad, Z_g, marg_g
                gc.collect()
                torch.cuda.empty_cache()

                if peak_mem >= limit_5gb:
                    stopped_at = f"Exceeded 5 GB at E_sub={n_edges:,} ({format_bytes(peak_mem)})"
                    print(f"    Stopping: {stopped_at}")
            except torch.cuda.OutOfMemoryError as oom_err:
                stopped_at = f"CUDA OOM at E_sub={n_edges:,}: {oom_err}"
                print(f"    {stopped_at}")
                part3_runs.append({"E_sub": n_edges, "status": "oom"})
                gc.collect()
                torch.cuda.empty_cache()
                break

        results["part3_gpu_grad"] = {"runs": part3_runs, "stopped_at": stopped_at}

        # ------------------------------------------------------------------
        # Part 4: CPU forward_backward, K=3, chi=4, D=1440, float32, no grad
        # ------------------------------------------------------------------
        print("\n=== Part 4: CPU forward_backward (K=3, chi=4, D=1440, float32, no grad) ===")
        # Estimate CPU RAM needed:
        # index (6 * E * 8) + U (E * 8 * 4) + 3 state tensors (3 * E * 16 * 4) + cumsum slice (E * 8 * 8)
        est_cpu_bytes = E * (6 * 8 + d * 4 + 3 * chi3 * chi3 * 4 + 8 * 8)
        print(f"  Estimated CPU RAM for Part 4: {format_bytes(est_cpu_bytes)}")
        if est_cpu_bytes > 3 * (1024 ** 3):
            msg = f"Skipped: estimated RAM {format_bytes(est_cpu_bytes)} > 3 GB"
            print(f"  {msg}")
            results["part4_cpu"] = {"status": "skipped", "reason": msg, "est_bytes": est_cpu_bytes}
        else:
            idx_cpu_1440 = TemporalWalkIndex(src, dst, t, 1440.0, device="cpu")
            # Free raw numpy arrays so CPU RAM stays minimal during Part 4
            del src, dst, t
            gc.collect()

            U_cpu_f32 = U_cpu_f64.to(dtype=torch.float32)
            del U_cpu_f64
            gc.collect()

            torch.manual_seed(134)
            model_cpu = FormS(K3, d, chi_list3, q, m).to(device="cpu", dtype=torch.float32)

            t0 = time.perf_counter()
            with torch.no_grad():
                Z_c, marg_c = forward_backward(model_cpu, U_cpu_f32, idx_cpu_1440)
            dt_cpu = time.perf_counter() - t0
            Z_c_val = float(Z_c.item())
            print(f"  CPU full graph K=3, chi=4, D=1440, float32: time={dt_cpu:.3f}s, Z={Z_c_val:.6e}")
            results["part4_cpu"] = {
                "status": "ok",
                "time_s": dt_cpu,
                "est_bytes": est_cpu_bytes,
                "Z": Z_c_val,
            }
            del idx_cpu_1440, U_cpu_f32, model_cpu, Z_c, marg_c

        out_json = "results_scale_quick.json" if args.quick else "results_scale.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved {out_json}. Total time: {time.perf_counter() - t_total0:.2f}s.")
    finally:
        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    main()
