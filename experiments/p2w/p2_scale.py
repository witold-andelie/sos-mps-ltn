import gc
import json
import sys
import time
import numpy as np
import torch

from aml_walks import TemporalWalkIndex, count_walks, forward_backward
from p2_walks import forall2, forward_p2
from ref_g1_models import FormS, normalize_rows

torch.set_num_threads(4)

GPU_LIMIT_BYTES = 7_000_000_000  # Stay strictly under 7 GB GPU memory


def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cleanup_cuda(model=None):
    if model is not None:
        model.zero_grad(set_to_none=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def make_model(chi: int, device: torch.device) -> FormS:
    torch.manual_seed(134)
    model = FormS(K=3, d=8, chi_list=[1, chi, chi, chi], q=2, m=2).to(
        device=device, dtype=torch.float32
    )
    return model


def run_warmup(src_np, dst_np, t_np, U_cpu, D: float, chi: int, with_grad: bool, device: torch.device):
    E_warm = min(100_000, len(src_np))
    idx_w = TemporalWalkIndex(
        src_np[:E_warm], dst_np[:E_warm], t_np[:E_warm], D, device=device
    )
    U_w = U_cpu[:E_warm].to(device)
    model_w = make_model(chi, device)

    if with_grad:
        U_w.requires_grad_(True)
        model_w.zero_grad(set_to_none=True)
        f2_w = forall2(model_w, U_w, idx_w, chunk_size=50_000)
        f2_w.backward()
    else:
        with torch.no_grad():
            _ = forward_backward(model_w, U_w, idx_w, chunk_size=50_000)
            _ = forward_p2(model_w, U_w, idx_w, chunk_size=50_000)

    sync_cuda()
    del idx_w, U_w, model_w
    cleanup_cuda()


def measure_p1(
    model: FormS,
    U_dev: torch.Tensor,
    index: TemporalWalkIndex,
    with_grad: bool,
    chunk_size: int = 250_000,
) -> dict:
    cleanup_cuda(model)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        counts = count_walks(index, model.K)
        N_w = int(round(counts[0].sum().item()))
        del counts

    sync_cuda()
    t0 = time.perf_counter()

    if with_grad:
        U_in = U_dev.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        Z, marginals = forward_backward(model, U_in, index, chunk_size=chunk_size)
        del marginals
        f1 = Z / N_w
        f1.backward()
        z_val = float(Z.detach().item())
        f1_val = float(f1.detach().item())
        del U_in, Z, f1
    else:
        with torch.no_grad():
            Z, marginals = forward_backward(model, U_dev, index, chunk_size=chunk_size)
            z_val = float(Z.item())
            f1_val = z_val / N_w if N_w > 0 else float("nan")
            del Z, marginals

    sync_cuda()
    elapsed = time.perf_counter() - t0
    peak_mem = (
        int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    )
    cleanup_cuda(model)
    return {
        "status": "OK",
        "wall_time_sec": elapsed,
        "peak_gpu_memory_bytes": peak_mem,
        "N_w": N_w,
        "Z": z_val,
        "forall1": f1_val,
    }


def _attempt_p2_single(
    model: FormS,
    U_dev: torch.Tensor,
    index: TemporalWalkIndex,
    with_grad: bool,
    chunk_size: int,
) -> dict:
    cleanup_cuda(model)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    sync_cuda()
    t0 = time.perf_counter()

    if with_grad:
        U_in = U_dev.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        f2, Z, Z2, N_w = forall2(
            model, U_in, index, chunk_size=chunk_size, return_details=True
        )
        f2.backward()
        sync_cuda()
        elapsed = time.perf_counter() - t0
        peak_mem = (
            int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        )
        z_val = float(Z.detach().item())
        z2_val = float(Z2.detach().item())
        f2_val = float(f2.detach().item())
        f1_val = z_val / N_w if N_w > 0 else float("nan")
        grad_u_norm = float(torch.linalg.norm(U_in.grad.reshape(-1)).item())
        grad_theta_norms = [
            float(torch.linalg.norm(p.grad.reshape(-1)).item()) for p in model.Theta
        ]
        del U_in, f2, Z, Z2
        cleanup_cuda(model)
        return {
            "status": "OK",
            "chunk_size": chunk_size,
            "wall_time_sec": elapsed,
            "forward_p2_only_time_sec": None,
            "peak_gpu_memory_bytes": peak_mem,
            "N_w": N_w,
            "Z": z_val,
            "Z2": z2_val,
            "forall1": f1_val,
            "forall2": f2_val,
            "grad_U_norm": grad_u_norm,
            "grad_Theta_norms": grad_theta_norms,
        }
    else:
        with torch.no_grad():
            Z, marginals = forward_backward(model, U_dev, index, chunk_size=chunk_size)
            del marginals
            sync_cuda()
            t_p2_start = time.perf_counter()
            Z2, N_w = forward_p2(model, U_dev, index, chunk_size=chunk_size)
            radicand = (1.0 - 2.0 * (Z / N_w) + (Z2 / N_w)).clamp_min(0.0)
            f2 = 1.0 - torch.sqrt(radicand)
            sync_cuda()
            t_end = time.perf_counter()

            elapsed_total = t_end - t0
            elapsed_p2_only = t_end - t_p2_start
            peak_mem = (
                int(torch.cuda.max_memory_allocated())
                if torch.cuda.is_available()
                else 0
            )
            z_val = float(Z.item())
            z2_val = float(Z2.item())
            f2_val = float(f2.item())
            f1_val = z_val / N_w if N_w > 0 else float("nan")
            del Z, Z2, f2
            cleanup_cuda(model)
            return {
                "status": "OK",
                "chunk_size": chunk_size,
                "wall_time_sec": elapsed_total,
                "forward_p2_only_time_sec": elapsed_p2_only,
                "peak_gpu_memory_bytes": peak_mem,
                "N_w": N_w,
                "Z": z_val,
                "Z2": z2_val,
                "forall1": f1_val,
                "forall2": f2_val,
            }


def run_config_on_edges(
    src_np,
    dst_np,
    t_np,
    U_cpu: torch.Tensor,
    E_sub: int,
    D: float,
    chi: int,
    with_grad: bool,
    chunk_sizes: list[int],
    device: torch.device,
    log_fn,
) -> dict:
    mode_str = "grad" if with_grad else "no_grad"
    log_fn(f"--- Running chi={chi}, mode={mode_str}, E={E_sub} ---")

    index = TemporalWalkIndex(
        src_np[:E_sub], dst_np[:E_sub], t_np[:E_sub], D, device=device
    )
    U_dev = U_cpu[:E_sub].to(device)
    model = make_model(chi, device)

    # Measure p = 1 forward_backward baseline on the same E_sub
    p1_res = measure_p1(model, U_dev, index, with_grad=with_grad, chunk_size=250_000)
    log_fn(
        f"  [p=1 baseline] chi={chi} mode={mode_str} E={E_sub}: "
        f"time={p1_res['wall_time_sec']:.4f}s peak_mem={p1_res['peak_gpu_memory_bytes'] / 1e6:.1f}MB "
        f"N_w={p1_res['N_w']} Z={p1_res['Z']:.6f} forall1={p1_res['forall1']:.6f}"
    )

    chunk_attempts = []
    p2_success = None

    for cs in chunk_sizes:
        try:
            res = _attempt_p2_single(
                model, U_dev, index, with_grad=with_grad, chunk_size=cs
            )
            chunk_attempts.append({"chunk_size": cs, "status": "OK"})
            p2_success = res
            break
        except torch.cuda.OutOfMemoryError:
            peak_oom = (
                int(torch.cuda.max_memory_allocated())
                if torch.cuda.is_available()
                else 0
            )
            cleanup_cuda(model)
            log_fn(
                f"  [p=2 OOM] chi={chi} mode={mode_str} E={E_sub} chunk_size={cs} "
                f"(peak allocated before OOM: {peak_oom / 1e6:.1f}MB)"
            )
            chunk_attempts.append(
                {
                    "chunk_size": cs,
                    "status": "OOM",
                    "peak_gpu_memory_bytes_before_oom": peak_oom,
                }
            )

    del index, U_dev, model
    cleanup_cuda()

    if p2_success is not None:
        ratio_total = p2_success["wall_time_sec"] / max(p1_res["wall_time_sec"], 1e-12)
        ratio_p2_only = (
            p2_success["forward_p2_only_time_sec"] / max(p1_res["wall_time_sec"], 1e-12)
            if p2_success["forward_p2_only_time_sec"] is not None
            else None
        )
        p2_success["p1_wall_time_sec"] = p1_res["wall_time_sec"]
        p2_success["p1_peak_gpu_memory_bytes"] = p1_res["peak_gpu_memory_bytes"]
        p2_success["ratio_to_p1"] = ratio_total
        p2_success["ratio_forward_p2_only_to_p1"] = ratio_p2_only
        p2_success["E"] = E_sub
        p2_success["chi"] = chi
        p2_success["with_grad"] = with_grad
        p2_success["chunk_attempts"] = chunk_attempts

        p2_only_str = (
            f" (p2_only={p2_success['forward_p2_only_time_sec']:.4f}s, ratio_p2_only={ratio_p2_only:.2f}x)"
            if ratio_p2_only is not None
            else ""
        )
        log_fn(
            f"  [p=2 OK] chi={chi} mode={mode_str} E={E_sub} chunk={p2_success['chunk_size']}: "
            f"time={p2_success['wall_time_sec']:.4f}s{p2_only_str} "
            f"ratio_to_p1={ratio_total:.2f}x "
            f"peak_mem={p2_success['peak_gpu_memory_bytes'] / 1e6:.1f}MB | "
            f"N_w={p2_success['N_w']} Z={p2_success['Z']:.6f} Z2={p2_success['Z2']:.6f} "
            f"forall1={p2_success['forall1']:.6f} forall2={p2_success['forall2']:.6f}"
        )
        return p2_success

    return {
        "status": "OOM",
        "E": E_sub,
        "chi": chi,
        "with_grad": with_grad,
        "p1_wall_time_sec": p1_res["wall_time_sec"],
        "p1_peak_gpu_memory_bytes": p1_res["peak_gpu_memory_bytes"],
        "N_w": p1_res["N_w"],
        "Z": p1_res["Z"],
        "forall1": p1_res["forall1"],
        "chunk_attempts": chunk_attempts,
    }


def main():
    quick = "--quick" in sys.argv
    log_path = "p2_scale_quick.log" if quick else "p2_scale.log"
    json_path = "results_scale_quick.json" if quick else "results_scale.json"

    log_lines = []

    def log(msg: str):
        print(msg, flush=True)
        log_lines.append(msg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        total_vram = torch.cuda.get_device_properties(0).total_memory
        frac = min(1.0, GPU_LIMIT_BYTES / float(total_vram))
        torch.cuda.set_per_process_memory_fraction(frac, 0)
        gpu_name = torch.cuda.get_device_name(0)
    else:
        total_vram = 0
        gpu_name = "CPU"

    log(
        f"p2_scale.py starting (quick={quick}, device={device}, gpu={gpu_name}, "
        f"total_vram={total_vram / 1e9:.2f}GB, cap={GPU_LIMIT_BYTES / 1e9:.2f}GB)"
    )

    with np.load("prep/aml.npz", allow_pickle=False) as data:
        E_full = len(data["src"])
        E_target = min(200_000, E_full) if quick else E_full
        src_np = np.array(data["src"][:E_target], dtype=np.int64, copy=True)
        dst_np = np.array(data["dst"][:E_target], dtype=np.int64, copy=True)
        t_np = np.array(data["t"][:E_target], dtype=np.int64, copy=True)

    D = 1440.0
    K = 3
    d = 8

    log(f"Loaded AML edges: E_target={E_target} (E_full={E_full}), D={D}, K={K}, d={d}")

    torch.manual_seed(0)
    U_cpu = normalize_rows(torch.randn(E_target, d, dtype=torch.float32))

    chunk_sizes = [100_000, 50_000] if quick else [250_000, 100_000, 50_000]
    fallback_subsets = [500_000, 1_000_000, 2_000_000]

    all_results = []
    global_max_mem = 0

    for chi in [2, 4]:
        for with_grad in [False, True]:
            # Warm-up on 100,000 edges
            run_warmup(
                src_np,
                dst_np,
                t_np,
                U_cpu,
                D=D,
                chi=chi,
                with_grad=with_grad,
                device=device,
            )

            res = run_config_on_edges(
                src_np,
                dst_np,
                t_np,
                U_cpu,
                E_sub=E_target,
                D=D,
                chi=chi,
                with_grad=with_grad,
                chunk_sizes=chunk_sizes,
                device=device,
                log_fn=log,
            )
            if res.get("peak_gpu_memory_bytes", 0) > global_max_mem:
                global_max_mem = res["peak_gpu_memory_bytes"]

            if res["status"] == "OOM" and not quick:
                log(
                    f"  -> Full graph (E={E_target}) OOM for chi={chi}, with_grad={with_grad}; "
                    f"falling back to subsets {fallback_subsets}"
                )
                subset_results = []
                max_subset_reached = 0
                for E_sub in fallback_subsets:
                    if E_sub >= E_target:
                        continue
                    sub_res = run_config_on_edges(
                        src_np,
                        dst_np,
                        t_np,
                        U_cpu,
                        E_sub=E_sub,
                        D=D,
                        chi=chi,
                        with_grad=with_grad,
                        chunk_sizes=chunk_sizes,
                        device=device,
                        log_fn=log,
                    )
                    if sub_res.get("peak_gpu_memory_bytes", 0) > global_max_mem:
                        global_max_mem = sub_res["peak_gpu_memory_bytes"]
                    subset_results.append(sub_res)
                    if sub_res["status"] == "OK":
                        max_subset_reached = E_sub
                res["fallback_subsets"] = subset_results
                res["max_subset_reached"] = max_subset_reached
                log(
                    f"  -> Fallback summary for chi={chi}, with_grad={with_grad}: "
                    f"max_subset_reached={max_subset_reached}"
                )

            all_results.append(res)

    current_max_mem = (
        int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    )
    final_max_mem = max(global_max_mem, current_max_mem)
    log("-" * 80)
    log(f"torch.cuda.max_memory_allocated(): {final_max_mem}")

    output_data = {
        "quick": quick,
        "E_target": E_target,
        "D": D,
        "K": K,
        "d": d,
        "q": 2,
        "m": 2,
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_limit_bytes": GPU_LIMIT_BYTES,
        "max_cuda_memory_allocated_bytes": final_max_mem,
        "results": all_results,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
