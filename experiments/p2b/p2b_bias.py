import argparse
import json
import math
import os
import time
import torch

from p2b_core import (
    CONFIGS,
    DomainSamplerInfo,
    TeeLogger,
    eval_stratified,
    eval_uniform_masked,
    exact_guarded,
    generate_class_data,
    get_device,
    make_form_s,
    max_cuda_memory_bytes,
    sample_stratified,
    sample_uniform_masked,
    setup_runtime,
)

CKPT_STEPS = [0, 100, 1000]
BATCH_SIZES = [16, 64, 256, 1024]
SAMPLERS = ["uniform_masked", "stratified"]


def load_checkpoint_into_model(path: str, model, device: torch.device):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    payload = torch.load(path, map_location=device, weights_only=True)
    with torch.no_grad():
        for p, saved in zip(model.Theta, payload["Theta"]):
            p.copy_(saved.to(device=device, dtype=p.dtype))


def summarize_samples(vals: list[float], exact_val: float) -> dict:
    n = len(vals)
    if n == 0:
        return {
            "count": 0,
            "exact": exact_val,
            "mean": None,
            "std": None,
            "se": None,
            "bias": None,
            "bias_over_se": None,
            "rmse": None,
        }
    t = torch.tensor(vals, dtype=torch.float64)
    mean_v = float(t.mean().item())
    bias = mean_v - exact_val
    rmse = float(torch.sqrt(((t - exact_val) ** 2).mean()).item())
    if n >= 2:
        std_v = float(t.std(unbiased=True).item())
        se_v = std_v / math.sqrt(n)
        bias_over_se = (bias / se_v) if se_v > 0.0 else float("nan")
    else:
        std_v = float("nan")
        se_v = float("nan")
        bias_over_se = float("nan")
    return {
        "count": n,
        "exact": exact_val,
        "mean": mean_v,
        "std": std_v,
        "se": se_v,
        "bias": bias,
        "bias_over_se": bias_over_se,
        "rmse": rmse,
    }


def flatten_grads(grads) -> torch.Tensor:
    return torch.cat([g.detach().reshape(-1).to(torch.float64) for g in grads], dim=0)


def eval_bias_case(
    model,
    U: torch.Tensor,
    labels: torch.Tensor,
    C: int,
    info: DomainSamplerInfo,
    sampler: str,
    B: int,
    R: int,
    exact_vals: dict,
    g_exact: torch.Tensor,
    gen: torch.Generator,
) -> dict:
    r1_list, r2_list, A1_list, A2_list, Sat_list = [], [], [], [], []
    absent_any_cnt = 0
    absent_S_cnt = 0
    absent_M_cnt = 0

    g_exact_norm = float(torch.linalg.norm(g_exact).item())
    g_sum = torch.zeros_like(g_exact)
    cos_list = []

    params = list(model.parameters())

    for _ in range(R):
        if sampler == "uniform_masked":
            idx_list, mask_S = sample_uniform_masked(info, B, gen)
            r1_h, r2_h, A1_h, A2_h, Sat_h, _, any_abs, abs_S, abs_M = eval_uniform_masked(
                model, U, idx_list, mask_S
            )
            if any_abs:
                absent_any_cnt += 1
            if abs_S:
                absent_S_cnt += 1
            if abs_M:
                absent_M_cnt += 1
        elif sampler == "stratified":
            idx_list, b_half = sample_stratified(info, B, gen)
            r1_h, r2_h, A1_h, A2_h, Sat_h, _ = eval_stratified(
                model, U, idx_list, b_half
            )
        else:
            raise ValueError(f"Unknown sampler: {sampler}")

        grads = torch.autograd.grad(Sat_h, params)
        g_flat = flatten_grads(grads)
        g_sum += g_flat

        g_norm = float(torch.linalg.norm(g_flat).item())
        if g_norm > 0.0 and g_exact_norm > 0.0:
            cos_b = float((torch.dot(g_flat, g_exact) / (g_norm * g_exact_norm)).item())
        else:
            cos_b = 0.0
        cos_list.append(cos_b)

        if r1_h is not None:
            r1_list.append(float(r1_h.item()))
            A1_list.append(float(A1_h.item()))
        if r2_h is not None:
            r2_list.append(float(r2_h.item()))
            A2_list.append(float(A2_h.item()))
        Sat_list.append(float(Sat_h.item()))

    g_mean = g_sum / float(R)
    g_mean_norm = float(torch.linalg.norm(g_mean).item())
    if g_mean_norm > 0.0 and g_exact_norm > 0.0:
        mean_grad_cos = float((torch.dot(g_mean, g_exact) / (g_mean_norm * g_exact_norm)).item())
    else:
        mean_grad_cos = 0.0
    mean_grad_rel_err = float(
        (torch.linalg.norm(g_mean - g_exact) / max(g_exact_norm, 1e-12)).item()
    )
    cos_t = torch.tensor(cos_list, dtype=torch.float64)
    mean_per_batch_cos = float(cos_t.mean().item())
    std_per_batch_cos = float(cos_t.std(unbiased=True).item()) if R >= 2 else float("nan")

    return {
        "sampler": sampler,
        "B": B,
        "R": R,
        "absent_any_frac": absent_any_cnt / R,
        "absent_S_frac": absent_S_cnt / R,
        "absent_M_frac": absent_M_cnt / R,
        "metrics": {
            "r1": summarize_samples(r1_list, exact_vals["r1"]),
            "r2": summarize_samples(r2_list, exact_vals["r2"]),
            "A1": summarize_samples(A1_list, exact_vals["A1"]),
            "A2": summarize_samples(A2_list, exact_vals["A2"]),
            "Sat": summarize_samples(Sat_list, exact_vals["Sat"]),
        },
        "grad": {
            "exact_norm": g_exact_norm,
            "mean_norm": g_mean_norm,
            "mean_grad_cos": mean_grad_cos,
            "mean_grad_rel_err": mean_grad_rel_err,
            "mean_per_batch_cos": mean_per_batch_cos,
            "std_per_batch_cos": std_per_batch_cos,
        },
    }


def fmt(val, spec=".5f"):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "NaN"
    return format(val, spec)


def write_summary_md(records: list[dict], path: str, R: int):
    lines = [
        f"# Bias and Gradient Analysis (`R = {R}` batches per setting)",
        "",
        "Note: For `uniform_masked`, `r1_hat` and `A1_hat` (resp. `r2_hat` and `A2_hat`) are summarized over the batches where axiom 1 (resp. axiom 2) was present; `Sat_hat` and its gradient use the absent-axiom fallback loss from `p2b_math.md` on all `R` batches.",
        "",
    ]

    grouped = {}
    for rec in records:
        grouped.setdefault((rec["cfg"], rec["step"]), []).append(rec)

    for (cfg_name, step), recs in grouped.items():
        ex = recs[0]["exact"]
        lines.append(
            f"## {cfg_name}, step {step} "
            f"(exact: A1={ex['A1']:.6f}, A2={ex['A2']:.6f}, Sat={ex['Sat']:.6f}, "
            f"r1={ex['r1']:.6e}, r2={ex['r2']:.6e})"
        )
        lines.append("")
        lines.append(
            "| Sampler | B | abs_any | Sat bias (b/SE) | Sat RMSE | "
            "A1 bias (b/SE) | A2 bias (b/SE) | r1 bias (b/SE) | r2 bias (b/SE) | "
            "cos(mean_g, g) | rel_err(mean_g) | mean batch cos |"
        )
        lines.append(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        for rec in recs:
            m = rec["metrics"]
            g = rec["grad"]
            lines.append(
                f"| {rec['sampler']} | {rec['B']} | {rec['absent_any_frac']:.4f} | "
                f"{fmt(m['Sat']['bias'], '+.5f')} ({fmt(m['Sat']['bias_over_se'], '+.2f')}) | {fmt(m['Sat']['rmse'], '.5f')} | "
                f"{fmt(m['A1']['bias'], '+.5f')} ({fmt(m['A1']['bias_over_se'], '+.2f')}) | "
                f"{fmt(m['A2']['bias'], '+.5f')} ({fmt(m['A2']['bias_over_se'], '+.2f')}) | "
                f"{fmt(m['r1']['bias'], '+.2e')} ({fmt(m['r1']['bias_over_se'], '+.2f')}) | "
                f"{fmt(m['r2']['bias'], '+.2e')} ({fmt(m['r2']['bias_over_se'], '+.2f')}) | "
                f"{g['mean_grad_cos']:.5f} | {g['mean_grad_rel_err']:.5f} | {g['mean_per_batch_cos']:.5f} |"
            )
        lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    setup_runtime()
    device = get_device()
    R = 200 if args.quick else 2000
    cfg_names = ["cfgA"] if args.quick else ["cfgA", "cfgB"]
    log_path = "p2b_bias_quick.log" if args.quick else "p2b_bias.log"

    with TeeLogger(log_path):
        t_start = time.perf_counter()
        print(f"p2b_bias.py (quick={args.quick}, R={R}, device={device}, cfgs={cfg_names})")
        records = []

        for cfg_idx, cfg_name in enumerate(cfg_names):
            cfg = CONFIGS[cfg_name]
            U, labels = generate_class_data(
                cfg["N"], cfg["C"], cfg["d"], seed=cfg["data_seed"],
                dtype=torch.float32, device=device,
            )
            info = DomainSamplerInfo(labels, cfg["C"], cfg["K"])
            model = make_form_s(
                cfg["K"], cfg["d"], cfg["chi_list"], cfg["q"], cfg["m"],
                seed=0, dtype=torch.float32, device=device,
            )

            for step in CKPT_STEPS:
                ckpt_path = f"ckpt/{cfg_name}_exact_seed0_step{step}.pt"
                load_checkpoint_into_model(ckpt_path, model, device)

                r1_t, r2_t, A1_t, A2_t, Sat_t = exact_guarded(model, U, labels, cfg["C"])
                grads_ex = torch.autograd.grad(Sat_t, list(model.parameters()))
                g_exact = flatten_grads(grads_ex)
                exact_vals = {
                    "r1": float(r1_t.item()),
                    "r2": float(r2_t.item()),
                    "A1": float(A1_t.item()),
                    "A2": float(A2_t.item()),
                    "Sat": float(Sat_t.item()),
                }
                print(
                    f"\n=== {cfg_name} step={step}: exact A1={exact_vals['A1']:.6f} "
                    f"A2={exact_vals['A2']:.6f} Sat={exact_vals['Sat']:.6f} "
                    f"||g_exact||={float(torch.linalg.norm(g_exact).item()):.6e} ==="
                )

                for s_idx, sampler in enumerate(SAMPLERS):
                    for b_idx, B in enumerate(BATCH_SIZES):
                        gen_seed = 50_000 + cfg_idx * 10_000 + step * 10 + s_idx * 100 + b_idx
                        gen = torch.Generator(device=device).manual_seed(gen_seed)
                        res = eval_bias_case(
                            model=model,
                            U=U,
                            labels=labels,
                            C=cfg["C"],
                            info=info,
                            sampler=sampler,
                            B=B,
                            R=R,
                            exact_vals=exact_vals,
                            g_exact=g_exact,
                            gen=gen,
                        )
                        rec = {
                            "cfg": cfg_name,
                            "step": step,
                            "exact": exact_vals,
                            **res,
                        }
                        records.append(rec)
                        m = res["metrics"]
                        g = res["grad"]
                        print(
                            f"  [{sampler:14s} B={B:4d}] abs={res['absent_any_frac']:.4f} "
                            f"Sat_bias={fmt(m['Sat']['bias'], '+.5f')}({fmt(m['Sat']['bias_over_se'], '+.1f')}SE) "
                            f"r1_bias={fmt(m['r1']['bias'], '+.2e')}({fmt(m['r1']['bias_over_se'], '+.1f')}SE) "
                            f"r2_bias={fmt(m['r2']['bias'], '+.2e')}({fmt(m['r2']['bias_over_se'], '+.1f')}SE) "
                            f"cos(mean_g)={g['mean_grad_cos']:.4f} rel_err={g['mean_grad_rel_err']:.4f} "
                            f"mean_cos={g['mean_per_batch_cos']:.4f}"
                        )

        elapsed = time.perf_counter() - t_start
        max_mem = max_cuda_memory_bytes()
        print(f"\nCompleted {len(records)} bias cases in {elapsed:.2f}s")
        print(f"torch.cuda.max_memory_allocated() = {max_mem}")

        out = {
            "meta": {
                "quick": args.quick,
                "R": R,
                "cfg_names": cfg_names,
                "device": str(device),
                "elapsed_s": elapsed,
                "max_cuda_memory_bytes": max_mem,
            },
            "records": records,
        }
        with open("results_bias.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        write_summary_md(records, "summary_bias.md", R)


if __name__ == "__main__":
    main()
