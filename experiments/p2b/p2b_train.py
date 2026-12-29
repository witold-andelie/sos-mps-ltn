import argparse
import csv
import json
import os
import statistics
import time
import torch

from p2b_core import (
    CONFIGS,
    DomainSamplerInfo,
    TeeLogger,
    brute_force_stats,
    embedding_cosine_stats,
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

METHODS = [
    ("exact", None),
    ("uniform_masked", 64),
    ("uniform_masked", 256),
    ("uniform_masked", 1024),
    ("stratified", 64),
    ("stratified", 256),
    ("stratified", 1024),
]


def method_key(kind: str, B: int | None) -> str:
    return kind if B is None else f"{kind}_B{B}"


def save_checkpoint(path: str, model, cfg_name: str, m_key: str, seed: int, step: int):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "Theta": [p.detach().cpu().clone() for p in model.Theta],
        "cfg": cfg_name,
        "method": m_key,
        "seed": seed,
        "step": step,
    }
    torch.save(payload, path)


def sync_if_cuda(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_single(
    cfg_name: str,
    cfg: dict,
    U: torch.Tensor,
    labels: torch.Tensor,
    info: DomainSamplerInfo,
    init_state: dict,
    kind: str,
    B: int | None,
    seed: int,
    method_idx: int,
    cfg_idx: int,
    total_steps: int,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    m_key = method_key(kind, B)
    model = make_form_s(
        cfg["K"], cfg["d"], cfg["chi_list"], cfg["q"], cfg["m"],
        seed=0, dtype=torch.float32, device=device,
    )
    model.load_state_dict(init_state)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    sampler_seed = 20_000 + cfg_idx * 1000 + seed * 100 + method_idx
    gen = torch.Generator(device=device).manual_seed(sampler_seed)

    curve = []
    step_times_s = []
    absent_steps = 0

    def record_eval(step: int):
        with torch.no_grad():
            r1, r2, A1, A2, Sat = [
                float(x.item()) for x in exact_guarded(model, U, labels, cfg["C"])
            ]
        abs_frac = (absent_steps / step) if (step > 0 and kind != "exact") else 0.0
        pt = {
            "step": step,
            "r1": r1,
            "r2": r2,
            "A1": A1,
            "A2": A2,
            "Sat": Sat,
            "absent_frac": abs_frac,
        }
        curve.append(pt)
        return pt

    t_run_start = time.perf_counter()
    record_eval(0)
    if kind == "exact" and seed == 0:
        save_checkpoint(f"ckpt/{cfg_name}_exact_seed0_step0.pt", model, cfg_name, m_key, seed, 0)

    for step in range(1, total_steps + 1):
        sync_if_cuda(device)
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        if kind == "exact":
            _, _, _, _, Sat = exact_guarded(model, U, labels, cfg["C"])
            loss = 1.0 - Sat
        elif kind == "uniform_masked":
            idx_list, mask_S = sample_uniform_masked(info, B, gen)
            _, _, _, _, _, loss, any_absent, _, _ = eval_uniform_masked(
                model, U, idx_list, mask_S
            )
            if any_absent:
                absent_steps += 1
        elif kind == "stratified":
            idx_list, b_half = sample_stratified(info, B, gen)
            _, _, _, _, _, loss = eval_stratified(model, U, idx_list, b_half)
        else:
            raise ValueError(f"Unknown method kind: {kind}")

        loss.backward()
        optimizer.step()

        sync_if_cuda(device)
        step_times_s.append(time.perf_counter() - t0)

        if step % 20 == 0 or step == total_steps:
            record_eval(step)

        if kind == "exact" and seed == 0 and step in (100, 1000):
            save_checkpoint(
                f"ckpt/{cfg_name}_exact_seed0_step{step}.pt",
                model, cfg_name, m_key, seed, step,
            )

    save_checkpoint(
        f"ckpt/{cfg_name}_{m_key}_seed{seed}_final.pt",
        model, cfg_name, m_key, seed, total_steps,
    )

    bf = brute_force_stats(model, U, labels, chunk_size=524_288, compute_auc=True)
    sync_if_cuda(device)
    total_time_s = time.perf_counter() - t_run_start
    median_step_ms = 1000.0 * statistics.median(step_times_s)

    final_pt = curve[-1]
    print(
        f"  [{cfg_name}][seed={seed}][{m_key:20s}] "
        f"Sat={final_pt['Sat']:.5f} A1={final_pt['A1']:.5f} A2={final_pt['A2']:.5f} "
        f"AUC={bf['roc_auc']:.5f} abs={final_pt['absent_frac']:.4f} "
        f"med={median_step_ms:.2f}ms tot={total_time_s:.2f}s"
    )

    run_res = {
        "cfg": cfg_name,
        "method": m_key,
        "kind": kind,
        "B": B,
        "seed": seed,
        "total_steps": total_steps,
        "final": {
            "r1": final_pt["r1"],
            "r2": final_pt["r2"],
            "A1": final_pt["A1"],
            "A2": final_pt["A2"],
            "Sat": final_pt["Sat"],
            "absent_frac": final_pt["absent_frac"],
            "roc_auc": bf["roc_auc"],
            "bf_r1": bf["r1"],
            "bf_r2": bf["r2"],
        },
        "median_step_ms": median_step_ms,
        "total_time_s": total_time_s,
        "curve": curve,
    }

    csv_rows = [
        {
            "cfg": cfg_name,
            "method": m_key,
            "B": "" if B is None else B,
            "seed": seed,
            "step": pt["step"],
            "r1": pt["r1"],
            "r2": pt["r2"],
            "A1": pt["A1"],
            "A2": pt["A2"],
            "Sat": pt["Sat"],
            "absent_frac": pt["absent_frac"],
        }
        for pt in curve
    ]
    return run_res, csv_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    setup_runtime()
    device = get_device()
    log_path = "p2b_train_quick.log" if args.quick else "p2b_train.log"

    cfg_names = ["cfgA"] if args.quick else ["cfgA", "cfgB"]
    seeds = [0, 1] if args.quick else [0, 1, 2, 3, 4]
    total_steps = 100 if args.quick else 1000

    with TeeLogger(log_path):
        t_all = time.perf_counter()
        print(f"p2b_train.py (quick={args.quick}, device={device}, steps={total_steps}, seeds={seeds})")

        config_stats = {}
        all_runs = []
        all_csv_rows = []

        for cfg_idx, cfg_name in enumerate(cfg_names):
            cfg = CONFIGS[cfg_name]
            U, labels = generate_class_data(
                cfg["N"], cfg["C"], cfg["d"], seed=cfg["data_seed"],
                dtype=torch.float32, device=device,
            )
            within_cos, between_cos = embedding_cosine_stats(U, labels)
            print(
                f"\n=== {cfg_name}: K={cfg['K']} C={cfg['C']} N={cfg['N']} "
                f"d={cfg['d']} chi={cfg['chi_list']} q={cfg['q']} m={cfg['m']} | "
                f"within_cos={within_cos:.6f}, between_cos={between_cos:.6f} ==="
            )
            config_stats[cfg_name] = {
                **cfg,
                "within_cos": within_cos,
                "between_cos": between_cos,
            }
            info = DomainSamplerInfo(labels, cfg["C"], cfg["K"])

            for seed in seeds:
                init_seed = 10_000 + cfg_idx * 1000 + seed
                init_model = make_form_s(
                    cfg["K"], cfg["d"], cfg["chi_list"], cfg["q"], cfg["m"],
                    seed=init_seed, dtype=torch.float32, device=device,
                )
                init_state = {k: v.clone() for k, v in init_model.state_dict().items()}
                del init_model

                for method_idx, (kind, B) in enumerate(METHODS):
                    run_res, csv_rows = run_single(
                        cfg_name=cfg_name,
                        cfg=cfg,
                        U=U,
                        labels=labels,
                        info=info,
                        init_state=init_state,
                        kind=kind,
                        B=B,
                        seed=seed,
                        method_idx=method_idx,
                        cfg_idx=cfg_idx,
                        total_steps=total_steps,
                        device=device,
                    )
                    all_runs.append(run_res)
                    all_csv_rows.extend(csv_rows)

        total_elapsed = time.perf_counter() - t_all
        max_mem = max_cuda_memory_bytes()
        print(f"\nCompleted {len(all_runs)} runs in {total_elapsed:.2f}s")
        print(f"torch.cuda.max_memory_allocated() = {max_mem}")

        out = {
            "meta": {
                "quick": args.quick,
                "total_steps": total_steps,
                "seeds": seeds,
                "device": str(device),
                "total_elapsed_s": total_elapsed,
                "max_cuda_memory_bytes": max_mem,
            },
            "configs": config_stats,
            "runs": all_runs,
        }
        with open("results_train.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

        fieldnames = [
            "cfg", "method", "B", "seed", "step",
            "r1", "r2", "A1", "A2", "Sat", "absent_frac",
        ]
        with open("curves_train.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_csv_rows)


if __name__ == "__main__":
    main()
