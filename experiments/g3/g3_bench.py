"""Microbenchmark of one training step at full batch size."""

from __future__ import annotations

import time

import torch

from g3_common import (
    bce_clamped,
    cfg_full,
    efficient_renyi2_sum,
    eval_G,
    make_dataset,
    make_form_s,
    seed_all,
    setup_script,
    train_model,
)


def main():
    with setup_script("g3_bench.log"):
        cfg = cfg_full()
        seed_all(0)
        ds = make_dataset("R1", 0, n_pos=cfg.n_pos, n_neg=cfg.n_neg,
                          n_test_pos=64, n_test_neg=64)
        model = make_form_s(cfg.K, cfg.d, cfg.chi, cfg.q, cfg.m)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        U, idx, y = ds["U"], ds["train_idx"], ds["train_y"]
        print(f"B={idx.shape[0]}", flush=True)

        def step(beta):
            opt.zero_grad(set_to_none=True)
            G = eval_G(model, U, idx)
            loss = bce_clamped(G, y)
            if beta > 0:
                loss = loss + beta * efficient_renyi2_sum(model)
            loss.backward()
            opt.step()
            return float(loss.detach())

        for name, beta, n in (("b0_warmup", 0.0, 5), ("b0", 0.0, 20),
                              ("b03_warmup", 0.03, 3), ("b03", 0.03, 10)):
            t0 = time.perf_counter()
            last = None
            for _ in range(n):
                last = step(beta)
            dt = (time.perf_counter() - t0) / n
            print(f"{name}: {dt*1000:.2f} ms/step  last_loss={last:.6f}", flush=True)

        from g3_common import build_E_from_model, renyi2_sum_unweighted
        with torch.no_grad():
            E = build_E_from_model(model)
            r_dense = float(renyi2_sum_unweighted(E, cfg.K, cfg.d))
            r_gram = float(efficient_renyi2_sum(model))
        print(f"renyi2 dense={r_dense:.12e} gram_fused={r_gram:.12e} "
              f"diff={abs(r_dense-r_gram):.3e}", flush=True)


if __name__ == "__main__":
    main()
