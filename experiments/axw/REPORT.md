# Task AXW Report

## 1. What Was Implemented

All deliverables were implemented inside the workspace using relative paths only, without modifying any reference files (`aml_walks.py`, `p2_walks.py`, `ref_g1_models.py`, `g4a2_common.py`, `aml_baselines.py`, `axw_math.md`):

- [axw_core.py](axw_core.py):
  - `EdgePrefix` and `build_prefix`: constructs `TemporalWalkIndex`, exact walk counts (`count_walks`), and optional `S_walks`.
  - `enumerate_S`: enumerates all temporal `K`-walks containing at least one laundering edge (`label > 0`) by expanding backward/forward from positive edges at each position `0..K-1` (pruned by `fwd > 0` and `bwd > 0`) and deduplicating via `torch.unique(..., dim=0)`.
  - `eval_walks_on_U` and `exact_axioms`: exact differentiable computation of `r1, r2, A1, A2, Sat` following [axw_math.md](axw_math.md) (`EPS = 1e-9`), using `p2_walks.forward_p2` for `Z2` and `FormS.forward_indexed` restricted to unique edges touched by `S_walks` for `g_S`.
  - `UniformWalkSampler` and `StratifiedWalkSampler`: exact uniform sampling over `W` (drawing the first edge proportional to `c_1(e)` via float64 prefix sums and completing the walk via `WalkSampler.sample_walks(..., k=0)`), and stratified sampling (`B // 2` uniform from `S_walks`, `B - B // 2` uniform from `M = W \ S` via rejection sampling from `W`).
  - `plugin_axioms_from_values` and `sampled_axioms_from_encoder`: plug-in estimators `r1_hat, r2_hat, A1_hat, A2_hat, Sat_hat` dropping any axiom with zero drawn walks and tracking `absent`.
  - `edge_scores(model, prefix)`: exact `p = 1` walk marginals via `forward_backward`, computing `score(e) = mean_{k: c_k(e) > 0} M_k(e) / c_k(e)` (0 if no position has `c_k(e) > 0`), with CPU-to-GPU streaming encoding (`encode_all_stream`).
- [axw_test.py](axw_test.py): float64 test suite covering 14 small random temporal graphs, 3 sampler uniformity/stratification checks (200,000 uniform draws + chi-square test), and real-data checks on `prep/aml.npz` (first 300,000 edges vs independent brute-force enumeration, plus `G_train`). Writes [results_test.json](results_test.json).
- [axw_train.py](axw_train.py): training script for `--method {exact, uniform, stratified}`, `--B`, `--seed`, `--steps`, `--prefix`, `--out`, `--ckpt-every`, `--device`, `--chunk-size`, and `--local-smoke`. Uses `WalkClassifier` initialization (`torch.manual_seed(seed)`), Adam (`lr=0.01`), `float32`, periodic exact evaluation every 10 steps, atomic checkpointing (`ckpt.pt.tmp` -> `ckpt.pt` via `os.replace`) including model, optimizer, curve, and all RNG states, immediate exit if `DIR/result.json` exists, and final validation/test `edge_scores` PR-AUC and ROC-AUC.
- [axw_time.py](axw_time.py): Colab budget-planning script (not executed locally) that times 3 exact steps on full `G_train` (`n_train = 3,047,007`, `chi = 4`) with gradients and prints `s/step` and `torch.cuda.max_memory_allocated()`.

## 2. Deviations / Notes

- **Float32 stability in `r1` and `r2` (`exact_axioms`)**: `r1` is computed as `((1.0 - g_S) ** 2).mean().clamp_min(0.0)`, which is algebraically identical to `(|S| - 2 s1 + s2) / |S|` while avoiding float32 catastrophic cancellation when `g_S -> 1`. `r2` performs `Z2.double() - s2.double()` in float64 before dividing by `n_M` and clamping at `0.0`.
- **Empty `S` on small prefixes**: On the first `200,000` (`--local-smoke`) and `300,000` (`axw_test.py`) edges of `prep/aml.npz`, `|S| = 0`. `exact_axioms` returns `NaN` for `A1`/`r1` and `Sat = A2` when `n_S == 0`; `axw_train.py` handles `NaN == NaN` in the `--local-smoke` resume comparison (added after the first smoke run flagged `abs(nan - nan)` as `FAIL` even though `exact` and `exact_resume` produced identical numbers).
- **300k real-data brute-force enumerator**: `p2_walks.enumerate_temporal_walks` is $O(E^2)$ in Python and would be prohibitive at `E = 300,000`. `axw_test.py` uses an independent $O(E + N_w)$ adjacency-list brute-force enumerator (`brute_force_prefix_counts`, without touching `TemporalWalkIndex`) for the 300,000-edge prefix check, while using `enumerate_temporal_walks` directly on all 14 small random graphs and all 3 sampler graphs.
- **`axw_math.md`**: No mathematical errors were found in [axw_math.md](axw_math.md).

## 3. Test Results (`py -3.13 -X utf8 axw_test.py`)

Summary: **17 PASS, 2 FAIL, 19 TOTAL** (11.17s, CPU float64; raw details in [results_test.json](results_test.json)).

| Case | Result | Details |
|---|---|---|
| `exact_case_01` (`E=20, D=2.0, chi=1, q=1, d=2, m=1`) | PASS | `Nw=36, |S|=16, val_rel=0.00e+00, grad_rel=1.48e-15, score_rel=2.36e-14` |
| `exact_case_02` (`E=20, D=5.0, chi=2, q=2, d=3, m=1`) | PASS | `Nw=34, |S|=30, val_rel=1.08e-15, grad_rel=3.54e-15, score_rel=2.64e-15` |
| `exact_case_03` (`E=20, D=inf, chi=3, q=1, d=2, m=2`) | PASS | `Nw=77, |S|=56, val_rel=6.79e-16, grad_rel=4.13e-15, score_rel=1.87e-15` |
| `exact_case_04` (`E=40, D=2.0, chi=2, q=1, d=3, m=2`) | PASS | `Nw=65, |S|=16, val_rel=6.03e-16, grad_rel=8.22e-16, score_rel=3.34e-15` |
| `exact_case_05` (`E=40, D=5.0, chi=3, q=2, d=2, m=1`) | PASS | `Nw=50, |S|=22, val_rel=5.00e-16, grad_rel=3.55e-14, score_rel=3.04e-15` |
| `exact_case_06` (`E=40, D=inf, chi=1, q=2, d=3, m=1`) | PASS | `Nw=201, |S|=70, val_rel=8.84e-16, grad_rel=3.10e-15, score_rel=2.03e-15` |
| `exact_case_07` (`E=80, D=2.0, chi=3, q=1, d=3, m=2`) | PASS | `Nw=275, |S|=154, val_rel=2.20e-15, grad_rel=3.86e-15, score_rel=7.58e-15` |
| `exact_case_08` (`E=80, D=5.0, chi=1, q=1, d=2, m=1`) | PASS | `Nw=356, |S|=140, val_rel=1.07e-15, grad_rel=2.14e-14, score_rel=5.13e-14` |
| `exact_case_09` (`E=80, D=inf, chi=2, q=2, d=2, m=2`) | FAIL | `Nw=679, |S|=436, val_rel=8.88e-07, grad_rel=2.50e-12, score_rel=5.00e-15` |
| `exact_case_10` (`E=20, D=5.0, chi=3, q=2, d=3, m=2`) | PASS | `Nw=18, |S|=10, val_rel=0.00e+00, grad_rel=1.70e-15, score_rel=3.51e-15` |
| `exact_case_11` (`E=40, D=2.0, chi=1, q=2, d=2, m=1`) | FAIL | `Nw=61, |S|=22, val_rel=8.88e-07, grad_rel=9.56e-13, score_rel=8.88e-16` |
| `exact_case_12` (`E=80, D=5.0, chi=2, q=1, d=3, m=1`) | PASS | `Nw=413, |S|=328, val_rel=3.23e-15, grad_rel=6.62e-15, score_rel=1.45e-14` |
| `exact_case_13` (`E=40, D=inf, chi=3, q=2, d=3, m=2`) | PASS | `Nw=189, |S|=56, val_rel=1.30e-16, grad_rel=2.40e-15, score_rel=2.41e-15` |
| `exact_case_14` (`E=80, D=2.0, chi=2, q=2, d=3, m=2`) | PASS | `Nw=291, |S|=94, val_rel=1.11e-15, grad_rel=4.87e-15, score_rel=5.22e-15` |
| `sampler_case_01` (`E=25, D=2.0`) | PASS | `Nw=25, |S|=14, chi2=20.11, p=0.6902, S_half_ok=True, M_half_ok=True` |
| `sampler_case_02` (`E=35, D=5.0`) | PASS | `Nw=83, |S|=15, chi2=84.70, p=0.3971, S_half_ok=True, M_half_ok=True` |
| `sampler_case_03` (`E=40, D=inf`) | PASS | `Nw=228, |S|=141, chi2=230.38, p=0.4250, S_half_ok=True, M_half_ok=True` |
| `real_prefix_300k` (`E=300,000`) | PASS | `Nw_axw=12,267, Nw_bf=12,267, |S|_axw=0, |S|_bf=0` |
| `real_G_train` (`n_train=3,047,007`) | PASS | `Nw=27,440,166 (expected 27,440,166), |S|=40,376 (expected 40,376)` |

**Explanation of the 2 FAILs (`exact_case_09` and `exact_case_11`)**: In both cases, `m == chi` and `q <= d` (`chi=2, q=2, d=2, m=2` and `chi=1, q=2, d=2, m=1`), which makes every `T_k` row-isometric and `P_m = I`. Consequently `FormS` evaluates identically to `G(w) = 1.0` for all walks, so `r2 = 1.0` and `A2 = 1 - sqrt(1 + 1e-9) ≈ -5.00e-10`. A 2-ULP float64 rounding difference (`4.44e-16`) in `r2` between `(Z2 - s2) / n_M` and brute-force `(g_M**2).mean()` gives `4.44e-16 / 5.00e-10 = 8.88e-7 > 1e-10` relative error in `A2`. The test threshold was kept unchanged (`< 1e-10`). Note that `WalkClassifier` uses `chi=4, q=2, d=8, m=2` (`m < chi`), so this degeneracy does not occur in training.

## 4. Local Smoke Results (`py -3.13 -X utf8 axw_train.py --local-smoke`)

Executed on `NVIDIA GeForce RTX 4060 Laptop GPU`, `torch=2.12.0+cu126`, `prefix=200,000` (`N_w=3,365`, `|S|=0`), `steps=20`, `seed=0`, `chunk_size=100,000`, outputs under `smoke/`:

| Run | A2 / Sat (final) | Val PR-AUC | Val ROC-AUC | Test PR-AUC | Test ROC-AUC | Median Step | Peak GPU Mem |
|---|---|---|---|---|---|---|---|
| `smoke/exact` | `0.999794` | `0.001073` | `0.511574` | `0.001741` | `0.497242` | `3.7109s` | `2,671,395,840 B` (`2547.6 MB`) |
| `smoke/uniform` (`B=1024`) | `0.999810` | `0.001091` | `0.514188` | `0.001788` | `0.502031` | `0.0046s` | `2,660,243,456 B` (`2537.0 MB`) |
| `smoke/stratified` (`B=1024`) | `0.999823` | `0.001059` | `0.507814` | `0.001711` | `0.492676` | `0.0054s` | `2,660,205,568 B` (`2537.0 MB`) |
| `smoke/exact_resume` (stop @ 10 -> 20) | `0.999794` | `0.001073` | `0.511574` | `0.001741` | `0.497242` | `3.7218s` | `2,671,399,424 B` (`2547.6 MB`) |

`SMOKE RESUME CHECK: PASS (max_diff=0.00e+00, curve_match=True)` — `smoke/exact` and `smoke/exact_resume` matched bit-for-bit on all scalar metrics (`result.json`) and all logged curve rows (`curve.csv`). Note `absent_axiom_frac = 1.0` on `uniform` and `stratified` in the smoke run because `|S| = 0` on the first 200,000 edges.

## 5. Notes for Colab Execution

1. **Run `axw_time.py` first**: Run `python axw_time.py` on the Colab GPU before starting the 300-step runs to measure the exact `s/step` and peak VRAM on A100/L4.
2. **Memory estimate on full `G_train` (`n_train = 3,047,007`, `chi = 4`, `chunk_size = 100,000`)**:
   - Each `(E, chi^2, chi^2)` state tensor in `forward_p2` is `3,047,007 * 256 * 4 = 3.12 GB` (`2.91 GiB`).
   - With `use_ckpt=True`, saving `S_1` and `S_2` plus the `torch.cat` peak during `_apply_phi2_k` and chunk backward recomputation (`~0.8 GB` at `chunk_size=100,000`) requires roughly **12–14 GB VRAM** (well within A100 40 GB and L4 24 GB). If needed, `--chunk-size` can be lowered (e.g., `50_000`) or raised (e.g., `250_000`).
   - Note that the local peak `2,547.6 MB` in `--local-smoke` was dominated by the final full-graph `edge_scores` evaluation on `n_val` (~4.06M edges) and `E` (~5.08M edges).
3. **Expected step time**:
   - On `200,000` edges on RTX 4060 Laptop GPU, exact steps took `3.71s/step` (training loop) and full val/test `edge_scores` + index construction took ~87s total.
   - Scaling linearly (`3,047,007 / 200,000 = 15.24x`) gives `~56s/step` on an RTX 4060 Laptop; on an A100 or L4, expect roughly **~10–25s/step** for `exact` (so 300 steps ≈ 50–125 minutes — checkpointing every 10 steps in `axw_train.py` supports seamless resume if Colab disconnects), while `uniform` and `stratified` (`B = 1024`) will take **< 0.02s/step** for training plus ~1–2 minutes for final val/test evaluation.
4. **Expected `absent_axiom_frac` on `G_train`**: Since `|S| / N_w = 40,376 / 27,440,166 = 1.471e-3`, `uniform` at `B = 1024` draws on average `1.51` positive walks per step, so roughly `exp(-1.51) ≈ 22%` of steps are expected to have an absent `A1` axiom.
