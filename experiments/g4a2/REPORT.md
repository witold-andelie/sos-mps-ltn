# Task G4a-2 Report: Exact vs Sampled Walk Quantification on IBM AML (HI-Small)

Dataset: `prep/aml.npz` (`E = 5,078,345`, `positives = 5,177`). Protocol split: train `0:3,047,007` (2,298 pos), val `3,047,007:4,062,676`, test `4,062,676:5,078,345` (`D = 1440`, `K = 3`). Code: [g4a2_common.py](g4a2_common.py), [g4a2_test.py](g4a2_test.py), [g4a2_train.py](g4a2_train.py), [g4a2_grad.py](g4a2_grad.py), [g4a2_gbt.py](g4a2_gbt.py).

## 1. Sampler Test Results (`g4a2_test.py`, CPU float64)

| Graph | E | D | Walks checked | Active / var (e,k) | Max const err | Max \|z\| (4000 draws) | Status |
|---|---|---|---|---|---|---|---|
| `random_multigraph_0_D20` | 250 | 20 | 10,700 | 535 / 503 | 4.34e-16 | 2.8644 | passed |
| `random_multigraph_1_D60` | 250 | 60 | 11,260 | 563 / 548 | 1.44e-15 | 3.5924 | passed |
| `real_slice_2539172_2540672` | 1500 | 1440 | 80 | 4 / 3 | 5.20e-18 | 0.3794 | passed |

- Enumerable graph uniformity (`E = 10`, 24 walks, `forward_backward` vs brute force max diff `1.11e-16`, 20,000 draws each):
  - `k=1, edge=0` (12 walks): `chi2 = 12.8128`, `p = 0.3057` (`obs = 1598..1736`)
  - `k=2, edge=2` (10 walks): `chi2 = 2.7050`, `p = 0.9749` (`obs = 1967..2037`)
  - `k=3, edge=8` (6 walks): `chi2 = 2.3788`, `p = 0.7946` (`obs = 3279..3386`)

## 2. Training Results (`g4a2_train.py`)

Validation choices from `--quick` (`cap=600,000`, 40 steps, exact mode): `pos_weight=100.0` (val PR-AUC `0.000520`) beat `pos_weight=10.0` (val PR-AUC `0.000286`); full-graph exact timing probe gave `33.140s/step`, `20.931s/val_eval`, fixing `num_steps = 30` across all runs.

| Mode | Seed | Steps | Step time (s) | Eval mode | Best step | Test F1 | Test P | Test R | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| `exact` | 0 | 30 | 33.096 | exact | 30 | 0.0354 | 0.0190 | 0.2532 | 0.0135 | 0.8778 |
| `norule` | 0 | 30 | 0.030 | exact | 30 | 0.0285 | 0.0149 | 0.3205 | 0.0119 | 0.8822 |
| `sampled` (S=8) | 0 | 30 | 0.467 | sampled (S=8) | 30 | 0.0350 | 0.0188 | 0.2549 | 0.0135 | 0.8776 |
| `sampled` (S=8) | 0 | 30 | 0.467 | exact | 30 | 0.0350 | 0.0188 | 0.2543 | 0.0135 | 0.8775 |
| `sampled` (S=1) | 0 | 30 | 0.209 | sampled (S=1) | 30 | 0.0362 | 0.0195 | 0.2460 | 0.0137 | 0.8780 |
| `sampled` (S=1) | 0 | 30 | 0.209 | exact | 30 | 0.0359 | 0.0194 | 0.2504 | 0.0136 | 0.8770 |
| `exact` | 1 | 30 | 33.071 | exact | 30 | 0.0228 | 0.0255 | 0.0206 | 0.0142 | 0.8905 |
| `sampled` (S=8) | 1 | 30 | 0.467 | sampled (S=8) | 30 | 0.0320 | 0.0226 | 0.0551 | 0.0132 | 0.8827 |
| `sampled` (S=8) | 1 | 30 | 0.467 | exact | 30 | 0.0350 | 0.0279 | 0.0467 | 0.0132 | 0.8826 |

Validation PR-AUC every 5 steps (step 5, 10, 15, 20, 25, 30):
- `exact` seed 0: `0.00133, 0.00232, 0.00365, 0.00460, 0.00543, 0.00625`
- `norule` seed 0: `0.00223, 0.00332, 0.00432, 0.00536, 0.00650, 0.00760`
- `sampled S=8` seed 0: `0.00133, 0.00231, 0.00364, 0.00471, 0.00553, 0.00634`
- `sampled S=1` seed 0: `0.00133, 0.00231, 0.00365, 0.00476, 0.00552, 0.00623`
- `exact` seed 1: `0.00110, 0.00236, 0.00401, 0.00474, 0.00540, 0.00759`
- `sampled S=8` seed 1: `0.00110, 0.00216, 0.00367, 0.00461, 0.00558, 0.00661`

## 3. Gradient Quality (`g4a2_grad.py`, 20 trials per S)

Fraction of training positives with `c_k(e) > 0`: `k=1`: `0.1836`, `k=2`: `0.2315`, `k=3`: `0.3351` (all train edges: `0.1917`, `0.2498`, `0.3669`).

| Checkpoint | S | Group | Cos mean | Cos min | Rel norm err (mean +/- std) |
|---|---|---|---|---|---|
| `initial_seed0` | 1 | `W` | 0.9993 | 0.9987 | 0.0367 +/- 0.0067 |
| `initial_seed0` | 1 | `encoder` | 0.9992 | 0.9985 | 0.0407 +/- 0.0055 |
| `initial_seed0` | 1 | `head` | 1.0000 | 1.0000 | 0.0008 +/- 0.0004 |
| `initial_seed0` | 8 | `W` | 0.9999 | 0.9998 | 0.0121 +/- 0.0025 |
| `initial_seed0` | 8 | `encoder` | 0.9999 | 0.9998 | 0.0144 +/- 0.0020 |
| `initial_seed0` | 8 | `head` | 1.0000 | 1.0000 | 0.0003 +/- 0.0001 |
| `initial_seed0` | 64 | `W` | 1.0000 | 1.0000 | 0.0043 +/- 0.0012 |
| `initial_seed0` | 64 | `encoder` | 1.0000 | 1.0000 | 0.0048 +/- 0.0008 |
| `initial_seed0` | 64 | `head` | 1.0000 | 1.0000 | 0.0001 +/- 0.0001 |
| `best_exact_seed0` | 1 | `W` | 0.9802 | 0.9648 | 0.2200 +/- 0.0269 |
| `best_exact_seed0` | 1 | `encoder` | 0.9629 | 0.9342 | 0.2678 +/- 0.0405 |
| `best_exact_seed0` | 1 | `head` | 0.9985 | 0.9980 | 0.0596 +/- 0.0055 |
| `best_exact_seed0` | 8 | `W` | 0.9999 | 0.9996 | 0.0139 +/- 0.0055 |
| `best_exact_seed0` | 8 | `encoder` | 0.9996 | 0.9991 | 0.0269 +/- 0.0065 |
| `best_exact_seed0` | 8 | `head` | 1.0000 | 1.0000 | 0.0050 +/- 0.0017 |
| `best_exact_seed0` | 64 | `W` | 1.0000 | 1.0000 | 0.0028 +/- 0.0006 |
| `best_exact_seed0` | 64 | `encoder` | 1.0000 | 0.9999 | 0.0071 +/- 0.0014 |
| `best_exact_seed0` | 64 | `head` | 1.0000 | 1.0000 | 0.0010 +/- 0.0005 |

## 4. GBT Results (`g4a2_gbt.py`, 3 seeds)

| Model | Features | Test F1 | Test P | Test R | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|---|---|---|
| B2 | `x_e` | 0.1695 +/- 0.0038 | 0.1779 +/- 0.0086 | 0.1627 +/- 0.0125 | 0.0704 +/- 0.0068 | 0.8859 +/- 0.0040 |
| B3 | `x_e, n` | 0.1650 +/- 0.0145 | 0.1734 +/- 0.0157 | 0.1630 +/- 0.0419 | 0.0789 +/- 0.0059 | 0.9124 +/- 0.0060 |
| B5 | `x_e, n, a, b` (exact s0) | 0.1877 +/- 0.0195 | 0.2039 +/- 0.0126 | 0.1771 +/- 0.0368 | 0.0890 +/- 0.0086 | 0.9014 +/- 0.0138 |
| B6 | `x_e, n, a, b` (sampled S=8 s0) | 0.1765 +/- 0.0189 | 0.1716 +/- 0.0366 | 0.1985 +/- 0.0573 | 0.0837 +/- 0.0087 | 0.8922 +/- 0.0273 |

Published HI-Small minority-class F1 (%): LightGBM+GFs `62.86`, XGBoost+GFs `63.23`, Multi-GIN+EU `64.79`, Multi-PNA+EU `68.16` (vs B2 `16.95`, B3 `16.50`, B5 `18.77`, B6 `17.65`).

Per-pattern test recall (mean +/- std over 3 seeds):

| Pattern | n | B2 | B3 | B5 | B6 |
|---|---|---|---|---|---|
| `BIPARTITE` | 74 | 0.1847 +/- 0.0609 | 0.2027 +/- 0.0487 | 0.1757 +/- 0.0468 | 0.1712 +/- 0.0475 |
| `CYCLE` | 109 | 0.1346 +/- 0.0295 | 0.2202 +/- 0.0558 | 0.2752 +/- 0.0784 | 0.2538 +/- 0.0644 |
| `FAN-IN` | 137 | 0.2482 +/- 0.0193 | 0.2701 +/- 0.0386 | 0.3260 +/- 0.0367 | 0.3285 +/- 0.0456 |
| `FAN-OUT` | 140 | 0.2357 +/- 0.0071 | 0.2333 +/- 0.0431 | 0.2810 +/- 0.0730 | 0.2905 +/- 0.0852 |
| `GATHER-SCATTER` | 401 | 0.2294 +/- 0.0066 | 0.2211 +/- 0.0519 | 0.2319 +/- 0.0433 | 0.2959 +/- 0.0814 |
| `RANDOM` | 86 | 0.2054 +/- 0.0537 | 0.1822 +/- 0.0440 | 0.2558 +/- 0.0993 | 0.2326 +/- 0.1034 |
| `SCATTER-GATHER` | 252 | 0.2090 +/- 0.0150 | 0.1918 +/- 0.0683 | 0.1825 +/- 0.0692 | 0.2288 +/- 0.0992 |
| `STACK` | 140 | 0.2190 +/- 0.0289 | 0.1905 +/- 0.0664 | 0.1857 +/- 0.0567 | 0.2024 +/- 0.1107 |
| `NO_PATTERN` (`-1`) | 458 | 0.0087 +/- 0.0022 | 0.0109 +/- 0.0095 | 0.0095 +/- 0.0033 | 0.0131 +/- 0.0058 |

## 5. Verification Statements

- Sampler passes all three tests: **met** (validity 22,040 walks passed; max |z| = 2.8644, 3.5924, 0.3794 < 4; chi-square p = 0.3057, 0.9749, 0.7946 > 0.01).
- `exact` beats `norule` in test F1 by at least 0.02 (seed 0): **not met** (`0.0354` vs `0.0285`, diff = `+0.0069`).
- `exact` beats `sampled S=8` in test F1 by at least 0.02 at same steps (mean over seeds; sampled eval): **not met** (`exact` mean `0.0291` vs `sampled S=8` mean `0.0335`, diff = `-0.0044`).
- `exact` takes less wall time per step than `sampled S=8`: **not met** (`exact` `33.096s` / `33.071s` vs `sampled S=8` `0.467s` / `0.467s`).
- At best exact checkpoint, mean cosine between S=8 sampled grad of W and exact grad of W < 0.5: **not met** (`cos_mean = 0.9999`, `cos_min = 0.9996`).
- B5 beats B2 in test F1 by at least 0.05: **not met** (`0.1877` vs `0.1695`, diff = `+0.0182`).
- B5 beats B3 in test F1 by at least 0.02: **met** (`0.1877` vs `0.1650`, diff = `+0.0227`).
- B5 beats B6 in test F1: **met** (`0.1877` vs `0.1765`, diff = `+0.0112`).
- B5 has higher recall than B2 on at least 5 of 8 pattern types: **met** (5/8: `CYCLE`, `FAN-IN`, `FAN-OUT`, `GATHER-SCATTER`, `RANDOM`).

## 6. Unfinished or Uncertain

- All 10 commands ran to completion (`exit 0`). Because `exact` took `33.1s/step` on `G_train`, the 22-minute per-run cap limited all runs to `30` steps; validation PR-AUC was still rising at step 30 across every run.
- `--quick` `pos_weight` selection used a `600,000`-edge prefix (`29` train positives); `g4a2_test.py` used a middle `1500`-edge slice (`2539172:2540672`, 4 active `(e,k)` pairs) since `0:1500` had `<100` active pairs.
