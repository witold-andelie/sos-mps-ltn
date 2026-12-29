# Task G4a-1 Report

## 1. Prep Summary (`aml_prep.py` -> `prep/aml.npz`)

- **Graph size**: `E = 5,078,345` edges, `515,088` accounts, `5,177` positives (`0.101943%`).
- **Time range**: `2022/09/01 00:00` to `2022/09/18 16:18` (`t` in `[0, 25458]` minutes = `17.679` days).
- **Self-transfers (`src == dst`)**: `591,212` (`11` positives).
- **Patterns (`HI-Small_Patterns.txt`)**: `370` blocks, `3,209` lines (all matched uniquely in CSV; `0` ambiguous texts/rows). Every row with `pat_type >= 0` (`3,209`) has `label == 1`; `1,968` positive rows have `pat_type == -1`.
- **Positives by format**: ACH `4,483 / 600,797` (`0.746175%`), Bitcoin `56 / 146,091` (`0.038332%`), Cash `108 / 490,891` (`0.022001%`), Cheque `324 / 1,864,331` (`0.017379%`), Credit Card `206 / 1,323,324` (`0.015567%`), Reinvestment `0 / 481,056`, Wire `0 / 171,855`.
- **Pattern counts**: BIPARTITE `263`, CYCLE `287`, FAN-IN `318`, FAN-OUT `342`, GATHER-SCATTER `716`, RANDOM `191`, SCATTER-GATHER `626`, STACK `466`.
- **60/20/20 splits**: train `[0:3,047,007]` `2,298` pos (`0.075418%`); val `[3,047,007:4,062,676]` `1,082` pos (`0.106531%`); test `[4,062,676:5,078,345]` `1,797` pos (`0.176928%`).

## 2. Correctness (`aml_test.py`, 120 cases, CPU float64, `1.05s`)

Summary across 120 cases (`2` random multigraphs + `3` real-data slices x `K in {2,3,4}` x `2` windows x `2` model configs x `2` seeds): max `d_cnt_abs = 0.000e+00`, worst criterion error `= 2.448e-13 <= 1e-9` (`passes_1e-9 = True`), autograd dummy-weights check (`rand_s0, K=4, D=20, (4,3,2,1), sd=11`): `max |dZ/dw - marginals| = 7.327e-15`. Table reports max over the 4 `(cfg, seed)` runs per `(graph, K, D)`:

| Graph (`E`, accts, self) | K | D | Walks | Max `d_marg_abs` | Max `d_cnt_abs` | Max `d_Z_abs` | Max `spread_rel` | Max `crit_err` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rand_s0` (250, 30, 12) | 2 | 20 | 596 | 1.110e-14 | 0.000e+00 | 4.263e-14 | 8.556e-16 | 7.438e-15 |
| `rand_s0` (250, 30, 12) | 3 | 20 | 1,377 | 2.043e-14 | 0.000e+00 | 7.105e-14 | 1.101e-15 | 1.278e-14 |
| `rand_s0` (250, 30, 12) | 4 | 20 | 2,964 | 2.620e-14 | 0.000e+00 | 8.527e-14 | 1.868e-15 | 1.367e-14 |
| `rand_s0` (250, 30, 12) | 2 | inf | 1,080 | 2.087e-14 | 0.000e+00 | 8.527e-14 | 7.856e-16 | 8.867e-15 |
| `rand_s0` (250, 30, 12) | 3 | inf | 3,102 | 4.152e-14 | 0.000e+00 | 2.274e-13 | 1.678e-15 | 2.128e-14 |
| `rand_s0` (250, 30, 12) | 4 | inf | 6,500 | 6.573e-14 | 0.000e+00 | 2.274e-13 | 1.279e-15 | 2.320e-14 |
| `rand_s1` (250, 30, 13) | 2 | 20 | 619 | 8.882e-15 | 0.000e+00 | 7.105e-14 | 8.330e-16 | 8.105e-15 |
| `rand_s1` (250, 30, 13) | 3 | 20 | 1,442 | 1.821e-14 | 0.000e+00 | 5.684e-14 | 9.019e-16 | 1.182e-14 |
| `rand_s1` (250, 30, 13) | 4 | 20 | 2,982 | 3.197e-14 | 0.000e+00 | 1.137e-13 | 1.576e-15 | 2.409e-14 |
| `rand_s1` (250, 30, 13) | 2 | inf | 1,072 | 1.044e-14 | 0.000e+00 | 1.137e-13 | 8.230e-16 | 7.409e-15 |
| `rand_s1` (250, 30, 13) | 3 | inf | 3,148 | 3.730e-14 | 0.000e+00 | 1.137e-13 | 1.238e-15 | 2.476e-14 |
| `rand_s1` (250, 30, 13) | 4 | inf | 6,773 | 4.974e-14 | 0.000e+00 | 2.274e-13 | 2.077e-15 | 3.880e-14 |
| `real_slice0` (1500, 386, 551) | 2 | 240 | 565 | 4.696e-14 | 0.000e+00 | 1.705e-13 | 3.009e-15 | 4.696e-14 |
| `real_slice0` (1500, 386, 551) | 3 | 240 | 166 | 4.907e-14 | 0.000e+00 | 6.928e-14 | 6.957e-15 | 4.897e-14 |
| `real_slice0` (1500, 386, 551) | 4 | 240 | 63 | 3.375e-14 | 0.000e+00 | 4.574e-14 | 1.652e-14 | 2.605e-14 |
| `real_slice0` (1500, 386, 551) | 2 | inf | 3,076 | 8.704e-14 | 0.000e+00 | 9.095e-13 | 2.862e-15 | 6.861e-14 |
| `real_slice0` (1500, 386, 551) | 3 | inf | 3,334 | 2.700e-13 | 0.000e+00 | 1.364e-12 | 6.550e-15 | 6.084e-14 |
| `real_slice0` (1500, 386, 551) | 4 | inf | 2,858 | 2.611e-13 | 0.000e+00 | 5.826e-13 | 7.905e-15 | 1.089e-13 |
| `real_slice1` (1500, 380, 531) | 2 | 240 | 460 | 4.108e-14 | 0.000e+00 | 2.132e-13 | 3.233e-15 | 3.531e-14 |
| `real_slice1` (1500, 380, 531) | 3 | 240 | 145 | 4.896e-14 | 0.000e+00 | 3.819e-14 | 1.149e-14 | 4.896e-14 |
| `real_slice1` (1500, 380, 531) | 4 | 240 | 54 | 1.565e-14 | 0.000e+00 | 2.154e-14 | 1.572e-14 | 1.639e-14 |
| `real_slice1` (1500, 380, 531) | 2 | inf | 3,245 | 1.110e-13 | 0.000e+00 | 2.046e-12 | 5.438e-15 | 5.873e-14 |
| `real_slice1` (1500, 380, 531) | 3 | inf | 4,405 | 2.487e-13 | 0.000e+00 | 1.478e-12 | 5.855e-15 | 8.964e-14 |
| `real_slice1` (1500, 380, 531) | 4 | inf | 6,450 | 5.711e-13 | 0.000e+00 | 2.245e-12 | 1.352e-14 | 2.448e-13 |
| `real_slice2` (1500, 383, 543) | 2 | 240 | 558 | 5.285e-14 | 0.000e+00 | 8.527e-14 | 2.885e-15 | 4.763e-14 |
| `real_slice2` (1500, 383, 543) | 3 | 240 | 243 | 3.841e-14 | 0.000e+00 | 1.279e-13 | 8.548e-15 | 3.841e-14 |
| `real_slice2` (1500, 383, 543) | 4 | 240 | 114 | 1.493e-14 | 0.000e+00 | 2.442e-14 | 1.055e-14 | 1.493e-14 |
| `real_slice2` (1500, 383, 543) | 2 | inf | 3,182 | 9.148e-14 | 0.000e+00 | 9.095e-13 | 3.226e-15 | 4.985e-14 |
| `real_slice2` (1500, 383, 543) | 3 | inf | 4,629 | 1.510e-13 | 0.000e+00 | 1.307e-12 | 3.931e-15 | 7.538e-14 |
| `real_slice2` (1500, 383, 543) | 4 | inf | 6,072 | 2.149e-13 | 0.000e+00 | 9.095e-13 | 6.221e-15 | 1.357e-13 |

## 3. Scale (`aml_scale.py`, `results_scale.json`)

**Part 1 Counts** (`max_in_degree = 1,084`, `max_out_degree = 168,672`, time `85.59s`):

| D | K | `N_K` | All-laundering | >=1 laundering | `f_L(allL)` | `f_L(any)` | `f_NL(any)` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 240 | 2 | 7,853,196 | 203 | 12,051 | 0.066448 | 0.295731 | 0.317378 |
| 240 | 3 | 3,124,494 | 28 | 8,614 | 0.014101 | 0.097354 | 0.095421 |
| 240 | 4 | 1,398,727 | 1 | 3,643 | 0.000773 | 0.032838 | 0.031795 |
| 240 | 5 | 685,792 | 0 | 2,589 | - | - | - |
| 240 | 6 | 303,748 | 0 | 653 | - | - | - |
| 1440 | 2 | 34,753,252 | 1,023 | 53,997 | 0.199536 | 0.691134 | 0.757896 |
| 1440 | 3 | 48,137,379 | 769 | 111,014 | 0.103342 | 0.515936 | 0.544904 |
| 1440 | 4 | 66,589,630 | 970 | 250,604 | 0.091559 | 0.407765 | 0.397978 |
| 1440 | 5 | 103,310,187 | 1,323 | 593,636 | - | - | - |
| 1440 | 6 | 199,506,718 | 2,026 | 1,510,139 | - | - | - |
| inf | 2 | 164,833,557 | 6,265 | 255,330 | 0.463975 | 0.983002 | 0.943338 |
| inf | 3 | 1,015,012,274 | 14,764 | 2,874,537 | 0.153564 | 0.862082 | 0.816217 |
| inf | 4 | 5,045,352,676 | 71,198 | 20,607,843 | 0.132702 | 0.759320 | 0.697315 |
| inf | 5 | 21,731,249,007 | 289,431 | 129,041,710 | - | - | - |
| inf | 6 | 89,555,016,614 | 1,007,029 | 669,854,344 | - | - | - |

**Part 2 GPU No-Grad Timing & Memory** (`d=8, q=2, m=2`):
Float32 vs Float64 (`K=3, chi=4`): `D=1440` `max_rel_diff(nz) = 3.071e-06`, `rel_Z_diff = 1.233e-07`; `D=inf` `max_rel_diff(nz) = 3.098e-06`, `rel_Z_diff = 1.046e-07`.

| D | K | chi | dtype | Time (s) | Peak GPU |
|---:|---:|---:|---|---:|---:|
| 1440 | 3 | 4 | float32 | 27.022 | 2.357 GB (2413.1 MB) |
| 1440 | 3 | 4 | float64 | 37.653 | 2.394 GB (2451.8 MB) |
| 1440 | 3 | 8 | float32 | 132.008 | 3.246 GB (3323.7 MB) |
| 1440 | 4 | 4 | float32 | 60.581 | 1.752 GB (1793.6 MB) |
| 1440 | 4 | 8 | float32 | 236.933 | 4.476 GB (4583.6 MB) |
| 1440 | 5 | 4 | float32 | 94.379 | 1.770 GB (1812.4 MB) |
| 1440 | 5 | 8 | float32 | 369.397 | 4.495 GB (4602.5 MB) |
| inf | 3 | 4 | float32 | 27.266 | 2.357 GB (2413.1 MB) |
| inf | 3 | 4 | float64 | 38.046 | 2.394 GB (2451.8 MB) |
| inf | 3 | 8 | float32 | 132.325 | 3.246 GB (3323.7 MB) |
| inf | 4 | 4 | float32 | 60.938 | 1.752 GB (1793.6 MB) |
| inf | 4 | 8 | float32 | 237.349 | 4.476 GB (4583.6 MB) |
| inf | 5 | 4 | float32 | 93.175 | 1.770 GB (1812.4 MB) |
| inf | 5 | 8 | float32 | 370.343 | 4.495 GB (4602.5 MB) |

**Part 3 GPU With Gradients (`Z.backward()`, `K=3, chi=4, D=1440, float32`) & Part 4 CPU (`no grad`)**:

| Mode | `E_sub` | Time (s) | Peak GPU / Est CPU RAM |
|---|---:|---:|---:|
| GPU grad | 500,000 | 3.570 | 0.437 GB (448.0 MB) |
| GPU grad | 1,000,000 | 4.261 | 0.886 GB (907.5 MB) |
| GPU grad | 2,000,000 | 16.880 | 1.288 GB (1318.7 MB) |
| GPU grad | 5,078,345 | 43.091 | 3.235 GB (3312.5 MB) |
| CPU no-grad | 5,078,345 | 10.327 | 1.589 GB est. CPU RAM |

## 4. Baselines (`aml_baselines.py`, `results_baselines.json`)

**Test metrics** (mean +/- std over 3 seeds for B2-B4; single run for B1):

| Model | Features | Test F1 | Precision | Recall | PR-AUC | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| B1 (LogReg) | `X_edge` | 0.0684 | 0.0370 | 0.4496 | 0.0296 | 0.9348 |
| B2 (HGB) | `X_edge` | 0.1695 +/- 0.0038 | 0.1779 +/- 0.0086 | 0.1627 +/- 0.0125 | 0.0704 +/- 0.0068 | 0.8859 +/- 0.0040 |
| B3 (HGB) | `X_edge + X_count` | 0.1476 +/- 0.0080 | 0.1504 +/- 0.0263 | 0.1495 +/- 0.0224 | 0.0670 +/- 0.0062 | 0.9198 +/- 0.0099 |
| B4 (HGB) | `X_count` | 0.0022 +/- 0.0014 | 0.0096 +/- 0.0031 | 0.0013 +/- 0.0009 | 0.0020 +/- 0.0000 | 0.5376 +/- 0.0006 |

**Test recall per pattern type (B2 vs B3)**:

| Pattern | Test `n` | B2 Recall | B3 Recall |
|---|---:|---:|---:|
| BIPARTITE | 74 | 0.1847 +/- 0.0609 | 0.1486 +/- 0.0270 |
| CYCLE | 109 | 0.1346 +/- 0.0295 | 0.2018 +/- 0.0092 |
| FAN-IN | 137 | 0.2482 +/- 0.0193 | 0.2628 +/- 0.0624 |
| FAN-OUT | 140 | 0.2357 +/- 0.0071 | 0.2238 +/- 0.0289 |
| GATHER-SCATTER | 401 | 0.2294 +/- 0.0066 | 0.2086 +/- 0.0363 |
| RANDOM | 86 | 0.2054 +/- 0.0537 | 0.1860 +/- 0.0201 |
| SCATTER-GATHER | 252 | 0.2090 +/- 0.0150 | 0.1561 +/- 0.0270 |
| STACK | 140 | 0.2190 +/- 0.0289 | 0.1762 +/- 0.0322 |
| `pat_type == -1` | 458 | 0.0087 +/- 0.0022 | 0.0102 +/- 0.0067 |

## 5. Hypothesis Checklist

1. Marginals, counts and Z equal brute force to 1e-9 in every test case: **met** (worst criterion error across 120 cases = `2.448e-13`; counts max abs diff = `0.000e+00`).
2. Full graph, `K=3, chi=4, D=1440`, no gradients, float32 under 60 s and under 5 GB: **met** (`27.022 s`, `2.357 GB`).
3. Full graph, `K=3, chi=4, D=1440`, with gradients fits under 5 GB: **met** (`3.235 GB`, `43.091 s`).
4. All-laundering 3-walks fewer than 1 in 100,000 of all temporal 3-walks (`D=1440`): **not met** (`769 / 48,137,379 = 1.598e-5`, i.e., `1 in 62,597 > 1e-5`).
5. At least half of laundering edges lie on an all-laundering 2-walk (`D=1440`): **not met** (`0.199536` = `19.95% < 50%`).
6. B3 has a higher test F1 than B2 by at least 0.02: **not met** (`B3 = 0.1476`, `B2 = 0.1695`, `B3 - B2 = -0.0219`).

## 6. Unfinished or Uncertain

- `aml_scale.py` completed all stages with exit code 0 and every GPU run under 5 GB, but total wall time was `2177.14 s` (`36.3` min, exceeding the 25-min guideline) because `slice_cols=2` in `_neighbor_sum_raw` ran 32 prefix-sum slices per step on `chi=8`. All other scripts finished well under 25 min (`aml_prep.py` `13.69s`, `aml_test.py` `1.05s`, `aml_baselines.py` `288.16s`).
