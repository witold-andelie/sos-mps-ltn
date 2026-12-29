# Task C1: MPS vs LSTM for RUL on C-MAPSS FD001

## Decision

**NO-GO.**

Rule (applied after all selection on validation, then test evaluation):
let \(R_{\mathrm{LSTM}}\) and \(R_G\) be the mean test RMSE on **capped** truth of the LSTM and of the best G-MPS (chosen on validation). **GO** if \(R_G \le 1.15\,R_{\mathrm{LSTM}}\), otherwise **NO-GO**.

| quantity | value |
| --- | ---: |
| \(R_{\mathrm{LSTM}}\) (test, capped) | 15.015 |
| \(R_G\) (test, capped) | 19.322 |
| \(R_G / R_{\mathrm{LSTM}}\) (test) | **1.287** |
| 1.15 threshold | 1.15 |
| \(R_{\mathrm{LSTM}}\) (val) | 12.967 |
| \(R_G\) (val) | 21.286 |
| \(R_G / R_{\mathrm{LSTM}}\) (val) | 1.641 |
| N-MPS test RMSE capped mean | 19.580 |
| D-MPS test RMSE capped mean | 20.555 |

\(1.287 > 1.15\), so **NO-GO**.

## Data checks

Source: NASA Open Data Portal, `https://data.nasa.gov/docs/legacy/CMAPSSData.zip`
(landing page `https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data`). Retrieved 2026-11-14. Hashes and sizes in `data/SOURCE.md`.

| check | observed | expected |
| --- | ---: | ---: |
| train engines | 100 | 100 |
| train rows | 20631 | 20631 |
| test engines | 100 | 100 |
| test rows | 13096 | 13096 |
| RUL values | 100 | 100 |
| columns | 26 | 26 |

All checks passed.

- Train engine lengths: min 128, max 362. No training engine shorter than 30; no padding on train.
- Test engine lengths: min 31, max 303. **Zero** test engines shorter than 30; **no left-padding**.
- Empirically constant sensors (std \(< 10^{-8}\)): s1, s5, s10, s16, s18, s19.
- Empirically non-constant also includes **s6**. The protocol's 14 sensors (s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21) were used; s6 was dropped as specified.
- Windows: 13818 train (engines 1–80), 3913 val (81–100), 17731 full-train (1–100), 100 test (last window each).
- Min-max scaler and 10-bin quantile edges fitted on the current training engines only. RUL piecewise-linear, cap 125.
- Test true RUL from `RUL_FD001.txt`: min 7, max 145; 11 engines have uncapped RUL \(> 125\).

## Exact-MPS test

`test_mps.py`: 6 sites, local dim 3, \(\chi=4\), brute-force over \(3^6=729\) configs, G-MPS and N-MPS, y at end and middle.

**OVERALL PASS**, max abs/rel error \(3.411\times 10^{-13}\) (tol \(10^{-8}\)). Log: `results/test_mps.log`.

## What was tried on validation

Split: engines 1–80 train, 81–100 val. Selection metric: val RMSE. Seed 0. Test set unused until the final retrain.

### LSTM

Two LSTM layers, dropout 0.2, dense head 32→1, Adam \(10^{-3}\), batch 256, max 50 epochs, patience 10.

| hidden | params | best epoch | val RMSE |
| --- | ---: | ---: | ---: |
| 32/64 | 33345 | 50 (still improving at cap) | 13.034 |
| **64/64** | **55873** | **30** | **12.967** |

Selected: 64/64, 30 epochs, dropout 0.2.

### G-MPS (Born, \(p=|\psi|^2/Z\), exact \(Z\) every step)

84 discrete inputs (6 blocks × 14 sensors, 10 quantile bins) + 25 RUL bins of width 5. Site order: time-block major, sensor minor. Prediction: \(E[y\mid x]\) from exact \(p(y\mid x)\) at bin centres. Adam \(10^{-3}\), batch 512, max 25 epochs, patience 8.

| \(\chi\) | y site | params | best epoch | val RMSE (mean) | val RMSE (median) | val NLL | 80% cover |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | end | 53402 | 20 | 21.556 | 22.050 | 2.001 | 0.898 |
| 8 | mid | 54242 | 19 | 24.930 | 25.111 | 2.154 | 0.905 |
| **16** | **end** | **213042** | **18** | **21.286** | 21.873 | 2.003 | 0.900 |
| 16 | mid | 216642 | 25 | 24.647 | — | 2.192 | 0.905 |
| 32 | end | 851042 | 22 | 21.296 | 21.755 | 2.035 | 0.888 |
| 32 | mid | 865922 | 22 | 24.661 | — | 2.270 | 0.888 |

Selected: \(\chi=16\), y at end (site 84), 18 epochs.

### N-MPS (non-negative, \(p=\psi/Z\), exact \(Z\))

Same grid. Adam \(10^{-3}\) did not leave a product-state (val RMSE ~46.2 after 25 epochs, NLL ~2.95, cover 0.56). Additional val run with **lr = 0.1**:

| \(\chi\) | y site | params | best epoch | val RMSE | val NLL | 80% cover |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | end | 53402 | 11 | 22.055 | 2.024 | 0.925 |
| 8 | mid | 54242 | 25 | 25.693 | 2.173 | 0.899 |
| 16 | end | 213042 | 24 | 21.692 | 2.003 | 0.897 |
| 16 | mid | 216642 | 12 | 25.299 | 2.160 | 0.907 |
| **32** | **end** | **851042** | **22** | **21.645** | 2.020 | 0.908 |
| 32 | mid | 865922 | 15 | 25.300 | 2.149 | 0.899 |

Selected: \(\chi=32\), y at end, 22 epochs, lr 0.1.

### D-MPS (MSE regressor)

Tried first: **same 84 discretized one-hot inputs**, output site dim 1. With the underflow-safe unit-environment readout, every \((\chi, y)\) pair stayed at a constant predictor (val RMSE 42–48). Recorded in `results/dmps_val.json`.

Selected family: **continuous local feature map** \(\phi(x)=[1-x,\,x]\) on the 84 min-max block averages (values in \([0,1]\)), 84 sites + scalar output site, isometric-ish init, Adam lr \(10^{-2}\).

| \(\chi\) | y site | params | best epoch | val RMSE |
| --- | --- | ---: | ---: | ---: |
| 8 | end | 10650 | 20 | 19.169 |
| 8 | mid | 10594 | 21 | 22.561 |
| 16 | end | 42546 | 22 | 19.137 |
| 16 | mid | 42306 | 16 | 22.056 |
| **32** | **end** | **170082** | **20** | **18.997** |
| 32 | mid | 169090 | 6 | 21.442 |

Selected: \(\chi=32\), y at end, 20 epochs, continuous \(\phi\).

## Final table

Retrain on all 100 training engines for the selected epoch count. Three seeds {0,1,2}. Test: last window of each of 100 test engines vs `RUL_FD001.txt`. Std is sample std (ddof=1). Training time is wall time of the 3-seed final run (sum of per-seed train loops).

| model | size | params | val RMSE | test RMSE cap mean±std (seeds) | test RMSE uncap mean±std | PHM cap mean±std | test NLL | 80% cover | train s (3 seeds) |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- | ---: |
| LSTM | 64/64, drop 0.2, 30 ep | 55873 | 12.967 | **15.015 ± 0.651** (15.450, 15.328, 14.267) | 16.260 ± 0.717 | 430.1 ± 117.1 | — | — | 63 |
| G-MPS | χ=16, y=end, 18 ep | 213042 | 21.286 | **19.322 ± 0.334** (18.999, 19.667, 19.298) | 20.630 ± 0.309 | 831.2 ± 92.2 | 2.601 ± 0.034 | 0.890 ± 0.010 | 319 |
| N-MPS | χ=32, y=end, 22 ep, lr 0.1 | 851042 | 21.645 | 19.580 ± 0.163 (19.407, 19.600, 19.732) | 20.875 ± 0.158 | 926.9 ± 35.6 | 2.612 ± 0.008 | 0.893 ± 0.023 | 223 |
| D-MPS | χ=32, y=end, 20 ep, φ=[1−x,x] | 170082 | 18.997 | 20.555 ± 5.712 (17.159, 17.356, **27.149**) | 21.698 ± 5.413 | 12433 ± 20235 | — | — | 140 |

G-MPS test RMSE of the **median** of \(p(y\mid x)\), capped: 20.139, 22.049, 20.964 (worse than the conditional mean).

D-MPS seed 2 diverged (train MSE jumped; PHM 35798). That seed is included in the mean and std.

GPU `max_memory_allocated` peak across runs: 0.21 GiB. Host peak working set: 1.42 GiB. `torch.set_num_threads(4)`.

## Published FD001 numbers (pages actually opened)

1. **Zheng et al., ICPHM 2017.** IEEE Xplore abstract opened: `https://ieeexplore.ieee.org/document/7998311/`. That page is the abstract only; it does **not** print an FD001 RMSE, so no number is taken from it.

   The RMSE attributed to Zheng et al. (2017) **is** on a page that was opened: Table 4 of Vishnu et al., arXiv:1903.09795, `https://arxiv.org/html/1903.09795` — row “LSTM-MR (zheng2017long)”, FD001 **RMSE 16.14**, timeliness score \(3.38\times 10^2\).

2. **Li, Ding, Sun, RESS 2018** (DCNN). Full PDF opened: `https://escholarship.org/content/qt5ns8r3fs/qt5ns8r3fs.pdf`. Table 4, “Proposed method with rectified labels”: FD001 **RMSE 12.61**. Same table lists Babu et al. CNN at **18.45**.

This LSTM (15.02 test RMSE capped) sits next to the Zheng-attributed 16.14 and above Li’s DCNN 12.61.

## Decision (again)

\(R_G / R_{\mathrm{LSTM}} = 19.322 / 15.015 = 1.287 > 1.15\). **NO-GO.**
The validation ratio is 1.641. N-MPS test RMSE 19.580. D-MPS test RMSE 20.555.
