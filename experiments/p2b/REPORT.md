# Task P2B Report: Exact vs Sampled p = 2 Guarded Quantifiers on a Cartesian Domain

## 1. What Was Implemented

All deliverables were implemented in the workspace using relative paths only, importing `FormS` and `normalize_rows` directly from [ref_g1_models.py](ref_g1_models.py) without modifying it or [p2b_math.md](p2b_math.md):

- [p2b_core.py](p2b_core.py):
  - `exact_mu` and `exact_nu`: exact first and second moments $\mu(D^K)$ and $\nu(D^K)$ via the one-copy and two-copy channels (applying Copy 1 and Copy 2 successively on the 4-index state tensor $W \in \mathbb{R}^{c_0 \times c_0 \times c_0 \times c_0}$ per entity and averaging over $D_k$), slicing the final site to the first $m$ output rows.
  - `exact_guarded`: exact differentiable $r_1, r_2, A_1, A_2, \mathrm{Sat}$ for arbitrary class partitions with $\varepsilon = 10^{-9}$.
  - `generate_class_data` and `embedding_cosine_stats`: unit-sphere class centres with Gaussian jitter (`0.5 * xi / sqrt(d)`) normalized in `float64` using seed `1234`, plus within-class and between-class cosine summaries over distinct pairs ($i \ne j$).
  - `DomainSamplerInfo`, `sample_uniform_masked` / `eval_uniform_masked` (with the absent-axiom fallback loss from `p2b_math.md`), and `sample_stratified` / `eval_stratified` (sampling $B/2$ tuples from $S$ weighted by $w_c$ and $B/2$ tuples from $M$ via rejection sampling), both calling `FormS.forward_indexed`.
  - `brute_force_stats` and `compute_roc_auc_binary`: chunked brute-force evaluation over all $N^K$ tuples and exact tie-aware Mann-Whitney ROC-AUC separating $S$ from $M$.
- [p2b_test.py](p2b_test.py): verification suite in `float64` (CPU for small brute-force/gradient/sampler tests, CUDA GPU for `cfgA`/`cfgB` chunked brute-force), writing [p2b_test.log](p2b_test.log) and [results_test.json](results_test.json).
- [p2b_train.py](p2b_train.py): training benchmark in `float32` on CUDA (`Adam`, `lr = 0.01`, 1000 steps, seeds `0..4`, 7 methods per seed starting from identical initial `Theta`), saving checkpoints in `ckpt/`, curves in [curves_train.csv](curves_train.csv), and full results in [results_train.json](results_train.json) and [p2b_train.log](p2b_train.log).
- [p2b_bias.py](p2b_bias.py): plug-in estimator bias, RMSE, absent-axiom rate, and gradient alignment over $R = 2000$ independent batches at seed-0 exact checkpoints (steps `0, 100, 1000`), writing [results_bias.json](results_bias.json), [summary_bias.md](summary_bias.md), and [p2b_bias.log](p2b_bias.log).

---

## 2. Deviations and Protocol Notes

- **No protocol or threshold deviations**: All fixed hyperparameters, seeds, sample counts, batch sizes, optimizer settings, and test tolerances (`< 1e-10` value rel error, `< 1e-8` gradient rel error, `< 4` SE sampler check, `< 1e-9` config brute-force check) match [BRIEF.md](BRIEF.md).
- **Test-case degeneracy observation (`p2b_test.py`)**:
  1. `FormS.forward_indexed` slices the final site matrix `T_list[K-1][:m*q, :]` to shape `(m, q, chi_{K-1}, d)`, which requires `m <= chi_K`. Accordingly, brute-force test cases with `chi = 1` use `m = 1`.
  2. On the initial run of `p2b_test.py`, case `BF 03` / `GRAD 03` had `(N=6, C=2, K=3, chi=1, q=2, d=2, m=1)`. When `chi = 1, q = 2, d = 2, m = 1`, every site map `T_k` is square `2x2` orthogonal (`T_k^T T_k = I_2`), so on unit-norm embeddings `G(x) = 1` identically for all tuples and all `Theta`. Consequently `r1 = 0` and `grad(Sat) = 0` identically, causing `float64` noise (`~3e-16` in `r1`, `~5e-12` in `grad`) divided by the `1e-12` floor to report `max_rel_err = 3.331e-04` and `max_grad_rel_err = 4.800e+00`. That degenerate case was replaced with `(N=6, C=2, K=3, chi=1, q=2, d=3, m=1)` (still covering all required parameter values), after which all 54 checks passed.
- **Conditioning of `A1_hat` / `r1_hat` in `p2b_bias.py`**: For `uniform_masked`, when axiom 1 (or 2) is absent from a batch, `r1_hat` and `A1_hat` are undefined for that batch; their summary statistics are taken over the batches where that axiom is present, while `Sat_hat` and its gradient are evaluated on all $R$ batches using the absent-axiom fallback loss defined in `p2b_math.md`.

---

## 3. Verification Test Results (`p2b_test.py`)

Summary from [p2b_test.log](p2b_test.log): **`PASS=54, FAIL=0` (total = 54) in 31.14s**, `torch.cuda.max_memory_allocated() = 327,599,616` bytes (~312 MB).

### Suite 1: Exact vs Brute-Force Values (`float64`, CPU, threshold `< 1e-10`)
- `[BF 00]` `N= 6 C=2 K=2 chi=1 q=1 d=2 m=1 cc=eq` `max_rel_err=9.260e-16` -> **PASS**
- `[BF 01]` `N= 6 C=2 K=2 chi=2 q=1 d=3 m=1 cc=[2, 4]` `max_rel_err=4.442e-16` -> **PASS**
- `[BF 02]` `N= 6 C=2 K=2 chi=2 q=2 d=4 m=2 cc=eq` `max_rel_err=4.399e-16` -> **PASS**
- `[BF 03]` `N= 6 C=2 K=3 chi=1 q=2 d=3 m=1 cc=eq` `max_rel_err=4.660e-16` -> **PASS**
- `[BF 04]` `N= 6 C=2 K=3 chi=2 q=1 d=3 m=2 cc=[1, 5]` `max_rel_err=3.376e-16` -> **PASS**
- `[BF 05]` `N= 6 C=2 K=3 chi=3 q=2 d=4 m=2 cc=eq` `max_rel_err=1.760e-16` -> **PASS**
- `[BF 06]` `N= 6 C=2 K=4 chi=1 q=1 d=2 m=1 cc=eq` `max_rel_err=3.539e-15` -> **PASS**
- `[BF 07]` `N= 6 C=2 K=4 chi=2 q=2 d=3 m=2 cc=[2, 4]` `max_rel_err=2.801e-16` -> **PASS**
- `[BF 08]` `N= 6 C=2 K=4 chi=3 q=1 d=4 m=1 cc=eq` `max_rel_err=3.694e-14` -> **PASS**
- `[BF 09]` `N= 6 C=3 K=2 chi=1 q=1 d=2 m=1 cc=eq` `max_rel_err=2.955e-16` -> **PASS**
- `[BF 10]` `N= 6 C=3 K=2 chi=2 q=2 d=3 m=2 cc=[1, 2, 3]` `max_rel_err=1.908e-16` -> **PASS**
- `[BF 11]` `N= 6 C=3 K=3 chi=2 q=1 d=4 m=1 cc=eq` `max_rel_err=7.548e-15` -> **PASS**
- `[BF 12]` `N= 6 C=3 K=3 chi=3 q=2 d=2 m=2 cc=eq` `max_rel_err=4.541e-16` -> **PASS**
- `[BF 13]` `N= 6 C=3 K=4 chi=2 q=1 d=3 m=2 cc=[1, 2, 3]` `max_rel_err=2.305e-16` -> **PASS**
- `[BF 14]` `N= 6 C=3 K=4 chi=3 q=2 d=4 m=1 cc=eq` `max_rel_err=2.000e-15` -> **PASS**
- `[BF 15]` `N= 8 C=2 K=2 chi=1 q=2 d=3 m=1 cc=eq` `max_rel_err=1.564e-16` -> **PASS**
- `[BF 16]` `N= 8 C=2 K=2 chi=3 q=1 d=2 m=2 cc=[3, 5]` `max_rel_err=1.829e-15` -> **PASS**
- `[BF 17]` `N= 8 C=2 K=3 chi=2 q=2 d=4 m=2 cc=eq` `max_rel_err=2.290e-16` -> **PASS**
- `[BF 18]` `N= 8 C=2 K=3 chi=3 q=1 d=3 m=1 cc=[2, 6]` `max_rel_err=1.401e-16` -> **PASS**
- `[BF 19]` `N= 8 C=2 K=4 chi=1 q=1 d=4 m=1 cc=eq` `max_rel_err=1.762e-16` -> **PASS**
- `[BF 20]` `N= 8 C=2 K=4 chi=2 q=2 d=2 m=2 cc=eq` `max_rel_err=1.110e-16` -> **PASS**
- `[BF 21]` `N= 8 C=2 K=4 chi=3 q=2 d=3 m=2 cc=[3, 5]` `max_rel_err=2.723e-16` -> **PASS**
- `[BF 22]` `N= 8 C=3 K=2 chi=2 q=1 d=2 m=2 cc=[2, 3, 3]` `max_rel_err=3.485e-16` -> **PASS**
- `[BF 23]` `N= 8 C=3 K=3 chi=1 q=2 d=3 m=1 cc=[2, 3, 3]` `max_rel_err=5.795e-16` -> **PASS**
- `[BF 24]` `N= 8 C=3 K=3 chi=3 q=2 d=4 m=2 cc=[1, 3, 4]` `max_rel_err=1.658e-15` -> **PASS**
- `[BF 25]` `N= 8 C=3 K=4 chi=2 q=1 d=2 m=1 cc=[2, 3, 3]` `max_rel_err=2.767e-16` -> **PASS**
- `[BF 26]` `N= 8 C=3 K=4 chi=3 q=2 d=4 m=2 cc=[2, 2, 4]` `max_rel_err=1.316e-16` -> **PASS**
- `[BF 27]` `N=12 C=2 K=2 chi=1 q=1 d=2 m=1 cc=eq` `max_rel_err=2.830e-16` -> **PASS**
- `[BF 28]` `N=12 C=2 K=2 chi=2 q=2 d=3 m=2 cc=[4, 8]` `max_rel_err=8.377e-16` -> **PASS**
- `[BF 29]` `N=12 C=2 K=2 chi=3 q=2 d=4 m=2 cc=eq` `max_rel_err=4.334e-16` -> **PASS**
- `[BF 30]` `N=12 C=2 K=3 chi=1 q=2 d=3 m=1 cc=eq` `max_rel_err=5.920e-16` -> **PASS**
- `[BF 31]` `N=12 C=2 K=3 chi=2 q=1 d=4 m=2 cc=[5, 7]` `max_rel_err=1.064e-15` -> **PASS**
- `[BF 32]` `N=12 C=2 K=3 chi=3 q=2 d=2 m=2 cc=eq` `max_rel_err=6.459e-15` -> **PASS**
- `[BF 33]` `N=12 C=3 K=2 chi=2 q=2 d=3 m=2 cc=eq` `max_rel_err=2.177e-16` -> **PASS**
- `[BF 34]` `N=12 C=3 K=3 chi=2 q=1 d=2 m=1 cc=[3, 4, 5]` `max_rel_err=8.588e-16` -> **PASS**
- `[BF 35]` `N=12 C=3 K=3 chi=3 q=2 d=4 m=2 cc=eq` `max_rel_err=1.893e-16` -> **PASS**

### Suite 2: Exact vs Brute-Force Gradients (`float64`, CPU, threshold `< 1e-8`)
- `[GRAD 00]` `N= 6 C=2 K=2 chi=1 q=1 d=2 m=1` `max_grad_rel_err=4.538e-15` -> **PASS**
- `[GRAD 01]` `N= 6 C=2 K=2 chi=2 q=1 d=3 m=1` `max_grad_rel_err=4.191e-16` -> **PASS**
- `[GRAD 02]` `N= 6 C=2 K=2 chi=2 q=2 d=4 m=2` `max_grad_rel_err=3.988e-16` -> **PASS**
- `[GRAD 03]` `N= 6 C=2 K=3 chi=1 q=2 d=3 m=1` `max_grad_rel_err=1.112e-14` -> **PASS**
- `[GRAD 04]` `N= 6 C=2 K=3 chi=2 q=1 d=3 m=2` `max_grad_rel_err=2.332e-15` -> **PASS**
- `[GRAD 05]` `N= 6 C=2 K=3 chi=3 q=2 d=4 m=2` `max_grad_rel_err=8.448e-16` -> **PASS**
- `[GRAD 06]` `N= 6 C=2 K=4 chi=1 q=1 d=2 m=1` `max_grad_rel_err=1.922e-15` -> **PASS**
- `[GRAD 07]` `N= 6 C=2 K=4 chi=2 q=2 d=3 m=2` `max_grad_rel_err=2.306e-15` -> **PASS**
- `[GRAD 08]` `N= 6 C=2 K=4 chi=3 q=1 d=4 m=1` `max_grad_rel_err=8.645e-16` -> **PASS**
- `[GRAD 09]` `N= 6 C=3 K=2 chi=1 q=1 d=2 m=1` `max_grad_rel_err=3.709e-16` -> **PASS**
- `[GRAD 10]` `N= 6 C=3 K=2 chi=2 q=2 d=3 m=2` `max_grad_rel_err=7.169e-16` -> **PASS**
- `[GRAD 11]` `N= 6 C=3 K=3 chi=2 q=1 d=4 m=1` `max_grad_rel_err=1.901e-15` -> **PASS**

### Suite 3 & 3b: Sampler Unbiasedness (`20,000` batches, `B = 16`, threshold `< 4 SE`) and AUC Sanity Check
- `[SAMP 0]` `z_r1=0.08` (`r1=0.35613, mean=0.35618`), `z_r2=0.58` (`r2=0.31668, mean=0.31720`), `z_p=0.41` (`p=0.50000, p_hat=0.50036`) -> **PASS**
- `[SAMP 1]` `z_r1=1.36` (`r1=0.88433, mean=0.88390`), `z_r2=0.02` (`r2=0.00062, mean=0.00062`), `z_p=0.06` (`p=0.29688, p_hat=0.29692`) -> **PASS**
- `[SAMP 2]` `z_r1=1.90` (`r1=0.66918, mean=0.66875`), `z_r2=0.53` (`r2=0.06711, mean=0.06717`), `z_p=0.86` (`p=0.35802, p_hat=0.35876`) -> **PASS**
- `[AUC]` `naive=0.65625000`, `fast=0.65625000`, `abs_err=0.000e+00` -> **PASS**

### Suite 4: Experiment Configurations Exact vs GPU Brute Force (`float64`, threshold `< 1e-9`)
- `[cfgA]` (`1,728,000` tuples): `r1_err=0.000e+00`, `r2_err=1.800e-16` (`t_ex=0.037s, t_bf=0.26s`) -> **PASS**
- `[cfgB]` (`16,777,216` tuples): `r1_err=4.523e-16`, `r2_err=4.061e-16` (`t_ex=0.014s, t_bf=3.43s`) -> **PASS**

---

## 4. Embedding Cosine Statistics

- **`cfgA`** ($K=3, C=4, N=120, |S|/N^K = 1/16$): mean within-class cosine = **0.811466**, mean between-class cosine = **0.074505**.
- **`cfgB`** ($K=4, C=8, N=64, |S|/N^K = 1/512$): mean within-class cosine = **0.794145**, mean between-class cosine = **0.080774**.

---

## 5. Training Results (`p2b_train.py`, 5 seeds, 1000 steps)

Peak CUDA memory: `1,266,688,000` bytes (~1.18 GB). Total runtime for 70 runs: `510.07s`.

### 5.1 Final Exact Metrics (`mean +/- sample std` over seeds `0..4`)

#### `cfgA` ($K=3, C=4, N=120, |S|/N^K = 1/16$)

| Method | Sat | A1 | A2 | ROC-AUC | Absent frac | Med ms/step |
|---|---:|---:|---:|---:|---:|---:|
| `exact` | 0.73299 +/- 0.00185 | 0.58891 +/- 0.00230 | 0.87708 +/- 0.00207 | 0.99966 +/- 0.00006 | 0.0000 | ~14.7 |
| `uniform_masked_B64` | 0.71666 +/- 0.00757 | 0.55752 +/- 0.01707 | 0.87581 +/- 0.00395 | 0.99930 +/- 0.00036 | 0.0136 | ~3.2 |
| `uniform_masked_B256` | 0.72168 +/- 0.01343 | 0.56890 +/- 0.01939 | 0.87447 +/- 0.00782 | 0.99880 +/- 0.00180 | 0.0000 | ~3.2 |
| `uniform_masked_B1024` | 0.73117 +/- 0.00137 | 0.58702 +/- 0.00320 | 0.87531 +/- 0.00424 | 0.99966 +/- 0.00006 | 0.0000 | ~3.2 |
| `stratified_B64` | 0.72780 +/- 0.00465 | 0.58263 +/- 0.00364 | 0.87298 +/- 0.00703 | 0.99947 +/- 0.00028 | 0.0000 | ~2.9 |
| `stratified_B256` | 0.73156 +/- 0.00157 | 0.58612 +/- 0.00322 | 0.87700 +/- 0.00371 | 0.99965 +/- 0.00008 | 0.0000 | ~3.0 |
| `stratified_B1024` | 0.72778 +/- 0.00867 | 0.57256 +/- 0.02475 | 0.88299 +/- 0.00760 | 0.99957 +/- 0.00023 | 0.0000 | ~3.1 |

#### `cfgB` ($K=4, C=8, N=64, |S|/N^K = 1/512$)

| Method | Sat | A1 | A2 | ROC-AUC | Absent frac | Med ms/step |
|---|---:|---:|---:|---:|---:|---:|
| `exact` | 0.63782 +/- 0.00664 | 0.33515 +/- 0.01186 | 0.94049 +/- 0.00311 | 0.94445 +/- 0.04876 | 0.0000 | ~33.7 |
| `uniform_masked_B64` | 0.49996 +/- 0.00000 | 0.00009 +/- 0.00001 | 0.99983 +/- 0.00001 | 0.50839 +/- 0.00180 | 0.8832 | ~3.1 |
| `uniform_masked_B256` | 0.52782 +/- 0.01679 | 0.06413 +/- 0.03872 | 0.99152 +/- 0.00531 | 0.55834 +/- 0.06437 | 0.5880 | ~3.2 |
| `uniform_masked_B1024` | 0.59764 +/- 0.01008 | 0.23915 +/- 0.02113 | 0.95614 +/- 0.00649 | 0.80549 +/- 0.07006 | 0.1468 | ~3.6 |
| `stratified_B64` | 0.63218 +/- 0.00377 | 0.32494 +/- 0.00899 | 0.93941 +/- 0.00226 | 0.93504 +/- 0.04949 | 0.0000 | ~3.2 |
| `stratified_B256` | 0.63829 +/- 0.00941 | 0.33731 +/- 0.02128 | 0.93927 +/- 0.00269 | 0.94442 +/- 0.07818 | 0.0000 | ~3.2 |
| `stratified_B1024` | 0.63261 +/- 0.01413 | 0.32584 +/- 0.02948 | 0.93938 +/- 0.00222 | 0.96444 +/- 0.03809 | 0.0000 | ~3.4 |

### 5.2 Paired Differences (`exact - method`, mean +/- 95% $t$-interval, $df=4, t_{0.975,4}=2.7764$)

#### `cfgA` Paired Differences

| Method | $\Delta$ Sat (95% CI) | $\Delta$ A1 (95% CI) | $\Delta$ A2 (95% CI) | $\Delta$ AUC (95% CI) |
|---|---:|---:|---:|---:|
| `uniform_masked_B64` | **+0.01633 +/- 0.01127** | **+0.03139 +/- 0.02254** | +0.00127 +/- 0.00393 | +0.00036 +/- 0.00047 |
| `uniform_masked_B256` | +0.01131 +/- 0.01718 | +0.02001 +/- 0.02311 | +0.00261 +/- 0.01179 | +0.00086 +/- 0.00224 |
| `uniform_masked_B1024` | +0.00183 +/- 0.00300 | +0.00189 +/- 0.00525 | +0.00177 +/- 0.00726 | -0.00000 +/- 0.00012 |
| `stratified_B64` | **+0.00519 +/- 0.00506** | **+0.00628 +/- 0.00456** | +0.00410 +/- 0.00886 | +0.00019 +/- 0.00038 |
| `stratified_B256` | +0.00143 +/- 0.00401 | +0.00279 +/- 0.00579 | +0.00008 +/- 0.00591 | +0.00001 +/- 0.00011 |
| `stratified_B1024` | +0.00522 +/- 0.00963 | +0.01635 +/- 0.02911 | -0.00591 +/- 0.01094 | +0.00008 +/- 0.00025 |

#### `cfgB` Paired Differences

| Method | $\Delta$ Sat (95% CI) | $\Delta$ A1 (95% CI) | $\Delta$ A2 (95% CI) | $\Delta$ AUC (95% CI) |
|---|---:|---:|---:|---:|
| `uniform_masked_B64` | **+0.13786 +/- 0.00824** | **+0.33506 +/- 0.01473** | **-0.05934 +/- 0.00386** | **+0.43606 +/- 0.06066** |
| `uniform_masked_B256` | **+0.11000 +/- 0.01565** | **+0.27102 +/- 0.04073** | **-0.05103 +/- 0.01027** | **+0.38612 +/- 0.08210** |
| `uniform_masked_B1024` | **+0.04018 +/- 0.01640** | **+0.09600 +/- 0.03722** | **-0.01565 +/- 0.00662** | **+0.13897 +/- 0.02891** |
| `stratified_B64` | +0.00565 +/- 0.00611 | +0.01021 +/- 0.01202 | +0.00109 +/- 0.00433 | +0.00941 +/- 0.07959 |
| `stratified_B256` | -0.00047 +/- 0.00764 | -0.00216 +/- 0.02103 | +0.00123 +/- 0.00678 | +0.00003 +/- 0.01384 |
| `stratified_B1024` | +0.00521 +/- 0.01915 | +0.00931 +/- 0.03891 | +0.00112 +/- 0.00616 | -0.01999 +/- 0.08879 |

---

## 6. Bias and Gradient Results (`p2b_bias.py`, `R = 2000`)

Peak CUDA memory: `19,623,936` bytes (~18.7 MB). Total runtime for 48 settings: `334.27s`. Full tables are also stored in [summary_bias.md](summary_bias.md).

### `cfgA`, step 0 (exact: `A1=0.042736, A2=0.950910, Sat=0.496823, r1=9.163544e-01, r2=2.409866e-03, ||g_exact||=3.264754e-02`)

| Sampler | B | abs_any | Sat bias (b/SE) | Sat RMSE | A1 bias (b/SE) | A2 bias (b/SE) | r1 bias (b/SE) | r2 bias (b/SE) | cos(mean_g, g) | rel_err(mean_g) | mean batch cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform_masked` | 16 | 0.3620 | +0.16482 (+33.74) | 0.27361 | +0.00050 (+0.95) | +0.00041 (+2.70) | -6.03e-04 (-0.60) | +6.14e-06 (+0.40) | 0.73178 | 0.78398 | 0.22969 |
| `uniform_masked` | 64 | 0.0140 | +0.00636 (+5.30) | 0.05410 | -0.00009 (-0.34) | +0.00011 (+1.40) | +3.25e-04 (+0.63) | +1.04e-06 (+0.14) | 0.99876 | 0.04983 | 0.43618 |
| `uniform_masked` | 256 | 0.0000 | +0.00000 (+0.02) | 0.00285 | +0.00000 (+0.01) | +0.00000 (+0.03) | +2.56e-05 (+0.11) | +2.83e-06 (+0.75) | 0.99949 | 0.03311 | 0.70462 |
| `uniform_masked` | 1024 | 0.0000 | +0.00002 (+0.53) | 0.00134 | +0.00004 (+0.67) | -0.00001 (-0.31) | -6.67e-05 (-0.61) | +1.37e-06 (+0.71) | 0.99994 | 0.01068 | 0.89722 |
| `stratified` | 16 | 0.0000 | +0.00034 (+2.55) | 0.00597 | -0.00025 (-1.56) | +0.00093 (+4.54) | +5.34e-04 (+1.73) | -6.44e-06 (-0.31) | 0.99827 | 0.05909 | 0.41395 |
| `stratified` | 64 | 0.0000 | +0.00011 (+1.59) | 0.00302 | -0.00005 (-0.68) | +0.00027 (+2.46) | +1.17e-04 (+0.76) | -2.41e-06 (-0.22) | 0.99962 | 0.02748 | 0.66392 |
| `stratified` | 256 | 0.0000 | +0.00005 (+1.37) | 0.00149 | -0.00000 (-0.06) | +0.00009 (+1.77) | +7.98e-06 (+0.10) | -3.57e-06 (-0.68) | 0.99988 | 0.01591 | 0.87050 |
| `stratified` | 1024 | 0.0000 | -0.00003 (-1.78) | 0.00075 | -0.00002 (-1.06) | -0.00004 (-1.44) | +4.26e-05 (+1.08) | +5.06e-06 (+1.96) | 0.99998 | 0.00570 | 0.96195 |

### `cfgA`, step 100 (exact: `A1=0.462920, A2=0.848843, Sat=0.655882, r1=2.884549e-01, r2=2.284842e-02, ||g_exact||=6.245219e-02`)

| Sampler | B | abs_any | Sat bias (b/SE) | Sat RMSE | A1 bias (b/SE) | A2 bias (b/SE) | r1 bias (b/SE) | r2 bias (b/SE) | cos(mean_g, g) | rel_err(mean_g) | mean batch cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform_masked` | 16 | 0.3525 | +0.07388 (+32.81) | 0.12488 | +0.01227 (+4.64) | +0.00300 (+3.84) | -3.97e-03 (-1.43) | +3.22e-04 (+1.31) | 0.67131 | 0.75857 | 0.07268 |
| `uniform_masked` | 64 | 0.0170 | +0.00625 (+6.98) | 0.04052 | +0.00388 (+2.86) | +0.00200 (+5.01) | -5.35e-04 (-0.37) | -2.82e-04 (-2.31) | 0.99112 | 0.13308 | 0.23102 |
| `uniform_masked` | 256 | 0.0000 | +0.00009 (+0.26) | 0.01475 | +0.00004 (+0.06) | +0.00014 (+0.69) | +7.42e-04 (+1.11) | +3.74e-05 (+0.62) | 0.99885 | 0.04873 | 0.43376 |
| `uniform_masked` | 1024 | 0.0000 | +0.00029 (+1.84) | 0.00706 | +0.00042 (+1.41) | +0.00016 (+1.61) | -2.73e-04 (-0.85) | -2.85e-05 (-0.95) | 0.99952 | 0.03119 | 0.69009 |
| `stratified` | 16 | 0.0000 | +0.00522 (+7.90) | 0.02999 | +0.00228 (+2.71) | +0.00815 (+8.10) | -1.03e-03 (-1.15) | -3.71e-04 (-1.16) | 0.99460 | 0.11005 | 0.27901 |
| `stratified` | 64 | 0.0000 | +0.00161 (+4.78) | 0.01511 | +0.00069 (+1.63) | +0.00252 (+4.73) | -3.84e-04 (-0.85) | -1.88e-04 (-1.15) | 0.99752 | 0.07109 | 0.48203 |
| `stratified` | 256 | 0.0000 | +0.00034 (+2.01) | 0.00760 | -0.00017 (-0.82) | +0.00086 (+3.11) | +2.79e-04 (+1.22) | -1.06e-04 (-1.27) | 0.99935 | 0.03646 | 0.72411 |
| `stratified` | 1024 | 0.0000 | +0.00025 (+2.83) | 0.00395 | +0.00016 (+1.53) | +0.00033 (+2.39) | -1.53e-04 (-1.33) | -6.20e-05 (-1.47) | 0.99978 | 0.02095 | 0.89534 |

### `cfgA`, step 1000 (exact: `A1=0.585767, A2=0.875299, Sat=0.730533, r1=1.715888e-01, r2=1.555022e-02, ||g_exact||=1.088684e-03`)

| Sampler | B | abs_any | Sat bias (b/SE) | Sat RMSE | A1 bias (b/SE) | A2 bias (b/SE) | r1 bias (b/SE) | r2 bias (b/SE) | cos(mean_g, g) | rel_err(mean_g) | mean batch cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform_masked` | 16 | 0.3550 | +0.05565 (+31.61) | 0.09639 | +0.00742 (+2.97) | +0.00325 (+5.31) | +1.97e-03 (+0.93) | -5.11e-05 (-0.33) | 0.06784 | 15.71828 | 0.00489 |
| `uniform_masked` | 64 | 0.0205 | +0.00446 (+5.55) | 0.03619 | +0.00209 (+1.57) | +0.00099 (+3.24) | +1.74e-03 (+1.57) | -5.99e-05 (-0.79) | 0.18486 | 4.12403 | 0.00419 |
| `uniform_masked` | 256 | 0.0000 | +0.00041 (+1.37) | 0.01337 | +0.00071 (+1.23) | +0.00011 (+0.74) | +8.05e-05 (+0.17) | +1.69e-05 (+0.45) | 0.36764 | 2.71977 | 0.01150 |
| `uniform_masked` | 1024 | 0.0000 | +0.00018 (+1.20) | 0.00669 | +0.00026 (+0.90) | +0.00010 (+1.27) | -4.88e-05 (-0.20) | -1.25e-05 (-0.65) | 0.73063 | 0.91187 | 0.02252 |
| `stratified` | 16 | 0.0000 | +0.00373 (+6.61) | 0.02553 | +0.00066 (+0.85) | +0.00680 (+8.42) | +6.74e-04 (+1.04) | -3.47e-04 (-1.68) | 0.24067 | 3.37716 | 0.00509 |
| `stratified` | 64 | 0.0000 | +0.00029 (+1.02) | 0.01282 | +0.00006 (+0.15) | +0.00052 (+1.30) | +2.68e-04 (+0.81) | +1.96e-04 (+1.92) | 0.55577 | 1.66327 | 0.01355 |
| `stratified` | 256 | 0.0000 | -0.00009 (-0.66) | 0.00644 | -0.00022 (-1.07) | +0.00003 (+0.14) | +2.66e-04 (+1.56) | +7.70e-05 (+1.49) | 0.69831 | 0.98060 | 0.02446 |
| `stratified` | 1024 | 0.0000 | +0.00003 (+0.47) | 0.00323 | -0.00003 (-0.33) | +0.00010 (+0.96) | +4.64e-05 (+0.57) | -3.04e-06 (-0.12) | 0.91701 | 0.41977 | 0.04911 |

### `cfgB`, step 0 (exact: `A1=0.009137, A2=0.989995, Sat=0.499566, r1=9.818093e-01, r2=1.001063e-04, ||g_exact||=7.220718e-03`)

| Sampler | B | abs_any | Sat bias (b/SE) | Sat RMSE | A1 bias (b/SE) | A2 bias (b/SE) | r1 bias (b/SE) | r2 bias (b/SE) | cos(mean_g, g) | rel_err(mean_g) | mean batch cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform_masked` | 16 | 0.9720 | +0.47694 (+263.61) | 0.48375 | +0.00034 (+0.49) | +0.00024 (+5.76) | -6.42e-04 (-0.47) | -1.24e-06 (-1.43) | 0.11051 | 1.93991 | 0.04414 |
| `uniform_masked` | 64 | 0.8695 | +0.42649 (+115.44) | 0.45736 | +0.00022 (+0.66) | +0.00006 (+2.59) | -3.99e-04 (-0.61) | -1.91e-07 (-0.44) | 0.17745 | 1.77568 | 0.08579 |
| `uniform_masked` | 256 | 0.5940 | +0.29132 (+54.08) | 0.37799 | +0.00002 (+0.10) | -0.00001 (-0.47) | -7.74e-06 (-0.02) | +3.55e-07 (+1.58) | 0.41403 | 1.21607 | 0.13757 |
| `uniform_masked` | 1024 | 0.1605 | +0.07876 (+19.56) | 0.19649 | +0.00009 (+0.88) | +0.00000 (+0.63) | -1.64e-04 (-0.79) | -9.01e-09 (-0.08) | 0.94787 | 0.31896 | 0.25374 |
| `stratified` | 16 | 0.0000 | +0.00011 (+3.18) | 0.00159 | -0.00002 (-0.45) | +0.00024 (+4.38) | +4.32e-05 (+0.50) | +1.40e-06 (+1.16) | 0.99639 | 0.08494 | 0.31917 |
| `stratified` | 64 | 0.0000 | +0.00003 (+1.57) | 0.00085 | -0.00002 (-0.97) | +0.00008 (+2.72) | +4.41e-05 (+1.00) | +1.60e-07 (+0.26) | 0.99941 | 0.03424 | 0.53880 |
| `stratified` | 256 | 0.0000 | +0.00003 (+2.99) | 0.00041 | +0.00003 (+2.36) | +0.00003 (+1.97) | -5.13e-05 (-2.35) | -1.44e-07 (-0.48) | 0.99984 | 0.01825 | 0.78109 |
| `stratified` | 1024 | 0.0000 | -0.00000 (-0.29) | 0.00021 | +0.00000 (+0.52) | -0.00001 (-0.74) | -5.59e-06 (-0.51) | +2.25e-07 (+1.48) | 0.99996 | 0.00898 | 0.92723 |

### `cfgB`, step 100 (exact: `A1=0.279465, A2=0.943214, Sat=0.611340, r1=5.191709e-01, r2=3.224619e-03, ||g_exact||=1.886018e-02`)

| Sampler | B | abs_any | Sat bias (b/SE) | Sat RMSE | A1 bias (b/SE) | A2 bias (b/SE) | r1 bias (b/SE) | r2 bias (b/SE) | cos(mean_g, g) | rel_err(mean_g) | mean batch cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform_masked` | 16 | 0.9695 | +0.32616 (+249.96) | 0.33133 | +0.05579 (+2.09) | +0.00372 (+8.41) | -3.47e-02 (-0.95) | -1.79e-05 (-0.32) | 0.04133 | 1.63511 | 0.00660 |
| `uniform_masked` | 64 | 0.8870 | +0.29674 (+123.68) | 0.31554 | +0.02278 (+1.74) | +0.00117 (+4.90) | +6.33e-03 (+0.34) | -1.75e-05 (-0.63) | 0.10898 | 1.53207 | 0.00540 |
| `uniform_masked` | 256 | 0.5970 | +0.20381 (+54.63) | 0.26336 | +0.02635 (+4.12) | +0.00043 (+3.57) | -4.36e-03 (-0.48) | -1.95e-05 (-1.41) | 0.42647 | 1.04925 | 0.02413 |
| `uniform_masked` | 1024 | 0.1345 | +0.05093 (+17.41) | 0.14039 | +0.01426 (+3.98) | +0.00019 (+3.31) | +1.85e-03 (+0.37) | -1.51e-05 (-2.28) | 0.90393 | 0.43584 | 0.09306 |
| `stratified` | 16 | 0.0000 | +0.00593 (+7.16) | 0.03755 | +0.00555 (+3.56) | +0.00631 (+11.05) | -3.10e-03 (-1.38) | -2.47e-05 (-0.32) | 0.99025 | 0.16743 | 0.18692 |
| `stratified` | 64 | 0.0000 | +0.00140 (+3.30) | 0.01899 | +0.00048 (+0.61) | +0.00231 (+7.21) | +5.28e-04 (+0.47) | -5.13e-05 (-1.35) | 0.99750 | 0.07720 | 0.32424 |
| `stratified` | 256 | 0.0000 | +0.00012 (+0.57) | 0.00929 | -0.00027 (-0.71) | +0.00051 (+3.04) | +6.75e-04 (+1.24) | -1.67e-06 (-0.09) | 0.99938 | 0.03649 | 0.54085 |
| `stratified` | 1024 | 0.0000 | +0.00014 (+1.36) | 0.00476 | +0.00015 (+0.78) | +0.00014 (+1.59) | -1.43e-04 (-0.51) | -5.72e-07 (-0.06) | 0.99983 | 0.01869 | 0.78349 |

### `cfgB`, step 1000 (exact: `A1=0.349564, A2=0.941975, Sat=0.645770, r1=4.230671e-01, r2=3.366867e-03, ||g_exact||=6.550800e-03`)

| Sampler | B | abs_any | Sat bias (b/SE) | Sat RMSE | A1 bias (b/SE) | A2 bias (b/SE) | r1 bias (b/SE) | r2 bias (b/SE) | cos(mean_g, g) | rel_err(mean_g) | mean batch cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform_masked` | 16 | 0.9655 | +0.28934 (+217.46) | 0.29539 | -0.00552 (-0.38) | +0.00353 (+7.63) | +2.14e-02 (+1.17) | +3.02e-05 (+0.49) | -0.04049 | 2.34365 | -0.00749 |
| `uniform_masked` | 64 | 0.8925 | +0.26545 (+127.60) | 0.28127 | +0.00867 (+1.12) | +0.00065 (+2.60) | +1.72e-03 (+0.18) | +5.07e-05 (+1.65) | -0.05828 | 2.25536 | -0.02295 |
| `uniform_masked` | 256 | 0.5950 | +0.17872 (+54.55) | 0.23107 | +0.01172 (+3.17) | +0.00015 (+1.15) | -4.03e-03 (-0.89) | +1.75e-05 (+1.12) | 0.22621 | 1.54387 | -0.02122 |
| `uniform_masked` | 1024 | 0.1325 | +0.04154 (+17.40) | 0.11453 | +0.00528 (+2.66) | -0.00001 (-0.12) | -1.94e-05 (-0.01) | +1.01e-05 (+1.28) | 0.72088 | 0.83767 | 0.02277 |
| `stratified` | 16 | 0.0000 | +0.00378 (+7.54) | 0.02272 | +0.00057 (+0.68) | +0.00699 (+12.04) | +6.56e-04 (+0.61) | -8.93e-05 (-1.03) | 0.92043 | 0.43186 | 0.06902 |
| `stratified` | 64 | 0.0000 | +0.00125 (+4.68) | 0.01205 | +0.00045 (+1.10) | +0.00206 (+6.05) | -2.48e-04 (-0.47) | -3.03e-06 (-0.07) | 0.98376 | 0.18334 | 0.12754 |
| `stratified` | 256 | 0.0000 | +0.00044 (+3.13) | 0.00624 | +0.00015 (+0.71) | +0.00073 (+3.99) | -1.06e-04 (-0.39) | -1.75e-05 (-0.81) | 0.99600 | 0.10101 | 0.24835 |
| `stratified` | 1024 | 0.0000 | +0.00010 (+1.41) | 0.00317 | +0.00004 (+0.41) | +0.00016 (+1.67) | -3.39e-05 (-0.25) | -6.49e-07 (-0.06) | 0.99907 | 0.04344 | 0.44275 |

---

## 7. Where Exact Training Did and Did Not Differ from Sampling

1. **Where exact training differed sharply from `uniform_masked` sampling**:
   - In **`cfgB`** ($|S|/N^K = 1/512$), `uniform_masked` missed $S$ completely in **88.3%** of steps at $B=64$, **58.8%** at $B=256$, and **14.7%** at $B=1024$. Using the absent-axiom fallback loss drove $A_2 \to 1$ while leaving $A_1$ collapsed ($0.00009$ at $B=64$, $0.06413$ at $B=256$, $0.23915$ at $B=1024$ vs `exact` $0.33515$), lowering `Sat` by **0.13786**, **0.11000**, and **0.04018** respectively and dropping ROC-AUC from **0.94445** (`exact`) to **0.50839** ($B=64$), **0.55834** ($B=256$), and **0.80549** ($B=1024$). All paired differences on `Sat`, `A1`, `A2`, and `AUC` in `cfgB` are statistically significant (95% $t$-CIs exclude 0).
   - In `p2b_bias.py` on `cfgB`, `uniform_masked` exhibits huge upward `Sat` bias ($+0.289$ to $+0.477$ at $B=16$; $+0.042$ to $+0.079$ even at $B=1024$) and poor or even negative gradient alignment at step 1000 (`cos(mean_g, g) = -0.040` at $B=16$ and `-0.058` at $B=64$).
   - Even in **`cfgA`** ($|S|/N^K = 1/16$), at $B=64$ (`absent_frac = 0.0136`), `exact` significantly outperformed `uniform_masked_B64` in `Sat` (`+0.01633 +/- 0.01127`) and `A1` (`+0.03139 +/- 0.02254`).

2. **Where exact training did NOT differ substantially from sampling**:
   - In **`cfgA`** with larger uniform batches ($B=256, 1024$, zero absent axioms), final `Sat`, `A1`, `A2`, and `AUC` were statistically indistinguishable from `exact` (all 95% CIs include 0; at $B=1024$, `Sat = 0.73117` vs `exact 0.73299`, `AUC = 0.99966` vs `0.99966`).
   - Against **`stratified` sampling**, `exact` and `stratified` reached essentially the same final quality in both `cfgA` and `cfgB` once $B \ge 256$ (all paired 95% CIs for `Sat`, `A1`, `A2`, `AUC` include 0 for $B=256, 1024$ in `cfgA` and for all $B \in \{64, 256, 1024\}$ in `cfgB`; only `stratified_B64` in `cfgA` showed a small gap of `+0.00519 +/- 0.00506` in `Sat` and `+0.00628 +/- 0.00456` in `A1`).
   - In `p2b_bias.py`, `stratified` radicands `r1_hat` and `r2_hat` were unbiased everywhere (all $|b/\mathrm{SE}| \le 2.35$), while Jensen bias in $\hat{A}_k = 1 - \sqrt{\hat{r}_k + \varepsilon}$ appeared clearly at small $B$ ($b/\mathrm{SE}$ up to $+7.90$ on `Sat` in `cfgA` step 100 $B=16$, and $+7.54$ in `cfgB` step 1000 $B=16$), vanishing rapidly as $B$ grew to $256$–$1024$.
   - **Wall-clock trade-off**: Exact training was slower per step (`~14.7 ms/step` in `cfgA`, `~33.7 ms/step` in `cfgB`) than sampled batches (`~2.9–3.6 ms/step`) because it contracts the full two-copy channel over every entity, whereas `stratified` sampling achieves nearly identical final `Sat` and `AUC` in ~1/5 to 1/7 of the training wall time when $S$ and $M$ are explicitly sampled.
