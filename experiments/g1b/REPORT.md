# Task G1b Report

## 1. Implementation and Deviations

- **Shared module ([g1b_common.py](g1b_common.py))**: Reuses `FormP`, `FormS`, and `normalize_rows` from [ref_g1_models.py](ref_g1_models.py) and implements:
  - `form_p_contract(model, R_list)`: exact MPS density contraction $\langle W | R_0 \otimes \dots \otimes R_{K-1} | W \rangle / Z$.
  - `form_s_contract(model, R_list)`: exact operator-form propagation $\sigma_{k} = \mathrm{Tr}_q(T_k (\sigma_{k-1} \otimes R_k) T_k^T)$ and readout $\sum_{j=0}^{m-1} (\sigma_K)_{j,j}$.
  - `exact_sat_and_means(model, U, b_vals, form)`: forms $\rho = \frac{1}{N} \sum_x u_x u_x^T$ and $\rho_b = \frac{1}{N} \sum_x b(x) u_x u_x^T$, returning `sat = 1 - mean(A) + mean(A * B(x1))`, `mean(A)`, and `mean(A * B(x1))`.
  - `TeeLogger`: writes complete stdout to both console and log file.
- **Verification script ([g1b_check.py](g1b_check.py))**: Sets `torch.set_num_threads(2)` and `torch.set_default_dtype(torch.float64)` with fixed seeds; verifies `mean(A)`, `mean(A * B(x1))`, and `sat` against brute force over all $7^3 = 343$ tuples ($N=7, K=3, d=4$, `FormP` with $\chi=4$, `FormS` with $\chi=4, q=2, m=2$), and checks autograd $\partial \mathrm{sat}/\partial W$ against central finite differences ($\epsilon = 10^{-6}$) on 20 random entries of $W$. Logs verbatim to [g1b_check.log](g1b_check.log).
- **Collapse experiment ([g1b_collapse.py](g1b_collapse.py))**: Runs all 14 conditions (`form in {P, S}` $\times$ `alpha in {0, 0.1, 1, 10}` $\times$ `quantifier in {exact, sampled}`, with `exact` only at `alpha = 0`) $\times$ 5 seeds (`0..4`) $\times$ 1500 Adam steps (`lr = 0.01`) in `float64` with `torch.set_num_threads(2)`. Writes all metrics, per-seed values, and `seed 0` effective rank every 100 steps to [results.json](results.json) and logs verbatim to [g1b_collapse.log](g1b_collapse.log).
- **Implementation details / minor choices (no conditions or steps cut)**:
  - `FormS` uses `chi_list = [1, 4, 4, 4]`, `q = 2`, `m = 2`.
  - Encoder $W \in \mathbb{R}^{8 \times 16}$ is initialized as $\mathcal{N}(0, 1/16)$; $v \in \mathbb{R}^8$ as $\mathcal{N}(0, 1/8)$; $c = 0$.
  - Training (100+100) and held-out (2000+2000) tuple sets for `A` are sampled uniformly without replacement and kept disjoint.
  - Predicted probabilities inside `F.binary_cross_entropy` are clamped to `[1e-12, 1 - 1e-12]` for numerical safety.
  - Standard deviations are sample standard deviations (`ddof=1`) over the 5 seeds.

## 2. Verbatim Stdout of Both Scripts

### `py -3.13 -X utf8 g1b_check.py`

```text
PASS | Form S check 1 (means vs brute force, N=7, K=3, d=4): max_abs_diff=6.939e-18 (mean_A diff=0.000e+00, mean_AB diff=6.939e-18)
PASS | Form S check 2 (sat contraction vs brute force): abs_diff=2.220e-16 (contract=0.954210076602, brute=0.954210076602)
PASS | Form S check 3 (d(sat)/dW autograd vs central FD, 20 entries, eps=1e-06): max_abs_diff=5.903e-11
PASS | Form P check 1 (means vs brute force, N=7, K=3, d=4): max_abs_diff=3.469e-18 (mean_A diff=3.469e-18, mean_AB diff=2.602e-18)
PASS | Form P check 2 (sat contraction vs brute force): abs_diff=0.000e+00 (contract=0.986783192774, brute=0.986783192774)
PASS | Form P check 3 (d(sat)/dW autograd vs central FD, 20 entries, eps=1e-06): max_abs_diff=7.388e-11
```

### `py -3.13 -X utf8 g1b_collapse.py`

```text
Starting g1b_collapse: 14 conditions x 5 seeds x 1500 steps
[01/14] Form=P alpha=0 quant=exact   | B_acc=0.9963+/-0.0083 B_auc=1.0000+/-0.0000 A_acc=0.9996 sat=0.9946 meanA=0.0514 erank=4.316->2.527+/-0.454 lmax=0.547 (12.42s)
[02/14] Form=P alpha=0.1 quant=exact   | B_acc=0.9963+/-0.0083 B_auc=1.0000+/-0.0000 A_acc=0.9996 sat=0.9955 meanA=0.0491 erank=4.316->2.550+/-0.488 lmax=0.547 (28.16s)
[03/14] Form=P alpha=0.1 quant=sampled | B_acc=0.9963+/-0.0083 B_auc=1.0000+/-0.0000 A_acc=0.9996 sat=0.9955 meanA=0.0492 erank=4.316->2.545+/-0.482 lmax=0.547 (18.52s)
[04/14] Form=P alpha=1 quant=exact   | B_acc=0.9963+/-0.0083 B_auc=1.0000+/-0.0000 A_acc=1.0000 sat=0.9977 meanA=0.0431 erank=4.316->2.470+/-0.436 lmax=0.562 (28.06s)
[05/14] Form=P alpha=1 quant=sampled | B_acc=1.0000+/-0.0000 B_auc=1.0000+/-0.0000 A_acc=1.0000 sat=0.9977 meanA=0.0431 erank=4.316->2.466+/-0.437 lmax=0.563 (18.31s)
[06/14] Form=P alpha=10 quant=exact   | B_acc=0.9963+/-0.0083 B_auc=1.0000+/-0.0000 A_acc=1.0000 sat=0.9992 meanA=0.0386 erank=4.316->2.487+/-0.507 lmax=0.555 (27.81s)
[07/14] Form=P alpha=10 quant=sampled | B_acc=0.9889+/-0.0248 B_auc=1.0000+/-0.0000 A_acc=1.0000 sat=0.9992 meanA=0.0386 erank=4.316->2.482+/-0.518 lmax=0.556 (18.34s)
[08/14] Form=S alpha=0 quant=exact   | B_acc=0.9852+/-0.0203 B_auc=1.0000+/-0.0000 A_acc=0.9957 sat=0.9934 meanA=0.0561 erank=4.316->1.976+/-0.060 lmax=0.620 (10.83s)
[09/14] Form=S alpha=0.1 quant=exact   | B_acc=0.9963+/-0.0083 B_auc=1.0000+/-0.0000 A_acc=0.9977 sat=0.9890 meanA=0.0565 erank=4.316->2.089+/-0.301 lmax=0.612 (21.50s)
[10/14] Form=S alpha=0.1 quant=sampled | B_acc=0.9963+/-0.0083 B_auc=1.0000+/-0.0000 A_acc=0.9979 sat=0.9924 meanA=0.0529 erank=4.316->2.029+/-0.165 lmax=0.625 (18.81s)
[11/14] Form=S alpha=1 quant=exact   | B_acc=0.9963+/-0.0083 B_auc=1.0000+/-0.0000 A_acc=0.9992 sat=0.9980 meanA=0.0429 erank=4.316->1.943+/-0.046 lmax=0.648 (21.41s)
[12/14] Form=S alpha=1 quant=sampled | B_acc=0.9963+/-0.0083 B_auc=1.0000+/-0.0000 A_acc=0.9992 sat=0.9980 meanA=0.0429 erank=4.316->1.950+/-0.056 lmax=0.647 (18.78s)
[13/14] Form=S alpha=10 quant=exact   | B_acc=0.9963+/-0.0083 B_auc=1.0000+/-0.0000 A_acc=1.0000 sat=0.9994 meanA=0.0382 erank=4.316->2.063+/-0.182 lmax=0.642 (24.95s)
[14/14] Form=S alpha=10 quant=sampled | B_acc=0.9926+/-0.0166 B_auc=1.0000+/-0.0000 A_acc=1.0000 sat=0.9993 meanA=0.0389 erank=4.316->2.137+/-0.238 lmax=0.628 (20.62s)

=== SUMMARY TABLE (mean +/- std over 5 seeds) ===
Form alpha Quant   | B_acc         B_auc         | A_pos         A_neg         A_acc         | exact_sat     mean_A        | erank_0     erank_end     lam_max       | cos_diff      cos_same     
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
P    0     exact   | 0.9963+/-0.0083 1.0000+/-0.0000 | 0.9931+/-0.0038 0.0151+/-0.0074 0.9996+/-0.0009 | 0.9946+/-0.0027 0.0514+/-0.0067 | 4.316+/-0.479 2.5273+/-0.4544 0.5471+/-0.0916 | 0.3612+/-0.0837 0.9256+/-0.0239
P    0.1   exact   | 0.9963+/-0.0083 1.0000+/-0.0000 | 0.9925+/-0.0044 0.0128+/-0.0069 0.9996+/-0.0009 | 0.9955+/-0.0025 0.0491+/-0.0062 | 4.316+/-0.479 2.5498+/-0.4880 0.5470+/-0.0958 | 0.3533+/-0.0849 0.9285+/-0.0272
P    0.1   sampled | 0.9963+/-0.0083 1.0000+/-0.0000 | 0.9926+/-0.0042 0.0128+/-0.0070 0.9996+/-0.0009 | 0.9955+/-0.0025 0.0492+/-0.0062 | 4.316+/-0.479 2.5450+/-0.4821 0.5475+/-0.0956 | 0.3536+/-0.0847 0.9290+/-0.0267
P    1     exact   | 0.9963+/-0.0083 1.0000+/-0.0000 | 0.9910+/-0.0047 0.0068+/-0.0038 1.0000+/-0.0000 | 0.9977+/-0.0013 0.0431+/-0.0034 | 4.316+/-0.479 2.4703+/-0.4363 0.5622+/-0.0982 | 0.3355+/-0.0809 0.9543+/-0.0193
P    1     sampled | 1.0000+/-0.0000 1.0000+/-0.0000 | 0.9910+/-0.0047 0.0068+/-0.0038 1.0000+/-0.0000 | 0.9977+/-0.0013 0.0431+/-0.0034 | 4.316+/-0.479 2.4657+/-0.4365 0.5633+/-0.0977 | 0.3365+/-0.0807 0.9546+/-0.0191
P    10    exact   | 0.9963+/-0.0083 1.0000+/-0.0000 | 0.9827+/-0.0086 0.0024+/-0.0012 1.0000+/-0.0000 | 0.9992+/-0.0004 0.0386+/-0.0008 | 4.316+/-0.479 2.4865+/-0.5067 0.5554+/-0.1214 | 0.2997+/-0.0922 0.9681+/-0.0213
P    10    sampled | 0.9889+/-0.0248 1.0000+/-0.0000 | 0.9830+/-0.0082 0.0024+/-0.0011 1.0000+/-0.0000 | 0.9992+/-0.0003 0.0386+/-0.0008 | 4.316+/-0.479 2.4820+/-0.5185 0.5558+/-0.1228 | 0.3004+/-0.0933 0.9681+/-0.0240
S    0     exact   | 0.9852+/-0.0203 1.0000+/-0.0000 | 0.9965+/-0.0011 0.0205+/-0.0115 0.9957+/-0.0056 | 0.9934+/-0.0031 0.0561+/-0.0094 | 4.316+/-0.479 1.9759+/-0.0600 0.6201+/-0.0181 | 0.4341+/-0.0145 0.9435+/-0.0226
S    0.1   exact   | 0.9963+/-0.0083 1.0000+/-0.0000 | 0.9771+/-0.0428 0.0209+/-0.0156 0.9977+/-0.0035 | 0.9890+/-0.0134 0.0565+/-0.0140 | 4.316+/-0.479 2.0888+/-0.3008 0.6120+/-0.0464 | 0.4125+/-0.0355 0.9525+/-0.0232
S    0.1   sampled | 0.9963+/-0.0083 1.0000+/-0.0000 | 0.9904+/-0.0131 0.0169+/-0.0095 0.9979+/-0.0036 | 0.9924+/-0.0062 0.0529+/-0.0085 | 4.316+/-0.479 2.0290+/-0.1647 0.6247+/-0.0216 | 0.4227+/-0.0176 0.9555+/-0.0199
S    1     exact   | 0.9963+/-0.0083 1.0000+/-0.0000 | 0.9941+/-0.0025 0.0066+/-0.0037 0.9992+/-0.0017 | 0.9980+/-0.0010 0.0429+/-0.0031 | 4.316+/-0.479 1.9428+/-0.0458 0.6478+/-0.0106 | 0.4048+/-0.0133 0.9791+/-0.0115
S    1     sampled | 0.9963+/-0.0083 1.0000+/-0.0000 | 0.9941+/-0.0025 0.0066+/-0.0037 0.9992+/-0.0017 | 0.9980+/-0.0011 0.0429+/-0.0032 | 4.316+/-0.479 1.9502+/-0.0564 0.6470+/-0.0118 | 0.4043+/-0.0128 0.9786+/-0.0121
S    10    exact   | 0.9963+/-0.0083 1.0000+/-0.0000 | 0.9862+/-0.0065 0.0019+/-0.0008 1.0000+/-0.0000 | 0.9994+/-0.0003 0.0382+/-0.0005 | 4.316+/-0.479 2.0630+/-0.1825 0.6415+/-0.0280 | 0.3685+/-0.0148 0.9837+/-0.0163
S    10    sampled | 0.9926+/-0.0166 1.0000+/-0.0000 | 0.9860+/-0.0062 0.0027+/-0.0019 1.0000+/-0.0000 | 0.9993+/-0.0003 0.0389+/-0.0013 | 4.316+/-0.479 2.1374+/-0.2384 0.6277+/-0.0400 | 0.3598+/-0.0241 0.9753+/-0.0236

Finished all 14 conditions in 288.54s. Wrote results.json.
```

## 3. Summary Table

| Form | alpha | Quant | B_acc | B_auc | A_pos | A_neg | A_acc | exact_sat | mean_A | erank_0 | erank_end | lam_max | cos_diff | cos_same |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| P | 0 | exact | 0.9963+/-0.0083 | 1.0000+/-0.0000 | 0.9931+/-0.0038 | 0.0151+/-0.0074 | 0.9996+/-0.0009 | 0.9946+/-0.0027 | 0.0514+/-0.0067 | 4.316+/-0.479 | 2.5273+/-0.4544 | 0.5471+/-0.0916 | 0.3612+/-0.0837 | 0.9256+/-0.0239 |
| P | 0.1 | exact | 0.9963+/-0.0083 | 1.0000+/-0.0000 | 0.9925+/-0.0044 | 0.0128+/-0.0069 | 0.9996+/-0.0009 | 0.9955+/-0.0025 | 0.0491+/-0.0062 | 4.316+/-0.479 | 2.5498+/-0.4880 | 0.5470+/-0.0958 | 0.3533+/-0.0849 | 0.9285+/-0.0272 |
| P | 0.1 | sampled | 0.9963+/-0.0083 | 1.0000+/-0.0000 | 0.9926+/-0.0042 | 0.0128+/-0.0070 | 0.9996+/-0.0009 | 0.9955+/-0.0025 | 0.0492+/-0.0062 | 4.316+/-0.479 | 2.5450+/-0.4821 | 0.5475+/-0.0956 | 0.3536+/-0.0847 | 0.9290+/-0.0267 |
| P | 1 | exact | 0.9963+/-0.0083 | 1.0000+/-0.0000 | 0.9910+/-0.0047 | 0.0068+/-0.0038 | 1.0000+/-0.0000 | 0.9977+/-0.0013 | 0.0431+/-0.0034 | 4.316+/-0.479 | 2.4703+/-0.4363 | 0.5622+/-0.0982 | 0.3355+/-0.0809 | 0.9543+/-0.0193 |
| P | 1 | sampled | 1.0000+/-0.0000 | 1.0000+/-0.0000 | 0.9910+/-0.0047 | 0.0068+/-0.0038 | 1.0000+/-0.0000 | 0.9977+/-0.0013 | 0.0431+/-0.0034 | 4.316+/-0.479 | 2.4657+/-0.4365 | 0.5633+/-0.0977 | 0.3365+/-0.0807 | 0.9546+/-0.0191 |
| P | 10 | exact | 0.9963+/-0.0083 | 1.0000+/-0.0000 | 0.9827+/-0.0086 | 0.0024+/-0.0012 | 1.0000+/-0.0000 | 0.9992+/-0.0004 | 0.0386+/-0.0008 | 4.316+/-0.479 | 2.4865+/-0.5067 | 0.5554+/-0.1214 | 0.2997+/-0.0922 | 0.9681+/-0.0213 |
| P | 10 | sampled | 0.9889+/-0.0248 | 1.0000+/-0.0000 | 0.9830+/-0.0082 | 0.0024+/-0.0011 | 1.0000+/-0.0000 | 0.9992+/-0.0003 | 0.0386+/-0.0008 | 4.316+/-0.479 | 2.4820+/-0.5185 | 0.5558+/-0.1228 | 0.3004+/-0.0933 | 0.9681+/-0.0240 |
| S | 0 | exact | 0.9852+/-0.0203 | 1.0000+/-0.0000 | 0.9965+/-0.0011 | 0.0205+/-0.0115 | 0.9957+/-0.0056 | 0.9934+/-0.0031 | 0.0561+/-0.0094 | 4.316+/-0.479 | 1.9759+/-0.0600 | 0.6201+/-0.0181 | 0.4341+/-0.0145 | 0.9435+/-0.0226 |
| S | 0.1 | exact | 0.9963+/-0.0083 | 1.0000+/-0.0000 | 0.9771+/-0.0428 | 0.0209+/-0.0156 | 0.9977+/-0.0035 | 0.9890+/-0.0134 | 0.0565+/-0.0140 | 4.316+/-0.479 | 2.0888+/-0.3008 | 0.6120+/-0.0464 | 0.4125+/-0.0355 | 0.9525+/-0.0232 |
| S | 0.1 | sampled | 0.9963+/-0.0083 | 1.0000+/-0.0000 | 0.9904+/-0.0131 | 0.0169+/-0.0095 | 0.9979+/-0.0036 | 0.9924+/-0.0062 | 0.0529+/-0.0085 | 4.316+/-0.479 | 2.0290+/-0.1647 | 0.6247+/-0.0216 | 0.4227+/-0.0176 | 0.9555+/-0.0199 |
| S | 1 | exact | 0.9963+/-0.0083 | 1.0000+/-0.0000 | 0.9941+/-0.0025 | 0.0066+/-0.0037 | 0.9992+/-0.0017 | 0.9980+/-0.0010 | 0.0429+/-0.0031 | 4.316+/-0.479 | 1.9428+/-0.0458 | 0.6478+/-0.0106 | 0.4048+/-0.0133 | 0.9791+/-0.0115 |
| S | 1 | sampled | 0.9963+/-0.0083 | 1.0000+/-0.0000 | 0.9941+/-0.0025 | 0.0066+/-0.0037 | 0.9992+/-0.0017 | 0.9980+/-0.0011 | 0.0429+/-0.0032 | 4.316+/-0.479 | 1.9502+/-0.0564 | 0.6470+/-0.0118 | 0.4043+/-0.0128 | 0.9786+/-0.0121 |
| S | 10 | exact | 0.9963+/-0.0083 | 1.0000+/-0.0000 | 0.9862+/-0.0065 | 0.0019+/-0.0008 | 1.0000+/-0.0000 | 0.9994+/-0.0003 | 0.0382+/-0.0005 | 4.316+/-0.479 | 2.0630+/-0.1825 | 0.6415+/-0.0280 | 0.3685+/-0.0148 | 0.9837+/-0.0163 |
| S | 10 | sampled | 0.9926+/-0.0166 | 1.0000+/-0.0000 | 0.9860+/-0.0062 | 0.0027+/-0.0019 | 1.0000+/-0.0000 | 0.9993+/-0.0003 | 0.0389+/-0.0013 | 4.316+/-0.479 | 2.1374+/-0.2384 | 0.6277+/-0.0400 | 0.3598+/-0.0241 | 0.9753+/-0.0236 |

## 4. Statements

- Form S, exact: for some alpha > 0 the accuracy of B on unlabeled entities is higher than at alpha = 0 by at least 0.05: **not met** (`alpha=0`: `0.9852`, `alpha=0.1`: `0.9963`, `alpha=1`: `0.9963`, `alpha=10`: `0.9963`; max difference `0.0111`).
- Form S, exact, every alpha: effective rank of rho at the end is >= 2.0: **not met** (`alpha=0`: `1.9759`, `alpha=0.1`: `2.0888`, `alpha=1`: `1.9428`, `alpha=10`: `2.0630`).
- Form P, exact, alpha = 10: effective rank of rho at the end is below that of Form S at alpha = 10: **not met** (`Form P exact alpha=10`: `2.4865`, `Form S exact alpha=10`: `2.0630`, `Form S sampled alpha=10`: `2.1374`).
- Form S: at alpha = 1 the exact quantifier gives accuracy of B at least as high as the sampled one: **met** (`exact`: `0.9963`, `sampled`: `0.9963`).
- No condition has mean of A over all tuples below 0.005 (the "A is false everywhere" shortcut): **met** (minimum `mean_A` across all 14 conditions is `0.0382` at `Form S, alpha=10, exact`; range `0.0382` to `0.0565`).

## 5. Unfinished or Uncertain Items

- None unfinished: both scripts completed cleanly across all 14 conditions, 5 seeds, and 1500 steps (`g1b_collapse.py` finished in `288.54s`), producing [g1b_check.log](g1b_check.log), [g1b_collapse.log](g1b_collapse.log), and [results.json](results.json).
