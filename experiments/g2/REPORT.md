# Task G2 report: exact quantifier contraction

## 1. What was implemented

### Files

- `form_s.py` — form-S predicate. Reduced QR maps each `Theta_k` to an operator-norm-1 `T_k` (wide: `T = Q^T` from QR of `Theta^T`; tall: `T = Q` from QR of `Theta`). Batched `G` evaluation; Cartesian contraction (C1); walk DP (C2) and closed-walk DP (C2b); unary-factor mean (C4a); joint product-bond contraction (C4b); reverse-mode gradients of the Cartesian mean and of a sampled batch mean, including the QR VJP.
- `g2_contraction.py` — single entry point. Part 1 correctness vs brute force, Part 2 wall-clock scaling, Part 3 exact vs sampled quantifier. Tees stdout to `g2_contraction.log` and writes `results.json`.
- `test_core.py`, `test_qr.py` — development checks (identities vs brute force; QR VJP vs finite differences). Not required by the brief.
- Diagnostic scripts used while torch failed to load (`test_import.py`, `test_torch_dlls.py`, `test_torch2.py`, `test_env.py`).

### C4b index order

The joint state is the 4-tensor

`sigma[a, b, a', b'] = E[ sigma_A[a, a'] sigma_B[b, b'] ]`,

initialized at `1` (both incoming bonds size 1). At site `k`, each entity `x` contributes

`W_A[x, a_out, q_A, a_in] = sum_i T_A[a_out, q_A, a_in, i] u_x[i]`

and likewise `W_B`. Kraus indices are traced independently, the two kernels are contracted with the current `sigma`, and the result is averaged over the `N` entities of that site. That average is the same linear map as the per-site second moment `(1/N) sum_x (u_x u_x^T) ⊗ (u_x u_x^T)` with bond-then-physical on each factor and A-then-B on the product. The scalar is

`E[G_A G_B] = sum_{a < m_A} sum_{b < m_B} sigma_K[a, b, a, b]`.

Brute force matched this contraction at machine precision.

### Graphs, brute-force cutoff, Part 2 defaults

Directed graphs have exactly three distinct out-edges per node and no self-loops (average out-degree 3). Walk counts use the same adjacency DP as the density DP. Brute force runs when the number of tuples or walks is at most `2e6`; otherwise the time is `n/a`. Part 2 uses `m = 2` (C1/C2) and `q = 2, m = 2` (C4b); the brief does not set those for scaling.

### Deviations

Torch `2.12.0+cu126` raises `OSError: [WinError 1114]` while loading `c10.dll` (DLL initialization failed; CUDA build). NumPy float64 is used for every number. `torch.set_num_threads(2)` is attempted and skipped; `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `OPENBLAS_NUM_THREADS` are set to 2.

Part 3 gradients are reverse-mode through the same QR and channel as a torch autograd path would use. The thin-QR VJP is

`dA = (dQ + Q copyltu(R dR^T − dQ^T Q)) R^{−T}`

with `dR = 0` because only `Q` is consumed. `test_qr.py` compared this to central finite differences (`m,n` in `{(5,3),(4,4),(8,1),(6,5)}`): max abs error `1.1e-9`, cosine `1.0`. `test_core.py` compared the full mean gradient and a sampled-batch gradient to one-sided FD: max abs `2.3e-9` and `3.6e-10`.

All other claims were implemented as stated.

## 2. Complete stdout of the final run

Copied verbatim from `g2_contraction.log`.

```
g2_contraction.py
numpy 2.1.3  torch_available=False
dtype=float64  torch.set_num_threads attempted (2)
NOTE: torch 2.12.0+cu126 failed to load c10.dll (WinError 1114); all numerics use NumPy float64. QR reverse-mode VJP replaces torch autograd; it was checked against finite differences.

========== PART 1: correctness vs brute force ==========

--- C1 Cartesian mean ---
  C1 seed=101 N=16 K=2 d=4 chi=2 q=1 m=1 n_tuples=256 contract=9.340568580034e-02 brute=9.340568580034e-02 abs=0.000000e+00 rel=0.000000e+00
  C1 seed=102 N=12 K=3 d=4 chi=2 q=2 m=2 n_tuples=1728 contract=2.538714732765e-01 brute=2.538714732765e-01 abs=0.000000e+00 rel=0.000000e+00
  C1 seed=103 N=8 K=4 d=8 chi=4 q=1 m=1 n_tuples=4096 contract=2.883856472037e-04 brute=2.883856472037e-04 abs=5.421011e-20 rel=1.879778e-16
  C1 seed=104 N=6 K=5 d=8 chi=4 q=2 m=4 n_tuples=7776 contract=4.811890112497e-03 brute=4.811890112497e-03 abs=8.673617e-19 rel=1.802539e-16
  C1 seed=105 N=20 K=3 d=8 chi=2 q=1 m=2 n_tuples=8000 contract=3.109525428672e-03 brute=3.109525428672e-03 abs=4.336809e-19 rel=1.394685e-16
  C1 seed=106 N=10 K=4 d=4 chi=4 q=2 m=1 n_tuples=10000 contract=3.731764774238e-02 brute=3.731764774238e-02 abs=6.938894e-18 rel=1.859414e-16
  C1 seed=107 N=7 K=5 d=4 chi=2 q=2 m=1 n_tuples=16807 contract=2.581101512353e-02 brute=2.581101512353e-02 abs=0.000000e+00 rel=0.000000e+00
  C1 seed=108 N=32 K=2 d=8 chi=4 q=1 m=4 n_tuples=1024 contract=5.822400967996e-02 brute=5.822400967996e-02 abs=6.938894e-18 rel=1.191758e-16
C1 SUMMARY  n_instances=8  max_abs=6.938894e-18  max_rel=1.879778e-16

--- C2 walks on a graph ---
  C2 seed=201 N=20 K=2 d=4 chi=2 q=1 m=1 n_walks=60 count_dp=60.0 S_contract=2.604537401120e+00 S_brute=2.604537401120e+00 mean_c=4.340895668534e-02 mean_b=4.340895668534e-02 abs=4.440892e-16 rel=1.705060e-16
  C2 seed=202 N=20 K=3 d=4 chi=2 q=2 m=2 n_walks=180 count_dp=180.0 S_contract=4.902372983542e+01 S_brute=4.902372983542e+01 mean_c=2.723540546412e-01 mean_b=2.723540546412e-01 abs=1.421085e-14 rel=2.898771e-16
  C2 seed=203 N=20 K=4 d=8 chi=4 q=1 m=1 n_walks=540 count_dp=540.0 S_contract=2.412874037169e-01 S_brute=2.412874037169e-01 mean_c=4.468285254016e-04 mean_b=4.468285254016e-04 abs=8.326673e-17 rel=3.450936e-16
  C2 seed=204 N=20 K=5 d=8 chi=4 q=2 m=4 n_walks=1620 count_dp=1620.0 S_contract=6.541922134233e+00 S_brute=6.541922134233e+00 mean_c=4.038223539650e-03 mean_b=4.038223539650e-03 abs=0.000000e+00 rel=0.000000e+00
  C2 seed=205 N=50 K=2 d=4 chi=4 q=2 m=1 n_walks=150 count_dp=150.0 S_contract=1.596950330512e+01 S_brute=1.596950330512e+01 mean_c=1.064633553675e-01 mean_b=1.064633553675e-01 abs=1.776357e-15 rel=1.112343e-16
  C2 seed=206 N=50 K=3 d=8 chi=2 q=1 m=2 n_walks=450 count_dp=450.0 S_contract=1.772489706521e+00 S_brute=1.772489706521e+00 mean_c=3.938866014490e-03 mean_b=3.938866014490e-03 abs=2.220446e-16 rel=1.252727e-16
  C2 seed=207 N=50 K=4 d=4 chi=2 q=2 m=2 n_walks=1350 count_dp=1350.0 S_contract=1.485723584636e+02 S_brute=1.485723584636e+02 mean_c=1.100535988619e-01 mean_b=1.100535988619e-01 abs=0.000000e+00 rel=0.000000e+00
  C2 seed=208 N=50 K=5 d=8 chi=4 q=1 m=1 n_walks=4050 count_dp=4050.0 S_contract=1.380586549316e-01 S_brute=1.380586549316e-01 mean_c=3.408855677324e-05 mean_b=3.408855677324e-05 abs=0.000000e+00 rel=0.000000e+00
C2 SUMMARY  n_instances=8  max_abs=1.421085e-14  max_rel=3.450936e-16

--- C2b closed walks ---
  C2b seed=301 N=8 K=2 d=4 chi=2 q=1 m=1 n_walks=12 count_dp=12.0 S_contract=6.404479652941e-01 S_brute=6.404479652941e-01 mean_c=5.337066377451e-02 mean_b=5.337066377451e-02 abs=0.000000e+00 rel=0.000000e+00
  C2b seed=302 N=8 K=3 d=4 chi=2 q=2 m=2 n_walks=18 count_dp=18.0 S_contract=5.643826523898e+00 S_brute=5.643826523898e+00 mean_c=3.135459179943e-01 mean_b=3.135459179943e-01 abs=0.000000e+00 rel=0.000000e+00
  C2b seed=303 N=8 K=4 d=8 chi=4 q=1 m=1 n_walks=76 count_dp=76.0 S_contract=1.034921088915e-02 S_brute=1.034921088915e-02 mean_c=1.361738274888e-04 mean_b=1.361738274888e-04 abs=0.000000e+00 rel=0.000000e+00
  C2b seed=304 N=10 K=3 d=8 chi=4 q=2 m=4 n_walks=24 count_dp=24.0 S_contract=1.597997131706e+00 S_brute=1.597997131706e+00 mean_c=6.658321382108e-02 mean_b=6.658321382108e-02 abs=2.220446e-16 rel=1.389518e-16
  C2b seed=305 N=10 K=4 d=4 chi=2 q=1 m=2 n_walks=112 count_dp=112.0 S_contract=8.936803171208e-01 S_brute=8.936803171208e-01 mean_c=7.979288545721e-03 mean_b=7.979288545721e-03 abs=1.110223e-16 rel=1.242304e-16
  C2b seed=306 N=6 K=5 d=8 chi=4 q=2 m=1 n_walks=240 count_dp=240.0 S_contract=2.466388431160e-01 S_brute=2.466388431160e-01 mean_c=1.027661846317e-03 mean_b=1.027661846317e-03 abs=2.775558e-17 rel=1.125353e-16
C2b SUMMARY  n_instances=6  max_abs=2.220446e-16  max_rel=1.389518e-16

--- C4a unary factor ---
  C4a seed=401 N=16 K=2 d=4 chi=2 q=1 m=1 contract=2.042386770241e-02 brute=2.042386770241e-02 abs=3.469447e-18 rel=1.698722e-16
  C4a seed=402 N=10 K=3 d=4 chi=2 q=2 m=2 contract=1.467461618695e-01 brute=1.467461618695e-01 abs=0.000000e+00 rel=0.000000e+00
  C4a seed=403 N=8 K=4 d=8 chi=4 q=1 m=1 contract=5.710552339061e-05 brute=5.710552339061e-05 abs=2.710505e-20 rel=4.746486e-16
  C4a seed=404 N=6 K=5 d=8 chi=4 q=2 m=4 contract=1.526646600950e-03 brute=1.526646600950e-03 abs=0.000000e+00 rel=0.000000e+00
  C4a seed=405 N=12 K=3 d=8 chi=4 q=2 m=1 contract=7.554483400504e-03 brute=7.554483400504e-03 abs=1.734723e-18 rel=2.296283e-16
  C4a seed=406 N=7 K=4 d=4 chi=2 q=1 m=2 contract=2.769301318185e-03 brute=2.769301318185e-03 abs=4.336809e-19 rel=1.566030e-16
C4a SUMMARY  n_instances=6  max_abs=3.469447e-18  max_rel=4.746486e-16

--- C4b product of two predicates ---
  C4b seed=501 same=False N=8 K=2 d=4 chi=2 q=1 m=1 contract=1.017297975265e-02 brute=1.017297975265e-02 abs=1.734723e-18 rel=1.705227e-16
  C4b seed=502 same=False N=6 K=3 d=4 chi=2 q=2 m=2 contract=5.551843278408e-02 brute=5.551843278408e-02 abs=1.387779e-17 rel=2.499672e-16
  C4b seed=503 same=False N=5 K=4 d=8 chi=4 q=1 m=1 contract=5.746533544157e-08 brute=5.746533544157e-08 abs=0.000000e+00 rel=0.000000e+00
  C4b seed=504 same=False N=4 K=5 d=8 chi=4 q=2 m=4 contract=1.027882439791e-05 brute=1.027882439791e-05 abs=0.000000e+00 rel=0.000000e+00
  C4b seed=505 same=True N=8 K=3 d=4 chi=2 q=2 m=1 contract=8.217709533885e-02 brute=8.217709533885e-02 abs=2.775558e-17 rel=3.377532e-16
    agg p=2 contract=2.258440583907e-01 brute=2.258440583907e-01 abs=0.000000e+00 rel=0.000000e+00
  C4b seed=506 same=True N=6 K=4 d=8 chi=4 q=2 m=2 contract=6.343040304510e-05 brute=6.343040304510e-05 abs=4.065758e-20 rel=6.409794e-16
    agg p=2 contract=6.839289218763e-03 brute=6.839289218763e-03 abs=0.000000e+00 rel=0.000000e+00
  C4b seed=507 same=True N=10 K=2 d=8 chi=4 q=1 m=4 contract=5.233819828240e-03 brute=5.233819828240e-03 abs=8.673617e-19 rel=1.657225e-16
    agg p=2 contract=5.523147135482e-02 brute=5.523147135482e-02 abs=1.110223e-16 rel=2.010128e-15
  C4b seed=508 same=False N=5 K=3 d=4 chi=2 q=1 m=2 contract=5.592989711004e-04 brute=5.592989711004e-04 abs=1.084202e-19 rel=1.938502e-16
  C4b seed=509 same=True N=7 K=3 d=8 chi=4 q=2 m=2 contract=1.056040265507e-03 brute=1.056040265507e-03 abs=4.336809e-19 rel=4.106670e-16
    agg p=2 contract=2.731267532429e-02 brute=2.731267532429e-02 abs=1.110223e-16 rel=4.064864e-15
  C4b seed=510 same=True N=5 K=4 d=4 chi=2 q=1 m=1 contract=1.114674411712e-05 brute=1.114674411712e-05 abs=6.776264e-21 rel=6.079142e-16
    agg p=2 contract=1.593739114811e-03 brute=1.593739114811e-03 abs=1.110223e-16 rel=6.966153e-14
C4b SUMMARY  n_instances=10  max_abs=2.775558e-17  max_rel=6.409794e-16

--- p=2 aggregator 1 - sqrt(mean((1-G)^2)) ---
  agg seed=505 contract=2.258440583907e-01 brute=2.258440583907e-01 abs=0.000000e+00 rel=0.000000e+00
  agg seed=506 contract=6.839289218763e-03 brute=6.839289218763e-03 abs=0.000000e+00 rel=0.000000e+00
  agg seed=507 contract=5.523147135482e-02 brute=5.523147135482e-02 abs=1.110223e-16 rel=2.010128e-15
  agg seed=509 contract=2.731267532429e-02 brute=2.731267532429e-02 abs=1.110223e-16 rel=4.064864e-15
  agg seed=510 contract=1.593739114811e-03 brute=1.593739114811e-03 abs=1.110223e-16 rel=6.966153e-14
aggregator_p2 SUMMARY  n_instances=5  max_abs=1.110223e-16  max_rel=6.966153e-14

========== PART 2: scaling (wall-clock seconds) ==========

--- C1 scaling  d=8 chi=4 q=2 m=2 ---
     N    K       n_tuples   t_contract_s      t_brute_s
     8    2             64   5.410000e-05   1.166000e-04
     8    3            512   5.860000e-05   9.805000e-04
     8    4           4096   7.670000e-05   1.416330e-02
     8    5          32768   1.082000e-04   1.411666e-01
     8    6         262144   1.122000e-04   1.272584e+00
    16    2            256   6.400000e-05   4.571000e-04
    16    3           4096   5.880000e-05   1.008100e-02
    16    4          65536   8.230000e-05   1.914504e-01
    16    5        1048576   9.680000e-05   4.171600e+00
    16    6       16777216   1.150000e-04            n/a
    32    2           1024   4.100000e-05   1.181700e-03
    32    3          32768   5.990000e-05   7.203560e-02
    32    4        1048576   8.370000e-05   3.169482e+00
    32    5       33554432   1.169000e-04            n/a
    32    6     1073741824   1.275000e-04            n/a
    64    2           4096   3.830000e-05   5.112400e-03
    64    3         262144   6.050000e-05   5.584829e-01
    64    4       16777216   9.470000e-05            n/a
    64    5     1073741824   9.290000e-05            n/a
    64    6    68719476736   1.094000e-04            n/a
   256    2          65536   4.100000e-05   8.552430e-02
   256    3       16777216   6.910000e-05            n/a
   256    4     4294967296   8.450000e-05            n/a
   256    5  1099511627776   9.780000e-05            n/a
   256    6 281474976710656   1.151000e-04            n/a

--- C2 scaling  avg_out=3 d=8 chi=4 q=2 m=2 ---
     N    K        n_walks   t_contract_s      t_brute_s
    50    3            450   1.426000e-04   8.398000e-04
    50    4           1350   1.948000e-04   3.362000e-03
    50    5           4050   2.528000e-04   1.832740e-02
    50    6          12150   3.146000e-04   6.721000e-02
   200    3           1800   4.401000e-04   3.327800e-03
   200    4           5400   6.144000e-04   1.852470e-02
   200    5          16200   8.207000e-04   6.786300e-02
   200    6          48600   1.011400e-03   2.328140e-01
  1000    3           9000   2.038100e-03   2.104780e-02
  1000    4          27000   3.500600e-03   9.062550e-02
  1000    5          81000   4.030200e-03   3.224391e-01
  1000    6         243000   5.266000e-03   1.184188e+00
  5000    3          45000   1.756440e-02   1.001595e-01
  5000    4         135000   2.329480e-02   4.128279e-01
  5000    5         405000   2.882090e-02   1.549199e+00
  5000    6        1215000   3.477730e-02   5.727244e+00

--- C4b scaling  K=4 N=32 q=2 m=2 ---
   chi    d       n_tuples   t_contract_s      t_brute_s
     2    4        1048576   3.650000e-04   1.652749e+00
     2    8        1048576   3.723000e-04   1.906738e+00
     4    4        1048576   4.059200e-03   5.015741e+00
     4    8        1048576   4.645500e-03   5.987737e+00
     8    4        1048576   8.581730e-02   1.720054e+01
     8    8        1048576   8.548920e-02   1.917839e+01

========== PART 3: exact vs sampled quantifier ==========
K=4 d=8 N=64 per position (N^K = 16777216 tuples)

pred          B       exact_mean         mean_est     rel_bias           cv  frac_no_G>0.5

[rare] exact mean (contraction) = 5.184411469734e-06
rare         64   5.18441147e-06   3.04415003e-07 -9.412826e-01 8.969252e+00       1.000000
rare        256   5.18441147e-06   8.08043407e-06 5.586020e-01 2.029959e+01       0.998000
rare       1024   5.18441147e-06   1.61207574e-06 -6.890533e-01 1.799092e+01       0.999000
rare       4096   5.18441147e-06   5.23330856e-06 9.431561e-03 6.080886e+00       0.980000
  [rare] exact grad wall time (one call) = 4.721000e-04 s
       B     mean_cos      min_cos    t_sampled_s
      64     0.117954    -0.351718   2.864000e-04
     256     0.102438    -0.362164   3.064000e-04
    1024     0.117533    -0.367009   4.399000e-04
    4096     0.117405    -0.250694   1.030600e-03
  [rare] exact vs sampled: t_exact=4.721000e-04 s; sampled per B in table above

[dense] exact mean (contraction) = 7.728729400956e-03
dense        64   7.72872940e-03   7.71768469e-03 -1.429046e-03 8.537932e-02       1.000000
dense       256   7.72872940e-03   7.72498223e-03 -4.848367e-04 4.346488e-02       1.000000
dense      1024   7.72872940e-03   7.73170471e-03 3.849679e-04 2.136554e-02       1.000000
dense      4096   7.72872940e-03   7.72517333e-03 -4.601113e-04 1.106088e-02       1.000000
  [dense] exact grad wall time (one call) = 4.423000e-04 s
       B     mean_cos      min_cos    t_sampled_s
      64     0.362448     0.143436   6.260000e-04
     256     0.607094     0.431135   1.684400e-03
    1024     0.839452     0.746597   6.955800e-03
    4096     0.949848     0.899717   2.884540e-02
  [dense] exact vs sampled: t_exact=4.423000e-04 s; sampled per B in table above

Wrote results.json  total_wall_s=96.410
done
```

## 3. Claim verdicts

Every identity was compared to brute-force enumeration. Relative difference is `|contract − brute| / max(|contract|, |brute|, 1e-30)`.

| Claim | Verdict | n | max abs | max rel |
|---|---|---|---|---|
| C1 Cartesian mean | verified | 8 | 6.938894e-18 | 1.879778e-16 |
| C2 walks | verified | 8 | 1.421085e-14 | 3.450936e-16 |
| C2b closed walks | verified | 6 | 2.220446e-16 | 1.389518e-16 |
| C4a unary factor | verified | 6 | 3.469447e-18 | 4.746486e-16 |
| C4b product `E[G_A G_B]` | verified | 10 | 2.775558e-17 | 6.409794e-16 |
| p=2 aggregator `1 − sqrt(mean((1−G)^2))` | verified | 5 | 1.110223e-16 | 6.966153e-14 |

All six statements in the brief are correct as written. C1 holds by multilinearity of `G` in the per-site `R_k`. C2/C2b hold by pushing the same linear channel through an adjacency scatter. C4a holds because `G` is linear in `R_1`, so the factor `b(x_1)` moves into `rho_1`. C4b holds with the joint 4-tensor above; `A = B` gives `E[G^2]`, and the aggregator is then `1 − sqrt(1 − 2 E[G] + E[G^2])`.

Part 1 covered `d ∈ {4, 8}`, `K ∈ {2, 3, 4, 5}`, `chi ∈ {2, 4}`, `q ∈ {1, 2}`, `m ∈ {1, chi}`, and graphs with `N ∈ {20, 50}` (C2) plus smaller graphs for C2b.

## 4. Part 2 and Part 3 tables

### Part 2, C1 (`d=8`, `chi=4`, `q=2`, `m=2`)

Contraction is O(K (chi d)^3) and stays near 0.1 ms. Brute force is `n/a` when `N^K > 2e6`.

| N | K | n_tuples | t_contract (s) | t_brute (s) |
|---|---|---|---|---|
| 8 | 2 | 64 | 5.410000e-05 | 1.166000e-04 |
| 8 | 3 | 512 | 5.860000e-05 | 9.805000e-04 |
| 8 | 4 | 4096 | 7.670000e-05 | 1.416330e-02 |
| 8 | 5 | 32768 | 1.082000e-04 | 1.411666e-01 |
| 8 | 6 | 262144 | 1.122000e-04 | 1.272584e+00 |
| 16 | 2 | 256 | 6.400000e-05 | 4.571000e-04 |
| 16 | 3 | 4096 | 5.880000e-05 | 1.008100e-02 |
| 16 | 4 | 65536 | 8.230000e-05 | 1.914504e-01 |
| 16 | 5 | 1048576 | 9.680000e-05 | 4.171600e+00 |
| 16 | 6 | 16777216 | 1.150000e-04 | n/a |
| 32 | 2 | 1024 | 4.100000e-05 | 1.181700e-03 |
| 32 | 3 | 32768 | 5.990000e-05 | 7.203560e-02 |
| 32 | 4 | 1048576 | 8.370000e-05 | 3.169482e+00 |
| 32 | 5 | 33554432 | 1.169000e-04 | n/a |
| 32 | 6 | 1073741824 | 1.275000e-04 | n/a |
| 64 | 2 | 4096 | 3.830000e-05 | 5.112400e-03 |
| 64 | 3 | 262144 | 6.050000e-05 | 5.584829e-01 |
| 64 | 4 | 16777216 | 9.470000e-05 | n/a |
| 64 | 5 | 1073741824 | 9.290000e-05 | n/a |
| 64 | 6 | 68719476736 | 1.094000e-04 | n/a |
| 256 | 2 | 65536 | 4.100000e-05 | 8.552430e-02 |
| 256 | 3 | 16777216 | 6.910000e-05 | n/a |
| 256 | 4 | 4294967296 | 8.450000e-05 | n/a |
| 256 | 5 | 1099511627776 | 9.780000e-05 | n/a |
| 256 | 6 | 281474976710656 | 1.151000e-04 | n/a |

### Part 2, C2 (average out-degree 3, `d=8`, `chi=4`, `q=2`, `m=2`)

Walk count is exactly `N * 3^{K-1}`. Every listed size is under the 2e6 walk cap, so brute force ran for all 16 cells.

| N | K | n_walks | t_contract (s) | t_brute (s) |
|---|---|---|---|---|
| 50 | 3 | 450 | 1.426000e-04 | 8.398000e-04 |
| 50 | 4 | 1350 | 1.948000e-04 | 3.362000e-03 |
| 50 | 5 | 4050 | 2.528000e-04 | 1.832740e-02 |
| 50 | 6 | 12150 | 3.146000e-04 | 6.721000e-02 |
| 200 | 3 | 1800 | 4.401000e-04 | 3.327800e-03 |
| 200 | 4 | 5400 | 6.144000e-04 | 1.852470e-02 |
| 200 | 5 | 16200 | 8.207000e-04 | 6.786300e-02 |
| 200 | 6 | 48600 | 1.011400e-03 | 2.328140e-01 |
| 1000 | 3 | 9000 | 2.038100e-03 | 2.104780e-02 |
| 1000 | 4 | 27000 | 3.500600e-03 | 9.062550e-02 |
| 1000 | 5 | 81000 | 4.030200e-03 | 3.224391e-01 |
| 1000 | 6 | 243000 | 5.266000e-03 | 1.184188e+00 |
| 5000 | 3 | 45000 | 1.756440e-02 | 1.001595e-01 |
| 5000 | 4 | 135000 | 2.329480e-02 | 4.128279e-01 |
| 5000 | 5 | 405000 | 2.882090e-02 | 1.549199e+00 |
| 5000 | 6 | 1215000 | 3.477730e-02 | 5.727244e+00 |

### Part 2, C4b (`K=4`, `N=32`, `q=2`, `m=2`; 1 048 576 tuples)

| chi | d | t_contract (s) | t_brute (s) |
|---|---|---|---|
| 2 | 4 | 3.650000e-04 | 1.652749e+00 |
| 2 | 8 | 3.723000e-04 | 1.906738e+00 |
| 4 | 4 | 4.059200e-03 | 5.015741e+00 |
| 4 | 8 | 4.645500e-03 | 5.987737e+00 |
| 8 | 4 | 8.581730e-02 | 1.720054e+01 |
| 8 | 8 | 8.548920e-02 | 1.917839e+01 |

### Part 3, estimates (1000 batches)

`K=4`, `d=8`, `N=64` per position (`N^K = 16 777 216`). CV is `std(estimates) / |mean(estimates)|`. Relative bias is `(mean_est − exact) / |exact|`.

**rare** (`chi=1`, `q=1`, `m=1`, `G = prod_k (a_k · u_k)^2`). Exact mean `5.184411469734e-06`.

| B | mean_est | rel_bias | cv | frac no G>0.5 |
|---|---|---|---|---|
| 64 | 3.04415003e-07 | -9.412826e-01 | 8.969252e+00 | 1.000000 |
| 256 | 8.08043407e-06 | 5.586020e-01 | 2.029959e+01 | 0.998000 |
| 1024 | 1.61207574e-06 | -6.890533e-01 | 1.799092e+01 | 0.999000 |
| 4096 | 5.23330856e-06 | 9.431561e-03 | 6.080886e+00 | 0.980000 |

**dense** (random form-S, `chi=4`, `q=2`, `m=2`). Exact mean `7.728729400956e-03`.

| B | mean_est | rel_bias | cv | frac no G>0.5 |
|---|---|---|---|---|
| 64 | 7.71768469e-03 | -1.429046e-03 | 8.537932e-02 | 1.000000 |
| 256 | 7.72498223e-03 | -4.848367e-04 | 4.346488e-02 | 1.000000 |
| 1024 | 7.73170471e-03 | 3.849679e-04 | 2.136554e-02 | 1.000000 |
| 4096 | 7.72517333e-03 | -4.601113e-04 | 1.106088e-02 | 1.000000 |

### Part 3, gradients (200 batches; cosine vs exact contraction gradient)

| predicate | B | mean cos | min cos | t_sampled (s) | t_exact (s) |
|---|---|---|---|---|---|
| rare | 64 | 0.117954 | -0.351718 | 2.864000e-04 | 4.721000e-04 |
| rare | 256 | 0.102438 | -0.362164 | 3.064000e-04 | 4.721000e-04 |
| rare | 1024 | 0.117533 | -0.367009 | 4.399000e-04 | 4.721000e-04 |
| rare | 4096 | 0.117405 | -0.250694 | 1.030600e-03 | 4.721000e-04 |
| dense | 64 | 0.362448 | 0.143436 | 6.260000e-04 | 4.423000e-04 |
| dense | 256 | 0.607094 | 0.431135 | 1.684400e-03 | 4.423000e-04 |
| dense | 1024 | 0.839452 | 0.746597 | 6.955800e-03 | 4.423000e-04 |
| dense | 4096 | 0.949848 | 0.899717 | 2.884540e-02 | 4.423000e-04 |

On the rare predicate, uniform tuple sampling almost never hits `G > 0.5` (3 special entities per site, four sites). The Monte Carlo mean is heavy-tailed and the sampled gradient stays weakly aligned with the exact gradient even at `B = 4096`. On the dense predicate, `G` concentrates well below 0.5, so every batch has no tuple with `G > 0.5`, while the mean and gradient estimates improve with `B` (CV ~ `B^{-1/2}`, mean cosine 0.36 → 0.95). Exact contraction of the mean (and its gradient) is cheaper than one sampled batch of 4096 on the dense model.

## 5. Unfinished or uncertain

- Torch autograd was not used. The QR-and-channel reverse mode was checked against finite differences on small instances; it was not compared to a live `torch.autograd` tape on this machine.
- Single-call gradient timings are a few hundred microseconds and move with OS noise. Relative ordering (exact contraction vs a large sampled batch) is stable.
- Cosine similarity is defined as 0 when either flattened gradient has norm below `1e-30`.
- The dense random form-S used here has mean `G ≈ 7.7e-3` and never produced `G > 0.5` in the 1000 × {64, 256, 1024, 4096} sampled tuples. That is a property of this draw, not of form-S in general.
- Part 2 wall times include one warmup call for contraction and none for brute force (brute already dominates).
- Extra diagnostic files from the torch DLL investigation remain in the directory.

The final run wrote `results.json` and finished in 96.4 seconds, under the 15-minute / 2 GB budget.
