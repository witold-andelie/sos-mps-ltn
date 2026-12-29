# G3 report: operator Schmidt spectrum vs planted rule structure

## (1) Files and deviations

Files written in this directory:

- `g3_common.py`: Form-S dense operator E, unfold/fold, spectra, Gram spectra, data, training
- `g3_check.py` / `g3_check.log` / `g3_check_results.json`
- `g3_structure.py` / `g3_structure.log` / `g3_structure_results.json` / `ckpts/`
- `g3_split.py` / `g3_split.log` / `g3_split_results.json`
- `g3_efficient.py` / `g3_efficient.log` / `g3_efficient_results.json`
- `g3_bench.py` / `g3_bench.log` (step-time probe used while developing)
- `results.json`, `REPORT.md`
- read-only inputs: `ref_g1_models.py`, `ref_form_s.py`, `BRIEF.md`

Deviations from the letter of the brief:

- Bond list is `chi_list = [1, 4, 4, 4, 4]`. The last T is truncated to `m*q` rows, matching `FormS.forward`.
- Data covariance `rho_k` is the second moment of the 30 shared entity embeddings and is the same at every site.
- The training regularizer is the sum of Renyi-2 entropies of the unweighted operator Schmidt spectra, computed from the Gram matrices of the left and right operator blocks (cost polynomial in `chi,d,q`). This equals the dense-unfolding Renyi-2: fused Gram vs dense differed by `8.882e-16` on a trained model in `g3_bench.py`; dense vs Gram `p_j` differed by at most `8.882e-16` in `g3_efficient.py`.
- Bound violation uses `max|G'-G| > ||E||_F * sqrt(1-p_1) + 1e-10`.
- Test accuracy is `(G >= 0.5)` against `(target >= 0.5)`.
- No other hyperparameters were changed: K=4, d=4, chi=4, q=2, m=2, 4000+4000 train, 4000+4000 test, Adam lr=0.03, 2000 full-batch steps, 2 data seeds x 2 model seeds, beta in {0, 0.03}.

Dense E vs `FormS.forward` max abs difference (full check, B=32): 1.1102230246251565e-16 (threshold 1e-10).

## (2) Verbatim stdout of the final full runs

### g3_check.log

```
g3_check.py  quick=False
=== 1. Dense E vs FormS.forward ===
K=4 d=4 chi=4 q=2 m=2 B=32
max_abs(FormS.forward - wTEw) = 1.1102230246251565e-16
max_abs(FormS.forward - forward_literal) = 2.7755575615628914e-17
E shape=(256, 256)  E_fro=3.038942197822e+00  E_sym=0.0000000000000000e+00
G_model[:5]=[0.009298618174237007, 0.048622478543969824, 0.0490047236271768, 0.05382552857012205, 0.09711732073500287]
G_E[:5]=[0.009298618174237007, 0.048622478543969824, 0.04900472362717681, 0.053825528570122044, 0.09711732073500287]
PASS=True  (need max abs < 1e-10)
=== unfold/fold identity ===
cut 1: unfold+fold max_abs=0.0000000000000000e+00  M.shape=(16, 4096)
cut 2: unfold+fold max_abs=0.0000000000000000e+00  M.shape=(256, 256)
cut 3: unfold+fold max_abs=0.0000000000000000e+00  M.shape=(4096, 16)
=== 2. Product operator E = E_A x E_B ===
entropy S_2 = 3.8314914552647983e-28
leading p_1 = 1.0000000000000000e+00
purity_svd=1.0000000000000000e+00  purity_nosvd=1.0000000000000000e+00
max_abs(wTEw - G_A*G_B) = 6.9388939039072284e-17
G_prod[:5]=[0.0361285552998263, 0.0362203446358608, 0.07097715594458032, 0.04524634321447952, 0.0920633317774081]
G_E[:5]=[0.03612855529982628, 0.036220344635860796, 0.07097715594458034, 0.045246343214479505, 0.09206333177740805]
PASS_entropy=True  PASS_G=True
=== 3. Purity without SVD + autograd vs finite differences ===
K=2 d=2 chi=2 q=2 m=1 cut=1
purity_nosvd = 7.7061116127295748e-01
purity_svd    = 7.7061116127295737e-01
max_abs(purity_nosvd - purity_svd) = 1.1102230246251565e-16
autograd grad shape=(4, 2)  grad_fro=9.487715722771e-01
finite-diff eps=1e-07  n_checked=8
fd     = [-0.3195436215630565, 0.018483252151035856, 0.40362460096421415, -0.3887124533363817, 0.2375050184300065, 0.19973889209268236, 0.6216369818901057, 0.031156915936136897]
autograd=[-0.3195436211370323, 0.018483253441485843, 0.4036246005303591, -0.38871245206079635, 0.23750502122580003, 0.19973889272662887, 0.6216369821450993, 0.03115691589342049]
max_abs(fd-auto)=2.7957935411215828e-09
median_rel=1.3710088298459440e-09  max_rel=6.9817253252366479e-08
cosine(fd, auto) = 9.9999999999999989e-01
PASS_purity=True  PASS_grad=True
wrote g3_check_results.json
ALL_CHECKS_PASS=True
```

### g3_structure.log

```
g3_structure.py Part A
quick=False
K=4 d=4 chi=4 q=2 m=2 steps=2000 lr=0.03 n_pos=4000 n_test=4000
rules=['R1', 'R2', 'R3', 'R4', 'R4p', 'L0.25', 'L0.5', 'L0.75']
betas=[0.0, 0.03] data_seeds=[0, 1] model_seeds=[0, 1]

[1/64] train rule=R1 beta=0 data_seed=0 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.622544  train_acc=0.5000  Gmean=0.0624
    step  500/2000  loss=0.111083  train_acc=1.0000  Gmean=0.4218
    step 1000/2000  loss=0.109283  train_acc=1.0000  Gmean=0.4237
    step 1500/2000  loss=0.108907  train_acc=1.0000  Gmean=0.4241
    step 2000/2000  loss=0.108955  train_acc=1.0000  Gmean=0.4241
R1     beta=0  dseed=0  mseed=0  acc=1.0000  Gpos=0.8248  Gneg=0.0236
    cut 1:  S=1.133260  p1=0.562106  S_w=1.100082  p1_w=0.358896
    cut 2:  S=0.450038  p1=0.882066  S_w=0.009127  p1_w=0.998971
    cut 3:  S=1.059171  p1=0.470009  S_w=1.096793  p1_w=0.353846
    E_agree=7.772e-16  train_s=18.61  froE=4.5863
    saved ckpts\R1_b0_d0_m0.pt

[2/64] train rule=R1 beta=0 data_seed=0 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.636684  train_acc=0.5000  Gmean=0.0509
    step  500/2000  loss=0.110796  train_acc=1.0000  Gmean=0.4225
    step 1000/2000  loss=0.109262  train_acc=1.0000  Gmean=0.4248
    step 1500/2000  loss=0.109077  train_acc=1.0000  Gmean=0.4250
    step 2000/2000  loss=0.108971  train_acc=1.0000  Gmean=0.4251
R1     beta=0  dseed=0  mseed=1  acc=1.0000  Gpos=0.8249  Gneg=0.0238
    cut 1:  S=1.204973  p1=0.551471  S_w=1.100267  p1_w=0.359142
    cut 2:  S=0.495652  p1=0.875874  S_w=0.007318  p1_w=0.999203
    cut 3:  S=1.123649  p1=0.464656  S_w=1.097272  p1_w=0.355097
    E_agree=5.551e-16  train_s=17.92  froE=4.4822
    saved ckpts\R1_b0_d0_m1.pt

[3/64] train rule=R1 beta=0 data_seed=1 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.642937  train_acc=0.5000  Gmean=0.0502
    step  500/2000  loss=0.226900  train_acc=0.9711  Gmean=0.3673
    step 1000/2000  loss=0.103521  train_acc=1.0000  Gmean=0.4356
    step 1500/2000  loss=0.103940  train_acc=1.0000  Gmean=0.4356
    step 2000/2000  loss=0.103002  train_acc=1.0000  Gmean=0.4351
R1     beta=0  dseed=1  mseed=0  acc=1.0000  Gpos=0.8440  Gneg=0.0285
    cut 1:  S=0.913239  p1=0.657862  S_w=1.077328  p1_w=0.418091
    cut 2:  S=0.002178  p1=0.999804  S_w=0.000644  p1_w=0.999944
    cut 3:  S=1.043300  p1=0.499812  S_w=1.085382  p1_w=0.398377
    E_agree=1.110e-15  train_s=17.89  froE=4.8649
    saved ckpts\R1_b0_d1_m0.pt

[4/64] train rule=R1 beta=0 data_seed=1 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.596217  train_acc=0.5000  Gmean=0.0583
    step  500/2000  loss=0.104669  train_acc=1.0000  Gmean=0.4276
    step 1000/2000  loss=0.101253  train_acc=1.0000  Gmean=0.4309
    step 1500/2000  loss=0.101234  train_acc=1.0000  Gmean=0.4309
    step 2000/2000  loss=0.101223  train_acc=1.0000  Gmean=0.4309
R1     beta=0  dseed=1  mseed=1  acc=1.0000  Gpos=0.8416  Gneg=0.0223
    cut 1:  S=0.874582  p1=0.665794  S_w=1.084931  p1_w=0.399601
    cut 2:  S=0.002746  p1=0.999737  S_w=0.000686  p1_w=0.999940
    cut 3:  S=1.044362  p1=0.499724  S_w=1.085309  p1_w=0.398645
    E_agree=8.882e-16  train_s=17.84  froE=4.8955
    saved ckpts\R1_b0_d1_m1.pt

[5/64] train rule=R1 beta=0.03 data_seed=0 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.648731  train_acc=0.5000  Gmean=0.0602
    step  500/2000  loss=0.161071  train_acc=1.0000  Gmean=0.4229
    step 1000/2000  loss=0.160971  train_acc=1.0000  Gmean=0.4229
    step 1500/2000  loss=0.160845  train_acc=1.0000  Gmean=0.4230
    step 2000/2000  loss=0.160790  train_acc=1.0000  Gmean=0.4230
R1     beta=0.03  dseed=0  mseed=0  acc=1.0000  Gpos=0.8224  Gneg=0.0231
    cut 1:  S=0.869028  p1=0.666516  S_w=1.096822  p1_w=0.356573
    cut 2:  S=0.001706  p1=0.999837  S_w=0.001606  p1_w=0.999844
    cut 3:  S=1.039949  p1=0.500013  S_w=1.096519  p1_w=0.355154
    E_agree=7.772e-16  train_s=25.85  froE=4.8980
    saved ckpts\R1_b0.03_d0_m0.pt

[6/64] train rule=R1 beta=0.03 data_seed=0 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.637595  train_acc=0.5000  Gmean=0.0579
    step  500/2000  loss=0.168236  train_acc=1.0000  Gmean=0.4205
    step 1000/2000  loss=0.168150  train_acc=1.0000  Gmean=0.4208
    step 1500/2000  loss=0.163782  train_acc=1.0000  Gmean=0.4230
    step 2000/2000  loss=0.160637  train_acc=1.0000  Gmean=0.4227
R1     beta=0.03  dseed=0  mseed=1  acc=1.0000  Gpos=0.8221  Gneg=0.0235
    cut 1:  S=0.869605  p1=0.666539  S_w=1.096383  p1_w=0.360138
    cut 2:  S=0.002246  p1=0.999782  S_w=0.000680  p1_w=0.999943
    cut 3:  S=1.039954  p1=0.499990  S_w=1.096732  p1_w=0.353611
    E_agree=6.661e-16  train_s=25.73  froE=4.8983
    saved ckpts\R1_b0.03_d0_m1.pt

[7/64] train rule=R1 beta=0.03 data_seed=1 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.672636  train_acc=0.5000  Gmean=0.0621
    step  500/2000  loss=0.158854  train_acc=1.0000  Gmean=0.4258
    step 1000/2000  loss=0.151474  train_acc=1.0000  Gmean=0.4311
    step 1500/2000  loss=0.151456  train_acc=1.0000  Gmean=0.4311
    step 2000/2000  loss=0.151470  train_acc=1.0000  Gmean=0.4311
R1     beta=0.03  dseed=1  mseed=0  acc=1.0000  Gpos=0.8417  Gneg=0.0225
    cut 1:  S=0.868459  p1=0.666799  S_w=1.084789  p1_w=0.399920
    cut 2:  S=0.000526  p1=0.999956  S_w=0.000205  p1_w=0.999984
    cut 3:  S=1.039516  p1=0.500392  S_w=1.085091  p1_w=0.398931
    E_agree=7.772e-16  train_s=25.80  froE=4.8989
    saved ckpts\R1_b0.03_d1_m0.pt

[8/64] train rule=R1 beta=0.03 data_seed=1 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.693104  train_acc=0.5000  Gmean=0.0574
    step  500/2000  loss=0.160063  train_acc=1.0000  Gmean=0.4259
    step 1000/2000  loss=0.159102  train_acc=1.0000  Gmean=0.4251
    step 1500/2000  loss=0.159023  train_acc=1.0000  Gmean=0.4252
    step 2000/2000  loss=0.153754  train_acc=1.0000  Gmean=0.4277
R1     beta=0.03  dseed=1  mseed=1  acc=1.0000  Gpos=0.8374  Gneg=0.0205
    cut 1:  S=0.867979  p1=0.666747  S_w=1.085802  p1_w=0.398032
    cut 2:  S=0.002748  p1=0.999733  S_w=0.001457  p1_w=0.999862
    cut 3:  S=1.041075  p1=0.498478  S_w=1.085274  p1_w=0.398021
    E_agree=8.882e-16  train_s=26.65  froE=4.8911
    saved ckpts\R1_b0.03_d1_m1.pt

[9/64] train rule=R2 beta=0 data_seed=0 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.508148  train_acc=0.5000  Gmean=0.0703
    step  500/2000  loss=0.097062  train_acc=1.0000  Gmean=0.4293
    step 1000/2000  loss=0.223456  train_acc=0.9520  Gmean=0.3633
    step 1500/2000  loss=0.091621  train_acc=1.0000  Gmean=0.4338
    step 2000/2000  loss=0.092066  train_acc=1.0000  Gmean=0.4335
R2     beta=0  dseed=0  mseed=0  acc=1.0000  Gpos=0.8493  Gneg=0.0175
    cut 1:  S=1.370358  p1=0.534701  S_w=1.066274  p1_w=0.477234
    cut 2:  S=1.545485  p1=0.342952  S_w=1.101503  p1_w=0.371102
    cut 3:  S=1.280825  p1=0.424833  S_w=1.094808  p1_w=0.375527
    E_agree=8.882e-16  train_s=18.42  froE=3.9881
    saved ckpts\R2_b0_d0_m0.pt

[10/64] train rule=R2 beta=0 data_seed=0 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.550460  train_acc=0.5000  Gmean=0.0543
    step  500/2000  loss=0.099021  train_acc=0.9999  Gmean=0.4339
    step 1000/2000  loss=0.089792  train_acc=1.0000  Gmean=0.4323
    step 1500/2000  loss=0.086680  train_acc=1.0000  Gmean=0.4356
    step 2000/2000  loss=0.086587  train_acc=1.0000  Gmean=0.4357
R2     beta=0  dseed=0  mseed=1  acc=1.0000  Gpos=0.8567  Gneg=0.0148
    cut 1:  S=1.320746  p1=0.432015  S_w=1.094208  p1_w=0.370154
    cut 2:  S=1.325167  p1=0.411661  S_w=1.093914  p1_w=0.366144
    cut 3:  S=1.203365  p1=0.439589  S_w=1.093010  p1_w=0.372997
    E_agree=7.772e-16  train_s=18.28  froE=4.2353
    saved ckpts\R2_b0_d0_m1.pt

[11/64] train rule=R2 beta=0 data_seed=1 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.722840  train_acc=0.5000  Gmean=0.0478
    step  500/2000  loss=0.085715  train_acc=1.0000  Gmean=0.4423
    step 1000/2000  loss=0.185196  train_acc=0.9784  Gmean=0.3754
    step 1500/2000  loss=0.103517  train_acc=1.0000  Gmean=0.4370
    step 2000/2000  loss=0.082419  train_acc=1.0000  Gmean=0.4427
R2     beta=0  dseed=1  mseed=0  acc=1.0000  Gpos=0.8667  Gneg=0.0171
    cut 1:  S=0.912524  p1=0.680947  S_w=1.061868  p1_w=0.457332
    cut 2:  S=1.038661  p1=0.505969  S_w=1.067344  p1_w=0.441446
    cut 3:  S=1.030066  p1=0.518474  S_w=1.046846  p1_w=0.470382
    E_agree=9.992e-16  train_s=17.94  froE=3.9664
    saved ckpts\R2_b0_d1_m0.pt

[12/64] train rule=R2 beta=0 data_seed=1 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.663586  train_acc=0.5000  Gmean=0.0532
    step  500/2000  loss=0.085342  train_acc=1.0000  Gmean=0.4408
    step 1000/2000  loss=0.082554  train_acc=1.0000  Gmean=0.4432
    step 1500/2000  loss=0.082324  train_acc=1.0000  Gmean=0.4442
    step 2000/2000  loss=0.082027  train_acc=1.0000  Gmean=0.4469
R2     beta=0  dseed=1  mseed=1  acc=1.0000  Gpos=0.8718  Gneg=0.0200
    cut 1:  S=1.107754  p1=0.493268  S_w=1.031605  p1_w=0.501066
    cut 2:  S=1.102181  p1=0.420629  S_w=1.085701  p1_w=0.420501
    cut 3:  S=1.076106  p1=0.434120  S_w=1.065825  p1_w=0.450011
    E_agree=1.332e-15  train_s=17.86  froE=3.8923
    saved ckpts\R2_b0_d1_m1.pt

[13/64] train rule=R2 beta=0.03 data_seed=0 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.648402  train_acc=0.5000  Gmean=0.0608
    step  500/2000  loss=0.158804  train_acc=0.9941  Gmean=0.4236
    step 1000/2000  loss=0.180824  train_acc=0.9845  Gmean=0.4463
    step 1500/2000  loss=0.160811  train_acc=0.9941  Gmean=0.4247
    step 2000/2000  loss=0.156636  train_acc=0.9950  Gmean=0.4220
R2     beta=0.03  dseed=0  mseed=0  acc=0.9952  Gpos=0.8241  Gneg=0.0193
    cut 1:  S=0.674583  p1=0.785754  S_w=0.958785  p1_w=0.590445
    cut 2:  S=0.756154  p1=0.742646  S_w=1.036137  p1_w=0.498769
    cut 3:  S=0.748640  p1=0.742653  S_w=1.035863  p1_w=0.498991
    E_agree=1.110e-15  train_s=25.84  froE=2.8450
    saved ckpts\R2_b0.03_d0_m0.pt

[14/64] train rule=R2 beta=0.03 data_seed=0 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.632797  train_acc=0.5000  Gmean=0.0569
    step  500/2000  loss=0.120914  train_acc=1.0000  Gmean=0.4224
    step 1000/2000  loss=0.120519  train_acc=1.0000  Gmean=0.4226
    step 1500/2000  loss=0.120504  train_acc=1.0000  Gmean=0.4225
    step 2000/2000  loss=0.120482  train_acc=1.0000  Gmean=0.4225
R2     beta=0.03  dseed=0  mseed=1  acc=1.0000  Gpos=0.8352  Gneg=0.0110
    cut 1:  S=0.445867  p1=0.881852  S_w=1.090677  p1_w=0.377206
    cut 2:  S=0.445312  p1=0.881834  S_w=1.091215  p1_w=0.374859
    cut 3:  S=0.445037  p1=0.881880  S_w=1.090186  p1_w=0.380252
    E_agree=9.992e-16  train_s=25.92  froE=4.2592
    saved ckpts\R2_b0.03_d0_m1.pt

[15/64] train rule=R2 beta=0.03 data_seed=1 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.689312  train_acc=0.5000  Gmean=0.0607
    step  500/2000  loss=0.106686  train_acc=1.0000  Gmean=0.4380
    step 1000/2000  loss=0.106548  train_acc=1.0000  Gmean=0.4382
    step 1500/2000  loss=0.106538  train_acc=1.0000  Gmean=0.4382
    step 2000/2000  loss=0.106534  train_acc=1.0000  Gmean=0.4382
R2     beta=0.03  dseed=1  mseed=0  acc=1.0000  Gpos=0.8596  Gneg=0.0151
    cut 1:  S=0.435033  p1=0.886128  S_w=1.065839  p1_w=0.446456
    cut 2:  S=0.433903  p1=0.886129  S_w=1.067543  p1_w=0.443640
    cut 3:  S=0.426773  p1=0.888567  S_w=1.037135  p1_w=0.484539
    E_agree=6.661e-16  train_s=25.89  froE=4.2487
    saved ckpts\R2_b0.03_d1_m0.pt

[16/64] train rule=R2 beta=0.03 data_seed=1 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.623723  train_acc=0.5000  Gmean=0.0602
    step  500/2000  loss=0.162657  train_acc=0.9881  Gmean=0.4474
    step 1000/2000  loss=0.156466  train_acc=0.9914  Gmean=0.4472
    step 1500/2000  loss=0.157079  train_acc=0.9909  Gmean=0.4479
    step 2000/2000  loss=0.157456  train_acc=0.9908  Gmean=0.4476
R2     beta=0.03  dseed=1  mseed=1  acc=0.9879  Gpos=0.8520  Gneg=0.0410
    cut 1:  S=0.497309  p1=0.859527  S_w=0.663877  p1_w=0.774455
    cut 2:  S=0.878122  p1=0.614511  S_w=1.064763  p1_w=0.427227
    cut 3:  S=0.783415  p1=0.706258  S_w=1.054645  p1_w=0.426516
    E_agree=6.661e-16  train_s=25.79  froE=3.7911
    saved ckpts\R2_b0.03_d1_m1.pt

[17/64] train rule=R3 beta=0 data_seed=0 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.364372  train_acc=0.5000  Gmean=0.0778
    step  500/2000  loss=0.096815  train_acc=1.0000  Gmean=0.4269
    step 1000/2000  loss=0.096407  train_acc=1.0000  Gmean=0.4271
    step 1500/2000  loss=0.096322  train_acc=1.0000  Gmean=0.4272
    step 2000/2000  loss=0.098773  train_acc=1.0000  Gmean=0.4253
R3     beta=0  dseed=0  mseed=0  acc=1.0000  Gpos=0.8345  Gneg=0.0150
    cut 1:  S=0.008179  p1=0.999054  S_w=0.000595  p1_w=0.999948
    cut 2:  S=1.142216  p1=0.610688  S_w=1.099395  p1_w=0.380593
    cut 3:  S=1.017994  p1=0.528870  S_w=1.095710  p1_w=0.358710
    E_agree=8.882e-16  train_s=17.86  froE=3.7949
    saved ckpts\R3_b0_d0_m0.pt

[18/64] train rule=R3 beta=0 data_seed=0 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.592867  train_acc=0.5000  Gmean=0.0526
    step  500/2000  loss=0.101819  train_acc=0.9999  Gmean=0.4309
    step 1000/2000  loss=0.096237  train_acc=1.0000  Gmean=0.4281
    step 1500/2000  loss=0.097028  train_acc=1.0000  Gmean=0.4270
    step 2000/2000  loss=0.093310  train_acc=1.0000  Gmean=0.4304
R3     beta=0  dseed=0  mseed=1  acc=1.0000  Gpos=0.8445  Gneg=0.0146
    cut 1:  S=0.011172  p1=0.998712  S_w=0.001011  p1_w=0.999904
    cut 2:  S=1.347741  p1=0.457923  S_w=1.099674  p1_w=0.362554
    cut 3:  S=1.215782  p1=0.470716  S_w=1.098197  p1_w=0.363984
    E_agree=7.772e-16  train_s=17.86  froE=4.2847
    saved ckpts\R3_b0_d0_m1.pt

[19/64] train rule=R3 beta=0 data_seed=1 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.601393  train_acc=0.5000  Gmean=0.0517
    step  500/2000  loss=0.082286  train_acc=1.0000  Gmean=0.4466
    step 1000/2000  loss=0.079167  train_acc=0.9978  Gmean=0.4528
    step 1500/2000  loss=0.079535  train_acc=1.0000  Gmean=0.4474
    step 2000/2000  loss=0.072807  train_acc=1.0000  Gmean=0.4517
R3     beta=0  dseed=1  mseed=0  acc=1.0000  Gpos=0.8832  Gneg=0.0184
    cut 1:  S=0.008432  p1=0.999052  S_w=0.000622  p1_w=0.999947
    cut 2:  S=1.009440  p1=0.624297  S_w=1.121192  p1_w=0.417492
    cut 3:  S=0.990877  p1=0.629241  S_w=1.101287  p1_w=0.449485
    E_agree=1.221e-15  train_s=17.91  froE=4.7030
    saved ckpts\R3_b0_d1_m0.pt

[20/64] train rule=R3 beta=0 data_seed=1 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.602916  train_acc=0.5000  Gmean=0.0574
    step  500/2000  loss=0.073720  train_acc=1.0000  Gmean=0.4488
    step 1000/2000  loss=0.070177  train_acc=1.0000  Gmean=0.4527
    step 1500/2000  loss=0.070076  train_acc=1.0000  Gmean=0.4526
    step 2000/2000  loss=0.070080  train_acc=1.0000  Gmean=0.4527
R3     beta=0  dseed=1  mseed=1  acc=1.0000  Gpos=0.8866  Gneg=0.0177
    cut 1:  S=0.002400  p1=0.999777  S_w=0.000436  p1_w=0.999965
    cut 2:  S=0.889203  p1=0.666651  S_w=1.075559  p1_w=0.427976
    cut 3:  S=0.860144  p1=0.672947  S_w=1.054685  p1_w=0.460042
    E_agree=9.992e-16  train_s=17.86  froE=4.8926
    saved ckpts\R3_b0_d1_m1.pt

[21/64] train rule=R3 beta=0.03 data_seed=0 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.623134  train_acc=0.5000  Gmean=0.0656
    step  500/2000  loss=0.146311  train_acc=0.9945  Gmean=0.4346
    step 1000/2000  loss=0.133325  train_acc=0.9960  Gmean=0.4310
    step 1500/2000  loss=0.135032  train_acc=0.9950  Gmean=0.4293
    step 2000/2000  loss=0.134854  train_acc=0.9951  Gmean=0.4295
R3     beta=0.03  dseed=0  mseed=0  acc=0.9935  Gpos=0.8341  Gneg=0.0261
    cut 1:  S=0.001512  p1=0.999858  S_w=0.000490  p1_w=0.999958
    cut 2:  S=0.609013  p1=0.813083  S_w=0.923060  p1_w=0.603694
    cut 3:  S=0.781785  p1=0.722497  S_w=1.070768  p1_w=0.446830
    E_agree=5.551e-16  train_s=26.20  froE=4.0536
    saved ckpts\R3_b0.03_d0_m0.pt

[22/64] train rule=R3 beta=0.03 data_seed=0 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.863412  train_acc=0.5000  Gmean=0.0462
    step  500/2000  loss=0.150481  train_acc=0.9930  Gmean=0.4407
    step 1000/2000  loss=0.137943  train_acc=0.9929  Gmean=0.4332
    step 1500/2000  loss=0.136868  train_acc=0.9929  Gmean=0.4318
    step 2000/2000  loss=0.135816  train_acc=0.9929  Gmean=0.4281
R3     beta=0.03  dseed=0  mseed=1  acc=0.9940  Gpos=0.8324  Gneg=0.0237
    cut 1:  S=0.055617  p1=0.990277  S_w=0.002378  p1_w=0.999758
    cut 2:  S=0.536235  p1=0.844505  S_w=0.834355  p1_w=0.641782
    cut 3:  S=0.772622  p1=0.728163  S_w=1.064962  p1_w=0.457457
    E_agree=8.882e-16  train_s=26.07  froE=3.8033
    saved ckpts\R3_b0.03_d0_m1.pt

[23/64] train rule=R3 beta=0.03 data_seed=1 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.734594  train_acc=0.5000  Gmean=0.0589
    step  500/2000  loss=0.116502  train_acc=0.9966  Gmean=0.4481
    step 1000/2000  loss=0.117411  train_acc=0.9964  Gmean=0.4457
    step 1500/2000  loss=0.115639  train_acc=0.9968  Gmean=0.4480
    step 2000/2000  loss=0.114037  train_acc=0.9966  Gmean=0.4477
R3     beta=0.03  dseed=1  mseed=0  acc=0.9956  Gpos=0.8703  Gneg=0.0270
    cut 1:  S=0.047362  p1=0.991861  S_w=0.000539  p1_w=0.999952
    cut 2:  S=0.555753  p1=0.838333  S_w=0.900348  p1_w=0.605381
    cut 3:  S=0.778490  p1=0.721272  S_w=1.045441  p1_w=0.464373
    E_agree=6.661e-16  train_s=25.83  froE=3.7887
    saved ckpts\R3_b0.03_d1_m0.pt

[24/64] train rule=R3 beta=0.03 data_seed=1 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.644719  train_acc=0.5000  Gmean=0.0592
    step  500/2000  loss=0.123284  train_acc=1.0000  Gmean=0.4431
    step 1000/2000  loss=0.119466  train_acc=0.9994  Gmean=0.4431
    step 1500/2000  loss=0.118398  train_acc=0.9999  Gmean=0.4411
    step 2000/2000  loss=0.118119  train_acc=1.0000  Gmean=0.4405
R3     beta=0.03  dseed=1  mseed=1  acc=1.0000  Gpos=0.8599  Gneg=0.0197
    cut 1:  S=0.163822  p1=0.961313  S_w=0.003021  p1_w=0.999667
    cut 2:  S=0.636533  p1=0.813952  S_w=0.977256  p1_w=0.576080
    cut 3:  S=0.738011  p1=0.752578  S_w=1.049363  p1_w=0.473986
    E_agree=6.661e-16  train_s=25.94  froE=3.5476
    saved ckpts\R3_b0.03_d1_m1.pt

[25/64] train rule=R4 beta=0 data_seed=0 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.484546  train_acc=0.5000  Gmean=0.0681
    step  500/2000  loss=0.347443  train_acc=0.8715  Gmean=0.4366
    step 1000/2000  loss=0.303110  train_acc=0.9477  Gmean=0.3976
    step 1500/2000  loss=0.304247  train_acc=0.9380  Gmean=0.3983
    step 2000/2000  loss=0.302643  train_acc=0.9385  Gmean=0.3986
R4     beta=0  dseed=0  mseed=0  acc=0.9353  Gpos=0.6586  Gneg=0.1398
    cut 1:  S=1.226412  p1=0.550443  S_w=0.929797  p1_w=0.679410
    cut 2:  S=2.132558  p1=0.277491  S_w=2.008100  p1_w=0.282009
    cut 3:  S=0.648629  p1=0.662275  S_w=0.601111  p1_w=0.717396
    E_agree=4.441e-16  train_s=17.93  froE=4.6935
    saved ckpts\R4_b0_d0_m0.pt

[26/64] train rule=R4 beta=0 data_seed=0 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.543813  train_acc=0.5000  Gmean=0.0568
    step  500/2000  loss=0.347559  train_acc=0.8890  Gmean=0.4153
    step 1000/2000  loss=0.341238  train_acc=0.9018  Gmean=0.4078
    step 1500/2000  loss=0.378519  train_acc=0.8570  Gmean=0.3593
    step 2000/2000  loss=0.311118  train_acc=0.9110  Gmean=0.3984
R4     beta=0  dseed=0  mseed=1  acc=0.8898  Gpos=0.6335  Gneg=0.1431
    cut 1:  S=0.922745  p1=0.696653  S_w=0.668864  p1_w=0.804411
    cut 2:  S=2.057682  p1=0.282449  S_w=1.950991  p1_w=0.300358
    cut 3:  S=0.630032  p1=0.714926  S_w=0.550323  p1_w=0.778822
    E_agree=5.551e-16  train_s=17.88  froE=4.7018
    saved ckpts\R4_b0_d0_m1.pt

[27/64] train rule=R4 beta=0 data_seed=1 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.558929  train_acc=0.5000  Gmean=0.0546
    step  500/2000  loss=0.310284  train_acc=0.8845  Gmean=0.3948
    step 1000/2000  loss=0.294239  train_acc=0.9199  Gmean=0.4042
    step 1500/2000  loss=0.294065  train_acc=0.9199  Gmean=0.4044
    step 2000/2000  loss=0.297444  train_acc=0.9206  Gmean=0.3988
R4     beta=0  dseed=1  mseed=0  acc=0.9147  Gpos=0.6717  Gneg=0.1401
    cut 1:  S=1.501639  p1=0.430465  S_w=1.037324  p1_w=0.542648
    cut 2:  S=2.074516  p1=0.288324  S_w=1.904267  p1_w=0.309643
    cut 3:  S=0.692289  p1=0.563734  S_w=0.688805  p1_w=0.554908
    E_agree=6.661e-16  train_s=18.05  froE=4.3196
    saved ckpts\R4_b0_d1_m0.pt

[28/64] train rule=R4 beta=0 data_seed=1 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.578531  train_acc=0.5000  Gmean=0.0589
    step  500/2000  loss=0.310814  train_acc=0.9384  Gmean=0.4099
    step 1000/2000  loss=0.306707  train_acc=0.9395  Gmean=0.4143
    step 1500/2000  loss=0.348493  train_acc=0.9306  Gmean=0.3992
    step 2000/2000  loss=0.307338  train_acc=0.9250  Gmean=0.4122
R4     beta=0  dseed=1  mseed=1  acc=0.9265  Gpos=0.6690  Gneg=0.1515
    cut 1:  S=1.188718  p1=0.480193  S_w=1.009571  p1_w=0.606737
    cut 2:  S=2.189779  p1=0.225274  S_w=1.900699  p1_w=0.340441
    cut 3:  S=0.732506  p1=0.580900  S_w=0.648329  p1_w=0.677090
    E_agree=7.772e-16  train_s=18.14  froE=5.5633
    saved ckpts\R4_b0_d1_m1.pt

[29/64] train rule=R4 beta=0.03 data_seed=0 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.693201  train_acc=0.5000  Gmean=0.0571
    step  500/2000  loss=0.526826  train_acc=0.7886  Gmean=0.3708
    step 1000/2000  loss=0.383732  train_acc=0.9038  Gmean=0.4235
    step 1500/2000  loss=0.384765  train_acc=0.9074  Gmean=0.4207
    step 2000/2000  loss=0.406641  train_acc=0.8706  Gmean=0.4369
R4     beta=0.03  dseed=0  mseed=0  acc=0.8724  Gpos=0.6817  Gneg=0.1906
    cut 1:  S=0.367460  p1=0.884176  S_w=0.304141  p1_w=0.912126
    cut 2:  S=1.715369  p1=0.300774  S_w=1.669999  p1_w=0.282410
    cut 3:  S=0.340153  p1=0.905935  S_w=0.331084  p1_w=0.907999
    E_agree=4.441e-16  train_s=25.92  froE=5.2193
    saved ckpts\R4_b0.03_d0_m0.pt

[30/64] train rule=R4 beta=0.03 data_seed=0 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.647934  train_acc=0.5000  Gmean=0.0554
    step  500/2000  loss=0.410085  train_acc=0.8680  Gmean=0.4316
    step 1000/2000  loss=0.448634  train_acc=0.7751  Gmean=0.3890
    step 1500/2000  loss=0.381131  train_acc=0.9012  Gmean=0.4194
    step 2000/2000  loss=0.380200  train_acc=0.9011  Gmean=0.4198
R4     beta=0.03  dseed=0  mseed=1  acc=0.9069  Gpos=0.6776  Gneg=0.1601
    cut 1:  S=0.532612  p1=0.864510  S_w=0.453342  p1_w=0.889914
    cut 2:  S=1.836467  p1=0.294635  S_w=1.751243  p1_w=0.304537
    cut 3:  S=0.482245  p1=0.871262  S_w=0.485782  p1_w=0.872661
    E_agree=5.551e-16  train_s=25.92  froE=4.6810
    saved ckpts\R4_b0.03_d0_m1.pt

[31/64] train rule=R4 beta=0.03 data_seed=1 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.641734  train_acc=0.5000  Gmean=0.0606
    step  500/2000  loss=0.404421  train_acc=0.8694  Gmean=0.4390
    step 1000/2000  loss=0.391411  train_acc=0.8730  Gmean=0.4274
    step 1500/2000  loss=0.374809  train_acc=0.9151  Gmean=0.4206
    step 2000/2000  loss=0.382034  train_acc=0.9141  Gmean=0.4198
R4     beta=0.03  dseed=1  mseed=0  acc=0.9133  Gpos=0.6769  Gneg=0.1614
    cut 1:  S=0.461157  p1=0.840321  S_w=0.379751  p1_w=0.874830
    cut 2:  S=1.887138  p1=0.319480  S_w=1.895833  p1_w=0.270578
    cut 3:  S=0.528181  p1=0.854156  S_w=0.493338  p1_w=0.867876
    E_agree=6.661e-16  train_s=25.93  froE=4.6184
    saved ckpts\R4_b0.03_d1_m0.pt

[32/64] train rule=R4 beta=0.03 data_seed=1 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.584727  train_acc=0.5000  Gmean=0.0631
    step  500/2000  loss=0.373082  train_acc=0.8822  Gmean=0.4192
    step 1000/2000  loss=0.370980  train_acc=0.9009  Gmean=0.4183
    step 1500/2000  loss=0.369173  train_acc=0.9139  Gmean=0.4202
    step 2000/2000  loss=0.365648  train_acc=0.9234  Gmean=0.4234
R4     beta=0.03  dseed=1  mseed=1  acc=0.9216  Gpos=0.6815  Gneg=0.1691
    cut 1:  S=0.455155  p1=0.855898  S_w=0.519705  p1_w=0.819952
    cut 2:  S=1.320998  p1=0.604766  S_w=1.458879  p1_w=0.537039
    cut 3:  S=0.737056  p1=0.750434  S_w=0.696192  p1_w=0.759809
    E_agree=6.661e-16  train_s=25.90  froE=4.5187
    saved ckpts\R4_b0.03_d1_m1.pt

[33/64] train rule=R4p beta=0 data_seed=0 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.627130  train_acc=0.5000  Gmean=0.0622
    step  500/2000  loss=0.111666  train_acc=1.0000  Gmean=0.4223
    step 1000/2000  loss=0.109942  train_acc=1.0000  Gmean=0.4245
    step 1500/2000  loss=0.109637  train_acc=1.0000  Gmean=0.4248
    step 2000/2000  loss=0.109145  train_acc=1.0000  Gmean=0.4253
R4p    beta=0  dseed=0  mseed=0  acc=1.0000  Gpos=0.8261  Gneg=0.0238
    cut 1:  S=1.108831  p1=0.594039  S_w=1.099837  p1_w=0.358902
    cut 2:  S=0.433384  p1=0.887102  S_w=0.007502  p1_w=0.999163
    cut 3:  S=1.058010  p1=0.471729  S_w=1.096763  p1_w=0.353979
    E_agree=7.772e-16  train_s=17.85  froE=4.5900
    saved ckpts\R4p_b0_d0_m0.pt

[34/64] train rule=R4p beta=0 data_seed=0 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.639591  train_acc=0.5000  Gmean=0.0496
    step  500/2000  loss=0.110349  train_acc=1.0000  Gmean=0.4241
    step 1000/2000  loss=0.109311  train_acc=1.0000  Gmean=0.4256
    step 1500/2000  loss=0.109458  train_acc=1.0000  Gmean=0.4253
    step 2000/2000  loss=0.109813  train_acc=1.0000  Gmean=0.4254
R4p    beta=0  dseed=0  mseed=1  acc=1.0000  Gpos=0.8246  Gneg=0.0238
    cut 1:  S=1.143463  p1=0.544926  S_w=1.100953  p1_w=0.360540
    cut 2:  S=0.443786  p1=0.882675  S_w=0.009963  p1_w=0.998863
    cut 3:  S=1.056611  p1=0.475584  S_w=1.096931  p1_w=0.354874
    E_agree=5.551e-16  train_s=17.84  froE=4.5753
    saved ckpts\R4p_b0_d0_m1.pt

[35/64] train rule=R4p beta=0 data_seed=1 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.646182  train_acc=0.5000  Gmean=0.0499
    step  500/2000  loss=0.099330  train_acc=1.0000  Gmean=0.4325
    step 1000/2000  loss=0.099242  train_acc=1.0000  Gmean=0.4325
    step 1500/2000  loss=0.099238  train_acc=1.0000  Gmean=0.4325
    step 2000/2000  loss=0.099520  train_acc=1.0000  Gmean=0.4322
R4p    beta=0  dseed=1  mseed=0  acc=1.0000  Gpos=0.8429  Gneg=0.0231
    cut 1:  S=0.889140  p1=0.654746  S_w=1.084195  p1_w=0.401454
    cut 2:  S=0.000880  p1=0.999929  S_w=0.000152  p1_w=0.999989
    cut 3:  S=1.040092  p1=0.500070  S_w=1.085266  p1_w=0.398319
    E_agree=9.992e-16  train_s=17.92  froE=4.8137
    saved ckpts\R4p_b0_d1_m0.pt

[36/64] train rule=R4p beta=0 data_seed=1 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.597791  train_acc=0.5000  Gmean=0.0577
    step  500/2000  loss=0.102273  train_acc=1.0000  Gmean=0.4300
    step 1000/2000  loss=0.099272  train_acc=1.0000  Gmean=0.4324
    step 1500/2000  loss=0.099244  train_acc=1.0000  Gmean=0.4325
    step 2000/2000  loss=0.099226  train_acc=1.0000  Gmean=0.4325
R4p    beta=0  dseed=1  mseed=1  acc=1.0000  Gpos=0.8434  Gneg=0.0232
    cut 1:  S=0.878094  p1=0.665611  S_w=1.084466  p1_w=0.402033
    cut 2:  S=0.005494  p1=0.999427  S_w=0.000769  p1_w=0.999931
    cut 3:  S=1.044407  p1=0.499386  S_w=1.085284  p1_w=0.398357
    E_agree=1.554e-15  train_s=17.82  froE=4.8937
    saved ckpts\R4p_b0_d1_m1.pt

[37/64] train rule=R4p beta=0.03 data_seed=0 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.643386  train_acc=0.5000  Gmean=0.0601
    step  500/2000  loss=0.160717  train_acc=1.0000  Gmean=0.4231
    step 1000/2000  loss=0.160575  train_acc=1.0000  Gmean=0.4230
    step 1500/2000  loss=0.160544  train_acc=1.0000  Gmean=0.4230
    step 2000/2000  loss=0.160531  train_acc=1.0000  Gmean=0.4230
R4p    beta=0.03  dseed=0  mseed=0  acc=1.0000  Gpos=0.8220  Gneg=0.0227
    cut 1:  S=0.833563  p1=0.691096  S_w=1.096556  p1_w=0.356303
    cut 2:  S=0.021132  p1=0.996886  S_w=0.000854  p1_w=0.999920
    cut 3:  S=1.051909  p1=0.481568  S_w=1.096557  p1_w=0.353107
    E_agree=5.551e-16  train_s=25.96  froE=4.8103
    saved ckpts\R4p_b0.03_d0_m0.pt

[38/64] train rule=R4p beta=0.03 data_seed=0 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.638405  train_acc=0.5000  Gmean=0.0579
    step  500/2000  loss=0.167514  train_acc=1.0000  Gmean=0.4196
    step 1000/2000  loss=0.161864  train_acc=1.0000  Gmean=0.4232
    step 1500/2000  loss=0.161849  train_acc=1.0000  Gmean=0.4233
    step 2000/2000  loss=0.161804  train_acc=1.0000  Gmean=0.4233
R4p    beta=0.03  dseed=0  mseed=1  acc=1.0000  Gpos=0.8226  Gneg=0.0228
    cut 1:  S=0.869285  p1=0.666525  S_w=1.096987  p1_w=0.360167
    cut 2:  S=0.001314  p1=0.999873  S_w=0.001417  p1_w=0.999861
    cut 3:  S=1.039959  p1=0.500001  S_w=1.096419  p1_w=0.355108
    E_agree=7.772e-16  train_s=25.83  froE=4.8982
    saved ckpts\R4p_b0.03_d0_m1.pt

[39/64] train rule=R4p beta=0.03 data_seed=1 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.666360  train_acc=0.5000  Gmean=0.0623
    step  500/2000  loss=0.156624  train_acc=1.0000  Gmean=0.4284
    step 1000/2000  loss=0.156456  train_acc=1.0000  Gmean=0.4286
    step 1500/2000  loss=0.151307  train_acc=1.0000  Gmean=0.4301
    step 2000/2000  loss=0.151253  train_acc=1.0000  Gmean=0.4301
R4p    beta=0.03  dseed=1  mseed=0  acc=1.0000  Gpos=0.8395  Gneg=0.0227
    cut 1:  S=0.818746  p1=0.701133  S_w=1.083726  p1_w=0.402635
    cut 2:  S=0.036471  p1=0.994065  S_w=0.000635  p1_w=0.999942
    cut 3:  S=1.056263  p1=0.474354  S_w=1.085143  p1_w=0.398530
    E_agree=6.661e-16  train_s=25.90  froE=4.7779
    saved ckpts\R4p_b0.03_d1_m0.pt

[40/64] train rule=R4p beta=0.03 data_seed=1 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5000
    step    1/2000  loss=1.693557  train_acc=0.5000  Gmean=0.0572
    step  500/2000  loss=0.166898  train_acc=1.0000  Gmean=0.4346
    step 1000/2000  loss=0.166927  train_acc=1.0000  Gmean=0.4350
    step 1500/2000  loss=0.166558  train_acc=1.0000  Gmean=0.4348
    step 2000/2000  loss=0.166533  train_acc=1.0000  Gmean=0.4349
R4p    beta=0.03  dseed=1  mseed=1  acc=1.0000  Gpos=0.8372  Gneg=0.0351
    cut 1:  S=0.901457  p1=0.649522  S_w=1.026275  p1_w=0.496490
    cut 2:  S=0.040154  p1=0.993907  S_w=0.002133  p1_w=0.999793
    cut 3:  S=1.097440  p1=0.356352  S_w=1.085409  p1_w=0.397306
    E_agree=9.992e-16  train_s=25.87  froE=3.7727
    saved ckpts\R4p_b0.03_d1_m1.pt

[41/64] train rule=L0.25 beta=0 data_seed=0 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.4163
    step    1/2000  loss=1.351974  train_acc=0.5000  Gmean=0.0624
    step  500/2000  loss=0.234026  train_acc=1.0000  Gmean=0.3910
    step 1000/2000  loss=0.233086  train_acc=1.0000  Gmean=0.3912
    step 1500/2000  loss=0.233948  train_acc=1.0000  Gmean=0.3908
    step 2000/2000  loss=0.232094  train_acc=1.0000  Gmean=0.3924
L0.25  beta=0  dseed=0  mseed=0  mae=0.052690
    cut 1:  S=1.289049  p1=0.474262  S_w=1.138173  p1_w=0.345803
    cut 2:  S=0.494981  p1=0.880286  S_w=0.065888  p1_w=0.990145
    cut 3:  S=1.088169  p1=0.457671  S_w=1.102616  p1_w=0.354994
    E_agree=6.661e-16  train_s=18.08  froE=3.9966
    saved ckpts\L0.25_b0_d0_m0.pt

[42/64] train rule=L0.25 beta=0 data_seed=0 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.4163
    step    1/2000  loss=1.363620  train_acc=0.5000  Gmean=0.0509
    step  500/2000  loss=0.233278  train_acc=1.0000  Gmean=0.3901
    step 1000/2000  loss=0.233783  train_acc=1.0000  Gmean=0.3917
    step 1500/2000  loss=0.232608  train_acc=1.0000  Gmean=0.3918
    step 2000/2000  loss=0.232814  train_acc=1.0000  Gmean=0.3927
L0.25  beta=0  dseed=0  mseed=1  mae=0.053265
    cut 1:  S=1.262810  p1=0.514261  S_w=1.126441  p1_w=0.356316
    cut 2:  S=0.532205  p1=0.879029  S_w=0.062556  p1_w=0.990992
    cut 3:  S=1.067669  p1=0.466233  S_w=1.100472  p1_w=0.349510
    E_agree=7.772e-16  train_s=17.82  froE=3.9901
    saved ckpts\L0.25_b0_d0_m1.pt

[43/64] train rule=L0.25 beta=0 data_seed=1 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.4168
    step    1/2000  loss=1.383442  train_acc=0.5000  Gmean=0.0502
    step  500/2000  loss=0.229949  train_acc=1.0000  Gmean=0.3939
    step 1000/2000  loss=0.229677  train_acc=1.0000  Gmean=0.3937
    step 1500/2000  loss=0.229648  train_acc=1.0000  Gmean=0.3937
    step 2000/2000  loss=0.229635  train_acc=1.0000  Gmean=0.3937
L0.25  beta=0  dseed=1  mseed=0  mae=0.049001
    cut 1:  S=1.203287  p1=0.616423  S_w=1.100393  p1_w=0.396318
    cut 2:  S=0.333789  p1=0.935612  S_w=0.045973  p1_w=0.993170
    cut 3:  S=1.019250  p1=0.529166  S_w=1.087818  p1_w=0.395041
    E_agree=1.221e-15  train_s=17.77  froE=4.6924
    saved ckpts\L0.25_b0_d1_m0.pt

[44/64] train rule=L0.25 beta=0 data_seed=1 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.4168
    step    1/2000  loss=1.347398  train_acc=0.5000  Gmean=0.0583
    step  500/2000  loss=0.230862  train_acc=1.0000  Gmean=0.3932
    step 1000/2000  loss=0.229917  train_acc=1.0000  Gmean=0.3935
    step 1500/2000  loss=0.229802  train_acc=1.0000  Gmean=0.3933
    step 2000/2000  loss=0.229694  train_acc=1.0000  Gmean=0.3934
L0.25  beta=0  dseed=1  mseed=1  mae=0.049154
    cut 1:  S=1.019931  p1=0.655173  S_w=1.090506  p1_w=0.400172
    cut 2:  S=0.346210  p1=0.921302  S_w=0.036658  p1_w=0.994505
    cut 3:  S=1.081147  p1=0.479462  S_w=1.089245  p1_w=0.391851
    E_agree=1.554e-15  train_s=18.30  froE=4.2562
    saved ckpts\L0.25_b0_d1_m1.pt

[45/64] train rule=L0.25 beta=0.03 data_seed=0 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.4163
    step    1/2000  loss=1.409159  train_acc=0.5000  Gmean=0.0602
    step  500/2000  loss=0.288013  train_acc=1.0000  Gmean=0.3918
    step 1000/2000  loss=0.282254  train_acc=1.0000  Gmean=0.3877
    step 1500/2000  loss=0.281915  train_acc=1.0000  Gmean=0.3873
    step 2000/2000  loss=0.281802  train_acc=1.0000  Gmean=0.3871
L0.25  beta=0.03  dseed=0  mseed=0  mae=0.054969
    cut 1:  S=0.851481  p1=0.679558  S_w=1.098363  p1_w=0.353605
    cut 2:  S=0.040370  p1=0.994275  S_w=0.034050  p1_w=0.995132
    cut 3:  S=1.007304  p1=0.541576  S_w=1.097280  p1_w=0.351435
    E_agree=5.551e-16  train_s=25.69  froE=4.4986
    saved ckpts\L0.25_b0.03_d0_m0.pt

[46/64] train rule=L0.25 beta=0.03 data_seed=0 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.4163
    step    1/2000  loss=1.398304  train_acc=0.5000  Gmean=0.0579
    step  500/2000  loss=0.282618  train_acc=1.0000  Gmean=0.3887
    step 1000/2000  loss=0.287159  train_acc=1.0000  Gmean=0.3907
    step 1500/2000  loss=0.284344  train_acc=1.0000  Gmean=0.3885
    step 2000/2000  loss=0.285497  train_acc=1.0000  Gmean=0.3892
L0.25  beta=0.03  dseed=0  mseed=1  mae=0.056111
    cut 1:  S=0.933386  p1=0.654865  S_w=1.101522  p1_w=0.363775
    cut 2:  S=0.040703  p1=0.994507  S_w=0.035115  p1_w=0.994971
    cut 3:  S=1.027402  p1=0.516297  S_w=1.097271  p1_w=0.353732
    E_agree=7.772e-16  train_s=25.85  froE=4.4992
    saved ckpts\L0.25_b0.03_d0_m1.pt

[47/64] train rule=L0.25 beta=0.03 data_seed=1 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.4168
    step    1/2000  loss=1.433116  train_acc=0.5000  Gmean=0.0621
    step  500/2000  loss=0.284012  train_acc=1.0000  Gmean=0.3901
    step 1000/2000  loss=0.283966  train_acc=1.0000  Gmean=0.3904
    step 1500/2000  loss=0.283791  train_acc=1.0000  Gmean=0.3895
    step 2000/2000  loss=0.283699  train_acc=1.0000  Gmean=0.3897
L0.25  beta=0.03  dseed=1  mseed=0  mae=0.050730
    cut 1:  S=0.830974  p1=0.694231  S_w=1.089106  p1_w=0.393754
    cut 2:  S=0.021098  p1=0.997242  S_w=0.036961  p1_w=0.994284
    cut 3:  S=1.098479  p1=0.343271  S_w=1.087260  p1_w=0.395298
    E_agree=8.882e-16  train_s=26.61  froE=4.0437
    saved ckpts\L0.25_b0.03_d1_m0.pt

[48/64] train rule=L0.25 beta=0.03 data_seed=1 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.4168
    step    1/2000  loss=1.442654  train_acc=0.5000  Gmean=0.0574
    step  500/2000  loss=0.327719  train_acc=0.9924  Gmean=0.3839
    step 1000/2000  loss=0.323113  train_acc=0.9901  Gmean=0.3872
    step 1500/2000  loss=0.305447  train_acc=0.9948  Gmean=0.3973
    step 2000/2000  loss=0.306336  train_acc=0.9944  Gmean=0.3964
L0.25  beta=0.03  dseed=1  mseed=1  mae=0.068460
    cut 1:  S=0.900802  p1=0.668981  S_w=1.012401  p1_w=0.529843
    cut 2:  S=0.090545  p1=0.985347  S_w=0.074057  p1_w=0.987834
    cut 3:  S=1.093184  p1=0.364628  S_w=1.095516  p1_w=0.359069
    E_agree=8.882e-16  train_s=26.64  froE=3.6594
    saved ckpts\L0.25_b0.03_d1_m1.pt

[49/64] train rule=L0.5 beta=0 data_seed=0 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.3326
    step    1/2000  loss=1.081404  train_acc=0.5000  Gmean=0.0624
    step  500/2000  loss=0.273555  train_acc=0.8057  Gmean=0.3085
    step 1000/2000  loss=0.272129  train_acc=0.8023  Gmean=0.3095
    step 1500/2000  loss=0.271593  train_acc=0.8011  Gmean=0.3100
    step 2000/2000  loss=0.272413  train_acc=0.8113  Gmean=0.3104
L0.5   beta=0  dseed=0  mseed=0  mae=0.049013
    cut 1:  S=1.702116  p1=0.407332  S_w=1.220714  p1_w=0.359696
    cut 2:  S=1.017531  p1=0.714521  S_w=0.353194  p1_w=0.917576
    cut 3:  S=1.060176  p1=0.496769  S_w=1.099847  p1_w=0.351802
    E_agree=7.772e-16  train_s=18.34  froE=3.6407
    saved ckpts\L0.5_b0_d0_m0.pt

[50/64] train rule=L0.5 beta=0 data_seed=0 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.3326
    step    1/2000  loss=1.090556  train_acc=0.5000  Gmean=0.0509
    step  500/2000  loss=0.275458  train_acc=0.8307  Gmean=0.3095
    step 1000/2000  loss=0.272255  train_acc=0.8103  Gmean=0.3101
    step 1500/2000  loss=0.272467  train_acc=0.8054  Gmean=0.3098
    step 2000/2000  loss=0.272180  train_acc=0.8050  Gmean=0.3105
L0.5   beta=0  dseed=0  mseed=1  mae=0.046633
    cut 1:  S=1.616626  p1=0.426606  S_w=1.452683  p1_w=0.325071
    cut 2:  S=1.015146  p1=0.710653  S_w=0.475514  p1_w=0.876765
    cut 3:  S=1.063136  p1=0.507028  S_w=1.098165  p1_w=0.365906
    E_agree=8.882e-16  train_s=18.23  froE=3.7791
    saved ckpts\L0.5_b0_d0_m1.pt

[51/64] train rule=L0.5 beta=0 data_seed=1 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.3336
    step    1/2000  loss=1.123947  train_acc=0.5000  Gmean=0.0502
    step  500/2000  loss=0.269294  train_acc=0.7994  Gmean=0.3111
    step 1000/2000  loss=0.268885  train_acc=0.7934  Gmean=0.3116
    step 1500/2000  loss=0.268837  train_acc=0.7935  Gmean=0.3117
    step 2000/2000  loss=0.268939  train_acc=0.7910  Gmean=0.3114
L0.5   beta=0  dseed=1  mseed=0  mae=0.042250
    cut 1:  S=1.565761  p1=0.544829  S_w=1.140163  p1_w=0.413332
    cut 2:  S=1.008783  p1=0.748436  S_w=0.320479  p1_w=0.923611
    cut 3:  S=0.986574  p1=0.574546  S_w=1.077836  p1_w=0.416826
    E_agree=6.661e-16  train_s=18.19  froE=4.6008
    saved ckpts\L0.5_b0_d1_m0.pt

[52/64] train rule=L0.5 beta=0 data_seed=1 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.3336
    step    1/2000  loss=1.098580  train_acc=0.5000  Gmean=0.0583
    step  500/2000  loss=0.271977  train_acc=0.8093  Gmean=0.3108
    step 1000/2000  loss=0.269699  train_acc=0.8020  Gmean=0.3113
    step 1500/2000  loss=0.269390  train_acc=0.7959  Gmean=0.3112
    step 2000/2000  loss=0.270551  train_acc=0.7960  Gmean=0.3099
L0.5   beta=0  dseed=1  mseed=1  mae=0.043692
    cut 1:  S=1.454607  p1=0.526965  S_w=1.117710  p1_w=0.415819
    cut 2:  S=0.881659  p1=0.791508  S_w=0.330480  p1_w=0.924084
    cut 3:  S=1.014835  p1=0.541885  S_w=1.078581  p1_w=0.416536
    E_agree=5.551e-16  train_s=17.83  froE=3.8204
    saved ckpts\L0.5_b0_d1_m1.pt

[53/64] train rule=L0.5 beta=0.03 data_seed=0 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.3326
    step    1/2000  loss=1.169587  train_acc=0.5000  Gmean=0.0602
    step  500/2000  loss=0.330640  train_acc=0.8039  Gmean=0.3136
    step 1000/2000  loss=0.329824  train_acc=0.7564  Gmean=0.3133
    step 1500/2000  loss=0.338755  train_acc=0.7817  Gmean=0.3205
    step 2000/2000  loss=0.327086  train_acc=0.7751  Gmean=0.3184
L0.5   beta=0.03  dseed=0  mseed=0  mae=0.060978
    cut 1:  S=0.661528  p1=0.801839  S_w=0.905864  p1_w=0.604139
    cut 2:  S=0.364351  p1=0.914850  S_w=0.381329  p1_w=0.904557
    cut 3:  S=0.922241  p1=0.640430  S_w=1.088249  p1_w=0.404089
    E_agree=4.441e-16  train_s=25.79  froE=3.7385
    saved ckpts\L0.5_b0.03_d0_m0.pt

[54/64] train rule=L0.5 beta=0.03 data_seed=0 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.3326
    step    1/2000  loss=1.159013  train_acc=0.5000  Gmean=0.0579
    step  500/2000  loss=0.348480  train_acc=0.8998  Gmean=0.3191
    step 1000/2000  loss=0.339091  train_acc=0.8741  Gmean=0.3140
    step 1500/2000  loss=0.333538  train_acc=0.8044  Gmean=0.3079
    step 2000/2000  loss=0.333083  train_acc=0.8097  Gmean=0.3078
L0.5   beta=0.03  dseed=0  mseed=1  mae=0.127677
    cut 1:  S=1.077492  p1=0.589386  S_w=1.186969  p1_w=0.366968
    cut 2:  S=0.314358  p1=0.930171  S_w=0.327063  p1_w=0.918894
    cut 3:  S=0.999942  p1=0.539246  S_w=1.093808  p1_w=0.376957
    E_agree=6.661e-16  train_s=25.94  froE=3.1124
    saved ckpts\L0.5_b0.03_d0_m1.pt

[55/64] train rule=L0.5 beta=0.03 data_seed=1 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.3336
    step    1/2000  loss=1.193597  train_acc=0.5000  Gmean=0.0621
    step  500/2000  loss=0.317957  train_acc=0.7560  Gmean=0.3079
    step 1000/2000  loss=0.317499  train_acc=0.7559  Gmean=0.3077
    step 1500/2000  loss=0.317482  train_acc=0.7539  Gmean=0.3076
    step 2000/2000  loss=0.317427  train_acc=0.7539  Gmean=0.3076
L0.5   beta=0.03  dseed=1  mseed=0  mae=0.047714
    cut 1:  S=0.748817  p1=0.741910  S_w=1.082621  p1_w=0.412378
    cut 2:  S=0.278947  p1=0.935084  S_w=0.314677  p1_w=0.924132
    cut 3:  S=0.962646  p1=0.591307  S_w=1.078930  p1_w=0.410297
    E_agree=6.661e-16  train_s=26.04  froE=4.1906
    saved ckpts\L0.5_b0.03_d1_m0.pt

[56/64] train rule=L0.5 beta=0.03 data_seed=1 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.3336
    step    1/2000  loss=1.192205  train_acc=0.5000  Gmean=0.0574
    step  500/2000  loss=0.329385  train_acc=0.7941  Gmean=0.3150
    step 1000/2000  loss=0.319905  train_acc=0.7869  Gmean=0.3103
    step 1500/2000  loss=0.319414  train_acc=0.7843  Gmean=0.3098
    step 2000/2000  loss=0.318978  train_acc=0.7825  Gmean=0.3092
L0.5   beta=0.03  dseed=1  mseed=1  mae=0.049075
    cut 1:  S=0.838582  p1=0.699881  S_w=1.073323  p1_w=0.434571
    cut 2:  S=0.181199  p1=0.964814  S_w=0.292864  p1_w=0.930700
    cut 3:  S=0.958742  p1=0.601052  S_w=1.084511  p1_w=0.408025
    E_agree=5.551e-16  train_s=25.83  froE=3.9517
    saved ckpts\L0.5_b0.03_d1_m1.pt

[57/64] train rule=L0.75 beta=0 data_seed=0 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5098
    step    1/2000  loss=1.540211  train_acc=0.5000  Gmean=0.0703
    step  500/2000  loss=0.120204  train_acc=1.0000  Gmean=0.4371
    step 1000/2000  loss=0.120644  train_acc=1.0000  Gmean=0.4354
    step 1500/2000  loss=0.119766  train_acc=1.0000  Gmean=0.4377
    step 2000/2000  loss=0.121348  train_acc=1.0000  Gmean=0.4384
L0.75  beta=0  dseed=0  mseed=0  mae=0.093004
    cut 1:  S=1.873127  p1=0.384327  S_w=1.213697  p1_w=0.508596
    cut 2:  S=1.804162  p1=0.362460  S_w=1.067206  p1_w=0.561492
    cut 3:  S=1.300195  p1=0.418469  S_w=1.096117  p1_w=0.380475
    E_agree=1.221e-15  train_s=17.88  froE=3.9806
    saved ckpts\L0.75_b0_d0_m0.pt

[58/64] train rule=L0.75 beta=0 data_seed=0 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5098
    step    1/2000  loss=1.582339  train_acc=0.5000  Gmean=0.0543
    step  500/2000  loss=0.118453  train_acc=1.0000  Gmean=0.4361
    step 1000/2000  loss=0.116930  train_acc=1.0000  Gmean=0.4380
    step 1500/2000  loss=0.114483  train_acc=1.0000  Gmean=0.4389
    step 2000/2000  loss=0.114369  train_acc=1.0000  Gmean=0.4389
L0.75  beta=0  dseed=0  mseed=1  mae=0.087144
    cut 1:  S=1.713586  p1=0.381525  S_w=1.243045  p1_w=0.367128
    cut 2:  S=1.641368  p1=0.427244  S_w=1.062542  p1_w=0.561328
    cut 3:  S=1.209567  p1=0.407526  S_w=1.094523  p1_w=0.371111
    E_agree=7.772e-16  train_s=17.82  froE=4.0136
    saved ckpts\L0.75_b0_d0_m1.pt

[59/64] train rule=L0.75 beta=0 data_seed=1 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5093
    step    1/2000  loss=1.752219  train_acc=0.5000  Gmean=0.0478
    step  500/2000  loss=0.109464  train_acc=1.0000  Gmean=0.4479
    step 1000/2000  loss=0.107323  train_acc=1.0000  Gmean=0.4502
    step 1500/2000  loss=0.106101  train_acc=1.0000  Gmean=0.4502
    step 2000/2000  loss=0.104813  train_acc=1.0000  Gmean=0.4509
L0.75  beta=0  dseed=1  mseed=0  mae=0.079559
    cut 1:  S=1.392366  p1=0.583093  S_w=1.240376  p1_w=0.422963
    cut 2:  S=1.304322  p1=0.603788  S_w=1.076717  p1_w=0.570731
    cut 3:  S=0.911045  p1=0.647461  S_w=1.041125  p1_w=0.480227
    E_agree=7.772e-16  train_s=18.01  froE=4.6384
    saved ckpts\L0.75_b0_d1_m0.pt

[60/64] train rule=L0.75 beta=0 data_seed=1 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5093
    step    1/2000  loss=1.691362  train_acc=0.5000  Gmean=0.0532
    step  500/2000  loss=0.117837  train_acc=0.9946  Gmean=0.4417
    step 1000/2000  loss=0.109053  train_acc=1.0000  Gmean=0.4468
    step 1500/2000  loss=0.104444  train_acc=1.0000  Gmean=0.4518
    step 2000/2000  loss=0.104312  train_acc=1.0000  Gmean=0.4518
L0.75  beta=0  dseed=1  mseed=1  mae=0.078515
    cut 1:  S=1.381259  p1=0.587337  S_w=1.143185  p1_w=0.435699
    cut 2:  S=1.248107  p1=0.617558  S_w=1.010558  p1_w=0.596869
    cut 3:  S=0.889835  p1=0.653514  S_w=1.041217  p1_w=0.476740
    E_agree=4.441e-16  train_s=17.77  froE=4.6974
    saved ckpts\L0.75_b0_d1_m1.pt

[61/64] train rule=L0.75 beta=0.03 data_seed=0 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5098
    step    1/2000  loss=1.676139  train_acc=0.5000  Gmean=0.0608
    step  500/2000  loss=0.186072  train_acc=0.9895  Gmean=0.4314
    step 1000/2000  loss=0.165037  train_acc=1.0000  Gmean=0.4267
    step 1500/2000  loss=0.164804  train_acc=1.0000  Gmean=0.4265
    step 2000/2000  loss=0.164784  train_acc=1.0000  Gmean=0.4265
L0.75  beta=0.03  dseed=0  mseed=0  mae=0.095351
    cut 1:  S=0.687647  p1=0.779604  S_w=1.101487  p1_w=0.366864
    cut 2:  S=0.525600  p1=0.851829  S_w=0.878873  p1_w=0.657590
    cut 3:  S=0.720812  p1=0.758202  S_w=1.091341  p1_w=0.372122
    E_agree=5.551e-16  train_s=26.17  froE=3.3111
    saved ckpts\L0.75_b0.03_d0_m0.pt

[62/64] train rule=L0.75 beta=0.03 data_seed=0 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5098
    step    1/2000  loss=1.660219  train_acc=0.5000  Gmean=0.0569
    step  500/2000  loss=0.152425  train_acc=1.0000  Gmean=0.4269
    step 1000/2000  loss=0.152098  train_acc=1.0000  Gmean=0.4271
    step 1500/2000  loss=0.152219  train_acc=1.0000  Gmean=0.4271
    step 2000/2000  loss=0.152060  train_acc=1.0000  Gmean=0.4274
L0.75  beta=0.03  dseed=0  mseed=1  mae=0.095031
    cut 1:  S=0.538585  p1=0.867463  S_w=1.099593  p1_w=0.394021
    cut 2:  S=0.493823  p1=0.873886  S_w=1.018436  p1_w=0.525138
    cut 3:  S=0.489679  p1=0.865835  S_w=1.092223  p1_w=0.372130
    E_agree=7.772e-16  train_s=25.90  froE=4.2419
    saved ckpts\L0.75_b0.03_d0_m1.pt

[63/64] train rule=L0.75 beta=0.03 data_seed=1 model_seed=0
  train N=8000  n_target>=0.5=4000  ymean=0.5093
    step    1/2000  loss=1.716116  train_acc=0.5000  Gmean=0.0607
    step  500/2000  loss=0.156654  train_acc=0.9922  Gmean=0.4449
    step 1000/2000  loss=0.153799  train_acc=0.9988  Gmean=0.4426
    step 1500/2000  loss=0.153338  train_acc=0.9996  Gmean=0.4415
    step 2000/2000  loss=0.151727  train_acc=0.9991  Gmean=0.4428
L0.75  beta=0.03  dseed=1  mseed=0  mae=0.086139
    cut 1:  S=0.687279  p1=0.777650  S_w=1.089335  p1_w=0.406631
    cut 2:  S=0.524564  p1=0.850150  S_w=0.859941  p1_w=0.664668
    cut 3:  S=0.687045  p1=0.776534  S_w=0.994634  p1_w=0.525472
    E_agree=7.772e-16  train_s=25.74  froE=3.2950
    saved ckpts\L0.75_b0.03_d1_m0.pt

[64/64] train rule=L0.75 beta=0.03 data_seed=1 model_seed=1
  train N=8000  n_target>=0.5=4000  ymean=0.5093
    step    1/2000  loss=1.651822  train_acc=0.5000  Gmean=0.0602
    step  500/2000  loss=0.212472  train_acc=0.9919  Gmean=0.4410
    step 1000/2000  loss=0.164607  train_acc=1.0000  Gmean=0.4385
    step 1500/2000  loss=0.151448  train_acc=1.0000  Gmean=0.4411
    step 2000/2000  loss=0.152044  train_acc=1.0000  Gmean=0.4395
L0.75  beta=0.03  dseed=1  mseed=1  mae=0.086221
    cut 1:  S=0.730081  p1=0.749539  S_w=1.069916  p1_w=0.438133
    cut 2:  S=0.470864  p1=0.872785  S_w=0.831408  p1_w=0.680549
    cut 3:  S=0.667152  p1=0.786051  S_w=1.038020  p1_w=0.489531
    E_agree=5.551e-16  train_s=25.85  froE=3.6442
    saved ckpts\L0.75_b0.03_d1_m1.pt

========== DETECTOR AUC (-S_k vs separable cut) ==========
beta=0  unweighted      AUC=1.000000  n=60 pos=12 neg=48  meanS_sep=0.155362  meanS_non=1.154153
beta=0  data-weighted   AUC=1.000000  n=60 pos=12 neg=48  meanS_sep=0.003235  meanS_non=1.104330
beta=0.03  unweighted      AUC=1.000000  n=60 pos=12 neg=48  meanS_sep=0.031218  meanS_non=0.798891
beta=0.03  data-weighted   AUC=1.000000  n=60 pos=12 neg=48  meanS_sep=0.001285  meanS_non=0.999083

========== mean S_2 vs lam (R1=0, R2=1) ==========
beta0_unw:
  lam=0.0   meanS2=0.237654  std=0.235744  n=4
  lam=0.25  meanS2=0.426796  std=0.087899  n=4
  lam=0.5   meanS2=0.980780  std=0.057317  n=4
  lam=0.75  meanS2=1.499490  std=0.231430  n=4
  lam=1.0   meanS2=1.252874  std=0.199651  n=4
beta0_w:
  lam=0.0   meanS2=0.004444  std=0.003832  n=4
  lam=0.25  meanS2=0.052769  std=0.011976  n=4
  lam=0.5   meanS2=0.369917  std=0.062109  n=4
  lam=0.75  meanS2=1.054256  std=0.025741  n=4
  lam=1.0   meanS2=1.087115  std=0.012709  n=4
beta003_unw:
  lam=0.0   meanS2=0.001806  std=0.000826  n=4
  lam=0.25  meanS2=0.048179  std=0.025715  n=4
  lam=0.5   meanS2=0.284714  std=0.067025  n=4
  lam=0.75  meanS2=0.503713  std=0.022862  n=4
  lam=1.0   meanS2=0.628373  std=0.193670  n=4
beta003_w:
  lam=0.0   meanS2=0.000987  std=0.000572  n=4
  lam=0.25  meanS2=0.045046  std=0.016782  n=4
  lam=0.5   meanS2=0.328983  std=0.032608  n=4
  lam=0.75  meanS2=0.897164  std=0.072026  n=4
  lam=1.0   meanS2=1.064914  std=0.019537  n=4

========== mean S_k by rule/cut (hard rules) ==========
beta0_unw:
  R1_cut1       meanS=1.031514  std=0.140585
  R1_cut2       meanS=0.237654  std=0.235744
  R1_cut3       meanS=1.067620  std=0.032951
  R2_cut1       meanS=1.177845  std=0.182202
  R2_cut2       meanS=1.252874  std=0.199651
  R2_cut3       meanS=1.147590  std=0.099730
  R3_cut1       meanS=0.007546  std=0.003194
  R3_cut2       meanS=1.097150  std=0.170119
  R3_cut3       meanS=1.021199  std=0.127211
  R4_cut1       meanS=1.209879  std=0.205116
  R4_cut2       meanS=2.113634  std=0.052002
  R4_cut3       meanS=0.675864  std=0.039750
  R4p_cut1      meanS=1.004882  std=0.121944
  R4p_cut2      meanS=0.220886  std=0.217736
  R4p_cut3      meanS=1.049780  std=0.007700
beta0_w:
  R1_cut1       meanS=1.090652  std=0.009895
  R1_cut2       meanS=0.004444  std=0.003832
  R1_cut3       meanS=1.091189  std=0.005846
  R2_cut1       meanS=1.063489  std=0.022196
  R2_cut2       meanS=1.087115  std=0.012709
  R2_cut3       meanS=1.075122  std=0.019959
  R3_cut1       meanS=0.000666  std=0.000211
  R3_cut2       meanS=1.098955  std=0.016144
  R3_cut3       meanS=1.087470  std=0.019031
  R4_cut1       meanS=0.911389  std=0.145479
  R4_cut2       meanS=1.941014  std=0.043519
  R4_cut3       meanS=0.622142  std=0.051793
  R4p_cut1      meanS=1.092363  std=0.008043
  R4p_cut2      meanS=0.004596  std=0.004232
  R4p_cut3      meanS=1.091061  std=0.005786
beta0.03_unw:
  R1_cut1       meanS=0.868768  std=0.000610
  R1_cut2       meanS=0.001806  std=0.000826
  R1_cut3       meanS=1.040124  std=0.000577
  R2_cut1       meanS=0.513198  std=0.096100
  R2_cut2       meanS=0.628373  std=0.193670
  R2_cut3       meanS=0.600966  std=0.165644
  R3_cut1       meanS=0.067078  std=0.059537
  R3_cut2       meanS=0.584384  std=0.040200
  R3_cut3       meanS=0.767727  std=0.017467
  R4_cut1       meanS=0.454096  std=0.058570
  R4_cut2       meanS=1.689993  std=0.221992
  R4_cut3       meanS=0.521909  std=0.142246
  R4p_cut1      meanS=0.855763  std=0.032148
  R4p_cut2      meanS=0.024768  std=0.015305
  R4p_cut3      meanS=1.061393  std=0.021651
beta0.03_w:
  R1_cut1       meanS=1.090949  std=0.005667
  R1_cut2       meanS=0.000987  std=0.000572
  R1_cut3       meanS=1.090904  std=0.005722
  R2_cut1       meanS=0.944795  std=0.169590
  R2_cut2       meanS=1.064914  std=0.019537
  R2_cut3       meanS=1.054457  std=0.021923
  R3_cut1       meanS=0.001607  std=0.001116
  R3_cut2       meanS=0.908755  std=0.051242
  R3_cut3       meanS=1.057634  std=0.010527
  R4_cut1       meanS=0.414235  std=0.080565
  R4_cut2       meanS=1.693988  std=0.158012
  R4_cut3       meanS=0.501599  std=0.129673
  R4p_cut1      meanS=1.075886  std=0.029134
  R4p_cut2      meanS=0.001260  std=0.000579
  R4p_cut3      meanS=1.090882  std=0.005607

========== R4 vs separable-cut means ==========
beta=0 unweighted: smallest_sep=0.007546  sep={'R1_cut2': 0.23765357276880053, 'R3_cut1': 0.007545837985268214, 'R4p_cut2': 0.22088615754446522}  R4={'cut1': 1.2098787819675647, 'cut2': 2.1136336258079473, 'cut3': 0.675864021202456}  R4_all_above=True  R4p_cut2=0.220886
beta=0 data-weighted: smallest_sep=0.000666  sep={'R1_cut2': 0.004443805975084728, 'R3_cut1': 0.0006660853504887191, 'R4p_cut2': 0.004596400538071846}  R4={'cut1': 0.9113888245082922, 'cut2': 1.9410141293835799, 'cut3': 0.622142223127185}  R4_all_above=True  R4p_cut2=0.004596
beta=0.03 unweighted: smallest_sep=0.001806  sep={'R1_cut2': 0.0018064411316874407, 'R3_cut1': 0.06707828180466238, 'R4p_cut2': 0.02476777743772398}  R4={'cut1': 0.4540960495020791, 'cut2': 1.6899930467924102, 'cut3': 0.5219087494750946}  R4_all_above=True  R4p_cut2=0.024768
beta=0.03 data-weighted: smallest_sep=0.000987  sep={'R1_cut2': 0.0009868541791058282, 'R3_cut1': 0.0016071550063018276, 'R4p_cut2': 0.0012598439511080925}  R4={'cut1': 0.41423467682185044, 'cut2': 1.6939884643857632, 'cut3': 0.5015990833687878}  R4_all_above=True  R4p_cut2=0.001260

TOTAL_SECONDS=1420.81
wrote structure results json
```

### g3_split.log

```
g3_split.py Parts B and C
quick=False ckpt_dir=ckpts

[1/64] R1 beta=0 dseed=0 mseed=0
  R1    beta=0 d0 m0 cut=1  mean|dG|=2.904543e-01  max|dG|=8.858193e-01  bound=3.034903e+00  viol=False  acc 1.0000->0.6675 drop=0.3325  p1=0.562106 sep=False
  R1    beta=0 d0 m0 cut=2  mean|dG|=2.372906e-02  max|dG|=1.467100e-01  bound=1.574995e+00  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.882066 sep=True
  R1    beta=0 d0 m0 cut=3  mean|dG|=2.813384e-01  max|dG|=9.806426e-01  bound=3.338831e+00  viol=False  acc 1.0000->0.6693 drop=0.3307  p1=0.470009 sep=False

[2/64] R1 beta=0 dseed=0 mseed=1
  R1    beta=0 d0 m1 cut=1  mean|dG|=2.986128e-01  max|dG|=7.799413e-01  bound=3.001850e+00  viol=False  acc 1.0000->0.5725 drop=0.4275  p1=0.551471 sep=False
  R1    beta=0 d0 m1 cut=2  mean|dG|=2.415065e-02  max|dG|=1.554588e-01  bound=1.579158e+00  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.875874 sep=True
  R1    beta=0 d0 m1 cut=3  mean|dG|=2.795886e-01  max|dG|=9.799431e-01  bound=3.279521e+00  viol=False  acc 1.0000->0.6636 drop=0.3364  p1=0.464656 sep=False

[3/64] R1 beta=0 dseed=1 mseed=0
  R1    beta=0 d1 m0 cut=1  mean|dG|=2.899567e-01  max|dG|=9.639520e-01  bound=2.845616e+00  viol=False  acc 1.0000->0.6674 drop=0.3326  p1=0.657862 sep=False
  R1    beta=0 d1 m0 cut=2  mean|dG|=3.868197e-04  max|dG|=3.463720e-03  bound=6.805575e-02  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.999804 sep=True
  R1    beta=0 d1 m0 cut=3  mean|dG|=3.007113e-01  max|dG|=9.900878e-01  bound=3.440666e+00  viol=False  acc 1.0000->0.6643 drop=0.3357  p1=0.499812 sep=False

[4/64] R1 beta=0 dseed=1 mseed=1
  R1    beta=0 d1 m1 cut=1  mean|dG|=2.924141e-01  max|dG|=9.820281e-01  bound=2.830105e+00  viol=False  acc 1.0000->0.6674 drop=0.3326  p1=0.665794 sep=False
  R1    beta=0 d1 m1 cut=2  mean|dG|=5.986224e-04  max|dG|=5.411631e-03  bound=7.935223e-02  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.999737 sep=True
  R1    beta=0 d1 m1 cut=3  mean|dG|=2.975974e-01  max|dG|=9.903739e-01  bound=3.462581e+00  viol=False  acc 1.0000->0.6643 drop=0.3357  p1=0.499724 sep=False

[5/64] R1 beta=0.03 dseed=0 mseed=0
  R1    beta=0.03 d0 m0 cut=1  mean|dG|=2.796027e-01  max|dG|=9.781494e-01  bound=2.828499e+00  viol=False  acc 1.0000->0.6679 drop=0.3321  p1=0.666516 sep=False
  R1    beta=0.03 d0 m0 cut=2  mean|dG|=9.141970e-04  max|dG|=7.102644e-03  bound=6.258762e-02  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.999837 sep=True
  R1    beta=0.03 d0 m0 cut=3  mean|dG|=2.783536e-01  max|dG|=9.782649e-01  bound=3.463362e+00  viol=False  acc 1.0000->0.6636 drop=0.3364  p1=0.500013 sep=False

[6/64] R1 beta=0.03 dseed=0 mseed=1
  R1    beta=0.03 d0 m1 cut=1  mean|dG|=2.758644e-01  max|dG|=9.707305e-01  bound=2.828592e+00  viol=False  acc 1.0000->0.6643 drop=0.3357  p1=0.666539 sep=False
  R1    beta=0.03 d0 m1 cut=2  mean|dG|=4.687716e-04  max|dG|=3.563395e-03  bound=7.238018e-02  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.999782 sep=True
  R1    beta=0.03 d0 m1 cut=3  mean|dG|=2.812579e-01  max|dG|=9.863540e-01  bound=3.463675e+00  viol=False  acc 1.0000->0.6693 drop=0.3307  p1=0.499990 sep=False

[7/64] R1 beta=0.03 dseed=1 mseed=0
  R1    beta=0.03 d1 m0 cut=1  mean|dG|=2.923897e-01  max|dG|=9.820444e-01  bound=2.827797e+00  viol=False  acc 1.0000->0.6674 drop=0.3326  p1=0.666799 sep=False
  R1    beta=0.03 d1 m0 cut=2  mean|dG|=3.168942e-04  max|dG|=2.391535e-03  bound=3.253331e-02  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.999956 sep=True
  R1    beta=0.03 d1 m0 cut=3  mean|dG|=2.971801e-01  max|dG|=9.897417e-01  bound=3.462657e+00  viol=False  acc 1.0000->0.6643 drop=0.3357  p1=0.500392 sep=False

[8/64] R1 beta=0.03 dseed=1 mseed=1
  R1    beta=0.03 d1 m1 cut=1  mean|dG|=2.910936e-01  max|dG|=9.831508e-01  bound=2.823566e+00  viol=False  acc 1.0000->0.6674 drop=0.3326  p1=0.666747 sep=False
  R1    beta=0.03 d1 m1 cut=2  mean|dG|=7.177425e-04  max|dG|=4.838835e-03  bound=7.985668e-02  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.999733 sep=True
  R1    beta=0.03 d1 m1 cut=3  mean|dG|=2.754929e-01  max|dG|=9.946085e-01  bound=3.463826e+00  viol=False  acc 1.0000->0.6735 drop=0.3265  p1=0.498478 sep=False

[9/64] R2 beta=0 dseed=0 mseed=0
  R2    beta=0 d0 m0 cut=1  mean|dG|=2.735406e-01  max|dG|=7.489305e-01  bound=2.720425e+00  viol=False  acc 1.0000->0.5122 drop=0.4878  p1=0.534701 sep=False
  R2    beta=0 d0 m0 cut=2  mean|dG|=2.891182e-01  max|dG|=9.881359e-01  bound=3.232731e+00  viol=False  acc 1.0000->0.6640 drop=0.3360  p1=0.342952 sep=False
  R2    beta=0 d0 m0 cut=3  mean|dG|=3.032532e-01  max|dG|=9.687788e-01  bound=3.024600e+00  viol=False  acc 1.0000->0.6640 drop=0.3360  p1=0.424833 sep=False
  C R2 beta=0 d0 m0 r=1  unw mean=2.891182e-01 max=9.881359e-01  w mean=2.860061e-01 max=9.739936e-01  w_better=True
  C R2 beta=0 d0 m0 r=2  unw mean=1.485367e-01 max=9.881307e-01  w mean=1.369018e-01 max=9.739693e-01  w_better=True
  C R2 beta=0 d0 m0 r=4  unw mean=3.755275e-04 max=4.625260e-03  w mean=1.961298e-04 max=4.666082e-03  w_better=True

[10/64] R2 beta=0 dseed=0 mseed=1
  R2    beta=0 d0 m1 cut=1  mean|dG|=2.876674e-01  max|dG|=9.718893e-01  bound=3.191927e+00  viol=False  acc 1.0000->0.6640 drop=0.3360  p1=0.432015 sep=False
  R2    beta=0 d0 m1 cut=2  mean|dG|=2.932117e-01  max|dG|=9.822582e-01  bound=3.248618e+00  viol=False  acc 1.0000->0.6640 drop=0.3360  p1=0.411661 sep=False
  R2    beta=0 d0 m1 cut=3  mean|dG|=2.955178e-01  max|dG|=9.722240e-01  bound=3.170575e+00  viol=False  acc 1.0000->0.6640 drop=0.3360  p1=0.439589 sep=False
  C R2 beta=0 d0 m1 r=1  unw mean=2.932117e-01 max=9.822582e-01  w mean=2.875278e-01 max=9.854617e-01  w_better=True
  C R2 beta=0 d0 m1 r=2  unw mean=1.514371e-01 max=9.796665e-01  w mean=1.374092e-01 max=9.852656e-01  w_better=True
  C R2 beta=0 d0 m1 r=4  unw mean=2.572774e-04 max=4.242241e-03  w mean=5.176730e-05 max=1.931331e-03  w_better=True

[11/64] R2 beta=0 dseed=1 mseed=0
  R2    beta=0 d1 m0 cut=1  mean|dG|=2.849093e-01  max|dG|=7.960675e-01  bound=2.240396e+00  viol=False  acc 1.0000->0.6382 drop=0.3618  p1=0.680947 sep=False
  R2    beta=0 d1 m0 cut=2  mean|dG|=3.022649e-01  max|dG|=9.890747e-01  bound=2.787856e+00  viol=False  acc 1.0000->0.6727 drop=0.3273  p1=0.505969 sep=False
  R2    beta=0 d1 m0 cut=3  mean|dG|=2.939377e-01  max|dG|=9.660510e-01  bound=2.752347e+00  viol=False  acc 1.0000->0.6727 drop=0.3273  p1=0.518474 sep=False
  C R2 beta=0 d1 m0 r=1  unw mean=3.022649e-01 max=9.890747e-01  w mean=2.852904e-01 max=9.815185e-01  w_better=True
  C R2 beta=0 d1 m0 r=2  unw mean=1.457581e-01 max=9.661178e-01  w mean=1.396939e-01 max=9.815180e-01  w_better=True
  C R2 beta=0 d1 m0 r=4  unw mean=8.329850e-05 max=9.633567e-04  w mean=3.014483e-05 max=1.033135e-03  w_better=True

[12/64] R2 beta=0 dseed=1 mseed=1
  R2    beta=0 d1 m1 cut=1  mean|dG|=2.696404e-01  max|dG|=8.087146e-01  bound=2.770755e+00  viol=False  acc 1.0000->0.6656 drop=0.3344  p1=0.493268 sep=False
  R2    beta=0 d1 m1 cut=2  mean|dG|=3.058446e-01  max|dG|=9.775220e-01  bound=2.962697e+00  viol=False  acc 1.0000->0.6727 drop=0.3273  p1=0.420629 sep=False
  R2    beta=0 d1 m1 cut=3  mean|dG|=2.956109e-01  max|dG|=9.649653e-01  bound=2.928000e+00  viol=False  acc 1.0000->0.6725 drop=0.3275  p1=0.434120 sep=False
  C R2 beta=0 d1 m1 r=1  unw mean=3.058446e-01 max=9.775220e-01  w mean=2.886393e-01 max=9.886910e-01  w_better=True
  C R2 beta=0 d1 m1 r=2  unw mean=1.616306e-01 max=7.303850e-01  w mean=1.429841e-01 max=9.869473e-01  w_better=True
  C R2 beta=0 d1 m1 r=4  unw mean=3.273649e-04 max=2.809780e-03  w mean=6.836978e-05 max=1.971139e-03  w_better=True

[13/64] R2 beta=0.03 dseed=0 mseed=0
  R2    beta=0.03 d0 m0 cut=1  mean|dG|=2.381054e-01  max|dG|=8.799801e-01  bound=1.316850e+00  viol=False  acc 0.9952->0.6573 drop=0.3380  p1=0.785754 sep=False
  R2    beta=0.03 d0 m0 cut=2  mean|dG|=2.692754e-01  max|dG|=9.863560e-01  bound=1.443262e+00  viol=False  acc 0.9952->0.6593 drop=0.3360  p1=0.742646 sep=False
  R2    beta=0.03 d0 m0 cut=3  mean|dG|=2.692236e-01  max|dG|=9.860989e-01  bound=1.443243e+00  viol=False  acc 0.9952->0.6593 drop=0.3360  p1=0.742653 sep=False
  C R2 beta=0.03 d0 m0 r=1  unw mean=2.692754e-01 max=9.863560e-01  w mean=2.692766e-01 max=9.863522e-01  w_better=False
  C R2 beta=0.03 d0 m0 r=2  unw mean=1.312792e-01 max=9.095620e-01  w mean=1.278661e-01 max=9.672473e-01  w_better=True
  C R2 beta=0.03 d0 m0 r=4  unw mean=6.994233e-05 max=2.439037e-03  w mean=2.375276e-05 max=1.092811e-03  w_better=True

[14/64] R2 beta=0.03 dseed=0 mseed=1
  R2    beta=0.03 d0 m1 cut=1  mean|dG|=2.681809e-01  max|dG|=9.675427e-01  bound=1.463987e+00  viol=False  acc 1.0000->0.6693 drop=0.3307  p1=0.881852 sep=False
  R2    beta=0.03 d0 m1 cut=2  mean|dG|=2.684323e-01  max|dG|=9.678943e-01  bound=1.464095e+00  viol=False  acc 1.0000->0.6693 drop=0.3307  p1=0.881834 sep=False
  R2    beta=0.03 d0 m1 cut=3  mean|dG|=2.681734e-01  max|dG|=9.675218e-01  bound=1.463812e+00  viol=False  acc 1.0000->0.6693 drop=0.3307  p1=0.881880 sep=False
  C R2 beta=0.03 d0 m1 r=1  unw mean=2.684323e-01 max=9.678943e-01  w mean=2.686357e-01 max=9.676990e-01  w_better=False
  C R2 beta=0.03 d0 m1 r=2  unw mean=1.401209e-01 max=9.365156e-01  w mean=1.286117e-01 max=9.676978e-01  w_better=True
  C R2 beta=0.03 d0 m1 r=4  unw mean=3.807427e-05 max=4.947683e-04  w mean=2.001649e-05 max=3.701074e-04  w_better=True

[15/64] R2 beta=0.03 dseed=1 mseed=0
  R2    beta=0.03 d1 m0 cut=1  mean|dG|=2.929159e-01  max|dG|=9.846519e-01  bound=1.433713e+00  viol=False  acc 1.0000->0.6727 drop=0.3273  p1=0.886128 sep=False
  R2    beta=0.03 d1 m0 cut=2  mean|dG|=2.934239e-01  max|dG|=9.860441e-01  bound=1.433706e+00  viol=False  acc 1.0000->0.6727 drop=0.3273  p1=0.886129 sep=False
  R2    beta=0.03 d1 m0 cut=3  mean|dG|=2.868290e-01  max|dG|=9.455143e-01  bound=1.418277e+00  viol=False  acc 1.0000->0.6727 drop=0.3273  p1=0.888567 sep=False
  C R2 beta=0.03 d1 m0 r=1  unw mean=2.934239e-01 max=9.860441e-01  w mean=2.834350e-01 max=9.816166e-01  w_better=True
  C R2 beta=0.03 d1 m0 r=2  unw mean=1.535745e-01 max=9.860406e-01  w mean=1.435568e-01 max=9.816166e-01  w_better=True
  C R2 beta=0.03 d1 m0 r=4  unw mean=2.481279e-05 max=9.121942e-04  w mean=1.517667e-05 max=4.220457e-04  w_better=True

[16/64] R2 beta=0.03 dseed=1 mseed=1
  R2    beta=0.03 d1 m1 cut=1  mean|dG|=1.877193e-01  max|dG|=7.386920e-01  bound=1.420893e+00  viol=False  acc 0.9879->0.7143 drop=0.2736  p1=0.859527 sep=False
  R2    beta=0.03 d1 m1 cut=2  mean|dG|=2.962209e-01  max|dG|=9.846116e-01  bound=2.353809e+00  viol=False  acc 0.9879->0.6492 drop=0.3386  p1=0.614511 sep=False
  R2    beta=0.03 d1 m1 cut=3  mean|dG|=3.035360e-01  max|dG|=9.659700e-01  bound=2.054699e+00  viol=False  acc 0.9879->0.6713 drop=0.3166  p1=0.706258 sep=False
  C R2 beta=0.03 d1 m1 r=1  unw mean=2.962209e-01 max=9.846116e-01  w mean=2.947617e-01 max=9.846061e-01  w_better=True
  C R2 beta=0.03 d1 m1 r=2  unw mean=1.566312e-01 max=9.846115e-01  w mean=1.395832e-01 max=9.764279e-01  w_better=True
  C R2 beta=0.03 d1 m1 r=4  unw mean=1.285862e-04 max=1.746972e-03  w mean=2.776612e-05 max=1.223744e-03  w_better=True

[17/64] R3 beta=0 dseed=0 mseed=0
  R3    beta=0 d0 m0 cut=1  mean|dG|=5.817677e-04  max|dG|=6.484058e-03  bound=1.167010e-01  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.999054 sep=True
  R3    beta=0 d0 m0 cut=2  mean|dG|=2.654408e-01  max|dG|=7.959512e-01  bound=2.367837e+00  viol=False  acc 1.0000->0.6599 drop=0.3401  p1=0.610688 sep=False
  R3    beta=0 d0 m0 cut=3  mean|dG|=2.893346e-01  max|dG|=9.793218e-01  bound=2.604792e+00  viol=False  acc 1.0000->0.6623 drop=0.3377  p1=0.528870 sep=False

[18/64] R3 beta=0 dseed=0 mseed=1
  R3    beta=0 d0 m1 cut=1  mean|dG|=6.148485e-04  max|dG|=8.658309e-03  bound=1.538011e-01  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.998712 sep=True
  R3    beta=0 d0 m1 cut=2  mean|dG|=2.897484e-01  max|dG|=9.417557e-01  bound=3.154670e+00  viol=False  acc 1.0000->0.6623 drop=0.3377  p1=0.457923 sep=False
  R3    beta=0 d0 m1 cut=3  mean|dG|=2.970173e-01  max|dG|=9.141507e-01  bound=3.117221e+00  viol=False  acc 1.0000->0.6623 drop=0.3377  p1=0.470716 sep=False

[19/64] R3 beta=0 dseed=1 mseed=0
  R3    beta=0 d1 m0 cut=1  mean|dG|=2.532732e-04  max|dG|=2.139244e-03  bound=1.447858e-01  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.999052 sep=True
  R3    beta=0 d1 m0 cut=2  mean|dG|=3.038000e-01  max|dG|=9.797117e-01  bound=2.882680e+00  viol=False  acc 1.0000->0.6706 drop=0.3294  p1=0.624297 sep=False
  R3    beta=0 d1 m0 cut=3  mean|dG|=2.988547e-01  max|dG|=9.644573e-01  bound=2.863650e+00  viol=False  acc 1.0000->0.6706 drop=0.3294  p1=0.629241 sep=False

[20/64] R3 beta=0 dseed=1 mseed=1
  R3    beta=0 d1 m1 cut=1  mean|dG|=1.269525e-04  max|dG|=2.414726e-03  bound=7.298574e-02  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.999777 sep=True
  R3    beta=0 d1 m1 cut=2  mean|dG|=3.015085e-01  max|dG|=9.755523e-01  bound=2.824836e+00  viol=False  acc 1.0000->0.6706 drop=0.3294  p1=0.666651 sep=False
  R3    beta=0 d1 m1 cut=3  mean|dG|=2.968650e-01  max|dG|=9.635555e-01  bound=2.798032e+00  viol=False  acc 1.0000->0.6706 drop=0.3294  p1=0.672947 sep=False

[21/64] R3 beta=0.03 dseed=0 mseed=0
  R3    beta=0.03 d0 m0 cut=1  mean|dG|=6.611390e-04  max|dG|=5.865911e-03  bound=4.832614e-02  viol=False  acc 0.9935->0.9935 drop=0.0000  p1=0.999858 sep=True
  R3    beta=0.03 d0 m0 cut=2  mean|dG|=2.265561e-01  max|dG|=9.265573e-01  bound=1.752518e+00  viol=False  acc 0.9935->0.6556 drop=0.3379  p1=0.813083 sep=False
  R3    beta=0.03 d0 m0 cut=3  mean|dG|=2.874144e-01  max|dG|=9.780137e-01  bound=2.135365e+00  viol=False  acc 0.9935->0.6558 drop=0.3377  p1=0.722497 sep=False

[22/64] R3 beta=0.03 dseed=0 mseed=1
  R3    beta=0.03 d0 m1 cut=1  mean|dG|=2.371221e-02  max|dG|=1.099112e-01  bound=3.750291e-01  viol=False  acc 0.9940->0.9939 drop=0.0001  p1=0.990277 sep=True
  R3    beta=0.03 d0 m1 cut=2  mean|dG|=2.099286e-01  max|dG|=9.458583e-01  bound=1.499770e+00  viol=False  acc 0.9940->0.6717 drop=0.3223  p1=0.844505 sep=False
  R3    beta=0.03 d0 m1 cut=3  mean|dG|=2.662177e-01  max|dG|=9.652062e-01  bound=1.982987e+00  viol=False  acc 0.9940->0.6704 drop=0.3236  p1=0.728163 sep=False

[23/64] R3 beta=0.03 dseed=1 mseed=0
  R3    beta=0.03 d1 m0 cut=1  mean|dG|=2.853975e-02  max|dG|=9.226618e-02  bound=3.417990e-01  viol=False  acc 0.9956->0.9956 drop=0.0000  p1=0.991861 sep=True
  R3    beta=0.03 d1 m0 cut=2  mean|dG|=2.336970e-01  max|dG|=9.164175e-01  bound=1.523360e+00  viol=False  acc 0.9956->0.6606 drop=0.3350  p1=0.838333 sep=False
  R3    beta=0.03 d1 m0 cut=3  mean|dG|=2.880821e-01  max|dG|=9.865253e-01  bound=2.000238e+00  viol=False  acc 0.9956->0.6604 drop=0.3352  p1=0.721272 sep=False

[24/64] R3 beta=0.03 dseed=1 mseed=1
  R3    beta=0.03 d1 m1 cut=1  mean|dG|=6.411098e-02  max|dG|=2.583124e-01  bound=6.977875e-01  viol=False  acc 1.0000->0.9848 drop=0.0152  p1=0.961313 sep=True
  R3    beta=0.03 d1 m1 cut=2  mean|dG|=2.527666e-01  max|dG|=9.567021e-01  bound=1.530212e+00  viol=False  acc 1.0000->0.6576 drop=0.3424  p1=0.813952 sep=False
  R3    beta=0.03 d1 m1 cut=3  mean|dG|=2.811349e-01  max|dG|=9.633102e-01  bound=1.764649e+00  viol=False  acc 1.0000->0.6630 drop=0.3370  p1=0.752578 sep=False

[25/64] R4 beta=0 dseed=0 mseed=0
  R4    beta=0 d0 m0 cut=1  mean|dG|=1.359743e-01  max|dG|=3.816384e-01  bound=3.146912e+00  viol=False  acc 0.9353->0.6119 drop=0.3234  p1=0.550443 sep=False
  R4    beta=0 d0 m0 cut=2  mean|dG|=3.056578e-01  max|dG|=6.252618e-01  bound=3.989459e+00  viol=False  acc 0.9353->0.5495 drop=0.3858  p1=0.277491 sep=False
  R4    beta=0 d0 m0 cut=3  mean|dG|=1.311265e-01  max|dG|=5.188231e-01  bound=2.727557e+00  viol=False  acc 0.9353->0.5960 drop=0.3393  p1=0.662275 sep=False
  C R4 beta=0 d0 m0 r=1  unw mean=3.056578e-01 max=6.252618e-01  w mean=3.059350e-01 max=6.692610e-01  w_better=False
  C R4 beta=0 d0 m0 r=2  unw mean=2.382613e-01 max=5.629599e-01  w mean=2.232729e-01 max=6.223021e-01  w_better=True
  C R4 beta=0 d0 m0 r=4  unw mean=7.880014e-02 max=2.925660e-01  w mean=7.480585e-02 max=3.322827e-01  w_better=True

[26/64] R4 beta=0 dseed=0 mseed=1
  R4    beta=0 d0 m1 cut=1  mean|dG|=9.627055e-02  max|dG|=4.643684e-01  bound=2.589628e+00  viol=False  acc 0.8898->0.7090 drop=0.1808  p1=0.696653 sep=False
  R4    beta=0 d0 m1 cut=2  mean|dG|=2.972775e-01  max|dG|=7.090486e-01  bound=3.982850e+00  viol=False  acc 0.8898->0.5000 drop=0.3898  p1=0.282449 sep=False
  R4    beta=0 d0 m1 cut=3  mean|dG|=9.865335e-02  max|dG|=4.670930e-01  bound=2.510418e+00  viol=False  acc 0.8898->0.6816 drop=0.2081  p1=0.714926 sep=False
  C R4 beta=0 d0 m1 r=1  unw mean=2.972775e-01 max=7.090486e-01  w mean=2.895617e-01 max=8.869642e-01  w_better=True
  C R4 beta=0 d0 m1 r=2  unw mean=1.665957e-01 max=6.878806e-01  w mean=1.516194e-01 max=8.702850e-01  w_better=True
  C R4 beta=0 d0 m1 r=4  unw mean=4.542214e-02 max=2.073984e-01  w mean=3.522579e-02 max=2.521212e-01  w_better=True

[27/64] R4 beta=0 dseed=1 mseed=0
  R4    beta=0 d1 m0 cut=1  mean|dG|=1.794295e-01  max|dG|=8.521564e-01  bound=3.259894e+00  viol=False  acc 0.9147->0.7079 drop=0.2069  p1=0.430465 sep=False
  R4    beta=0 d1 m0 cut=2  mean|dG|=2.976244e-01  max|dG|=6.879229e-01  bound=3.644049e+00  viol=False  acc 0.9147->0.5675 drop=0.3472  p1=0.288324 sep=False
  R4    beta=0 d1 m0 cut=3  mean|dG|=1.776214e-01  max|dG|=9.250535e-01  bound=2.853111e+00  viol=False  acc 0.9147->0.7530 drop=0.1617  p1=0.563734 sep=False
  C R4 beta=0 d1 m0 r=1  unw mean=2.976244e-01 max=6.879229e-01  w mean=2.947667e-01 max=6.888204e-01  w_better=True
  C R4 beta=0 d1 m0 r=2  unw mean=2.303234e-01 max=6.729604e-01  w mean=2.202521e-01 max=6.863921e-01  w_better=True
  C R4 beta=0 d1 m0 r=4  unw mean=6.388733e-02 max=2.302073e-01  w mean=6.686577e-02 max=2.623559e-01  w_better=False

[28/64] R4 beta=0 dseed=1 mseed=1
  R4    beta=0 d1 m1 cut=1  mean|dG|=1.700308e-01  max|dG|=4.765228e-01  bound=4.011016e+00  viol=False  acc 0.9265->0.5052 drop=0.4213  p1=0.480193 sep=False
  R4    beta=0 d1 m1 cut=2  mean|dG|=3.138307e-01  max|dG|=6.781136e-01  bound=4.896745e+00  viol=False  acc 0.9265->0.5000 drop=0.4265  p1=0.225274 sep=False
  R4    beta=0 d1 m1 cut=3  mean|dG|=1.650156e-01  max|dG|=5.773178e-01  bound=3.601576e+00  viol=False  acc 0.9265->0.5106 drop=0.4159  p1=0.580900 sep=False
  C R4 beta=0 d1 m1 r=1  unw mean=3.138307e-01 max=6.781136e-01  w mean=2.892372e-01 max=9.131203e-01  w_better=True
  C R4 beta=0 d1 m1 r=2  unw mean=2.371687e-01 max=6.681751e-01  w mean=2.211647e-01 max=7.970802e-01  w_better=True
  C R4 beta=0 d1 m1 r=4  unw mean=9.571863e-02 max=3.272299e-01  w mean=8.168099e-02 max=6.012880e-01  w_better=True

[29/64] R4 beta=0.03 dseed=0 mseed=0
  R4    beta=0.03 d0 m0 cut=1  mean|dG|=7.631658e-03  max|dG|=5.824610e-02  bound=1.776285e+00  viol=False  acc 0.8724->0.8726 drop=-0.0002  p1=0.884176 sep=False
  R4    beta=0.03 d0 m0 cut=2  mean|dG|=2.883964e-01  max|dG|=7.947247e-01  bound=4.364385e+00  viol=False  acc 0.8724->0.6295 drop=0.2429  p1=0.300774 sep=False
  R4    beta=0.03 d0 m0 cut=3  mean|dG|=1.592422e-02  max|dG|=1.059324e-01  bound=1.600771e+00  viol=False  acc 0.8724->0.8739 drop=-0.0015  p1=0.905935 sep=False
  C R4 beta=0.03 d0 m0 r=1  unw mean=2.883964e-01 max=7.947247e-01  w mean=3.387364e-01 max=6.757375e-01  w_better=False
  C R4 beta=0.03 d0 m0 r=2  unw mean=1.477503e-01 max=7.848801e-01  w mean=1.752082e-01 max=6.180095e-01  w_better=False
  C R4 beta=0.03 d0 m0 r=4  unw mean=6.965777e-03 max=5.909216e-02  w mean=6.909596e-03 max=5.850589e-02  w_better=True

[30/64] R4 beta=0.03 dseed=0 mseed=1
  R4    beta=0.03 d0 m1 cut=1  mean|dG|=5.638473e-02  max|dG|=2.846919e-01  bound=1.723034e+00  viol=False  acc 0.9069->0.8077 drop=0.0991  p1=0.864510 sep=False
  R4    beta=0.03 d0 m1 cut=2  mean|dG|=2.929614e-01  max|dG|=8.061177e-01  bound=3.931401e+00  viol=False  acc 0.9069->0.6035 drop=0.3034  p1=0.294635 sep=False
  R4    beta=0.03 d0 m1 cut=3  mean|dG|=6.162721e-02  max|dG|=3.302910e-01  bound=1.679557e+00  viol=False  acc 0.9069->0.7931 drop=0.1138  p1=0.871262 sep=False
  C R4 beta=0.03 d0 m1 r=1  unw mean=2.929614e-01 max=8.061177e-01  w mean=3.022573e-01 max=7.942347e-01  w_better=False
  C R4 beta=0.03 d0 m1 r=2  unw mean=1.725341e-01 max=8.056344e-01  w mean=1.788389e-01 max=7.906154e-01  w_better=False
  C R4 beta=0.03 d0 m1 r=4  unw mean=5.745938e-02 max=3.190679e-01  w mean=5.900929e-02 max=3.183638e-01  w_better=False

[31/64] R4 beta=0.03 dseed=1 mseed=0
  R4    beta=0.03 d1 m0 cut=1  mean|dG|=6.784194e-02  max|dG|=2.807580e-01  bound=1.845519e+00  viol=False  acc 0.9133->0.8766 drop=0.0366  p1=0.840321 sep=False
  R4    beta=0.03 d1 m0 cut=2  mean|dG|=2.944969e-01  max|dG|=8.801607e-01  bound=3.809913e+00  viol=False  acc 0.9133->0.6136 drop=0.2996  p1=0.319480 sep=False
  R4    beta=0.03 d1 m0 cut=3  mean|dG|=6.404370e-02  max|dG|=3.442034e-01  bound=1.763757e+00  viol=False  acc 0.9133->0.8500 drop=0.0633  p1=0.854156 sep=False
  C R4 beta=0.03 d1 m0 r=1  unw mean=2.944969e-01 max=8.801607e-01  w mean=3.181379e-01 max=8.095146e-01  w_better=False
  C R4 beta=0.03 d1 m0 r=2  unw mean=1.892256e-01 max=7.870055e-01  w mean=1.933886e-01 max=6.963034e-01  w_better=False
  C R4 beta=0.03 d1 m0 r=4  unw mean=5.618852e-02 max=2.740201e-01  w mean=4.804248e-02 max=3.579092e-01  w_better=True

[32/64] R4 beta=0.03 dseed=1 mseed=1
  R4    beta=0.03 d1 m1 cut=1  mean|dG|=1.094508e-01  max|dG|=7.174271e-01  bound=1.715340e+00  viol=False  acc 0.9216->0.7739 drop=0.1478  p1=0.855898 sep=False
  R4    beta=0.03 d1 m1 cut=2  mean|dG|=2.505332e-01  max|dG|=7.891469e-01  bound=2.840816e+00  viol=False  acc 0.9216->0.5767 drop=0.3449  p1=0.604766 sep=False
  R4    beta=0.03 d1 m1 cut=3  mean|dG|=1.179648e-01  max|dG|=7.174035e-01  bound=2.257401e+00  viol=False  acc 0.9216->0.7768 drop=0.1449  p1=0.750434 sep=False
  C R4 beta=0.03 d1 m1 r=1  unw mean=2.505332e-01 max=7.891469e-01  w mean=2.512983e-01 max=7.282317e-01  w_better=False
  C R4 beta=0.03 d1 m1 r=2  unw mean=1.595281e-01 max=7.171859e-01  w mean=1.561344e-01 max=7.171440e-01  w_better=True
  C R4 beta=0.03 d1 m1 r=4  unw mean=5.464898e-02 max=5.106353e-01  w mean=5.260488e-02 max=5.370566e-01  w_better=True

[33/64] R4p beta=0 dseed=0 mseed=0
  R4p   beta=0 d0 m0 cut=1  mean|dG|=2.945906e-01  max|dG|=8.919756e-01  bound=2.924524e+00  viol=False  acc 1.0000->0.6639 drop=0.3361  p1=0.594039 sep=False
  R4p   beta=0 d0 m0 cut=2  mean|dG|=1.898826e-02  max|dG|=1.313811e-01  bound=1.542251e+00  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.887102 sep=True
  R4p   beta=0 d0 m0 cut=3  mean|dG|=2.821406e-01  max|dG|=9.792839e-01  bound=3.336118e+00  viol=False  acc 1.0000->0.6693 drop=0.3307  p1=0.471729 sep=False

[34/64] R4p beta=0 dseed=0 mseed=1
  R4p   beta=0 d0 m1 cut=1  mean|dG|=2.906418e-01  max|dG|=8.803933e-01  bound=3.086444e+00  viol=False  acc 1.0000->0.6639 drop=0.3361  p1=0.544926 sep=False
  R4p   beta=0 d0 m1 cut=2  mean|dG|=2.702092e-02  max|dG|=1.611862e-01  bound=1.567160e+00  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.882675 sep=True
  R4p   beta=0 d0 m1 cut=3  mean|dG|=2.808852e-01  max|dG|=9.780374e-01  bound=3.313259e+00  viol=False  acc 1.0000->0.6614 drop=0.3386  p1=0.475584 sep=False

[35/64] R4p beta=0 dseed=1 mseed=0
  R4p   beta=0 d1 m0 cut=1  mean|dG|=2.921650e-01  max|dG|=9.772536e-01  bound=2.828427e+00  viol=False  acc 1.0000->0.6661 drop=0.3339  p1=0.654746 sep=False
  R4p   beta=0 d1 m0 cut=2  mean|dG|=2.235751e-04  max|dG|=1.564275e-03  bound=4.069086e-02  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.999929 sep=True
  R4p   beta=0 d1 m0 cut=3  mean|dG|=3.001386e-01  max|dG|=9.846641e-01  bound=3.403536e+00  viol=False  acc 1.0000->0.6626 drop=0.3374  p1=0.500070 sep=False

[36/64] R4p beta=0 dseed=1 mseed=1
  R4p   beta=0 d1 m1 cut=1  mean|dG|=2.926647e-01  max|dG|=9.796329e-01  bound=2.829826e+00  viol=False  acc 1.0000->0.6661 drop=0.3339  p1=0.665611 sep=False
  R4p   beta=0 d1 m1 cut=2  mean|dG|=3.865919e-04  max|dG|=3.627593e-03  bound=1.171278e-01  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.999427 sep=True
  R4p   beta=0 d1 m1 cut=3  mean|dG|=3.003821e-01  max|dG|=9.867138e-01  bound=3.462463e+00  viol=False  acc 1.0000->0.6626 drop=0.3374  p1=0.499386 sep=False

[37/64] R4p beta=0.03 dseed=0 mseed=0
  R4p   beta=0.03 d0 m0 cut=1  mean|dG|=2.814446e-01  max|dG|=9.768593e-01  bound=2.673541e+00  viol=False  acc 1.0000->0.6647 drop=0.3353  p1=0.691096 sep=False
  R4p   beta=0.03 d0 m0 cut=2  mean|dG|=1.370932e-02  max|dG|=4.116563e-02  bound=2.684166e-01  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.996886 sep=True
  R4p   beta=0.03 d0 m0 cut=3  mean|dG|=2.805287e-01  max|dG|=9.772290e-01  bound=3.463545e+00  viol=False  acc 1.0000->0.6614 drop=0.3386  p1=0.481568 sep=False

[38/64] R4p beta=0.03 dseed=0 mseed=1
  R4p   beta=0.03 d0 m1 cut=1  mean|dG|=2.734728e-01  max|dG|=9.670221e-01  bound=2.828591e+00  viol=False  acc 1.0000->0.6679 drop=0.3321  p1=0.666525 sep=False
  R4p   beta=0.03 d0 m1 cut=2  mean|dG|=6.489997e-04  max|dG|=5.768687e-03  bound=5.515723e-02  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.999873 sep=True
  R4p   beta=0.03 d0 m1 cut=3  mean|dG|=2.747047e-01  max|dG|=9.671566e-01  bound=3.463566e+00  viol=False  acc 1.0000->0.6694 drop=0.3306  p1=0.500001 sep=False

[39/64] R4p beta=0.03 dseed=1 mseed=0
  R4p   beta=0.03 d1 m0 cut=1  mean|dG|=2.907422e-01  max|dG|=9.822175e-01  bound=2.611997e+00  viol=False  acc 1.0000->0.6661 drop=0.3339  p1=0.701133 sep=False
  R4p   beta=0.03 d1 m0 cut=2  mean|dG|=1.990618e-02  max|dG|=5.732082e-02  bound=3.680805e-01  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.994065 sep=True
  R4p   beta=0.03 d1 m0 cut=3  mean|dG|=2.757037e-01  max|dG|=9.701100e-01  bound=3.464020e+00  viol=False  acc 1.0000->0.6685 drop=0.3315  p1=0.474354 sep=False

[40/64] R4p beta=0.03 dseed=1 mseed=1
  R4p   beta=0.03 d1 m1 cut=1  mean|dG|=2.600046e-01  max|dG|=9.591156e-01  bound=2.233505e+00  viol=False  acc 1.0000->0.7029 drop=0.2971  p1=0.649522 sep=False
  R4p   beta=0.03 d1 m1 cut=2  mean|dG|=8.637654e-03  max|dG|=3.908265e-02  bound=2.944989e-01  viol=False  acc 1.0000->0.9999 drop=0.0001  p1=0.993907 sep=True
  R4p   beta=0.03 d1 m1 cut=3  mean|dG|=2.851018e-01  max|dG|=9.830064e-01  bound=3.026779e+00  viol=False  acc 1.0000->0.6689 drop=0.3311  p1=0.356352 sep=False

[41/64] L0.25 beta=0 dseed=0 mseed=0
  L0.25 beta=0 d0 m0 cut=1  mean|dG|=2.689539e-01  max|dG|=8.673718e-01  bound=2.897873e+00  viol=False  acc 1.0000->0.6643 drop=0.3357  p1=0.474262 sep=False
  L0.25 beta=0 d0 m0 cut=2  mean|dG|=2.817143e-02  max|dG|=1.625068e-01  bound=1.382826e+00  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.880286 sep=False
  L0.25 beta=0 d0 m0 cut=3  mean|dG|=2.622865e-01  max|dG|=9.827918e-01  bound=2.943243e+00  viol=False  acc 1.0000->0.6693 drop=0.3307  p1=0.457671 sep=False

[42/64] L0.25 beta=0 dseed=0 mseed=1
  L0.25 beta=0 d0 m1 cut=1  mean|dG|=2.688256e-01  max|dG|=9.747979e-01  bound=2.780922e+00  viol=False  acc 1.0000->0.5927 drop=0.4073  p1=0.514261 sep=False
  L0.25 beta=0 d0 m1 cut=2  mean|dG|=3.139597e-02  max|dG|=1.740582e-01  bound=1.387804e+00  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.879029 sep=False
  L0.25 beta=0 d0 m1 cut=3  mean|dG|=2.618512e-01  max|dG|=9.764903e-01  bound=2.915164e+00  viol=False  acc 1.0000->0.6693 drop=0.3307  p1=0.466233 sep=False

[43/64] L0.25 beta=0 dseed=1 mseed=0
  L0.25 beta=0 d1 m0 cut=1  mean|dG|=2.683661e-01  max|dG|=9.836869e-01  bound=2.906176e+00  viol=False  acc 1.0000->0.6674 drop=0.3326  p1=0.616423 sep=False
  L0.25 beta=0 d1 m0 cut=2  mean|dG|=2.576568e-02  max|dG|=1.598293e-01  bound=1.190690e+00  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.935612 sep=False
  L0.25 beta=0 d1 m0 cut=3  mean|dG|=2.704237e-01  max|dG|=9.845198e-01  bound=3.219806e+00  viol=False  acc 1.0000->0.6643 drop=0.3357  p1=0.529166 sep=False

[44/64] L0.25 beta=0 dseed=1 mseed=1
  L0.25 beta=0 d1 m1 cut=1  mean|dG|=2.679006e-01  max|dG|=9.832684e-01  bound=2.499348e+00  viol=False  acc 1.0000->0.6674 drop=0.3326  p1=0.655173 sep=False
  L0.25 beta=0 d1 m1 cut=2  mean|dG|=3.684280e-02  max|dG|=2.119123e-01  bound=1.194007e+00  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.921302 sep=False
  L0.25 beta=0 d1 m1 cut=3  mean|dG|=2.704412e-01  max|dG|=9.833811e-01  bound=3.070806e+00  viol=False  acc 1.0000->0.6643 drop=0.3357  p1=0.479462 sep=False

[45/64] L0.25 beta=0.03 dseed=0 mseed=0
  L0.25 beta=0.03 d0 m0 cut=1  mean|dG|=2.564755e-01  max|dG|=9.767785e-01  bound=2.546551e+00  viol=False  acc 1.0000->0.6679 drop=0.3321  p1=0.679558 sep=False
  L0.25 beta=0.03 d0 m0 cut=2  mean|dG|=2.201177e-02  max|dG|=1.633029e-01  bound=3.403741e-01  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.994275 sep=False
  L0.25 beta=0.03 d0 m0 cut=3  mean|dG|=2.567863e-01  max|dG|=9.768190e-01  bound=3.045868e+00  viol=False  acc 1.0000->0.6693 drop=0.3307  p1=0.541576 sep=False

[46/64] L0.25 beta=0.03 dseed=0 mseed=1
  L0.25 beta=0.03 d0 m1 cut=1  mean|dG|=2.636547e-01  max|dG|=9.242903e-01  bound=2.643172e+00  viol=False  acc 1.0000->0.6635 drop=0.3365  p1=0.654865 sep=False
  L0.25 beta=0.03 d0 m1 cut=2  mean|dG|=2.072941e-02  max|dG|=1.406580e-01  bound=3.334535e-01  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.994507 sep=False
  L0.25 beta=0.03 d0 m1 cut=3  mean|dG|=2.550563e-01  max|dG|=9.635326e-01  bound=3.129106e+00  viol=False  acc 1.0000->0.6671 drop=0.3329  p1=0.516297 sep=False

[47/64] L0.25 beta=0.03 dseed=1 mseed=0
  L0.25 beta=0.03 d1 m0 cut=1  mean|dG|=2.641162e-01  max|dG|=9.827646e-01  bound=2.236012e+00  viol=False  acc 1.0000->0.6674 drop=0.3326  p1=0.694231 sep=False
  L0.25 beta=0.03 d1 m0 cut=2  mean|dG|=2.318987e-02  max|dG|=1.054423e-01  bound=2.123602e-01  viol=False  acc 1.0000->1.0000 drop=0.0000  p1=0.997242 sep=False
  L0.25 beta=0.03 d1 m0 cut=3  mean|dG|=2.702692e-01  max|dG|=9.822021e-01  bound=3.276952e+00  viol=False  acc 1.0000->0.6643 drop=0.3357  p1=0.343271 sep=False

[48/64] L0.25 beta=0.03 dseed=1 mseed=1
  L0.25 beta=0.03 d1 m1 cut=1  mean|dG|=2.208643e-01  max|dG|=9.431499e-01  bound=2.105426e+00  viol=False  acc 0.9941->0.6667 drop=0.3274  p1=0.668981 sep=False
  L0.25 beta=0.03 d1 m1 cut=2  mean|dG|=2.085634e-02  max|dG|=1.528889e-01  bound=4.429666e-01  viol=False  acc 0.9941->0.9994 drop=-0.0052  p1=0.985347 sep=False
  L0.25 beta=0.03 d1 m1 cut=3  mean|dG|=2.731028e-01  max|dG|=9.456225e-01  bound=2.916940e+00  viol=False  acc 0.9941->0.6590 drop=0.3351  p1=0.364628 sep=False

[49/64] L0.5 beta=0 dseed=0 mseed=0
  L0.5  beta=0 d0 m0 cut=1  mean|dG|=2.116708e-01  max|dG|=8.336025e-01  bound=2.802772e+00  viol=False  acc 0.7976->0.5554 drop=0.2423  p1=0.407332 sep=False
  L0.5  beta=0 d0 m0 cut=2  mean|dG|=7.395883e-02  max|dG|=4.755356e-01  bound=1.945220e+00  viol=False  acc 0.7976->0.8701 drop=-0.0725  p1=0.714521 sep=False
  L0.5  beta=0 d0 m0 cut=3  mean|dG|=2.063833e-01  max|dG|=9.777498e-01  bound=2.582652e+00  viol=False  acc 0.7976->0.6004 drop=0.1973  p1=0.496769 sep=False

[50/64] L0.5 beta=0 dseed=0 mseed=1
  L0.5  beta=0 d0 m1 cut=1  mean|dG|=2.046139e-01  max|dG|=7.390072e-01  bound=2.861666e+00  viol=False  acc 0.8023->0.5330 drop=0.2692  p1=0.426606 sep=False
  L0.5  beta=0 d0 m1 cut=2  mean|dG|=7.697279e-02  max|dG|=4.155457e-01  bound=2.032833e+00  viol=False  acc 0.8023->0.8290 drop=-0.0267  p1=0.710653 sep=False
  L0.5  beta=0 d0 m1 cut=3  mean|dG|=2.062037e-01  max|dG|=9.823896e-01  bound=2.653405e+00  viol=False  acc 0.8023->0.5979 drop=0.2044  p1=0.507028 sep=False

[51/64] L0.5 beta=0 dseed=1 mseed=0
  L0.5  beta=0 d1 m0 cut=1  mean|dG|=2.129380e-01  max|dG|=9.785249e-01  bound=3.103969e+00  viol=False  acc 0.7937->0.5959 drop=0.1979  p1=0.544829 sep=False
  L0.5  beta=0 d1 m0 cut=2  mean|dG|=7.304463e-02  max|dG|=4.457181e-01  bound=2.307565e+00  viol=False  acc 0.7937->0.9019 drop=-0.1081  p1=0.748436 sep=False
  L0.5  beta=0 d1 m0 cut=3  mean|dG|=2.153255e-01  max|dG|=9.850069e-01  bound=3.000934e+00  viol=False  acc 0.7937->0.5995 drop=0.1942  p1=0.574546 sep=False

[52/64] L0.5 beta=0 dseed=1 mseed=1
  L0.5  beta=0 d1 m1 cut=1  mean|dG|=2.142939e-01  max|dG|=9.776133e-01  bound=2.627603e+00  viol=False  acc 0.7873->0.5935 drop=0.1937  p1=0.526965 sep=False
  L0.5  beta=0 d1 m1 cut=2  mean|dG|=7.426482e-02  max|dG|=3.929548e-01  bound=1.744447e+00  viol=False  acc 0.7873->0.9666 drop=-0.1794  p1=0.791508 sep=False
  L0.5  beta=0 d1 m1 cut=3  mean|dG|=2.135573e-01  max|dG|=9.814908e-01  bound=2.585835e+00  viol=False  acc 0.7873->0.5950 drop=0.1923  p1=0.541885 sep=False

[53/64] L0.5 beta=0.03 dseed=0 mseed=0
  L0.5  beta=0.03 d0 m0 cut=1  mean|dG|=1.614390e-01  max|dG|=9.254733e-01  bound=1.664193e+00  viol=False  acc 0.7759->0.6128 drop=0.1631  p1=0.801839 sep=False
  L0.5  beta=0.03 d0 m0 cut=2  mean|dG|=7.401397e-02  max|dG|=5.639788e-01  bound=1.090902e+00  viol=False  acc 0.7759->0.7646 drop=0.0112  p1=0.914850 sep=False
  L0.5  beta=0.03 d0 m0 cut=3  mean|dG|=2.147988e-01  max|dG|=9.741664e-01  bound=2.241744e+00  viol=False  acc 0.7759->0.6014 drop=0.1745  p1=0.640430 sep=False

[54/64] L0.5 beta=0.03 dseed=0 mseed=1
  L0.5  beta=0.03 d0 m1 cut=1  mean|dG|=1.801483e-01  max|dG|=8.442222e-01  bound=1.994392e+00  viol=False  acc 0.8037->0.6302 drop=0.1735  p1=0.589386 sep=False
  L0.5  beta=0.03 d0 m1 cut=2  mean|dG|=6.116594e-02  max|dG|=3.325710e-01  bound=8.224540e-01  viol=False  acc 0.8037->0.8144 drop=-0.0106  p1=0.930171 sep=False
  L0.5  beta=0.03 d0 m1 cut=3  mean|dG|=1.813479e-01  max|dG|=9.594040e-01  bound=2.112654e+00  viol=False  acc 0.8037->0.6268 drop=0.1770  p1=0.539246 sep=False

[55/64] L0.5 beta=0.03 dseed=1 mseed=0
  L0.5  beta=0.03 d1 m0 cut=1  mean|dG|=2.094233e-01  max|dG|=9.827383e-01  bound=2.128921e+00  viol=False  acc 0.7570->0.6006 drop=0.1564  p1=0.741910 sep=False
  L0.5  beta=0.03 d1 m0 cut=2  mean|dG|=7.028948e-02  max|dG|=5.774704e-01  bound=1.067705e+00  viol=False  acc 0.7570->0.7766 drop=-0.0196  p1=0.935084 sep=False
  L0.5  beta=0.03 d1 m0 cut=3  mean|dG|=2.016870e-01  max|dG|=9.827280e-01  bound=2.679001e+00  viol=False  acc 0.7570->0.6074 drop=0.1496  p1=0.591307 sep=False

[56/64] L0.5 beta=0.03 dseed=1 mseed=1
  L0.5  beta=0.03 d1 m1 cut=1  mean|dG|=2.027694e-01  max|dG|=9.505111e-01  bound=2.164872e+00  viol=False  acc 0.7874->0.6395 drop=0.1479  p1=0.699881 sep=False
  L0.5  beta=0.03 d1 m1 cut=2  mean|dG|=7.330972e-02  max|dG|=4.260599e-01  bound=7.412587e-01  viol=False  acc 0.7874->0.9176 drop=-0.1302  p1=0.964814 sep=False
  L0.5  beta=0.03 d1 m1 cut=3  mean|dG|=2.160720e-01  max|dG|=9.840335e-01  bound=2.495992e+00  viol=False  acc 0.7874->0.6255 drop=0.1619  p1=0.601052 sep=False

[57/64] L0.75 beta=0 dseed=0 mseed=0
  L0.75 beta=0 d0 m0 cut=1  mean|dG|=2.580373e-01  max|dG|=7.443257e-01  bound=3.123360e+00  viol=False  acc 1.0000->0.5131 drop=0.4869  p1=0.384327 sep=False
  L0.75 beta=0 d0 m0 cut=2  mean|dG|=2.481284e-01  max|dG|=6.743312e-01  bound=3.178343e+00  viol=False  acc 1.0000->0.5035 drop=0.4965  p1=0.362460 sep=False
  L0.75 beta=0 d0 m0 cut=3  mean|dG|=3.098984e-01  max|dG|=9.020439e-01  bound=3.035522e+00  viol=False  acc 1.0000->0.6640 drop=0.3360  p1=0.418469 sep=False

[58/64] L0.75 beta=0 dseed=0 mseed=1
  L0.75 beta=0 d0 m1 cut=1  mean|dG|=2.895667e-01  max|dG|=8.574667e-01  bound=3.156452e+00  viol=False  acc 1.0000->0.6220 drop=0.3780  p1=0.381525 sep=False
  L0.75 beta=0 d0 m1 cut=2  mean|dG|=2.492269e-01  max|dG|=6.717808e-01  bound=3.037547e+00  viol=False  acc 1.0000->0.6564 drop=0.3436  p1=0.427244 sep=False
  L0.75 beta=0 d0 m1 cut=3  mean|dG|=2.969664e-01  max|dG|=9.705752e-01  bound=3.089392e+00  viol=False  acc 1.0000->0.6640 drop=0.3360  p1=0.407526 sep=False

[59/64] L0.75 beta=0 dseed=1 mseed=0
  L0.75 beta=0 d1 m0 cut=1  mean|dG|=3.033397e-01  max|dG|=9.719355e-01  bound=2.994945e+00  viol=False  acc 1.0000->0.6727 drop=0.3273  p1=0.583093 sep=False
  L0.75 beta=0 d1 m0 cut=2  mean|dG|=2.852363e-01  max|dG|=9.037312e-01  bound=2.919665e+00  viol=False  acc 1.0000->0.6727 drop=0.3273  p1=0.603788 sep=False
  L0.75 beta=0 d1 m0 cut=3  mean|dG|=2.971629e-01  max|dG|=9.571264e-01  bound=2.754057e+00  viol=False  acc 1.0000->0.6727 drop=0.3273  p1=0.647461 sep=False

[60/64] L0.75 beta=0 dseed=1 mseed=1
  L0.75 beta=0 d1 m1 cut=1  mean|dG|=3.035328e-01  max|dG|=9.792298e-01  bound=3.017575e+00  viol=False  acc 1.0000->0.6727 drop=0.3273  p1=0.587337 sep=False
  L0.75 beta=0 d1 m1 cut=2  mean|dG|=2.876189e-01  max|dG|=9.229048e-01  bound=2.904978e+00  viol=False  acc 1.0000->0.6727 drop=0.3273  p1=0.617558 sep=False
  L0.75 beta=0 d1 m1 cut=3  mean|dG|=2.987455e-01  max|dG|=9.571937e-01  bound=2.765051e+00  viol=False  acc 1.0000->0.6727 drop=0.3273  p1=0.653514 sep=False

[61/64] L0.75 beta=0.03 dseed=0 mseed=0
  L0.75 beta=0.03 d0 m0 cut=1  mean|dG|=2.739925e-01  max|dG|=9.840948e-01  bound=1.554438e+00  viol=False  acc 1.0000->0.6640 drop=0.3360  p1=0.779604 sep=False
  L0.75 beta=0.03 d0 m0 cut=2  mean|dG|=2.333990e-01  max|dG|=8.305907e-01  bound=1.274537e+00  viol=False  acc 1.0000->0.6640 drop=0.3360  p1=0.851829 sep=False
  L0.75 beta=0.03 d0 m0 cut=3  mean|dG|=2.737229e-01  max|dG|=9.836334e-01  bound=1.628160e+00  viol=False  acc 1.0000->0.6640 drop=0.3360  p1=0.758202 sep=False

[62/64] L0.75 beta=0.03 dseed=0 mseed=1
  L0.75 beta=0.03 d0 m1 cut=1  mean|dG|=2.692781e-01  max|dG|=9.685754e-01  bound=1.544302e+00  viol=False  acc 1.0000->0.6693 drop=0.3307  p1=0.867463 sep=False
  L0.75 beta=0.03 d0 m1 cut=2  mean|dG|=2.650897e-01  max|dG|=9.532438e-01  bound=1.506418e+00  viol=False  acc 1.0000->0.6693 drop=0.3307  p1=0.873886 sep=False
  L0.75 beta=0.03 d0 m1 cut=3  mean|dG|=2.725939e-01  max|dG|=9.684779e-01  bound=1.553757e+00  viol=False  acc 1.0000->0.6693 drop=0.3307  p1=0.865835 sep=False

[63/64] L0.75 beta=0.03 dseed=1 mseed=0
  L0.75 beta=0.03 d1 m0 cut=1  mean|dG|=2.989144e-01  max|dG|=9.851535e-01  bound=1.553704e+00  viol=False  acc 0.9995->0.6723 drop=0.3273  p1=0.777650 sep=False
  L0.75 beta=0.03 d1 m0 cut=2  mean|dG|=2.530379e-01  max|dG|=8.306794e-01  bound=1.275492e+00  viol=False  acc 0.9995->0.6723 drop=0.3273  p1=0.850150 sep=False
  L0.75 beta=0.03 d1 m0 cut=3  mean|dG|=2.782367e-01  max|dG|=9.448613e-01  bound=1.557597e+00  viol=False  acc 0.9995->0.6716 drop=0.3279  p1=0.776534 sep=False

[64/64] L0.75 beta=0.03 dseed=1 mseed=1
  L0.75 beta=0.03 d1 m1 cut=1  mean|dG|=2.954298e-01  max|dG|=9.458050e-01  bound=1.823804e+00  viol=False  acc 1.0000->0.6723 drop=0.3277  p1=0.749539 sep=False
  L0.75 beta=0.03 d1 m1 cut=2  mean|dG|=2.498077e-01  max|dG|=8.288617e-01  bound=1.299801e+00  viol=False  acc 1.0000->0.6727 drop=0.3273  p1=0.872785 sep=False
  L0.75 beta=0.03 d1 m1 cut=3  mean|dG|=2.909222e-01  max|dG|=9.456933e-01  bound=1.685633e+00  viol=False  acc 1.0000->0.6727 drop=0.3273  p1=0.786051 sep=False

========== PART B SUMMARY ==========
n_(model,cut)=192  n_violate=0
separable-cut acc_drop: n=24  mean=0.000646  max=0.015250  n_drop>0.02=0
  sep R1 beta=0 cut=2 d0 m0  drop=0.000000  acc 1.0000->1.0000  max|dG|=1.4671e-01 p1=0.882066
  sep R1 beta=0 cut=2 d0 m1  drop=0.000000  acc 1.0000->1.0000  max|dG|=1.5546e-01 p1=0.875874
  sep R1 beta=0 cut=2 d1 m0  drop=0.000000  acc 1.0000->1.0000  max|dG|=3.4637e-03 p1=0.999804
  sep R1 beta=0 cut=2 d1 m1  drop=0.000000  acc 1.0000->1.0000  max|dG|=5.4116e-03 p1=0.999737
  sep R1 beta=0.03 cut=2 d0 m0  drop=0.000000  acc 1.0000->1.0000  max|dG|=7.1026e-03 p1=0.999837
  sep R1 beta=0.03 cut=2 d0 m1  drop=0.000000  acc 1.0000->1.0000  max|dG|=3.5634e-03 p1=0.999782
  sep R1 beta=0.03 cut=2 d1 m0  drop=0.000000  acc 1.0000->1.0000  max|dG|=2.3915e-03 p1=0.999956
  sep R1 beta=0.03 cut=2 d1 m1  drop=0.000000  acc 1.0000->1.0000  max|dG|=4.8388e-03 p1=0.999733
  sep R3 beta=0 cut=1 d0 m0  drop=0.000000  acc 1.0000->1.0000  max|dG|=6.4841e-03 p1=0.999054
  sep R3 beta=0 cut=1 d0 m1  drop=0.000000  acc 1.0000->1.0000  max|dG|=8.6583e-03 p1=0.998712
  sep R3 beta=0 cut=1 d1 m0  drop=0.000000  acc 1.0000->1.0000  max|dG|=2.1392e-03 p1=0.999052
  sep R3 beta=0 cut=1 d1 m1  drop=0.000000  acc 1.0000->1.0000  max|dG|=2.4147e-03 p1=0.999777
  sep R3 beta=0.03 cut=1 d0 m0  drop=0.000000  acc 0.9935->0.9935  max|dG|=5.8659e-03 p1=0.999858
  sep R3 beta=0.03 cut=1 d0 m1  drop=0.000125  acc 0.9940->0.9939  max|dG|=1.0991e-01 p1=0.990277
  sep R3 beta=0.03 cut=1 d1 m0  drop=0.000000  acc 0.9956->0.9956  max|dG|=9.2266e-02 p1=0.991861
  sep R3 beta=0.03 cut=1 d1 m1  drop=0.015250  acc 1.0000->0.9848  max|dG|=2.5831e-01 p1=0.961313
  sep R4p beta=0 cut=2 d0 m0  drop=0.000000  acc 1.0000->1.0000  max|dG|=1.3138e-01 p1=0.887102
  sep R4p beta=0 cut=2 d0 m1  drop=0.000000  acc 1.0000->1.0000  max|dG|=1.6119e-01 p1=0.882675
  sep R4p beta=0 cut=2 d1 m0  drop=0.000000  acc 1.0000->1.0000  max|dG|=1.5643e-03 p1=0.999929
  sep R4p beta=0 cut=2 d1 m1  drop=0.000000  acc 1.0000->1.0000  max|dG|=3.6276e-03 p1=0.999427
  sep R4p beta=0.03 cut=2 d0 m0  drop=0.000000  acc 1.0000->1.0000  max|dG|=4.1166e-02 p1=0.996886
  sep R4p beta=0.03 cut=2 d0 m1  drop=0.000000  acc 1.0000->1.0000  max|dG|=5.7687e-03 p1=0.999873
  sep R4p beta=0.03 cut=2 d1 m0  drop=0.000000  acc 1.0000->1.0000  max|dG|=5.7321e-02 p1=0.994065
  sep R4p beta=0.03 cut=2 d1 m1  drop=0.000125  acc 1.0000->0.9999  max|dG|=3.9083e-02 p1=0.993907

========== PART C SUMMARY (mean over seeds) ==========
  R2 r=1 beta=0  unw_mean|dG|=2.976098e-01  w_mean|dG|=2.868659e-01  unw_max=9.890747e-01  w_max=9.886910e-01  w_better=True n=4
  R2 r=2 beta=0  unw_mean|dG|=1.518406e-01  w_mean|dG|=1.392473e-01  unw_max=9.881307e-01  w_max=9.869473e-01  w_better=True n=4
  R2 r=4 beta=0  unw_mean|dG|=2.608671e-04  w_mean|dG|=8.660292e-05  unw_max=4.625260e-03  w_max=4.666082e-03  w_better=True n=4
  R2 r=1 beta=0.03  unw_mean|dG|=2.818381e-01  w_mean|dG|=2.790273e-01  unw_max=9.863560e-01  w_max=9.863522e-01  w_better=True n=4
  R2 r=2 beta=0.03  unw_mean|dG|=1.454014e-01  w_mean|dG|=1.349045e-01  unw_max=9.860406e-01  w_max=9.816166e-01  w_better=True n=4
  R2 r=4 beta=0.03  unw_mean|dG|=6.535391e-05  w_mean|dG|=2.167801e-05  unw_max=2.439037e-03  w_max=1.223744e-03  w_better=True n=4
  R4 r=1 beta=0  unw_mean|dG|=3.035976e-01  w_mean|dG|=2.948751e-01  unw_max=7.090486e-01  w_max=9.131203e-01  w_better=True n=4
  R4 r=2 beta=0  unw_mean|dG|=2.180873e-01  w_mean|dG|=2.040773e-01  unw_max=6.878806e-01  w_max=8.702850e-01  w_better=True n=4
  R4 r=4 beta=0  unw_mean|dG|=7.095706e-02  w_mean|dG|=6.464460e-02  unw_max=3.272299e-01  w_max=6.012880e-01  w_better=True n=4
  R4 r=1 beta=0.03  unw_mean|dG|=2.815970e-01  w_mean|dG|=3.026075e-01  unw_max=8.801607e-01  w_max=8.095146e-01  w_better=False n=4
  R4 r=2 beta=0.03  unw_mean|dG|=1.672595e-01  w_mean|dG|=1.758925e-01  unw_max=8.056344e-01  w_max=7.906154e-01  w_better=False n=4
  R4 r=4 beta=0.03  unw_mean|dG|=4.381566e-02  w_mean|dG|=4.164156e-02  unw_max=5.106353e-01  w_max=5.370566e-01  w_better=True n=4
Part C: data-weighted lower mean|dG| in 10/12 (rule,r,beta) cases

TOTAL_SECONDS=13.36
wrote split results json
```

### g3_efficient.log

```
g3_efficient.py  quick=False
=== dense vs Gram p_j ===
-- unweighted --
  cut 1: max|dp_j|=4.9960036108132044e-16  extra_d=0.000e+00 extra_g=0.000e+00  S_d=1.9809886807 S_g=1.9809886807  p1_d=0.3378999028 p1_g=0.3378999028
  cut 2: max|dp_j|=3.8857805861880479e-16  extra_d=2.547e-31 extra_g=0.000e+00  S_d=2.3768095312 S_g=2.3768095312  p1_d=0.3090313605 p1_g=0.3090313605
  cut 3: max|dp_j|=2.2204460492503131e-16  extra_d=0.000e+00 extra_g=0.000e+00  S_d=1.8513813292 S_g=1.8513813292  p1_d=0.4235966383 p1_g=0.4235966383
-- weighted --
  cut 1: max|dp_j|=8.8817841970012523e-16  extra_d=0.000e+00 extra_g=0.000e+00  S_d=1.7997069121 S_g=1.7997069121  p1_d=0.4247756494 p1_g=0.4247756494
  cut 2: max|dp_j|=1.9428902930940239e-16  extra_d=5.214e-31 extra_g=0.000e+00  S_d=2.2984516633 S_g=2.2984516633  p1_d=0.3443863958 p1_g=0.3443863958
  cut 3: max|dp_j|=3.3306690738754696e-16  extra_d=0.000e+00 extra_g=0.000e+00  S_d=1.6668129031 S_g=1.6668129031  p1_d=0.5205755013 p1_g=0.5205755013
=== timing K=8 d=8 chi=4 q=2 (Gram only) ===
K=8 d=8 chi=4 q=2 m=2
seconds_all_cuts (mean of 3) = 0.013537
  cut 1: S=2.74376065 p1=0.09167506 purity=0.06614059 n_p=16
  cut 2: S=2.64244734 p1=0.13870883 purity=0.07922327 n_p=16
  cut 3: S=2.72909292 p1=0.10858746 purity=0.06816790 n_p=16
  cut 4: S=2.69385919 p1=0.11270921 purity=0.07211760 n_p=16
  cut 5: S=2.69833968 p1=0.11381227 purity=0.07162437 n_p=16
  cut 6: S=2.71241362 p1=0.12624187 purity=0.07071144 n_p=16
  cut 7: S=2.47419431 p1=0.24238525 purity=0.11061021 n_p=16
GLOBAL max_abs p_j difference (dense vs Gram) = 8.8817841970012523e-16
wrote efficient results json
```

## (3) Tables

### Part A: every rule, beta, seed

| rule | beta | dseed | mseed | acc | mae | Gpos | Gneg | S1 | p1_1 | Sw1 | p1w_1 | S2 | p1_2 | Sw2 | p1w_2 | S3 | p1_3 | Sw3 | p1w_3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 | 0 | 0 | 0 | 1.000000 | 0.099421 | 0.824782 | 0.023625 | 1.133260 | 0.562106 | 1.100082 | 0.358896 | 0.450038 | 0.882066 | 0.009127 | 0.998971 | 1.059171 | 0.470009 | 1.096793 | 0.353846 |
| R1 | 0 | 0 | 1 | 1.000000 | 0.099448 | 0.824928 | 0.023823 | 1.204973 | 0.551471 | 1.100267 | 0.359142 | 0.495652 | 0.875874 | 0.007318 | 0.999203 | 1.123649 | 0.464656 | 1.097272 | 0.355097 |
| R1 | 0 | 1 | 0 | 1.000000 | 0.092267 | 0.843984 | 0.028518 | 0.913239 | 0.657862 | 1.077328 | 0.418091 | 0.002178 | 0.999804 | 0.000644 | 0.999944 | 1.043300 | 0.499812 | 1.085382 | 0.398377 |
| R1 | 0 | 1 | 1 | 1.000000 | 0.090379 | 0.841590 | 0.022347 | 0.874582 | 0.665794 | 1.084931 | 0.399601 | 0.002746 | 0.999737 | 0.000686 | 0.999940 | 1.044362 | 0.499724 | 1.085309 | 0.398645 |
| R1 | 0.03 | 0 | 0 | 1.000000 | 0.100308 | 0.822443 | 0.023059 | 0.869028 | 0.666516 | 1.096822 | 0.356573 | 0.001706 | 0.999837 | 0.001606 | 0.999844 | 1.039949 | 0.500013 | 1.096519 | 0.355154 |
| R1 | 0.03 | 0 | 1 | 1.000000 | 0.100671 | 0.822142 | 0.023483 | 0.869605 | 0.666539 | 1.096383 | 0.360138 | 0.002246 | 0.999782 | 0.000680 | 0.999943 | 1.039954 | 0.499990 | 1.096732 | 0.353611 |
| R1 | 0.03 | 1 | 0 | 1.000000 | 0.090401 | 0.841675 | 0.022477 | 0.868459 | 0.666799 | 1.084789 | 0.399920 | 0.000526 | 0.999956 | 0.000205 | 0.999984 | 1.039516 | 0.500392 | 1.085091 | 0.398931 |
| R1 | 0.03 | 1 | 1 | 1.000000 | 0.091535 | 0.837402 | 0.020471 | 0.867979 | 0.666747 | 1.085802 | 0.398032 | 0.002748 | 0.999733 | 0.001457 | 0.999862 | 1.041075 | 0.498478 | 1.085274 | 0.398021 |
| R2 | 0 | 0 | 0 | 1.000000 | 0.084098 | 0.849272 | 0.017468 | 1.370358 | 0.534701 | 1.066274 | 0.477234 | 1.545485 | 0.342952 | 1.101503 | 0.371102 | 1.280825 | 0.424833 | 1.094808 | 0.375527 |
| R2 | 0 | 0 | 1 | 1.000000 | 0.079015 | 0.856747 | 0.014777 | 1.320746 | 0.432015 | 1.094208 | 0.370154 | 1.325167 | 0.411661 | 1.093914 | 0.366144 | 1.203365 | 0.439589 | 1.093010 | 0.372997 |
| R2 | 0 | 1 | 0 | 1.000000 | 0.075173 | 0.866737 | 0.017084 | 0.912524 | 0.680947 | 1.061868 | 0.457332 | 1.038661 | 0.505969 | 1.067344 | 0.441446 | 1.030066 | 0.518474 | 1.046846 | 0.470382 |
| R2 | 0 | 1 | 1 | 1.000000 | 0.074125 | 0.871778 | 0.020028 | 1.107754 | 0.493268 | 1.031605 | 0.501066 | 1.102181 | 0.420629 | 1.085701 | 0.420501 | 1.076106 | 0.434120 | 1.065825 | 0.450011 |
| R2 | 0.03 | 0 | 0 | 0.995250 | 0.097599 | 0.824067 | 0.019265 | 0.674583 | 0.785754 | 0.958785 | 0.590445 | 0.756154 | 0.742646 | 1.036137 | 0.498769 | 0.748640 | 0.742653 | 1.035863 | 0.498991 |
| R2 | 0.03 | 0 | 1 | 1.000000 | 0.087887 | 0.835234 | 0.011008 | 0.445867 | 0.881852 | 1.090677 | 0.377206 | 0.445312 | 0.881834 | 1.091215 | 0.374859 | 0.445037 | 0.881880 | 1.090186 | 0.380252 |
| R2 | 0.03 | 1 | 0 | 1.000000 | 0.077721 | 0.859615 | 0.015057 | 0.435033 | 0.886128 | 1.065839 | 0.446456 | 0.433903 | 0.886129 | 1.067543 | 0.443640 | 0.426773 | 0.888567 | 1.037135 | 0.484539 |
| R2 | 0.03 | 1 | 1 | 0.987875 | 0.094501 | 0.852028 | 0.041031 | 0.497309 | 0.859527 | 0.663877 | 0.774455 | 0.878122 | 0.614511 | 1.064763 | 0.427227 | 0.783415 | 0.706258 | 1.054645 | 0.426516 |
| R3 | 0 | 0 | 0 | 1.000000 | 0.090241 | 0.834506 | 0.014989 | 0.008179 | 0.999054 | 0.000595 | 0.999948 | 1.142216 | 0.610688 | 1.099395 | 0.380593 | 1.017994 | 0.528870 | 1.095710 | 0.358710 |
| R3 | 0 | 0 | 1 | 1.000000 | 0.085050 | 0.844490 | 0.014590 | 0.011172 | 0.998712 | 0.001011 | 0.999904 | 1.347741 | 0.457923 | 1.099674 | 0.362554 | 1.215782 | 0.470716 | 1.098197 | 0.363984 |
| R3 | 0 | 1 | 0 | 1.000000 | 0.067615 | 0.883159 | 0.018389 | 0.008432 | 0.999052 | 0.000622 | 0.999947 | 1.009440 | 0.624297 | 1.121192 | 0.417492 | 0.990877 | 0.629241 | 1.101287 | 0.449485 |
| R3 | 0 | 1 | 1 | 1.000000 | 0.065534 | 0.886630 | 0.017698 | 0.002400 | 0.999777 | 0.000436 | 0.999965 | 0.889203 | 0.666651 | 1.075559 | 0.427976 | 0.860144 | 0.672947 | 1.054685 | 0.460042 |
| R3 | 0.03 | 0 | 0 | 0.993500 | 0.096002 | 0.834122 | 0.026127 | 0.001512 | 0.999858 | 0.000490 | 0.999958 | 0.609013 | 0.813083 | 0.923060 | 0.603694 | 0.781785 | 0.722497 | 1.070768 | 0.446830 |
| R3 | 0.03 | 0 | 1 | 0.994000 | 0.095642 | 0.832431 | 0.023714 | 0.055617 | 0.990277 | 0.002378 | 0.999758 | 0.536235 | 0.844505 | 0.834355 | 0.641782 | 0.772622 | 0.728163 | 1.064962 | 0.457457 |
| R3 | 0.03 | 1 | 0 | 0.995625 | 0.078345 | 0.870261 | 0.026952 | 0.047362 | 0.991861 | 0.000539 | 0.999952 | 0.555753 | 0.838333 | 0.900348 | 0.605381 | 0.778490 | 0.721272 | 1.045441 | 0.464373 |
| R3 | 0.03 | 1 | 1 | 1.000000 | 0.079887 | 0.859877 | 0.019651 | 0.163822 | 0.961313 | 0.003021 | 0.999667 | 0.636533 | 0.813952 | 0.977256 | 0.576080 | 0.738011 | 0.752578 | 1.049363 | 0.473986 |
| R4 | 0 | 0 | 0 | 0.935250 | 0.240580 | 0.658596 | 0.139756 | 1.226412 | 0.550443 | 0.929797 | 0.679410 | 2.132558 | 0.277491 | 2.008100 | 0.282009 | 0.648629 | 0.662275 | 0.601111 | 0.717396 |
| R4 | 0 | 0 | 1 | 0.889750 | 0.254804 | 0.633503 | 0.143111 | 0.922745 | 0.696653 | 0.668864 | 0.804411 | 2.057682 | 0.282449 | 1.950991 | 0.300358 | 0.630032 | 0.714926 | 0.550323 | 0.778822 |
| R4 | 0 | 1 | 0 | 0.914750 | 0.234196 | 0.671663 | 0.140055 | 1.501639 | 0.430465 | 1.037324 | 0.542648 | 2.074516 | 0.288324 | 1.904267 | 0.309643 | 0.692289 | 0.563734 | 0.688805 | 0.554908 |
| R4 | 0 | 1 | 1 | 0.926500 | 0.241271 | 0.668952 | 0.151494 | 1.188718 | 0.480193 | 1.009571 | 0.606737 | 2.189779 | 0.225274 | 1.900699 | 0.340441 | 0.732506 | 0.580900 | 0.648329 | 0.677090 |
| R4 | 0.03 | 0 | 0 | 0.872375 | 0.254479 | 0.681671 | 0.190629 | 0.367460 | 0.884176 | 0.304141 | 0.912126 | 1.715369 | 0.300774 | 1.669999 | 0.282410 | 0.340153 | 0.905935 | 0.331084 | 0.907999 |
| R4 | 0.03 | 0 | 1 | 0.906875 | 0.241233 | 0.677583 | 0.160050 | 0.532612 | 0.864510 | 0.453342 | 0.889914 | 1.836467 | 0.294635 | 1.751243 | 0.304537 | 0.482245 | 0.871262 | 0.485782 | 0.872661 |
| R4 | 0.03 | 1 | 0 | 0.913250 | 0.242249 | 0.676865 | 0.161362 | 0.461157 | 0.840321 | 0.379751 | 0.874830 | 1.887138 | 0.319480 | 1.895833 | 0.270578 | 0.528181 | 0.854156 | 0.493338 | 0.867876 |
| R4 | 0.03 | 1 | 1 | 0.921625 | 0.243806 | 0.681511 | 0.169124 | 0.455155 | 0.855898 | 0.519705 | 0.819952 | 1.320998 | 0.604766 | 1.458879 | 0.537039 | 0.737056 | 0.750434 | 0.696192 | 0.759809 |
| R4p | 0 | 0 | 0 | 1.000000 | 0.098838 | 0.826103 | 0.023780 | 1.108831 | 0.594039 | 1.099837 | 0.358902 | 0.433384 | 0.887102 | 0.007502 | 0.999163 | 1.058010 | 0.471729 | 1.096763 | 0.353979 |
| R4p | 0 | 0 | 1 | 1.000000 | 0.099588 | 0.824647 | 0.023824 | 1.143463 | 0.544926 | 1.100953 | 0.360540 | 0.443786 | 0.882675 | 0.009963 | 0.998863 | 1.056611 | 0.475584 | 1.096931 | 0.354874 |
| R4p | 0 | 1 | 0 | 1.000000 | 0.090096 | 0.842916 | 0.023108 | 0.889140 | 0.654746 | 1.084195 | 0.401454 | 0.000880 | 0.999929 | 0.000152 | 0.999989 | 1.040092 | 0.500070 | 1.085266 | 0.398319 |
| R4p | 0 | 1 | 1 | 1.000000 | 0.089917 | 0.843382 | 0.023215 | 0.878094 | 0.665611 | 1.084466 | 0.402033 | 0.005494 | 0.999427 | 0.000769 | 0.999931 | 1.044407 | 0.499386 | 1.085284 | 0.398357 |
| R4p | 0.03 | 0 | 0 | 1.000000 | 0.100325 | 0.822001 | 0.022652 | 0.833563 | 0.691096 | 1.096556 | 0.356303 | 0.021132 | 0.996886 | 0.000854 | 0.999920 | 1.051909 | 0.481568 | 1.096557 | 0.353107 |
| R4p | 0.03 | 0 | 1 | 1.000000 | 0.100082 | 0.822614 | 0.022779 | 0.869285 | 0.666525 | 1.096987 | 0.360167 | 0.001314 | 0.999873 | 0.001417 | 0.999861 | 1.039959 | 0.500001 | 1.096419 | 0.355108 |
| R4p | 0.03 | 1 | 0 | 1.000000 | 0.091579 | 0.839518 | 0.022676 | 0.818746 | 0.701133 | 1.083726 | 0.402635 | 0.036471 | 0.994065 | 0.000635 | 0.999942 | 1.056263 | 0.474354 | 1.085143 | 0.398530 |
| R4p | 0.03 | 1 | 1 | 1.000000 | 0.098945 | 0.837235 | 0.035124 | 0.901457 | 0.649522 | 1.026275 | 0.496490 | 0.040154 | 0.993907 | 0.002133 | 0.999793 | 1.097440 | 0.356352 | 1.085409 | 0.397306 |
| L0.25 | 0 | 0 | 0 | 1.000000 | 0.052690 | 0.765363 | 0.020109 | 1.289049 | 0.474262 | 1.138173 | 0.345803 | 0.494981 | 0.880286 | 0.065888 | 0.990145 | 1.088169 | 0.457671 | 1.102616 | 0.354994 |
| L0.25 | 0 | 0 | 1 | 1.000000 | 0.053265 | 0.766364 | 0.019712 | 1.262810 | 0.514261 | 1.126441 | 0.356316 | 0.532205 | 0.879029 | 0.062556 | 0.990992 | 1.067669 | 0.466233 | 1.100472 | 0.349510 |
| L0.25 | 0 | 1 | 0 | 1.000000 | 0.049001 | 0.770848 | 0.018328 | 1.203287 | 0.616423 | 1.100393 | 0.396318 | 0.333789 | 0.935612 | 0.045973 | 0.993170 | 1.019250 | 0.529166 | 1.087818 | 0.395041 |
| L0.25 | 0 | 1 | 1 | 1.000000 | 0.049154 | 0.770578 | 0.017881 | 1.019931 | 0.655173 | 1.090506 | 0.400172 | 0.346210 | 0.921302 | 0.036658 | 0.994505 | 1.081147 | 0.479462 | 1.089245 | 0.391851 |
| L0.25 | 0.03 | 0 | 0 | 1.000000 | 0.054969 | 0.754773 | 0.019750 | 0.851481 | 0.679558 | 1.098363 | 0.353605 | 0.040370 | 0.994275 | 0.034050 | 0.995132 | 1.007304 | 0.541576 | 1.097280 | 0.351435 |
| L0.25 | 0.03 | 0 | 1 | 1.000000 | 0.056111 | 0.756931 | 0.020782 | 0.933386 | 0.654865 | 1.101522 | 0.363775 | 0.040703 | 0.994507 | 0.035115 | 0.994971 | 1.027402 | 0.516297 | 1.097271 | 0.353732 |
| L0.25 | 0.03 | 1 | 0 | 1.000000 | 0.050730 | 0.764559 | 0.016825 | 0.830974 | 0.694231 | 1.089106 | 0.393754 | 0.021098 | 0.997242 | 0.036961 | 0.994284 | 1.098479 | 0.343271 | 1.087260 | 0.395298 |
| L0.25 | 0.03 | 1 | 1 | 0.994125 | 0.068460 | 0.758315 | 0.040444 | 0.900802 | 0.668981 | 1.012401 | 0.529843 | 0.090545 | 0.985347 | 0.074057 | 0.987834 | 1.093184 | 0.364628 | 1.095516 | 0.359069 |
| L0.5 | 0 | 0 | 0 | 0.797625 | 0.049013 | 0.601413 | 0.016598 | 1.702116 | 0.407332 | 1.220714 | 0.359696 | 1.017531 | 0.714521 | 0.353194 | 0.917576 | 1.060176 | 0.496769 | 1.099847 | 0.351802 |
| L0.5 | 0 | 0 | 1 | 0.802250 | 0.046633 | 0.604465 | 0.016830 | 1.616626 | 0.426606 | 1.452683 | 0.325071 | 1.015146 | 0.710653 | 0.475514 | 0.876765 | 1.063136 | 0.507028 | 1.098165 | 0.365906 |
| L0.5 | 0 | 1 | 0 | 0.793750 | 0.042250 | 0.608972 | 0.015460 | 1.565761 | 0.544829 | 1.140163 | 0.413332 | 1.008783 | 0.748436 | 0.320479 | 0.923611 | 0.986574 | 0.574546 | 1.077836 | 0.416826 |
| L0.5 | 0 | 1 | 1 | 0.787250 | 0.043692 | 0.604643 | 0.014758 | 1.454607 | 0.526965 | 1.117710 | 0.415819 | 0.881659 | 0.791508 | 0.330480 | 0.924084 | 1.014835 | 0.541885 | 1.078581 | 0.416536 |
| L0.5 | 0.03 | 0 | 0 | 0.775875 | 0.060978 | 0.600945 | 0.037570 | 0.661528 | 0.801839 | 0.905864 | 0.604139 | 0.364351 | 0.914850 | 0.381329 | 0.904557 | 0.922241 | 0.640430 | 1.088249 | 0.404089 |
| L0.5 | 0.03 | 0 | 1 | 0.803750 | 0.127677 | 0.554362 | 0.014189 | 1.077492 | 0.589386 | 1.186969 | 0.366968 | 0.314358 | 0.930171 | 0.327063 | 0.918894 | 0.999942 | 0.539246 | 1.093808 | 0.376957 |
| L0.5 | 0.03 | 1 | 0 | 0.757000 | 0.047714 | 0.602386 | 0.014089 | 0.748817 | 0.741910 | 1.082621 | 0.412378 | 0.278947 | 0.935084 | 0.314677 | 0.924132 | 0.962646 | 0.591307 | 1.078930 | 0.410297 |
| L0.5 | 0.03 | 1 | 1 | 0.787375 | 0.049075 | 0.605662 | 0.015384 | 0.838582 | 0.699881 | 1.073323 | 0.434571 | 0.181199 | 0.964814 | 0.292864 | 0.930700 | 0.958742 | 0.601052 | 1.084511 | 0.408025 |
| L0.75 | 0 | 0 | 0 | 1.000000 | 0.093004 | 0.843573 | 0.033947 | 1.873127 | 0.384327 | 1.213697 | 0.508596 | 1.804162 | 0.362460 | 1.067206 | 0.561492 | 1.300195 | 0.418469 | 1.096117 | 0.380475 |
| L0.75 | 0 | 0 | 1 | 1.000000 | 0.087144 | 0.850119 | 0.028107 | 1.713586 | 0.381525 | 1.243045 | 0.367128 | 1.641368 | 0.427244 | 1.062542 | 0.561328 | 1.209567 | 0.407526 | 1.094523 | 0.371111 |
| L0.75 | 0 | 1 | 0 | 1.000000 | 0.079559 | 0.867559 | 0.030001 | 1.392366 | 0.583093 | 1.240376 | 0.422963 | 1.304322 | 0.603788 | 1.076717 | 0.570731 | 0.911045 | 0.647461 | 1.041125 | 0.480227 |
| L0.75 | 0 | 1 | 1 | 1.000000 | 0.078515 | 0.869812 | 0.031873 | 1.381259 | 0.587337 | 1.143185 | 0.435699 | 1.248107 | 0.617558 | 1.010558 | 0.596869 | 0.889835 | 0.653514 | 1.041217 | 0.476740 |
| L0.75 | 0.03 | 0 | 0 | 1.000000 | 0.095351 | 0.825189 | 0.027608 | 0.687647 | 0.779604 | 1.101487 | 0.366864 | 0.525600 | 0.851829 | 0.878873 | 0.657590 | 0.720812 | 0.758202 | 1.091341 | 0.372122 |
| L0.75 | 0.03 | 0 | 1 | 1.000000 | 0.095031 | 0.833560 | 0.023215 | 0.538585 | 0.867463 | 1.099593 | 0.394021 | 0.493823 | 0.873886 | 1.018436 | 0.525138 | 0.489679 | 0.865835 | 1.092223 | 0.372130 |
| L0.75 | 0.03 | 1 | 0 | 0.999500 | 0.086139 | 0.850569 | 0.033724 | 0.687279 | 0.777650 | 1.089335 | 0.406631 | 0.524564 | 0.850150 | 0.859941 | 0.664668 | 0.687045 | 0.776534 | 0.994634 | 0.525472 |
| L0.75 | 0.03 | 1 | 1 | 1.000000 | 0.086221 | 0.846644 | 0.031230 | 0.730081 | 0.749539 | 1.069916 | 0.438133 | 0.470864 | 0.872785 | 0.831408 | 0.680549 | 0.667152 | 0.786051 | 1.038020 | 0.489531 |

### Part A: mean over 4 seeds, per rule and beta

| rule | beta | acc or mae | Gpos | Gneg | S1 | p1_1 | Sw1 | S2 | p1_2 | Sw2 | S3 | p1_3 | Sw3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0.25 | 0 | mae 0.051028 | — | — | 1.193769 | 0.565030 | 1.113878 | 0.426796 | 0.904057 | 0.052769 | 1.064059 | 0.483133 | 1.095038 |
| L0.25 | 0.03 | mae 0.057568 | — | — | 0.879161 | 0.674409 | 1.075348 | 0.048179 | 0.992843 | 0.045046 | 1.056592 | 0.441443 | 1.094332 |
| L0.5 | 0 | mae 0.045397 | — | — | 1.584777 | 0.476433 | 1.232818 | 0.980780 | 0.741280 | 0.369917 | 1.031180 | 0.530057 | 1.088607 |
| L0.5 | 0.03 | mae 0.071361 | — | — | 0.831605 | 0.708254 | 1.062194 | 0.284714 | 0.936230 | 0.328983 | 0.960893 | 0.593009 | 1.086374 |
| L0.75 | 0 | mae 0.084555 | — | — | 1.590085 | 0.484071 | 1.210076 | 1.499490 | 0.502763 | 1.054256 | 1.077661 | 0.531742 | 1.068245 |
| L0.75 | 0.03 | mae 0.090686 | — | — | 0.660898 | 0.793564 | 1.090083 | 0.503713 | 0.862163 | 0.897164 | 0.641172 | 0.796656 | 1.054054 |
| R1 | 0 | acc 1.000000 | 0.833821 | 0.024578 | 1.031514 | 0.609308 | 1.090652 | 0.237654 | 0.939370 | 0.004444 | 1.067620 | 0.483550 | 1.091189 |
| R1 | 0.03 | acc 1.000000 | 0.830916 | 0.022373 | 0.868768 | 0.666650 | 1.090949 | 0.001806 | 0.999827 | 0.000987 | 1.040124 | 0.499718 | 1.090904 |
| R2 | 0 | acc 1.000000 | 0.861134 | 0.017339 | 1.177845 | 0.535233 | 1.063489 | 1.252874 | 0.420303 | 1.087115 | 1.147590 | 0.454254 | 1.075122 |
| R2 | 0.03 | acc 0.995781 | 0.842736 | 0.021590 | 0.513198 | 0.853315 | 0.944795 | 0.628373 | 0.781280 | 1.064914 | 0.600966 | 0.804840 | 1.054457 |
| R3 | 0 | acc 1.000000 | 0.862196 | 0.016416 | 0.007546 | 0.999149 | 0.000666 | 1.097150 | 0.589890 | 1.098955 | 1.021199 | 0.575443 | 1.087470 |
| R3 | 0.03 | acc 0.995781 | 0.849173 | 0.024111 | 0.067078 | 0.985827 | 0.001607 | 0.584384 | 0.827468 | 0.908755 | 0.767727 | 0.731128 | 1.057634 |
| R4 | 0 | acc 0.916562 | 0.658179 | 0.143604 | 1.209879 | 0.539439 | 0.911389 | 2.113634 | 0.268385 | 1.941014 | 0.675864 | 0.630459 | 0.622142 |
| R4 | 0.03 | acc 0.903531 | 0.679408 | 0.170291 | 0.454096 | 0.861226 | 0.414235 | 1.689993 | 0.379914 | 1.693988 | 0.521909 | 0.845446 | 0.501599 |
| R4p | 0 | acc 1.000000 | 0.834262 | 0.023482 | 1.004882 | 0.614830 | 1.092363 | 0.220886 | 0.942283 | 0.004596 | 1.049780 | 0.486692 | 1.091061 |
| R4p | 0.03 | acc 1.000000 | 0.830342 | 0.025808 | 0.855763 | 0.677069 | 1.075886 | 0.024768 | 0.996183 | 0.001260 | 1.061393 | 0.453069 | 1.090882 |

### Detector AUC of `-S_k` for separable cuts (R1,R2,R3,R4,R4p; 60 points)

| beta | spectrum | AUC | n_pos | n_neg | mean S (sep) | mean S (non) |
|---|---|---|---|---|---|---|
| 0 | unweighted | 1.000000 | 12 | 48 | 0.155362 | 1.154153 |
| 0 | data-weighted | 1.000000 | 12 | 48 | 0.003235 | 1.104330 |
| 0.03 | unweighted | 1.000000 | 12 | 48 | 0.031218 | 0.798891 |
| 0.03 | data-weighted | 1.000000 | 12 | 48 | 0.001285 | 0.999083 |

### Mean S_2 vs lam (R1 = 0, R2 = 1)

| variant | lam=0 | lam=0.25 | lam=0.5 | lam=0.75 | lam=1 |
|---|---|---|---|---|---|
| beta=0 unweighted | 0.237654 | 0.426796 | 0.980780 | 1.499490 | 1.252874 |
| beta=0 data-weighted | 0.004444 | 0.052769 | 0.369917 | 1.054256 | 1.087115 |
| beta=0.03 unweighted | 0.001806 | 0.048179 | 0.284714 | 0.503713 | 0.628373 |
| beta=0.03 data-weighted | 0.000987 | 0.045046 | 0.328983 | 0.897164 | 1.064914 |

### R4 vs separable-cut mean S (beta=0 unweighted)

smallest separable-cut mean S (R1 cut2, R3 cut1, R4p cut2) = 0.00754584

| | mean S |
|---|---|
| R1_cut2 | 0.23765357 |
| R3_cut1 | 0.00754584 |
| R4p_cut2 | 0.22088616 |
| R4 cut1 | 1.20987878 |
| R4 cut2 | 2.11363363 |
| R4 cut3 | 0.67586402 |
| R4p cut2 | 0.22088616 |

### Part B: rank-1 split at each cut

- (model, cut) cases: 192
- bound violations (max |G'-G| > ||E||_F sqrt(1-p_1) + 1e-10): 0
- separable-cut accuracy drops (hard rules R1/R3/R4p): n=24, mean=0.000646, max=0.015250, n>0.02=0

### Part C: truncation at cut 2, ranks {1,2,4}, mean |G'-G| over 4 seeds

| rule | r | beta | unweighted mean | data-weighted mean | unweighted max | data-weighted max | w better |
|---|---|---|---|---|---|---|---|
| R2 | 1 | 0 | 2.976098e-01 | 2.868659e-01 | 9.890747e-01 | 9.886910e-01 | True |
| R2 | 2 | 0 | 1.518406e-01 | 1.392473e-01 | 9.881307e-01 | 9.869473e-01 | True |
| R2 | 4 | 0 | 2.608671e-04 | 8.660292e-05 | 4.625260e-03 | 4.666082e-03 | True |
| R2 | 1 | 0.03 | 2.818381e-01 | 2.790273e-01 | 9.863560e-01 | 9.863522e-01 | True |
| R2 | 2 | 0.03 | 1.454014e-01 | 1.349045e-01 | 9.860406e-01 | 9.816166e-01 | True |
| R2 | 4 | 0.03 | 6.535391e-05 | 2.167801e-05 | 2.439037e-03 | 1.223744e-03 | True |
| R4 | 1 | 0 | 3.035976e-01 | 2.948751e-01 | 7.090486e-01 | 9.131203e-01 | True |
| R4 | 2 | 0 | 2.180873e-01 | 2.040773e-01 | 6.878806e-01 | 8.702850e-01 | True |
| R4 | 4 | 0 | 7.095706e-02 | 6.464460e-02 | 3.272299e-01 | 6.012880e-01 | True |
| R4 | 1 | 0.03 | 2.815970e-01 | 3.026075e-01 | 8.801607e-01 | 8.095146e-01 | False |
| R4 | 2 | 0.03 | 1.672595e-01 | 1.758925e-01 | 8.056344e-01 | 7.906154e-01 | False |
| R4 | 4 | 0.03 | 4.381566e-02 | 4.164156e-02 | 5.106353e-01 | 5.370566e-01 | True |

Data-weighted lower mean |G'-G| in 10/12 (rule, r, beta) cases.

### Optional efficient spectra

- max abs difference in p_j, dense vs Gram (K=4,d=4, unweighted and data-weighted, cuts 1..3): 8.8817841970012523e-16
- K=8 d=8 chi=4 q=2 Gram spectra, all 7 cuts: 0.013537 s (mean of 3)

## (4) Statements

- Part A, beta = 0, unweighted: detector AUC >= 0.9. **met**. AUC = 1.000000.
- Part A: some variant reaches detector AUC >= 0.95. **met**. All four variants have AUC = 1.000000 (beta=0 unweighted listed first by max).
- Part A: mean S_2 is non-decreasing in lam for at least one variant. **met**. Variants: beta0_w, beta003_unw, beta003_w. Values beta=0 data-weighted: [0.004443805975084728, 0.052768726206915445, 0.3699166493547087, 1.0542555823664808, 1.0871154902438172].
- R4 has no cut with mean S_k below the smallest separable-cut mean S_k of R1, R3, R4p, and R4p's cut 2 is detected. **met**. beta=0 unweighted: smallest separable mean S = 0.00754584 (R3 cut1=0.00754584, R1 cut2=0.23765357, R4p cut2=0.22088616); R4 means cut1=1.20987878, cut2=2.11363363, cut3=0.67586402; R4p cut2 = 0.22088616; detector AUC = 1.000000.
- Part B: no bound violation; and for cuts that are separable in the ground truth, the test accuracy drop after the split is <= 0.02. **met**. violations = 0/192; separable-cut acc drop max = 0.015250 (mean 0.000646, n=24, n>0.02=0).
- Part C: data-weighted truncation has lower mean |G'-G| than unweighted in a majority of the (rule, r, beta) cases. **met**. 10/12.

## (5) Unfinished or uncertain

- Nothing required is unfinished. Optional Gram spectra were implemented and checked.
- For beta=0 unweighted, mean S_2 at lam=1 (R2, 1.252874) is below lam=0.75 (1.499490), so that one variant is not monotone; the other three variants are.
- Two of twelve Part C cells (R4, r=1 and r=2, beta=0.03) have higher data-weighted mean |G'-G|; the other ten do not.
- R1/R4p at data_seed=0, beta=0 still have S_2 around 0.45 rather than machine zero (p_1 about 0.88); they remain the lowest entropy cuts for those models and the detector AUC is still 1.

