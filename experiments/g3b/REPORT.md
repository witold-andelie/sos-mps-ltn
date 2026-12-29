# G3b: does message passing confound the entropy detector?

## Setup

Graph: 300 nodes, 3 classes (100 each), out-degree 4. Features in R^8 with noise 0.5. Form-S K=4 d=4 chi=4 q=2 m=2. Steps=2000, lr_pred=0.03, lr_enc=0.01. Data seeds=[0, 1], model seeds=[0, 1], betas=[0.0, 0.03]. Wall time 1068.8s.

Walks are all length-3 directed walks. Train/test is a 70/30 split of walks. Each rule trains on all training positives plus an equal number of training negatives sampled once. Evaluation is on all test walks. Data-weighted spectra use rho_k = mean u u^T over the k-th members of the balanced training tuples, from the final embeddings. Leakage probe: multinomial logistic regression predicts class(x1) from u_{x2} on training walks, test accuracy on test walks.

## Table 1. Mean over seeds: accuracy and cut entropies

| encoder | rule | beta | acc | bacc | G_pos | G_neg | S1 | S2 | S3 | Sw1 | Sw2 | Sw3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F | R1 | 0 | 0.9998 | 0.9990 | 0.7952 | 0.0261 | 1.1413 | 0.4505 | 1.0947 | 1.1037 | 0.0217 | 1.0723 |
| F | R1 | 0.03 | 0.9997 | 0.9988 | 0.7930 | 0.0282 | 0.8999 | 0.0220 | 1.0557 | 1.0833 | 0.0041 | 1.0715 |
| F | R2 | 0 | 0.9913 | 0.9928 | 0.8270 | 0.0248 | 1.3099 | 1.3926 | 1.1159 | 0.9476 | 1.0188 | 1.0001 |
| F | R2 | 0.03 | 0.9851 | 0.9895 | 0.8074 | 0.0305 | 0.4845 | 0.6571 | 0.7132 | 0.8788 | 1.0047 | 0.9949 |
| F | R3 | 0 | 0.9999 | 0.9987 | 0.8301 | 0.0173 | 0.2688 | 1.2791 | 1.0499 | 0.0052 | 1.0266 | 1.0087 |
| F | R3 | 0.03 | 0.9969 | 0.9984 | 0.8156 | 0.0204 | 0.0177 | 0.6415 | 0.6866 | 0.0021 | 0.9822 | 1.0291 |
| E0 | R1 | 0 | 0.9983 | 0.9925 | 0.7745 | 0.0308 | 1.2301 | 0.3036 | 1.1895 | 1.0971 | 0.0066 | 1.0700 |
| E0 | R1 | 0.03 | 0.8982 | 0.9333 | 0.7661 | 0.1195 | 0.7127 | 0.0530 | 0.8301 | 0.7167 | 0.0053 | 0.6917 |
| E0 | R2 | 0 | 0.9872 | 0.9927 | 0.8061 | 0.0477 | 1.4187 | 1.4225 | 1.1725 | 1.1629 | 1.1517 | 1.0994 |
| E0 | R2 | 0.03 | 0.9846 | 0.9888 | 0.7997 | 0.0458 | 0.4554 | 0.5492 | 0.5914 | 0.8409 | 0.9656 | 0.9994 |
| E0 | R3 | 0 | 0.9869 | 0.9902 | 0.8208 | 0.0477 | 0.5201 | 1.5937 | 1.1587 | 0.0029 | 1.1041 | 1.0443 |
| E0 | R3 | 0.03 | 0.9711 | 0.9800 | 0.8190 | 0.0526 | 0.0697 | 0.5943 | 0.4596 | 0.0039 | 0.7549 | 0.5821 |
| E1 | R1 | 0 | 0.9655 | 0.9793 | 0.8380 | 0.0576 | 1.2289 | 0.3985 | 1.0428 | 0.9137 | 0.0054 | 0.9038 |
| E1 | R1 | 0.03 | 0.9557 | 0.9748 | 0.8499 | 0.0586 | 0.8834 | 0.0283 | 0.9752 | 0.8950 | 0.0017 | 0.8711 |
| E1 | R2 | 0 | 0.9851 | 0.9923 | 0.8783 | 0.0312 | 1.6027 | 1.7046 | 1.2652 | 0.9749 | 1.0030 | 0.9903 |
| E1 | R2 | 0.03 | 0.8951 | 0.9328 | 0.8323 | 0.1123 | 0.3130 | 0.3293 | 0.3556 | 0.3629 | 0.3585 | 0.3209 |
| E1 | R3 | 0 | 0.9924 | 0.9961 | 0.8827 | 0.0220 | 0.7572 | 1.7075 | 1.1371 | 0.0012 | 1.0113 | 0.9664 |
| E1 | R3 | 0.03 | 0.9626 | 0.9724 | 0.8512 | 0.0548 | 0.1097 | 0.4500 | 0.5277 | 0.0113 | 0.6652 | 0.6551 |
| E2 | R1 | 0 | 1.0000 | 1.0000 | 0.9994 | 0.0001 | 1.3089 | 0.3176 | 1.0895 | 1.0961 | 0.0000 | 1.0709 |
| E2 | R1 | 0.03 | 0.9701 | 0.9820 | 0.9712 | 0.0327 | 0.8645 | 0.0114 | 0.9327 | 0.9184 | 0.0002 | 0.9180 |
| E2 | R2 | 0 | 0.9451 | 0.9592 | 0.9505 | 0.0556 | 1.1635 | 1.2745 | 1.0525 | 0.5812 | 0.5810 | 0.5810 |
| E2 | R2 | 0.03 | 0.8772 | 0.9065 | 0.9014 | 0.1245 | 0.2871 | 0.3055 | 0.3441 | 0.1395 | 0.1392 | 0.1392 |
| E2 | R3 | 0 | 0.9707 | 0.9806 | 0.9772 | 0.0305 | 0.7148 | 1.4069 | 1.0362 | 0.0000 | 0.6072 | 0.6073 |
| E2 | R3 | 0.03 | 0.9374 | 0.9559 | 0.9524 | 0.0665 | 0.0603 | 0.3913 | 0.4353 | 0.0000 | 0.2085 | 0.2083 |

## Table 2. Detector AUC of -S_k for cut-is-separable (36 points)

| encoder | beta | spectrum | n | AUC | mean S sep | mean S non | max S sep | n non-sep with S < max sep |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| F | 0 | unweighted | 36 | 1.0000 | 0.3596 | 1.1976 | 0.5587 | 0 |
| F | 0 | weighted | 36 | 1.0000 | 0.0134 | 1.0254 | 0.0502 | 0 |
| F | 0.03 | unweighted | 36 | 1.0000 | 0.0199 | 0.7341 | 0.0747 | 0 |
| F | 0.03 | weighted | 36 | 1.0000 | 0.0031 | 1.0064 | 0.0101 | 0 |
| E0 | 0 | unweighted | 36 | 0.9688 | 0.4119 | 1.3122 | 1.1669 | 7 |
| E0 | 0 | weighted | 36 | 1.0000 | 0.0048 | 1.1042 | 0.0147 | 0 |
| E0 | 0.03 | unweighted | 36 | 1.0000 | 0.0614 | 0.5990 | 0.1497 | 0 |
| E0 | 0.03 | weighted | 36 | 1.0000 | 0.0046 | 0.7930 | 0.0116 | 0 |
| E1 | 0 | unweighted | 36 | 0.9375 | 0.5779 | 1.3841 | 1.2533 | 13 |
| E1 | 0 | weighted | 36 | 1.0000 | 0.0033 | 0.9662 | 0.0099 | 0 |
| E1 | 0.03 | unweighted | 36 | 0.9911 | 0.0690 | 0.5477 | 0.2683 | 2 |
| E1 | 0.03 | weighted | 36 | 1.0000 | 0.0065 | 0.5898 | 0.0443 | 0 |
| E2 | 0 | unweighted | 36 | 0.8973 | 0.5162 | 1.1903 | 1.1879 | 14 |
| E2 | 0 | weighted | 36 | 1.0000 | 0.0000 | 0.7321 | 0.0001 | 0 |
| E2 | 0.03 | unweighted | 36 | 1.0000 | 0.0359 | 0.5087 | 0.1614 | 0 |
| E2 | 0.03 | weighted | 36 | 1.0000 | 0.0001 | 0.3816 | 0.0007 | 0 |

## Table 3. Leakage probe test accuracy per encoder

| encoder | mean | min | max | n |
|---|---:|---:|---:|---:|
| F | 0.3504 | 0.3450 | 0.3559 | 24 |
| E0 | 0.3535 | 0.3406 | 0.3800 | 24 |
| E1 | 0.3721 | 0.3365 | 0.4681 | 24 |
| E2 | 0.3641 | 0.3368 | 0.4207 | 24 |

Chance is 1/3.

## Checks

- F (control): detector AUC >= 0.95 for the data-weighted spectrum at beta = 0. **met** (AUC=1.000000)
- E0: detector AUC >= 0.95 for some (beta, spectrum) variant. **met** (beta=0, weighted, AUC=1.000000)
- E1: detector AUC >= 0.9 for some variant. **met** (beta=0, weighted, AUC=1.000000)
- E2: detector AUC >= 0.9 for some variant. **met** (beta=0, weighted, AUC=1.000000)
- For R2, the mean data-weighted S_2 under E1 and under E2 is at least half of its value under E0. **not met** (E0=1.058655, E1=0.680760, E2=0.360128; E1/E0=0.643042, E2/E0=0.340175)
- Every (encoder, rule) reaches test balanced accuracy >= 0.9 at beta = 0. **met** (F/R1=0.998992(min 0.997581), F/R2=0.992764(min 0.976976), F/R3=0.998677(min 0.997354), E0/R1=0.992509(min 0.985484), E0/R2=0.992700(min 0.987014), E0/R3=0.990184(min 0.985644), E1/R1=0.979347(min 0.917386), E1/R2=0.992308(min 0.987731), E1/R3=0.996056(min 0.991978), E2/R1=1.000000(min 1.000000), E2/R2=0.959196(min 0.911547), E2/R3=0.980551(min 0.959262))

## Unfinished or uncertain

Nothing unfinished. 96/96 runs completed in 1068.8 s.

R2 data-weighted S_2 in the check is the mean over both betas and four seeds (eight values per encoder). Split by beta, same four seeds:

- beta=0: E0=1.151733, E1=1.002973 (E1/E0=0.8708), E2=0.581026 (E2/E0=0.5045)
- beta=0.03: E0=0.965578, E1=0.358547 (E1/E0=0.3713), E2=0.139231 (E2/E0=0.1442)

Balanced-accuracy check uses the mean over four seeds for each (encoder, rule) at beta=0. The minimum over those seeds is also >= 0.9 for every pair.

rho_k is the mean of u u^T over the balanced training tuples used to fit the predicate. The leakage probe is trained on all training walks and tested on all test walks.

## Verbatim stdout of the final full run

```
G3b confound experiment
quick=False
cfg={'n_ent': 300, 'n_classes': 3, 'per_class': 100, 'out_deg': 4, 'fdim': 8, 'd': 4, 'hidden': 8, 'K': 4, 'chi': 4, 'q': 2, 'm': 2, 'feat_noise': 0.5, 'emb_noise': 0.3, 'steps': 2000, 'log_every': 500, 'lr_pred': 0.03, 'lr_enc': 0.01, 'betas': (0.0, 0.03), 'data_seeds': (0, 1), 'model_seeds': (0, 1), 'probe_steps': 400, 'probe_lr': 0.1, 'quick': False}
planned runs=96

[world data_seed=0] n_walks=19200 n_train_walks=13440 n_test_walks=5760 in_deg min=0 max=12 mean=4.000 n_in0=5
  rule R1: train_pos=1540 train_neg_avail=11900 train_used=3080 test_n=5760 test_pos=654 test_neg=5106

=== [1/96] enc=F rule=R1 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.493171  train_acc=0.5000  Gmean=0.0707
    step  500/2000  loss=0.130953  train_acc=0.9997  Gmean=0.4080
    step 1000/2000  loss=0.130360  train_acc=1.0000  Gmean=0.4080
    step 1500/2000  loss=0.150730  train_acc=0.9990  Gmean=0.4006
    step 2000/2000  loss=0.135861  train_acc=0.9997  Gmean=0.4102
    DONE acc=1.0000 bacc=1.0000 Gpos=0.7887 Gneg=0.0294 S=[1.4531, 0.5216, 1.1969] Sw=[1.1219, 0.0502, 1.0869] erank=['3.140', '3.128', '3.113', '3.116'] leak=0.3450 time=10.56s

=== [2/96] enc=E0 rule=R1 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.500761  train_acc=0.5000  Gmean=0.0608
    step  500/2000  loss=0.152809  train_acc=0.9974  Gmean=0.3986
    step 1000/2000  loss=0.151352  train_acc=0.9974  Gmean=0.3990
    step 1500/2000  loss=0.151295  train_acc=0.9974  Gmean=0.3991
    step 2000/2000  loss=0.151037  train_acc=0.9977  Gmean=0.3993
    DONE acc=0.9997 bacc=0.9985 Gpos=0.7676 Gneg=0.0311 S=[1.1961, 0.4385, 1.1453] Sw=[1.1021, 0.0147, 1.0837] erank=['2.973', '2.980', '2.980', '2.981'] leak=0.3523 time=9.52s

=== [3/96] enc=E1 rule=R1 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.566492  train_acc=0.5000  Gmean=0.0585
    step  500/2000  loss=0.257669  train_acc=0.9110  Gmean=0.4732
    step 1000/2000  loss=0.256627  train_acc=0.9136  Gmean=0.4727
    step 1500/2000  loss=0.255423  train_acc=0.9159  Gmean=0.4738
    step 2000/2000  loss=0.255045  train_acc=0.9156  Gmean=0.4737
    DONE acc=0.8618 bacc=0.9174 Gpos=0.7731 Gneg=0.1715 S=[1.0117, 0.2269, 0.9255] Sw=[0.3649, 0.0099, 0.4164] erank=['2.097', '2.058', '2.062', '2.082'] leak=0.4681 time=9.65s

=== [4/96] enc=E2 rule=R1 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.516064  train_acc=0.5000  Gmean=0.0572
    step  500/2000  loss=0.001232  train_acc=1.0000  Gmean=0.4991
    step 1000/2000  loss=0.000300  train_acc=1.0000  Gmean=0.4998
    step 1500/2000  loss=0.000230  train_acc=1.0000  Gmean=0.4998
    step 2000/2000  loss=0.000407  train_acc=1.0000  Gmean=0.4997
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9988 Gneg=0.0002 S=[1.4151, 0.4354, 1.0839] Sw=[1.0975, 0.0000, 1.0855] erank=['2.999', '2.997', '2.995', '2.994'] leak=0.3472 time=10.69s

=== [5/96] enc=F rule=R1 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.526382  train_acc=0.5000  Gmean=0.0572
    step  500/2000  loss=0.127922  train_acc=1.0000  Gmean=0.4112
    step 1000/2000  loss=0.125402  train_acc=1.0000  Gmean=0.4145
    step 1500/2000  loss=0.125232  train_acc=1.0000  Gmean=0.4145
    step 2000/2000  loss=0.125205  train_acc=1.0000  Gmean=0.4145
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8022 Gneg=0.0247 S=[1.1253, 0.4653, 1.0593] Sw=[1.0995, 0.0099, 1.0851] erank=['3.140', '3.128', '3.113', '3.116'] leak=0.3450 time=8.87s

=== [6/96] enc=E0 rule=R1 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.567002  train_acc=0.5000  Gmean=0.0598
    step  500/2000  loss=0.162704  train_acc=0.9981  Gmean=0.4185
    step 1000/2000  loss=0.152675  train_acc=0.9974  Gmean=0.4022
    step 1500/2000  loss=0.151557  train_acc=0.9974  Gmean=0.3989
    step 2000/2000  loss=0.151454  train_acc=0.9974  Gmean=0.3991
    DONE acc=0.9997 bacc=0.9985 Gpos=0.7679 Gneg=0.0310 S=[1.2151, 0.4827, 1.0859] Sw=[1.0995, 0.0030, 1.0839] erank=['2.975', '2.981', '2.981', '2.982'] leak=0.3490 time=9.49s

=== [7/96] enc=E1 rule=R1 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.702458  train_acc=0.5000  Gmean=0.0437
    step  500/2000  loss=0.096958  train_acc=0.9994  Gmean=0.4343
    step 1000/2000  loss=0.096743  train_acc=0.9994  Gmean=0.4346
    step 1500/2000  loss=0.096652  train_acc=0.9994  Gmean=0.4349
    step 2000/2000  loss=0.096595  train_acc=0.9997  Gmean=0.4351
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8445 Gneg=0.0225 S=[1.2189, 0.3771, 1.0830] Sw=[1.0981, 0.0062, 1.0860] erank=['2.988', '2.980', '2.983', '2.982'] leak=0.3377 time=9.65s

=== [8/96] enc=E2 rule=R1 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.635000  train_acc=0.5000  Gmean=0.0452
    step  500/2000  loss=0.006254  train_acc=1.0000  Gmean=0.4954
    step 1000/2000  loss=0.000974  train_acc=1.0000  Gmean=0.4993
    step 1500/2000  loss=0.000359  train_acc=1.0000  Gmean=0.4997
    step 2000/2000  loss=0.000187  train_acc=1.0000  Gmean=0.4999
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9997 Gneg=0.0001 S=[1.0586, 0.0162, 1.1163] Sw=[1.0975, 0.0000, 1.0853] erank=['3.000', '2.998', '2.996', '2.994'] leak=0.3469 time=10.70s

=== [9/96] enc=F rule=R1 beta=0.03 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.704125  train_acc=0.5000  Gmean=0.0623
    step  500/2000  loss=0.256551  train_acc=0.9698  Gmean=0.4222
    step 1000/2000  loss=0.184657  train_acc=0.9997  Gmean=0.4081
    step 1500/2000  loss=0.176623  train_acc=1.0000  Gmean=0.4127
    step 2000/2000  loss=0.176588  train_acc=1.0000  Gmean=0.4126
    DONE acc=0.9998 bacc=0.9992 Gpos=0.7969 Gneg=0.0238 S=[0.8657, 0.0047, 1.0431] Sw=[1.0983, 0.0021, 1.0855] erank=['3.140', '3.128', '3.113', '3.116'] leak=0.3450 time=16.95s

=== [10/96] enc=E0 rule=R1 beta=0.03 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.777459  train_acc=0.5000  Gmean=0.0508
    step  500/2000  loss=0.203115  train_acc=0.9974  Gmean=0.3968
    step 1000/2000  loss=0.201249  train_acc=0.9974  Gmean=0.4002
    step 1500/2000  loss=0.201195  train_acc=0.9974  Gmean=0.4000
    step 2000/2000  loss=0.200889  train_acc=0.9974  Gmean=0.4008
    DONE acc=0.9997 bacc=0.9985 Gpos=0.7695 Gneg=0.0322 S=[0.8735, 0.0133, 1.0412] Sw=[1.1009, 0.0116, 1.0855] erank=['2.961', '2.968', '2.971', '2.972'] leak=0.3602 time=17.74s

=== [11/96] enc=E1 rule=R1 beta=0.03 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.667137  train_acc=0.5000  Gmean=0.0557
    step  500/2000  loss=0.300280  train_acc=0.9006  Gmean=0.4836
    step 1000/2000  loss=0.266302  train_acc=0.9071  Gmean=0.4842
    step 1500/2000  loss=0.262943  train_acc=0.9143  Gmean=0.4786
    step 2000/2000  loss=0.275161  train_acc=0.9026  Gmean=0.4987
    DONE acc=0.8227 bacc=0.8994 Gpos=0.8215 Gneg=0.1761 S=[0.7565, 0.1044, 0.6040] Sw=[0.2915, 0.0016, 0.2846] erank=['1.991', '1.976', '1.976', '1.996'] leak=0.3918 time=17.97s

=== [12/96] enc=E2 rule=R1 beta=0.03 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.605600  train_acc=0.5000  Gmean=0.0657
    step  500/2000  loss=0.230201  train_acc=0.9256  Gmean=0.4935
    step 1000/2000  loss=0.060876  train_acc=1.0000  Gmean=0.4988
    step 1500/2000  loss=0.059456  train_acc=1.0000  Gmean=0.4996
    step 2000/2000  loss=0.059171  train_acc=1.0000  Gmean=0.4998
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9994 Gneg=0.0001 S=[1.0258, 0.0099, 1.0522] Sw=[1.0975, 0.0000, 1.0853] erank=['3.000', '2.998', '2.996', '2.994'] leak=0.3505 time=18.85s

=== [13/96] enc=F rule=R1 beta=0.03 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.602482  train_acc=0.5000  Gmean=0.0647
    step  500/2000  loss=0.208442  train_acc=0.9812  Gmean=0.4250
    step 1000/2000  loss=0.213806  train_acc=0.9997  Gmean=0.4141
    step 1500/2000  loss=0.214892  train_acc=1.0000  Gmean=0.4100
    step 2000/2000  loss=0.201766  train_acc=1.0000  Gmean=0.4128
    DONE acc=1.0000 bacc=1.0000 Gpos=0.7882 Gneg=0.0385 S=[0.9953, 0.0747, 1.0991] Sw=[1.0470, 0.0101, 1.0843] erank=['3.140', '3.128', '3.113', '3.116'] leak=0.3450 time=16.75s

=== [14/96] enc=E0 rule=R1 beta=0.03 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.643087  train_acc=0.5000  Gmean=0.0662
    step  500/2000  loss=0.344494  train_acc=0.8740  Gmean=0.4850
    step 1000/2000  loss=0.344320  train_acc=0.8744  Gmean=0.4848
    step 1500/2000  loss=0.344278  train_acc=0.8744  Gmean=0.4849
    step 2000/2000  loss=0.344243  train_acc=0.8744  Gmean=0.4849
    DONE acc=0.7944 bacc=0.8754 Gpos=0.7593 Gneg=0.2113 S=[0.4013, 0.1497, 0.5323] Sw=[0.3366, 0.0018, 0.2682] erank=['1.839', '1.866', '1.816', '1.814'] leak=0.3800 time=17.33s

=== [15/96] enc=E1 rule=R1 beta=0.03 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.639873  train_acc=0.5000  Gmean=0.0659
    step  500/2000  loss=0.283117  train_acc=0.8880  Gmean=0.4925
    step 1000/2000  loss=0.224708  train_acc=0.9779  Gmean=0.4823
    step 1500/2000  loss=0.150289  train_acc=0.9994  Gmean=0.4354
    step 2000/2000  loss=0.150251  train_acc=0.9994  Gmean=0.4354
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8448 Gneg=0.0227 S=[0.8685, 0.0043, 1.0990] Sw=[1.0989, 0.0033, 1.0872] erank=['2.983', '2.978', '2.980', '2.980'] leak=0.3370 time=17.62s

=== [16/96] enc=E2 rule=R1 beta=0.03 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.781580  train_acc=0.5000  Gmean=0.0482
    step  500/2000  loss=0.057656  train_acc=1.0000  Gmean=0.4971
    step 1000/2000  loss=0.054759  train_acc=1.0000  Gmean=0.4993
    step 1500/2000  loss=0.054234  train_acc=1.0000  Gmean=0.4997
    step 2000/2000  loss=0.054029  train_acc=1.0000  Gmean=0.4998
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9994 Gneg=0.0001 S=[0.8676, 0.0000, 1.0986] Sw=[1.0975, 0.0000, 1.0853] erank=['3.000', '2.998', '2.996', '2.994'] leak=0.3474 time=18.56s
  rule R2: train_pos=544 train_neg_avail=12896 train_used=1088 test_n=5760 test_pos=221 test_neg=5539

=== [17/96] enc=F rule=R2 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.486031  train_acc=0.5000  Gmean=0.0700
    step  500/2000  loss=0.095225  train_acc=0.9991  Gmean=0.4304
    step 1000/2000  loss=0.094133  train_acc=0.9991  Gmean=0.4323
    step 1500/2000  loss=0.093787  train_acc=1.0000  Gmean=0.4318
    step 2000/2000  loss=0.093611  train_acc=1.0000  Gmean=0.4318
    DONE acc=0.9995 bacc=0.9997 Gpos=0.8405 Gneg=0.0214 S=[1.1854, 1.3110, 1.1104] Sw=[1.0406, 1.0821, 1.0744] erank=['3.132', '3.130', '3.117', '3.119'] leak=0.3450 time=4.95s

=== [18/96] enc=E0 rule=R2 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.461765  train_acc=0.5000  Gmean=0.0644
    step  500/2000  loss=0.132103  train_acc=0.9991  Gmean=0.4170
    step 1000/2000  loss=0.130980  train_acc=0.9982  Gmean=0.4222
    step 1500/2000  loss=0.130667  train_acc=0.9972  Gmean=0.4236
    step 2000/2000  loss=0.130046  train_acc=0.9982  Gmean=0.4244
    DONE acc=0.9946 bacc=0.9972 Gpos=0.8052 Gneg=0.0485 S=[1.5749, 1.4840, 1.3478] Sw=[1.0899, 1.0879, 1.2633] erank=['2.803', '2.815', '2.822', '2.825'] leak=0.3646 time=5.37s

=== [19/96] enc=E1 rule=R2 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.591564  train_acc=0.5000  Gmean=0.0572
    step  500/2000  loss=0.079715  train_acc=0.9991  Gmean=0.4474
    step 1000/2000  loss=0.079436  train_acc=0.9991  Gmean=0.4486
    step 1500/2000  loss=0.079396  train_acc=0.9991  Gmean=0.4496
    step 2000/2000  loss=0.079388  train_acc=0.9991  Gmean=0.4500
    DONE acc=0.9938 bacc=0.9968 Gpos=0.8729 Gneg=0.0301 S=[1.7797, 1.6860, 1.4302] Sw=[1.0654, 1.0710, 1.0337] erank=['2.865', '2.855', '2.857', '2.843'] leak=0.3490 time=5.55s

=== [20/96] enc=E2 rule=R2 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.537248  train_acc=0.5000  Gmean=0.0556
    step  500/2000  loss=0.003441  train_acc=1.0000  Gmean=0.4971
    step 1000/2000  loss=0.001025  train_acc=1.0000  Gmean=0.4991
    step 1500/2000  loss=0.000457  train_acc=1.0000  Gmean=0.4996
    step 2000/2000  loss=0.000233  train_acc=1.0000  Gmean=0.4998
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9994 Gneg=0.0000 S=[1.8322, 1.8316, 1.2337] Sw=[1.0735, 1.0735, 1.0735] erank=['2.998', '2.999', '2.990', '2.999'] leak=0.3535 time=6.49s

=== [21/96] enc=F rule=R2 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.599653  train_acc=0.5000  Gmean=0.0513
    step  500/2000  loss=0.103176  train_acc=1.0000  Gmean=0.4235
    step 1000/2000  loss=0.095856  train_acc=1.0000  Gmean=0.4267
    step 1500/2000  loss=0.095388  train_acc=1.0000  Gmean=0.4272
    step 2000/2000  loss=0.095340  train_acc=1.0000  Gmean=0.4273
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8330 Gneg=0.0160 S=[1.9347, 1.6225, 1.2267] Sw=[1.1106, 1.1166, 1.0739] erank=['3.132', '3.130', '3.117', '3.119'] leak=0.3450 time=4.77s

=== [22/96] enc=E0 rule=R2 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.574089  train_acc=0.5000  Gmean=0.0591
    step  500/2000  loss=0.133043  train_acc=0.9954  Gmean=0.4205
    step 1000/2000  loss=0.131513  train_acc=0.9972  Gmean=0.4224
    step 1500/2000  loss=0.130405  train_acc=0.9972  Gmean=0.4227
    step 2000/2000  loss=0.130325  train_acc=0.9963  Gmean=0.4230
    DONE acc=0.9941 bacc=0.9969 Gpos=0.8043 Gneg=0.0483 S=[1.0434, 1.0303, 0.8190] Sw=[1.2467, 1.2916, 1.0551] erank=['2.788', '2.801', '2.811', '2.816'] leak=0.3595 time=5.36s

=== [23/96] enc=E1 rule=R2 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.699615  train_acc=0.5000  Gmean=0.0424
    step  500/2000  loss=0.122643  train_acc=0.9899  Gmean=0.4350
    step 1000/2000  loss=0.081893  train_acc=0.9991  Gmean=0.4484
    step 1500/2000  loss=0.082206  train_acc=0.9991  Gmean=0.4420
    step 2000/2000  loss=0.079559  train_acc=0.9991  Gmean=0.4468
    DONE acc=0.9941 bacc=0.9969 Gpos=0.8698 Gneg=0.0267 S=[1.2520, 1.3996, 1.0803] Sw=[1.0761, 1.0683, 1.0571] erank=['2.883', '2.874', '2.871', '2.857'] leak=0.3576 time=5.54s

=== [24/96] enc=E2 rule=R2 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.647460  train_acc=0.5000  Gmean=0.0446
    step  500/2000  loss=0.168357  train_acc=0.9329  Gmean=0.5017
    step 1000/2000  loss=0.148179  train_acc=0.9384  Gmean=0.5051
    step 1500/2000  loss=0.137066  train_acc=0.9393  Gmean=0.5055
    step 2000/2000  loss=0.126734  train_acc=0.9421  Gmean=0.5064
    DONE acc=0.8884 bacc=0.9115 Gpos=0.8747 Gneg=0.1155 S=[0.6014, 0.8023, 0.8432] Sw=[0.1483, 0.1480, 0.1478] erank=['1.964', '1.928', '1.955', '1.926'] leak=0.4122 time=6.45s

=== [25/96] enc=F rule=R2 beta=0.03 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.708062  train_acc=0.5000  Gmean=0.0659
    step  500/2000  loss=0.171749  train_acc=0.9982  Gmean=0.4340
    step 1000/2000  loss=0.163406  train_acc=0.9972  Gmean=0.4283
    step 1500/2000  loss=0.161482  train_acc=0.9991  Gmean=0.4270
    step 2000/2000  loss=0.159207  train_acc=0.9954  Gmean=0.4269
    DONE acc=0.9892 bacc=0.9944 Gpos=0.8249 Gneg=0.0286 S=[0.4991, 0.7966, 0.9024] Sw=[0.8534, 0.9968, 0.9916] erank=['3.132', '3.130', '3.117', '3.119'] leak=0.3450 time=12.55s

=== [26/96] enc=E0 rule=R2 beta=0.03 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.794033  train_acc=0.5000  Gmean=0.0513
    step  500/2000  loss=0.188001  train_acc=0.9881  Gmean=0.4315
    step 1000/2000  loss=0.161895  train_acc=0.9926  Gmean=0.4161
    step 1500/2000  loss=0.158216  train_acc=0.9926  Gmean=0.4177
    step 2000/2000  loss=0.158186  train_acc=0.9926  Gmean=0.4179
    DONE acc=0.9932 bacc=0.9943 Gpos=0.7999 Gneg=0.0433 S=[0.5131, 0.5101, 0.5111] Sw=[1.0609, 1.0773, 1.0555] erank=['2.746', '2.766', '2.776', '2.777'] leak=0.3589 time=13.15s

=== [27/96] enc=E1 rule=R2 beta=0.03 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.598446  train_acc=0.5000  Gmean=0.0611
    step  500/2000  loss=0.224963  train_acc=0.9292  Gmean=0.4721
    step 1000/2000  loss=0.176123  train_acc=0.9844  Gmean=0.4474
    step 1500/2000  loss=0.145417  train_acc=0.9724  Gmean=0.4320
    step 2000/2000  loss=0.167917  train_acc=0.9807  Gmean=0.4118
    DONE acc=0.9854 bacc=0.9664 Gpos=0.7749 Gneg=0.0498 S=[0.4633, 0.4302, 0.3711] Sw=[1.1086, 1.0940, 0.9426] erank=['2.833', '2.823', '2.796', '2.799'] leak=0.3896 time=13.34s

=== [28/96] enc=E2 rule=R2 beta=0.03 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.615121  train_acc=0.5000  Gmean=0.0639
    step  500/2000  loss=0.168453  train_acc=0.9439  Gmean=0.5009
    step 1000/2000  loss=0.148671  train_acc=0.9476  Gmean=0.5055
    step 1500/2000  loss=0.143212  train_acc=0.9513  Gmean=0.5031
    step 2000/2000  loss=0.141156  train_acc=0.9522  Gmean=0.5004
    DONE acc=0.8755 bacc=0.8962 Gpos=0.8577 Gneg=0.1247 S=[0.4207, 0.4232, 0.4142] Sw=[0.0817, 0.0817, 0.0818] erank=['1.910', '1.880', '1.904', '1.923'] leak=0.3620 time=14.35s

=== [29/96] enc=F rule=R2 beta=0.03 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.713395  train_acc=0.5000  Gmean=0.0568
    step  500/2000  loss=0.166334  train_acc=0.9982  Gmean=0.4296
    step 1000/2000  loss=0.156795  train_acc=0.9982  Gmean=0.4150
    step 1500/2000  loss=0.156327  train_acc=0.9982  Gmean=0.4160
    step 2000/2000  loss=0.155734  train_acc=0.9982  Gmean=0.4162
    DONE acc=0.9865 bacc=0.9930 Gpos=0.8148 Gneg=0.0274 S=[0.6269, 0.6859, 0.6811] Sw=[1.0853, 1.0884, 0.8927] erank=['3.132', '3.130', '3.117', '3.119'] leak=0.3450 time=12.65s

=== [30/96] enc=E0 rule=R2 beta=0.03 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.643645  train_acc=0.5000  Gmean=0.0659
    step  500/2000  loss=0.175460  train_acc=0.9972  Gmean=0.4055
    step 1000/2000  loss=0.154998  train_acc=1.0000  Gmean=0.4131
    step 1500/2000  loss=0.154632  train_acc=1.0000  Gmean=0.4138
    step 2000/2000  loss=0.154604  train_acc=1.0000  Gmean=0.4139
    DONE acc=0.9951 bacc=0.9975 Gpos=0.7902 Gneg=0.0367 S=[0.4327, 0.4341, 0.4078] Sw=[1.0655, 1.0796, 1.0294] erank=['2.723', '2.738', '2.750', '2.760'] leak=0.3585 time=14.50s

=== [31/96] enc=E1 rule=R2 beta=0.03 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.640329  train_acc=0.5000  Gmean=0.0663
    step  500/2000  loss=0.208001  train_acc=0.9210  Gmean=0.4850
    step 1000/2000  loss=0.206393  train_acc=0.9237  Gmean=0.4857
    step 1500/2000  loss=0.206295  train_acc=0.9246  Gmean=0.4855
    step 2000/2000  loss=0.205951  train_acc=0.9246  Gmean=0.4851
    DONE acc=0.8582 bacc=0.9197 Gpos=0.8477 Gneg=0.1316 S=[0.2865, 0.2876, 0.2876] Sw=[0.0689, 0.0688, 0.0696] erank=['2.037', '1.971', '1.995', '1.974'] leak=0.3937 time=13.98s

=== [32/96] enc=E2 rule=R2 beta=0.03 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.787945  train_acc=0.5000  Gmean=0.0485
    step  500/2000  loss=0.149831  train_acc=0.9458  Gmean=0.4996
    step 1000/2000  loss=0.140684  train_acc=0.9513  Gmean=0.5004
    step 1500/2000  loss=0.126203  train_acc=0.9596  Gmean=0.5036
    step 2000/2000  loss=0.122548  train_acc=0.9596  Gmean=0.5019
    DONE acc=0.8948 bacc=0.9192 Gpos=0.8907 Gneg=0.1137 S=[0.2210, 0.2917, 0.3231] Sw=[0.1189, 0.1181, 0.1181] erank=['1.953', '1.927', '1.925', '1.944'] leak=0.3705 time=14.50s
  rule R3: train_pos=513 train_neg_avail=12927 train_used=1026 test_n=5760 test_pos=213 test_neg=5547

=== [33/96] enc=F rule=R3 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.317565  train_acc=0.5000  Gmean=0.0786
    step  500/2000  loss=0.124023  train_acc=0.9903  Gmean=0.4287
    step 1000/2000  loss=0.096442  train_acc=1.0000  Gmean=0.4283
    step 1500/2000  loss=0.093408  train_acc=1.0000  Gmean=0.4309
    step 2000/2000  loss=0.093206  train_acc=1.0000  Gmean=0.4312
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8369 Gneg=0.0181 S=[0.0059, 0.9605, 0.8913] Sw=[0.0008, 1.0888, 1.0841] erank=['2.277', '3.126', '3.119', '3.126'] leak=0.3450 time=4.69s

=== [34/96] enc=E0 rule=R3 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.589773  train_acc=0.5000  Gmean=0.0533
    step  500/2000  loss=0.123581  train_acc=0.9971  Gmean=0.4291
    step 1000/2000  loss=0.122505  train_acc=0.9971  Gmean=0.4293
    step 1500/2000  loss=0.122441  train_acc=0.9971  Gmean=0.4300
    step 2000/2000  loss=0.121072  train_acc=0.9961  Gmean=0.4365
    DONE acc=0.9877 bacc=0.9913 Gpos=0.8343 Gneg=0.0530 S=[0.2735, 1.7496, 1.2323] Sw=[0.0006, 1.4191, 1.1928] erank=['2.061', '2.900', '2.899', '2.884'] leak=0.3599 time=5.29s

=== [35/96] enc=E1 rule=R3 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.607629  train_acc=0.5000  Gmean=0.0564
    step  500/2000  loss=0.086254  train_acc=0.9903  Gmean=0.4579
    step 1000/2000  loss=0.077178  train_acc=0.9981  Gmean=0.4543
    step 1500/2000  loss=0.076412  train_acc=0.9981  Gmean=0.4560
    step 2000/2000  loss=0.076283  train_acc=0.9981  Gmean=0.4559
    DONE acc=0.9845 bacc=0.9920 Gpos=0.8865 Gneg=0.0334 S=[0.7995, 1.6957, 1.0092] Sw=[0.0004, 1.1201, 1.0233] erank=['2.077', '2.928', '2.937', '2.920'] leak=0.3365 time=5.47s

=== [36/96] enc=E2 rule=R3 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.611990  train_acc=0.5000  Gmean=0.0521
    step  500/2000  loss=0.080118  train_acc=0.9717  Gmean=0.5020
    step 1000/2000  loss=0.054576  train_acc=0.9795  Gmean=0.5014
    step 1500/2000  loss=0.051722  train_acc=0.9786  Gmean=0.5016
    step 2000/2000  loss=0.049216  train_acc=0.9786  Gmean=0.5014
    DONE acc=0.9417 bacc=0.9629 Gpos=0.9602 Gneg=0.0589 S=[0.7015, 1.4446, 0.9292] Sw=[0.0000, 0.1220, 0.1227] erank=['1.902', '1.989', '2.000', '2.017'] leak=0.3589 time=6.46s

=== [37/96] enc=F rule=R3 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.396819  train_acc=0.5000  Gmean=0.0686
    step  500/2000  loss=0.097723  train_acc=1.0000  Gmean=0.4264
    step 1000/2000  loss=0.095581  train_acc=1.0000  Gmean=0.4278
    step 1500/2000  loss=0.095444  train_acc=1.0000  Gmean=0.4279
    step 2000/2000  loss=0.095307  train_acc=1.0000  Gmean=0.4281
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8322 Gneg=0.0162 S=[0.0052, 1.8187, 1.1777] Sw=[0.0013, 1.1417, 1.0928] erank=['2.277', '3.126', '3.119', '3.126'] leak=0.3450 time=4.74s

=== [38/96] enc=E0 rule=R3 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.613313  train_acc=0.5000  Gmean=0.0561
    step  500/2000  loss=0.175707  train_acc=0.9542  Gmean=0.4620
    step 1000/2000  loss=0.131683  train_acc=0.9971  Gmean=0.4291
    step 1500/2000  loss=0.125012  train_acc=0.9932  Gmean=0.4235
    step 2000/2000  loss=0.127235  train_acc=0.9942  Gmean=0.4259
    DONE acc=0.9830 bacc=0.9889 Gpos=0.8191 Gneg=0.0453 S=[1.1669, 1.7168, 1.2504] Sw=[0.0022, 1.2408, 1.1567] erank=['2.097', '2.942', '2.945', '2.933'] leak=0.3646 time=5.27s

=== [39/96] enc=E1 rule=R3 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.708103  train_acc=0.5000  Gmean=0.0428
    step  500/2000  loss=0.076454  train_acc=0.9981  Gmean=0.4556
    step 1000/2000  loss=0.076237  train_acc=0.9981  Gmean=0.4562
    step 1500/2000  loss=0.075987  train_acc=0.9981  Gmean=0.4558
    step 2000/2000  loss=0.075896  train_acc=0.9981  Gmean=0.4561
    DONE acc=0.9851 bacc=0.9922 Gpos=0.8870 Gneg=0.0337 S=[1.2533, 1.5947, 1.0890] Sw=[0.0004, 1.1509, 1.0702] erank=['2.074', '2.926', '2.934', '2.917'] leak=0.3365 time=5.48s

=== [40/96] enc=E2 rule=R3 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.658545  train_acc=0.5000  Gmean=0.0433
    step  500/2000  loss=0.005668  train_acc=1.0000  Gmean=0.4956
    step 1000/2000  loss=0.001342  train_acc=1.0000  Gmean=0.4989
    step 1500/2000  loss=0.000672  train_acc=1.0000  Gmean=0.4994
    step 2000/2000  loss=0.000401  train_acc=1.0000  Gmean=0.4997
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9992 Gneg=0.0001 S=[0.1793, 1.3050, 1.1882] Sw=[0.0000, 1.0861, 1.0861] erank=['2.094', '2.995', '2.997', '2.999'] leak=0.3549 time=6.44s

=== [41/96] enc=F rule=R3 beta=0.03 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.656238  train_acc=0.5000  Gmean=0.0797
    step  500/2000  loss=0.125240  train_acc=1.0000  Gmean=0.4253
    step 1000/2000  loss=0.124885  train_acc=1.0000  Gmean=0.4252
    step 1500/2000  loss=0.124691  train_acc=1.0000  Gmean=0.4253
    step 2000/2000  loss=0.124645  train_acc=1.0000  Gmean=0.4254
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8248 Gneg=0.0163 S=[0.0022, 0.6598, 0.6521] Sw=[0.0010, 1.0851, 1.0826] erank=['2.277', '3.126', '3.119', '3.126'] leak=0.3450 time=12.60s

=== [42/96] enc=E0 rule=R3 beta=0.03 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.733440  train_acc=0.5000  Gmean=0.0540
    step  500/2000  loss=0.177405  train_acc=0.9834  Gmean=0.4525
    step 1000/2000  loss=0.169739  train_acc=0.9883  Gmean=0.4314
    step 1500/2000  loss=0.184974  train_acc=0.9883  Gmean=0.4137
    step 2000/2000  loss=0.172778  train_acc=0.9893  Gmean=0.4253
    DONE acc=0.9743 bacc=0.9844 Gpos=0.8097 Gneg=0.0509 S=[0.0568, 0.9263, 0.3579] Sw=[0.0082, 1.1112, 0.4820] erank=['2.112', '2.933', '2.933', '2.924'] leak=0.3726 time=13.08s

=== [43/96] enc=E1 rule=R3 beta=0.03 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.661612  train_acc=0.5000  Gmean=0.0568
    step  500/2000  loss=0.174871  train_acc=0.9854  Gmean=0.5101
    step 1000/2000  loss=0.151756  train_acc=0.9990  Gmean=0.4426
    step 1500/2000  loss=0.147200  train_acc=0.9990  Gmean=0.4333
    step 2000/2000  loss=0.171467  train_acc=0.9708  Gmean=0.4125
    DONE acc=0.9960 bacc=0.9776 Gpos=0.7924 Gneg=0.0376 S=[0.2683, 0.5281, 0.5229] Sw=[0.0443, 1.0447, 1.0240] erank=['2.118', '2.739', '2.726', '2.739'] leak=0.4082 time=13.22s

=== [44/96] enc=E2 rule=R3 beta=0.03 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.601660  train_acc=0.5000  Gmean=0.0656
    step  500/2000  loss=0.123628  train_acc=0.9620  Gmean=0.5078
    step 1000/2000  loss=0.106021  train_acc=0.9717  Gmean=0.5033
    step 1500/2000  loss=0.094230  train_acc=0.9727  Gmean=0.5086
    step 2000/2000  loss=0.092252  train_acc=0.9727  Gmean=0.5072
    DONE acc=0.9330 bacc=0.9607 Gpos=0.9468 Gneg=0.0743 S=[0.1614, 0.4595, 0.6520] Sw=[0.0000, 0.1354, 0.1353] erank=['1.809', '1.880', '1.865', '1.864'] leak=0.3597 time=14.30s

=== [45/96] enc=F rule=R3 beta=0.03 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.832549  train_acc=0.5000  Gmean=0.0520
    step  500/2000  loss=0.145762  train_acc=0.9864  Gmean=0.4367
    step 1000/2000  loss=0.144281  train_acc=0.9961  Gmean=0.4314
    step 1500/2000  loss=0.130528  train_acc=1.0000  Gmean=0.4201
    step 2000/2000  loss=0.130232  train_acc=1.0000  Gmean=0.4212
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8166 Gneg=0.0135 S=[0.0024, 0.6956, 0.6699] Sw=[0.0010, 1.0902, 1.0830] erank=['2.277', '3.126', '3.119', '3.126'] leak=0.3450 time=12.63s

=== [46/96] enc=E0 rule=R3 beta=0.03 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.624746  train_acc=0.5000  Gmean=0.0660
    step  500/2000  loss=0.188578  train_acc=0.9542  Gmean=0.4612
    step 1000/2000  loss=0.187306  train_acc=0.9542  Gmean=0.4612
    step 1500/2000  loss=0.186506  train_acc=0.9542  Gmean=0.4612
    step 2000/2000  loss=0.186436  train_acc=0.9542  Gmean=0.4612
    DONE acc=0.9307 bacc=0.9618 Gpos=0.8376 Gneg=0.0806 S=[0.0485, 0.3295, 0.2973] Sw=[0.0010, 0.1086, 0.1086] erank=['1.865', '1.834', '1.825', '1.843'] leak=0.3467 time=13.14s

=== [47/96] enc=E1 rule=R3 beta=0.03 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.650838  train_acc=0.5000  Gmean=0.0666
    step  500/2000  loss=0.116324  train_acc=0.9990  Gmean=0.4453
    step 1000/2000  loss=0.114044  train_acc=0.9990  Gmean=0.4454
    step 1500/2000  loss=0.112263  train_acc=0.9990  Gmean=0.4453
    step 2000/2000  loss=0.112188  train_acc=0.9990  Gmean=0.4455
    DONE acc=0.9979 bacc=0.9989 Gpos=0.8706 Gneg=0.0252 S=[0.0890, 0.6446, 0.6533] Sw=[0.0004, 1.0882, 1.0686] erank=['2.084', '2.834', '2.833', '2.822'] leak=0.3503 time=13.21s

=== [48/96] enc=E2 rule=R3 beta=0.03 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.773422  train_acc=0.5000  Gmean=0.0490
    step  500/2000  loss=0.090371  train_acc=0.9698  Gmean=0.4999
    step 1000/2000  loss=0.078140  train_acc=0.9795  Gmean=0.5049
    step 1500/2000  loss=0.055530  train_acc=0.9844  Gmean=0.5000
    step 2000/2000  loss=0.054571  train_acc=0.9844  Gmean=0.5026
    DONE acc=0.9396 bacc=0.9596 Gpos=0.9645 Gneg=0.0642 S=[0.0005, 0.3489, 0.3489] Sw=[0.0000, 0.1259, 0.1259] erank=['1.952', '2.184', '2.131', '2.103'] leak=0.3845 time=14.19s

[world data_seed=1] n_walks=19200 n_train_walks=13440 n_test_walks=5760 in_deg min=0 max=11 mean=4.000 n_in0=5
  rule R1: train_pos=1473 train_neg_avail=11967 train_used=2946 test_n=5760 test_pos=620 test_neg=5140

=== [49/96] enc=F rule=R1 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.717743  train_acc=0.5000  Gmean=0.0456
    step  500/2000  loss=0.172887  train_acc=0.9959  Gmean=0.3937
    step 1000/2000  loss=0.129917  train_acc=0.9997  Gmean=0.4085
    step 1500/2000  loss=0.128606  train_acc=0.9997  Gmean=0.4101
    step 2000/2000  loss=0.128302  train_acc=0.9997  Gmean=0.4105
    DONE acc=0.9995 bacc=0.9976 Gpos=0.7937 Gneg=0.0248 S=[0.9834, 0.3425, 1.0652] Sw=[1.0953, 0.0098, 1.0585] erank=['3.120', '3.115', '3.112', '3.105'] leak=0.3559 time=8.58s

=== [50/96] enc=E0 rule=R1 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.564264  train_acc=0.5000  Gmean=0.0524
    step  500/2000  loss=0.143404  train_acc=0.9874  Gmean=0.4054
    step 1000/2000  loss=0.143138  train_acc=0.9878  Gmean=0.4053
    step 1500/2000  loss=0.142122  train_acc=0.9902  Gmean=0.4083
    step 2000/2000  loss=0.142885  train_acc=0.9878  Gmean=0.4056
    DONE acc=0.9969 bacc=0.9855 Gpos=0.7782 Gneg=0.0283 S=[1.3235, 0.1197, 1.2671] Sw=[1.0954, 0.0051, 1.0590] erank=['2.986', '2.988', '2.976', '2.967'] leak=0.3406 time=9.17s

=== [51/96] enc=E1 rule=R1 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.499022  train_acc=0.5000  Gmean=0.0584
    step  500/2000  loss=0.155025  train_acc=0.9868  Gmean=0.4714
    step 1000/2000  loss=0.080186  train_acc=0.9997  Gmean=0.4443
    step 1500/2000  loss=0.080192  train_acc=0.9997  Gmean=0.4445
    step 2000/2000  loss=0.080028  train_acc=0.9997  Gmean=0.4445
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8669 Gneg=0.0181 S=[1.3122, 0.4845, 1.0821] Sw=[1.0959, 0.0029, 1.0565] erank=['2.996', '2.993', '2.980', '2.968'] leak=0.3415 time=9.37s

=== [52/96] enc=E2 rule=R1 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.501886  train_acc=0.5000  Gmean=0.0639
    step  500/2000  loss=0.007130  train_acc=1.0000  Gmean=0.4951
    step 1000/2000  loss=0.001640  train_acc=1.0000  Gmean=0.4989
    step 1500/2000  loss=0.000556  train_acc=1.0000  Gmean=0.4996
    step 2000/2000  loss=0.000218  train_acc=1.0000  Gmean=0.4998
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9996 Gneg=0.0001 S=[1.3520, 0.3004, 1.0874] Sw=[1.0947, 0.0000, 1.0564] erank=['2.998', '2.998', '2.984', '2.980'] leak=0.3417 time=10.30s

=== [53/96] enc=F rule=R1 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.453347  train_acc=0.5000  Gmean=0.0661
    step  500/2000  loss=0.129780  train_acc=0.9997  Gmean=0.4089
    step 1000/2000  loss=0.127861  train_acc=0.9997  Gmean=0.4112
    step 1500/2000  loss=0.127727  train_acc=0.9997  Gmean=0.4115
    step 2000/2000  loss=0.127359  train_acc=0.9997  Gmean=0.4117
    DONE acc=0.9997 bacc=0.9984 Gpos=0.7963 Gneg=0.0255 S=[1.0034, 0.4727, 1.0573] Sw=[1.0979, 0.0170, 1.0588] erank=['3.120', '3.115', '3.112', '3.105'] leak=0.3559 time=8.53s

=== [54/96] enc=E0 rule=R1 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.672093  train_acc=0.5000  Gmean=0.0465
    step  500/2000  loss=0.141685  train_acc=0.9891  Gmean=0.4108
    step 1000/2000  loss=0.141541  train_acc=0.9888  Gmean=0.4106
    step 1500/2000  loss=0.141486  train_acc=0.9888  Gmean=0.4106
    step 2000/2000  loss=0.141432  train_acc=0.9888  Gmean=0.4106
    DONE acc=0.9969 bacc=0.9876 Gpos=0.7841 Gneg=0.0328 S=[1.1859, 0.1737, 1.2595] Sw=[1.0916, 0.0037, 1.0535] erank=['2.951', '2.955', '2.942', '2.932'] leak=0.3406 time=9.13s

=== [55/96] enc=E1 rule=R1 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.567663  train_acc=0.5000  Gmean=0.0533
    step  500/2000  loss=0.080157  train_acc=0.9997  Gmean=0.4444
    step 1000/2000  loss=0.080035  train_acc=0.9997  Gmean=0.4445
    step 1500/2000  loss=0.080000  train_acc=0.9997  Gmean=0.4446
    step 2000/2000  loss=0.080033  train_acc=0.9997  Gmean=0.4447
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8672 Gneg=0.0183 S=[1.3728, 0.5056, 1.0804] Sw=[1.0960, 0.0026, 1.0563] erank=['2.995', '2.991', '2.979', '2.966'] leak=0.3458 time=9.36s

=== [56/96] enc=E2 rule=R1 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.589416  train_acc=0.5000  Gmean=0.0508
    step  500/2000  loss=0.004421  train_acc=1.0000  Gmean=0.4971
    step 1000/2000  loss=0.000961  train_acc=1.0000  Gmean=0.4994
    step 1500/2000  loss=0.000383  train_acc=1.0000  Gmean=0.4998
    step 2000/2000  loss=0.000212  train_acc=1.0000  Gmean=0.4999
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9996 Gneg=0.0001 S=[1.4100, 0.5183, 1.0703] Sw=[1.0947, 0.0000, 1.0564] erank=['2.998', '2.998', '2.984', '2.980'] leak=0.3368 time=10.31s

=== [57/96] enc=F rule=R1 beta=0.03 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.564111  train_acc=0.5000  Gmean=0.0624
    step  500/2000  loss=0.181114  train_acc=0.9997  Gmean=0.4092
    step 1000/2000  loss=0.180521  train_acc=0.9997  Gmean=0.4093
    step 1500/2000  loss=0.180458  train_acc=0.9997  Gmean=0.4093
    step 2000/2000  loss=0.180343  train_acc=0.9997  Gmean=0.4094
    DONE acc=0.9997 bacc=0.9984 Gpos=0.7922 Gneg=0.0252 S=[0.8687, 0.0038, 1.0408] Sw=[1.0938, 0.0013, 1.0587] erank=['3.120', '3.115', '3.112', '3.105'] leak=0.3559 time=16.50s

=== [58/96] enc=E0 rule=R1 beta=0.03 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.456109  train_acc=0.5000  Gmean=0.0870
    step  500/2000  loss=0.198764  train_acc=0.9905  Gmean=0.4155
    step 1000/2000  loss=0.193822  train_acc=0.9881  Gmean=0.4050
    step 1500/2000  loss=0.193893  train_acc=0.9885  Gmean=0.4046
    step 2000/2000  loss=0.193356  train_acc=0.9881  Gmean=0.4050
    DONE acc=0.9967 bacc=0.9847 Gpos=0.7774 Gneg=0.0277 S=[0.8691, 0.0057, 1.0411] Sw=[1.0951, 0.0051, 1.0577] erank=['2.989', '2.990', '2.979', '2.971'] leak=0.3406 time=17.15s

=== [59/96] enc=E1 rule=R1 beta=0.03 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.456529  train_acc=0.5000  Gmean=0.0827
    step  500/2000  loss=0.279632  train_acc=0.9250  Gmean=0.4742
    step 1000/2000  loss=0.141386  train_acc=0.9959  Gmean=0.4502
    step 1500/2000  loss=0.134117  train_acc=0.9997  Gmean=0.4444
    step 2000/2000  loss=0.133933  train_acc=0.9997  Gmean=0.4441
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8666 Gneg=0.0178 S=[0.8685, 0.0023, 1.0987] Sw=[1.0948, 0.0006, 1.0563] erank=['2.998', '2.994', '2.982', '2.971'] leak=0.3444 time=17.42s

=== [60/96] enc=E2 rule=R1 beta=0.03 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.680293  train_acc=0.5000  Gmean=0.0580
    step  500/2000  loss=0.341945  train_acc=0.8299  Gmean=0.4013
    step 1000/2000  loss=0.052057  train_acc=1.0000  Gmean=0.4987
    step 1500/2000  loss=0.050854  train_acc=1.0000  Gmean=0.4996
    step 2000/2000  loss=0.050526  train_acc=1.0000  Gmean=0.4998
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9995 Gneg=0.0001 S=[0.8676, 0.0000, 1.0397] Sw=[1.0947, 0.0000, 1.0564] erank=['2.998', '2.998', '2.984', '2.980'] leak=0.3424 time=18.38s

=== [61/96] enc=F rule=R1 beta=0.03 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.627829  train_acc=0.5000  Gmean=0.0577
    step  500/2000  loss=0.186647  train_acc=0.9997  Gmean=0.4097
    step 1000/2000  loss=0.185491  train_acc=0.9997  Gmean=0.4064
    step 1500/2000  loss=0.178863  train_acc=0.9997  Gmean=0.4105
    step 2000/2000  loss=0.178744  train_acc=0.9997  Gmean=0.4106
    DONE acc=0.9995 bacc=0.9976 Gpos=0.7948 Gneg=0.0252 S=[0.8699, 0.0049, 1.0397] Sw=[1.0943, 0.0030, 1.0574] erank=['3.120', '3.115', '3.112', '3.105'] leak=0.3559 time=16.65s

=== [62/96] enc=E0 rule=R1 beta=0.03 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.665787  train_acc=0.5000  Gmean=0.0562
    step  500/2000  loss=0.366222  train_acc=0.8795  Gmean=0.4844
    step 1000/2000  loss=0.365898  train_acc=0.8805  Gmean=0.4841
    step 1500/2000  loss=0.366234  train_acc=0.8809  Gmean=0.4821
    step 2000/2000  loss=0.365504  train_acc=0.8802  Gmean=0.4838
    DONE acc=0.8019 bacc=0.8748 Gpos=0.7583 Gneg=0.2069 S=[0.7068, 0.0434, 0.7058] Sw=[0.3340, 0.0028, 0.3554] erank=['1.874', '1.876', '1.876', '1.891'] leak=0.3623 time=17.00s

=== [63/96] enc=E1 rule=R1 beta=0.03 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.645715  train_acc=0.5000  Gmean=0.0605
    step  500/2000  loss=0.147174  train_acc=0.9997  Gmean=0.4433
    step 1000/2000  loss=0.142573  train_acc=0.9997  Gmean=0.4440
    step 1500/2000  loss=0.142522  train_acc=0.9997  Gmean=0.4443
    step 2000/2000  loss=0.142445  train_acc=0.9997  Gmean=0.4444
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8668 Gneg=0.0180 S=[1.0401, 0.0025, 1.0992] Sw=[1.0947, 0.0014, 1.0565] erank=['2.997', '2.993', '2.981', '2.970'] leak=0.3438 time=17.25s

=== [64/96] enc=E2 rule=R1 beta=0.03 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.636147  train_acc=0.5000  Gmean=0.0583
    step  500/2000  loss=0.218289  train_acc=0.9308  Gmean=0.5051
    step 1000/2000  loss=0.191936  train_acc=0.9369  Gmean=0.4999
    step 1500/2000  loss=0.189457  train_acc=0.9396  Gmean=0.5028
    step 2000/2000  loss=0.195770  train_acc=0.9389  Gmean=0.5004
    DONE acc=0.8806 bacc=0.9281 Gpos=0.8863 Gneg=0.1304 S=[0.6970, 0.0357, 0.5404] Sw=[0.3837, 0.0007, 0.4449] erank=['2.466', '2.295', '2.434', '2.289'] leak=0.4207 time=18.23s
  rule R2: train_pos=488 train_neg_avail=12952 train_used=976 test_n=5760 test_pos=177 test_neg=5583

=== [65/96] enc=F rule=R2 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.688884  train_acc=0.5000  Gmean=0.0477
    step  500/2000  loss=0.107064  train_acc=1.0000  Gmean=0.4168
    step 1000/2000  loss=0.110821  train_acc=0.9990  Gmean=0.4219
    step 1500/2000  loss=0.105327  train_acc=1.0000  Gmean=0.4209
    step 2000/2000  loss=0.103919  train_acc=1.0000  Gmean=0.4182
    DONE acc=0.9997 bacc=0.9944 Gpos=0.8123 Gneg=0.0167 S=[1.3303, 1.4866, 1.1089] Sw=[0.9032, 0.9069, 0.8948] erank=['3.115', '3.075', '3.080', '3.104'] leak=0.3559 time=4.67s

=== [66/96] enc=E0 rule=R2 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.607591  train_acc=0.5000  Gmean=0.0514
    step  500/2000  loss=0.126097  train_acc=0.9939  Gmean=0.4202
    step 1000/2000  loss=0.125407  train_acc=0.9928  Gmean=0.4203
    step 1500/2000  loss=0.125111  train_acc=0.9939  Gmean=0.4181
    step 2000/2000  loss=0.124334  train_acc=0.9939  Gmean=0.4191
    DONE acc=0.9852 bacc=0.9897 Gpos=0.7961 Gneg=0.0396 S=[1.4616, 1.5365, 1.2985] Sw=[1.1242, 0.9881, 0.9716] erank=['2.830', '2.818', '2.800', '2.820'] leak=0.3427 time=5.24s

=== [67/96] enc=E1 rule=R2 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.514835  train_acc=0.5000  Gmean=0.0566
    step  500/2000  loss=0.068733  train_acc=0.9990  Gmean=0.4507
    step 1000/2000  loss=0.065152  train_acc=0.9980  Gmean=0.4564
    step 1500/2000  loss=0.065698  train_acc=0.9980  Gmean=0.4557
    step 2000/2000  loss=0.066217  train_acc=0.9980  Gmean=0.4557
    DONE acc=0.9762 bacc=0.9877 Gpos=0.8842 Gneg=0.0342 S=[1.2307, 1.6966, 1.1561] Sw=[0.8526, 0.9416, 0.9398] erank=['2.971', '2.931', '2.940', '2.947'] leak=0.3795 time=5.45s

=== [68/96] enc=E2 rule=R2 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.502452  train_acc=0.5000  Gmean=0.0658
    step  500/2000  loss=0.005325  train_acc=1.0000  Gmean=0.4957
    step 1000/2000  loss=0.000864  train_acc=1.0000  Gmean=0.4993
    step 1500/2000  loss=0.000336  train_acc=1.0000  Gmean=0.4997
    step 2000/2000  loss=0.000182  train_acc=1.0000  Gmean=0.4998
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9996 Gneg=0.0000 S=[1.5635, 1.7522, 1.4922] Sw=[0.9013, 0.9013, 0.9013] erank=['2.988', '2.949', '2.958', '2.974'] leak=0.3384 time=6.38s

=== [69/96] enc=F rule=R2 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.482507  train_acc=0.5000  Gmean=0.0620
    step  500/2000  loss=0.123301  train_acc=0.9918  Gmean=0.4230
    step 1000/2000  loss=0.107380  train_acc=0.9949  Gmean=0.4282
    step 1500/2000  loss=0.106262  train_acc=0.9980  Gmean=0.4272
    step 2000/2000  loss=0.106268  train_acc=0.9959  Gmean=0.4290
    DONE acc=0.9660 bacc=0.9770 Gpos=0.8222 Gneg=0.0452 S=[0.7889, 1.1503, 1.0177] Sw=[0.7360, 0.9695, 0.9574] erank=['3.115', '3.075', '3.080', '3.104'] leak=0.3559 time=4.69s

=== [70/96] enc=E0 rule=R2 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.646996  train_acc=0.5000  Gmean=0.0477
    step  500/2000  loss=0.125766  train_acc=0.9949  Gmean=0.4211
    step 1000/2000  loss=0.121680  train_acc=0.9908  Gmean=0.4326
    step 1500/2000  loss=0.120876  train_acc=0.9918  Gmean=0.4332
    step 2000/2000  loss=0.120705  train_acc=0.9918  Gmean=0.4327
    DONE acc=0.9748 bacc=0.9870 Gpos=0.8189 Gneg=0.0546 S=[1.5948, 1.6390, 1.2244] Sw=[1.1908, 1.2393, 1.1075] erank=['2.901', '2.894', '2.877', '2.892'] leak=0.3451 time=5.24s

=== [71/96] enc=E1 rule=R2 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.569865  train_acc=0.5000  Gmean=0.0540
    step  500/2000  loss=0.155020  train_acc=0.9539  Gmean=0.4928
    step 1000/2000  loss=0.068209  train_acc=1.0000  Gmean=0.4535
    step 1500/2000  loss=0.065507  train_acc=0.9990  Gmean=0.4556
    step 2000/2000  loss=0.064897  train_acc=0.9980  Gmean=0.4566
    DONE acc=0.9764 bacc=0.9878 Gpos=0.8862 Gneg=0.0337 S=[2.1485, 2.0363, 1.3942] Sw=[0.9053, 0.9309, 0.9307] erank=['2.972', '2.932', '2.938', '2.945'] leak=0.3592 time=5.45s

=== [72/96] enc=E2 rule=R2 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.598655  train_acc=0.5000  Gmean=0.0513
    step  500/2000  loss=0.104986  train_acc=0.9498  Gmean=0.5074
    step 1000/2000  loss=0.069215  train_acc=0.9693  Gmean=0.4991
    step 1500/2000  loss=0.063275  train_acc=0.9672  Gmean=0.4984
    step 2000/2000  loss=0.056339  train_acc=0.9734  Gmean=0.5001
    DONE acc=0.8922 bacc=0.9252 Gpos=0.9285 Gneg=0.1067 S=[0.6569, 0.7120, 0.6408] Sw=[0.2015, 0.2013, 0.2013] erank=['2.136', '2.077', '2.073', '2.097'] leak=0.3757 time=6.40s

=== [73/96] enc=F rule=R2 beta=0.03 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.510271  train_acc=0.5000  Gmean=0.0674
    step  500/2000  loss=0.172943  train_acc=0.9990  Gmean=0.4105
    step 1000/2000  loss=0.165489  train_acc=0.9990  Gmean=0.4042
    step 1500/2000  loss=0.145043  train_acc=0.9990  Gmean=0.4081
    step 2000/2000  loss=0.145032  train_acc=0.9990  Gmean=0.4081
    DONE acc=0.9872 bacc=0.9879 Gpos=0.7944 Gneg=0.0254 S=[0.3966, 0.5630, 0.5572] Sw=[0.8187, 1.0132, 1.0127] erank=['3.115', '3.075', '3.080', '3.104'] leak=0.3559 time=12.84s

=== [74/96] enc=E0 rule=R2 beta=0.03 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.459626  train_acc=0.5000  Gmean=0.0889
    step  500/2000  loss=0.216863  train_acc=0.9744  Gmean=0.4144
    step 1000/2000  loss=0.173027  train_acc=0.9887  Gmean=0.4329
    step 1500/2000  loss=0.172236  train_acc=0.9857  Gmean=0.4211
    step 2000/2000  loss=0.172401  train_acc=0.9836  Gmean=0.4212
    DONE acc=0.9731 bacc=0.9806 Gpos=0.8033 Gneg=0.0495 S=[0.4856, 0.7462, 0.7437] Sw=[0.5132, 0.8481, 0.8435] erank=['2.900', '2.879', '2.870', '2.890'] leak=0.3410 time=13.56s

=== [75/96] enc=E1 rule=R2 beta=0.03 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.457215  train_acc=0.5000  Gmean=0.0849
    step  500/2000  loss=0.172213  train_acc=0.9355  Gmean=0.4872
    step 1000/2000  loss=0.170942  train_acc=0.9355  Gmean=0.4874
    step 1500/2000  loss=0.170861  train_acc=0.9365  Gmean=0.4871
    step 2000/2000  loss=0.170844  train_acc=0.9365  Gmean=0.4870
    DONE acc=0.8590 bacc=0.9163 Gpos=0.8515 Gneg=0.1377 S=[0.2159, 0.2637, 0.3722] Sw=[0.1609, 0.1583, 0.1583] erank=['1.902', '1.939', '1.947', '1.948'] leak=0.4003 time=12.95s

=== [76/96] enc=E2 rule=R2 beta=0.03 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.699680  train_acc=0.5000  Gmean=0.0569
    step  500/2000  loss=0.128035  train_acc=0.9447  Gmean=0.5044
    step 1000/2000  loss=0.100247  train_acc=0.9580  Gmean=0.5037
    step 1500/2000  loss=0.097824  train_acc=0.9621  Gmean=0.5023
    step 2000/2000  loss=0.094682  train_acc=0.9611  Gmean=0.5058
    DONE acc=0.8694 bacc=0.9053 Gpos=0.9264 Gneg=0.1294 S=[0.2715, 0.2713, 0.2713] Sw=[0.1871, 0.1869, 0.1869] erank=['1.914', '1.942', '1.949', '1.950'] leak=0.4101 time=13.82s

=== [77/96] enc=F rule=R2 beta=0.03 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.639941  train_acc=0.5000  Gmean=0.0566
    step  500/2000  loss=0.178620  train_acc=0.9928  Gmean=0.4273
    step 1000/2000  loss=0.158891  train_acc=0.9949  Gmean=0.4178
    step 1500/2000  loss=0.157136  train_acc=0.9969  Gmean=0.4146
    step 2000/2000  loss=0.157019  train_acc=0.9969  Gmean=0.4142
    DONE acc=0.9774 bacc=0.9829 Gpos=0.7955 Gneg=0.0407 S=[0.4156, 0.5830, 0.7121] Sw=[0.7579, 0.9203, 1.0825] erank=['3.115', '3.075', '3.080', '3.104'] leak=0.3559 time=12.14s

=== [78/96] enc=E0 rule=R2 beta=0.03 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.626445  train_acc=0.5000  Gmean=0.0584
    step  500/2000  loss=0.275866  train_acc=0.9027  Gmean=0.4556
    step 1000/2000  loss=0.279964  train_acc=0.9027  Gmean=0.4537
    step 1500/2000  loss=0.277341  train_acc=0.9006  Gmean=0.4541
    step 2000/2000  loss=0.167037  train_acc=0.9867  Gmean=0.4198
    DONE acc=0.9771 bacc=0.9827 Gpos=0.8054 Gneg=0.0539 S=[0.3903, 0.5066, 0.7031] Sw=[0.7241, 0.8573, 1.0694] erank=['2.900', '2.864', '2.850', '2.875'] leak=0.3500 time=12.77s

=== [79/96] enc=E1 rule=R2 beta=0.03 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.644433  train_acc=0.5000  Gmean=0.0605
    step  500/2000  loss=0.187276  train_acc=0.9375  Gmean=0.4733
    step 1000/2000  loss=0.186293  train_acc=0.9426  Gmean=0.4722
    step 1500/2000  loss=0.185084  train_acc=0.9426  Gmean=0.4718
    step 2000/2000  loss=0.185115  train_acc=0.9426  Gmean=0.4725
    DONE acc=0.8776 bacc=0.9287 Gpos=0.8552 Gneg=0.1299 S=[0.2862, 0.3357, 0.3913] Sw=[0.1131, 0.1131, 0.1129] erank=['2.044', '2.005', '1.999', '2.004'] leak=0.4186 time=12.92s

=== [80/96] enc=E2 rule=R2 beta=0.03 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.636864  train_acc=0.5000  Gmean=0.0592
    step  500/2000  loss=0.131216  train_acc=0.9518  Gmean=0.5007
    step 1000/2000  loss=0.097588  train_acc=0.9590  Gmean=0.5015
    step 1500/2000  loss=0.091653  train_acc=0.9672  Gmean=0.5013
    step 2000/2000  loss=0.090075  train_acc=0.9652  Gmean=0.5005
    DONE acc=0.8691 bacc=0.9051 Gpos=0.9310 Gneg=0.1302 S=[0.2352, 0.2359, 0.3677] Sw=[0.1702, 0.1702, 0.1700] erank=['1.939', '1.977', '1.974', '1.982'] leak=0.3667 time=13.81s
  rule R3: train_pos=474 train_neg_avail=12966 train_used=948 test_n=5760 test_pos=189 test_neg=5571

=== [81/96] enc=F rule=R3 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.641975  train_acc=0.5000  Gmean=0.0487
    step  500/2000  loss=0.114594  train_acc=0.9979  Gmean=0.4276
    step 1000/2000  loss=0.112309  train_acc=0.9937  Gmean=0.4353
    step 1500/2000  loss=0.105254  train_acc=1.0000  Gmean=0.4199
    step 2000/2000  loss=0.103368  train_acc=1.0000  Gmean=0.4216
    DONE acc=0.9998 bacc=0.9974 Gpos=0.8264 Gneg=0.0156 S=[0.5587, 1.1324, 1.0510] Sw=[0.0116, 0.9393, 0.9281] erank=['2.169', '3.081', '3.070', '3.100'] leak=0.3559 time=4.60s

=== [82/96] enc=E0 rule=R3 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.627774  train_acc=0.5000  Gmean=0.0513
    step  500/2000  loss=0.119323  train_acc=0.9968  Gmean=0.4282
    step 1000/2000  loss=0.118488  train_acc=0.9968  Gmean=0.4287
    step 1500/2000  loss=0.119542  train_acc=0.9958  Gmean=0.4291
    step 2000/2000  loss=0.117991  train_acc=0.9958  Gmean=0.4337
    DONE acc=0.9950 bacc=0.9948 Gpos=0.8230 Gneg=0.0410 S=[0.3596, 1.6738, 1.0814] Sw=[0.0037, 1.1056, 0.9354] erank=['2.011', '2.751', '2.778', '2.804'] leak=0.3464 time=5.18s

=== [83/96] enc=E1 rule=R3 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.565657  train_acc=0.5000  Gmean=0.0566
    step  500/2000  loss=0.065750  train_acc=1.0000  Gmean=0.4481
    step 1000/2000  loss=0.065410  train_acc=1.0000  Gmean=0.4482
    step 1500/2000  loss=0.065339  train_acc=1.0000  Gmean=0.4483
    step 2000/2000  loss=0.065325  train_acc=1.0000  Gmean=0.4482
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8784 Gneg=0.0098 S=[0.0499, 1.7336, 1.3179] Sw=[0.0017, 0.8841, 0.8830] erank=['2.030', '2.921', '2.903', '2.922'] leak=0.3675 time=5.36s

=== [84/96] enc=E2 rule=R3 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.622121  train_acc=0.5000  Gmean=0.0570
    step  500/2000  loss=0.065663  train_acc=0.9778  Gmean=0.5034
    step 1000/2000  loss=0.039622  train_acc=0.9842  Gmean=0.5000
    step 1500/2000  loss=0.036895  train_acc=0.9863  Gmean=0.4996
    step 2000/2000  loss=0.034694  train_acc=0.9863  Gmean=0.5003
    DONE acc=0.9410 bacc=0.9593 Gpos=0.9501 Gneg=0.0631 S=[0.7905, 1.0273, 0.6791] Sw=[0.0001, 0.2942, 0.2941] erank=['1.874', '2.150', '2.088', '2.142'] leak=0.3752 time=6.26s

=== [85/96] enc=F rule=R3 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.490982  train_acc=0.5000  Gmean=0.0627
    step  500/2000  loss=0.137553  train_acc=0.9863  Gmean=0.4365
    step 1000/2000  loss=0.128927  train_acc=0.9842  Gmean=0.4369
    step 1500/2000  loss=0.113369  train_acc=0.9989  Gmean=0.4338
    step 2000/2000  loss=0.104687  train_acc=1.0000  Gmean=0.4232
    DONE acc=0.9998 bacc=0.9974 Gpos=0.8249 Gneg=0.0194 S=[0.5053, 1.2050, 1.0797] Sw=[0.0071, 0.9365, 0.9297] erank=['2.169', '3.081', '3.070', '3.100'] leak=0.3559 time=4.59s

=== [86/96] enc=E0 rule=R3 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.516700  train_acc=0.5000  Gmean=0.0531
    step  500/2000  loss=0.126378  train_acc=0.9895  Gmean=0.4275
    step 1000/2000  loss=0.137488  train_acc=0.9916  Gmean=0.4134
    step 1500/2000  loss=0.119284  train_acc=0.9926  Gmean=0.4331
    step 2000/2000  loss=0.146269  train_acc=0.9778  Gmean=0.4285
    DONE acc=0.9821 bacc=0.9856 Gpos=0.8067 Gneg=0.0513 S=[0.2805, 1.2346, 1.0708] Sw=[0.0051, 0.6507, 0.8924] erank=['1.998', '2.794', '2.814', '2.858'] leak=0.3556 time=5.18s

=== [87/96] enc=E1 rule=R3 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.532043  train_acc=0.5000  Gmean=0.0561
    step  500/2000  loss=0.072461  train_acc=1.0000  Gmean=0.4543
    step 1000/2000  loss=0.065492  train_acc=1.0000  Gmean=0.4487
    step 1500/2000  loss=0.065352  train_acc=1.0000  Gmean=0.4483
    step 2000/2000  loss=0.065607  train_acc=1.0000  Gmean=0.4487
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8789 Gneg=0.0110 S=[0.9262, 1.8062, 1.1323] Sw=[0.0023, 0.8899, 0.8892] erank=['2.032', '2.922', '2.903', '2.924'] leak=0.3469 time=5.34s

=== [88/96] enc=E2 rule=R3 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.629275  train_acc=0.5000  Gmean=0.0505
    step  500/2000  loss=0.010557  train_acc=1.0000  Gmean=0.4926
    step 1000/2000  loss=0.001370  train_acc=1.0000  Gmean=0.4988
    step 1500/2000  loss=0.000562  train_acc=1.0000  Gmean=0.4995
    step 2000/2000  loss=0.000322  train_acc=1.0000  Gmean=0.4997
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9994 Gneg=0.0001 S=[1.1879, 1.8506, 1.3482] Sw=[0.0000, 0.9264, 0.9264] erank=['2.015', '2.962', '2.951', '2.979'] leak=0.3484 time=6.29s

=== [89/96] enc=F rule=R3 beta=0.03 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.680065  train_acc=0.5000  Gmean=0.0581
    step  500/2000  loss=0.154951  train_acc=0.9979  Gmean=0.4271
    step 1000/2000  loss=0.150148  train_acc=0.9968  Gmean=0.4175
    step 1500/2000  loss=0.150626  train_acc=0.9958  Gmean=0.4198
    step 2000/2000  loss=0.149032  train_acc=0.9958  Gmean=0.4217
    DONE acc=0.9884 bacc=0.9940 Gpos=0.8120 Gneg=0.0305 S=[0.0305, 0.5877, 0.8030] Sw=[0.0036, 0.8210, 1.0186] erank=['2.169', '3.081', '3.070', '3.100'] leak=0.3559 time=12.09s

=== [90/96] enc=E0 rule=R3 beta=0.03 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.437802  train_acc=0.5000  Gmean=0.0901
    step  500/2000  loss=0.154231  train_acc=0.9884  Gmean=0.4345
    step 1000/2000  loss=0.145767  train_acc=0.9905  Gmean=0.4215
    step 1500/2000  loss=0.145095  train_acc=0.9905  Gmean=0.4222
    step 2000/2000  loss=0.144873  train_acc=0.9905  Gmean=0.4226
    DONE acc=0.9887 bacc=0.9839 Gpos=0.8078 Gneg=0.0329 S=[0.0381, 0.6106, 0.5521] Sw=[0.0038, 0.9431, 0.8658] erank=['2.003', '2.678', '2.705', '2.734'] leak=0.3472 time=12.66s

=== [91/96] enc=E1 rule=R3 beta=0.03 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.468268  train_acc=0.5000  Gmean=0.0830
    step  500/2000  loss=0.130900  train_acc=0.9641  Gmean=0.4824
    step 1000/2000  loss=0.130216  train_acc=0.9641  Gmean=0.4824
    step 1500/2000  loss=0.129911  train_acc=0.9641  Gmean=0.4823
    step 2000/2000  loss=0.128784  train_acc=0.9620  Gmean=0.4810
    DONE acc=0.9283 bacc=0.9578 Gpos=0.8736 Gneg=0.0791 S=[0.0250, 0.3206, 0.3211] Sw=[0.0002, 0.2524, 0.2523] erank=['1.855', '1.969', '1.971', '1.963'] leak=0.4248 time=12.86s

=== [92/96] enc=E2 rule=R3 beta=0.03 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.634933  train_acc=0.5000  Gmean=0.0611
    step  500/2000  loss=0.079005  train_acc=0.9810  Gmean=0.4992
    step 1000/2000  loss=0.055890  train_acc=0.9842  Gmean=0.5001
    step 1500/2000  loss=0.049685  train_acc=0.9863  Gmean=0.5001
    step 2000/2000  loss=0.046139  train_acc=0.9873  Gmean=0.4984
    DONE acc=0.9352 bacc=0.9512 Gpos=0.9575 Gneg=0.0667 S=[0.0002, 0.3490, 0.3492] Sw=[0.0000, 0.3052, 0.3052] erank=['1.886', '2.219', '2.183', '2.228'] leak=0.3686 time=13.72s

=== [93/96] enc=F rule=R3 beta=0.03 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.708496  train_acc=0.5000  Gmean=0.0540
    step  500/2000  loss=0.341230  train_acc=0.8639  Gmean=0.3057
    step 1000/2000  loss=0.135760  train_acc=1.0000  Gmean=0.4140
    step 1500/2000  loss=0.135565  train_acc=1.0000  Gmean=0.4139
    step 2000/2000  loss=0.140976  train_acc=1.0000  Gmean=0.4145
    DONE acc=0.9993 bacc=0.9996 Gpos=0.8089 Gneg=0.0210 S=[0.0359, 0.6230, 0.6214] Sw=[0.0029, 0.9327, 0.9323] erank=['2.169', '3.081', '3.070', '3.100'] leak=0.3559 time=12.09s

=== [94/96] enc=E0 rule=R3 beta=0.03 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.573537  train_acc=0.5000  Gmean=0.0616
    step  500/2000  loss=0.163903  train_acc=0.9757  Gmean=0.4439
    step 1000/2000  loss=0.161055  train_acc=0.9873  Gmean=0.4473
    step 1500/2000  loss=0.159109  train_acc=0.9842  Gmean=0.4428
    step 2000/2000  loss=0.148477  train_acc=0.9884  Gmean=0.4339
    DONE acc=0.9905 bacc=0.9900 Gpos=0.8210 Gneg=0.0460 S=[0.1354, 0.5110, 0.6311] Sw=[0.0027, 0.8567, 0.8720] erank=['2.013', '2.801', '2.822', '2.856'] leak=0.3441 time=12.67s

=== [95/96] enc=E1 rule=R3 beta=0.03 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.605755  train_acc=0.5000  Gmean=0.0628
    step  500/2000  loss=0.139160  train_acc=0.9610  Gmean=0.4773
    step 1000/2000  loss=0.137527  train_acc=0.9599  Gmean=0.4786
    step 1500/2000  loss=0.137381  train_acc=0.9599  Gmean=0.4788
    step 2000/2000  loss=0.136917  train_acc=0.9599  Gmean=0.4786
    DONE acc=0.9281 bacc=0.9552 Gpos=0.8683 Gneg=0.0773 S=[0.0564, 0.3065, 0.6136] Sw=[0.0002, 0.2756, 0.2753] erank=['1.819', '1.947', '1.948', '1.940'] leak=0.4028 time=12.88s

=== [96/96] enc=E2 rule=R3 beta=0.03 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.659454  train_acc=0.5000  Gmean=0.0570
    step  500/2000  loss=0.087413  train_acc=0.9747  Gmean=0.5020
    step 1000/2000  loss=0.071368  train_acc=0.9789  Gmean=0.5022
    step 1500/2000  loss=0.067986  train_acc=0.9789  Gmean=0.4984
    step 2000/2000  loss=0.066370  train_acc=0.9789  Gmean=0.4978
    DONE acc=0.9417 bacc=0.9520 Gpos=0.9406 Gneg=0.0607 S=[0.0792, 0.4079, 0.3912] Sw=[0.0000, 0.2676, 0.2669] erank=['1.845', '2.025', '2.022', '2.047'] leak=0.3670 time=13.75s

all runs finished in 1068.8s

========== TABLE 1: mean over seeds ==========
enc  rule  beta   acc    bacc   Gpos   Gneg   S1     S2     S3     Sw1    Sw2    Sw3
F    R1   0      0.9998 0.9990 0.7952 0.0261 1.1413 0.4505 1.0947 1.1037 0.0217 1.0723
F    R1   0.03   0.9997 0.9988 0.7930 0.0282 0.8999 0.0220 1.0557 1.0833 0.0041 1.0715
F    R2   0      0.9913 0.9928 0.8270 0.0248 1.3099 1.3926 1.1159 0.9476 1.0188 1.0001
F    R2   0.03   0.9851 0.9895 0.8074 0.0305 0.4845 0.6571 0.7132 0.8788 1.0047 0.9949
F    R3   0      0.9999 0.9987 0.8301 0.0173 0.2688 1.2791 1.0499 0.0052 1.0266 1.0087
F    R3   0.03   0.9969 0.9984 0.8156 0.0204 0.0177 0.6415 0.6866 0.0021 0.9822 1.0291
E0   R1   0      0.9983 0.9925 0.7745 0.0308 1.2301 0.3036 1.1895 1.0971 0.0066 1.0700
E0   R1   0.03   0.8982 0.9333 0.7661 0.1195 0.7127 0.0530 0.8301 0.7167 0.0053 0.6917
E0   R2   0      0.9872 0.9927 0.8061 0.0477 1.4187 1.4225 1.1725 1.1629 1.1517 1.0994
E0   R2   0.03   0.9846 0.9888 0.7997 0.0458 0.4554 0.5492 0.5914 0.8409 0.9656 0.9994
E0   R3   0      0.9869 0.9902 0.8208 0.0477 0.5201 1.5937 1.1587 0.0029 1.1041 1.0443
E0   R3   0.03   0.9711 0.9800 0.8190 0.0526 0.0697 0.5943 0.4596 0.0039 0.7549 0.5821
E1   R1   0      0.9655 0.9793 0.8380 0.0576 1.2289 0.3985 1.0428 0.9137 0.0054 0.9038
E1   R1   0.03   0.9557 0.9748 0.8499 0.0586 0.8834 0.0283 0.9752 0.8950 0.0017 0.8711
E1   R2   0      0.9851 0.9923 0.8783 0.0312 1.6027 1.7046 1.2652 0.9749 1.0030 0.9903
E1   R2   0.03   0.8951 0.9328 0.8323 0.1123 0.3130 0.3293 0.3556 0.3629 0.3585 0.3209
E1   R3   0      0.9924 0.9961 0.8827 0.0220 0.7572 1.7075 1.1371 0.0012 1.0113 0.9664
E1   R3   0.03   0.9626 0.9724 0.8512 0.0548 0.1097 0.4500 0.5277 0.0113 0.6652 0.6551
E2   R1   0      1.0000 1.0000 0.9994 0.0001 1.3089 0.3176 1.0895 1.0961 0.0000 1.0709
E2   R1   0.03   0.9701 0.9820 0.9712 0.0327 0.8645 0.0114 0.9327 0.9184 0.0002 0.9180
E2   R2   0      0.9451 0.9592 0.9505 0.0556 1.1635 1.2745 1.0525 0.5812 0.5810 0.5810
E2   R2   0.03   0.8772 0.9065 0.9014 0.1245 0.2871 0.3055 0.3441 0.1395 0.1392 0.1392
E2   R3   0      0.9707 0.9806 0.9772 0.0305 0.7148 1.4069 1.0362 0.0000 0.6072 0.6073
E2   R3   0.03   0.9374 0.9559 0.9524 0.0665 0.0603 0.3913 0.4353 0.0000 0.2085 0.2083

========== TABLE 2: detector AUC (-S_k vs separable) ==========
enc  beta   spectrum    n  auc     meanS_sep  meanS_non  maxS_sep  n_non_below
F    0      unweighted  36  1.0000  0.3596     1.1976     0.5587    0
F    0      weighted    36  1.0000  0.0134     1.0254     0.0502    0
F    0.03   unweighted  36  1.0000  0.0199     0.7341     0.0747    0
F    0.03   weighted    36  1.0000  0.0031     1.0064     0.0101    0
E0   0      unweighted  36  0.9688  0.4119     1.3122     1.1669    7
E0   0      weighted    36  1.0000  0.0048     1.1042     0.0147    0
E0   0.03   unweighted  36  1.0000  0.0614     0.5990     0.1497    0
E0   0.03   weighted    36  1.0000  0.0046     0.7930     0.0116    0
E1   0      unweighted  36  0.9375  0.5779     1.3841     1.2533    13
E1   0      weighted    36  1.0000  0.0033     0.9662     0.0099    0
E1   0.03   unweighted  36  0.9911  0.0690     0.5477     0.2683    2
E1   0.03   weighted    36  1.0000  0.0065     0.5898     0.0443    0
E2   0      unweighted  36  0.8973  0.5162     1.1903     1.1879    14
E2   0      weighted    36  1.0000  0.0000     0.7321     0.0001    0
E2   0.03   unweighted  36  1.0000  0.0359     0.5087     0.1614    0
E2   0.03   weighted    36  1.0000  0.0001     0.3816     0.0007    0

========== TABLE 3: leakage probe test acc (class x1 from u_x2) ==========
enc  mean    min     max     n
F    0.3504 0.3450 0.3559 24
E0   0.3535 0.3406 0.3800 24
E1   0.3721 0.3365 0.4681 24
E2   0.3641 0.3368 0.4207 24

========== CHECKS ==========
F weighted beta=0 AUC=1.0000  met=True
E0 best={'beta': 0.0, 'spectrum': 'weighted', 'auc': 1.0}  met=True
E1 best={'beta': 0.0, 'spectrum': 'weighted', 'auc': 1.0}  met=True
E2 best={'beta': 0.0, 'spectrum': 'weighted', 'auc': 1.0}  met=True
R2 data-weighted S2  E0=1.0587  E1=0.6808  E2=0.3601  half_met=False
R2 S2w by beta: {'0.0': {'E0': 1.1517325186272545, 'E1': 1.0029730891369506, 'E2': 0.5810256647133057}, '0.03': {'E0': 0.9655780894523008, 'E1': 0.35854722091955904, 'E2': 0.13923079898898844}}
bacc all (encoder,rule) mean>=0.9 at beta=0: True
bacc all (encoder,rule) min>=0.9 at beta=0: True
  F R1: mean_bacc=0.9990 min_bacc=0.9976 n=4
  F R2: mean_bacc=0.9928 min_bacc=0.9770 n=4
  F R3: mean_bacc=0.9987 min_bacc=0.9974 n=4
  E0 R1: mean_bacc=0.9925 min_bacc=0.9855 n=4
  E0 R2: mean_bacc=0.9927 min_bacc=0.9870 n=4
  E0 R3: mean_bacc=0.9902 min_bacc=0.9856 n=4
  E1 R1: mean_bacc=0.9793 min_bacc=0.9174 n=4
  E1 R2: mean_bacc=0.9923 min_bacc=0.9877 n=4
  E1 R3: mean_bacc=0.9961 min_bacc=0.9920 n=4
  E2 R1: mean_bacc=1.0000 min_bacc=1.0000 n=4
  E2 R2: mean_bacc=0.9592 min_bacc=0.9115 n=4
  E2 R3: mean_bacc=0.9806 min_bacc=0.9593 n=4
wrote results.json
wall_seconds=1068.837
```
