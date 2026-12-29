# G3c: the entropy detector on homophilous graphs

## Setup

Graph: 1500 nodes, 3 classes (500 each), out-degree 2, h in [0.0, 0.5, 0.9]. Features in R^8 with noise 0.5. Form-S K=4 d=4 chi=4 q=2 m=2. Steps=2000, lr_pred=0.03, lr_enc=0.01. Data seeds=[0, 1], model seeds=[0, 1], beta=0 only. Encoders=['E0', 'E1', 'E2']. Wall time 1235.9s.

Each out-edge goes to a uniformly random other node of the same class with probability h, otherwise to a uniformly random other node of any class; the two out-neighbours of a node are distinct. Walks are all length-3 directed walks (1500 * 2^3). Train/test is a 70/30 split of walks. Each rule trains on min(#positives, #negatives) of each label, sampled once from the training walks. Evaluation is on all test walks. Data-weighted spectra use rho_k = mean u u^T over the k-th members of the balanced training tuples, from the final embeddings. Leakage probe: multinomial logistic regression predicts class(x1) from u_{x2} on training walks, test accuracy on test walks. Class-only baseline: for each class of x2, predict the most frequent class of x1 among training walks. Leakage = probe accuracy - class-only baseline.

## Table 1. Mean over seeds: positives, accuracy, cut entropies

| h | encoder | rule | frac_pos | acc | bacc | S1 | S2 | S3 | Sw1 | Sw2 | Sw3 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | E0 | R1 | 0.1043 | 0.9992 | 0.9961 | 1.4237 | 0.5154 | 1.1457 | 1.0957 | 0.0059 | 1.0913 |
| 0 | E0 | R2 | 0.0360 | 0.9635 | 0.9751 | 1.2740 | 1.5507 | 1.1039 | 0.9086 | 1.0903 | 0.9851 |
| 0 | E0 | R3 | 0.0358 | 0.9919 | 0.9931 | 0.9503 | 1.7090 | 1.2542 | 0.0023 | 1.3021 | 1.1666 |
| 0 | E1 | R1 | 0.1043 | 1.0000 | 1.0000 | 1.2724 | 0.4433 | 1.1750 | 1.0958 | 0.0023 | 1.0907 |
| 0 | E1 | R2 | 0.0360 | 0.9899 | 0.9936 | 1.4430 | 1.5819 | 1.1245 | 1.0218 | 1.0717 | 1.0370 |
| 0 | E1 | R3 | 0.0358 | 0.9958 | 0.9978 | 0.5194 | 1.6555 | 1.1969 | 0.0016 | 1.1443 | 1.0792 |
| 0 | E2 | R1 | 0.1043 | 1.0000 | 1.0000 | 1.3211 | 0.4737 | 1.1217 | 1.0947 | 0.0000 | 1.0903 |
| 0 | E2 | R2 | 0.0360 | 0.9419 | 0.9580 | 1.1936 | 1.4009 | 0.9382 | 0.5078 | 0.5667 | 0.5660 |
| 0 | E2 | R3 | 0.0358 | 0.9192 | 0.9289 | 1.0277 | 1.3880 | 0.8955 | 0.0000 | 0.1875 | 0.1968 |
| 0.5 | E0 | R1 | 0.4502 | 0.9958 | 0.9953 | 1.3701 | 0.4950 | 1.1914 | 1.0975 | 0.0094 | 1.0906 |
| 0.5 | E0 | R2 | 0.2989 | 0.9965 | 0.9957 | 1.8496 | 1.9633 | 1.3382 | 1.0769 | 1.0983 | 1.0498 |
| 0.5 | E0 | R3 | 0.1503 | 0.9885 | 0.9888 | 1.1176 | 1.6278 | 1.0293 | 0.0012 | 0.5933 | 0.5314 |
| 0.5 | E1 | R1 | 0.4502 | 0.9999 | 0.9998 | 1.3228 | 0.5052 | 1.2009 | 1.0991 | 0.0070 | 1.0904 |
| 0.5 | E1 | R2 | 0.2989 | 0.9779 | 0.9823 | 1.7997 | 1.5803 | 1.1385 | 0.8191 | 0.8142 | 0.8141 |
| 0.5 | E1 | R3 | 0.1503 | 0.9919 | 0.9948 | 0.9578 | 1.6529 | 1.2144 | 0.0013 | 0.4863 | 0.4920 |
| 0.5 | E2 | R1 | 0.4502 | 0.9663 | 0.9679 | 0.9616 | 0.1716 | 0.9646 | 0.7398 | 0.0001 | 0.7301 |
| 0.5 | E2 | R2 | 0.2989 | 0.9700 | 0.9728 | 1.3216 | 1.3744 | 0.9968 | 0.5619 | 0.5618 | 0.5625 |
| 0.5 | E2 | R3 | 0.1503 | 0.9819 | 0.9857 | 0.8918 | 1.6374 | 1.0680 | 0.0000 | 0.5934 | 0.5777 |
| 0.9 | E0 | R1 | 0.8685 | 0.9941 | 0.9929 | 1.2534 | 0.6046 | 1.1132 | 1.1176 | 0.5465 | 1.1211 |
| 0.9 | E0 | R2 | 0.8102 | 0.9958 | 0.9913 | 1.2819 | 1.4189 | 1.1245 | 1.0680 | 1.2208 | 1.0557 |
| 0.9 | E0 | R3 | 0.2802 | 0.9916 | 0.9926 | 0.8028 | 1.3164 | 0.8708 | 0.0738 | 0.4219 | 0.2225 |
| 0.9 | E1 | R1 | 0.8685 | 0.9895 | 0.9920 | 1.1807 | 0.5159 | 1.0858 | 0.8751 | 0.1919 | 0.8902 |
| 0.9 | E1 | R2 | 0.8102 | 0.9889 | 0.9902 | 1.4576 | 1.3828 | 1.1056 | 0.8035 | 0.8158 | 0.7719 |
| 0.9 | E1 | R3 | 0.2802 | 0.9956 | 0.9969 | 1.1754 | 1.5400 | 0.7380 | 0.0615 | 0.6017 | 0.5168 |
| 0.9 | E2 | R1 | 0.8685 | 0.9815 | 0.9886 | 1.1218 | 0.3694 | 0.9628 | 0.7041 | 0.0093 | 0.7185 |
| 0.9 | E2 | R2 | 0.8102 | 0.9972 | 0.9982 | 1.4088 | 1.5686 | 1.1533 | 0.8387 | 0.8850 | 0.8344 |
| 0.9 | E2 | R3 | 0.2802 | 0.9977 | 0.9980 | 1.1125 | 1.3956 | 0.7646 | 0.0007 | 0.6873 | 0.6863 |

## Table 2. Detector AUC of -S_k for cut-is-separable (pooled over R1, R2, R3)

| h | encoder | spectrum | n | AUC | mean S sep | mean S non | max S sep | min S non | n non-sep with S < max sep |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | E0 | unweighted | 36 | 0.9286 | 0.7329 | 1.3516 | 1.3271 | 0.9447 | 14 |
| 0 | E0 | weighted | 36 | 1.0000 | 0.0041 | 1.0914 | 0.0101 | 0.7595 | 0 |
| 0 | E1 | unweighted | 36 | 0.9732 | 0.4814 | 1.3499 | 1.1629 | 0.9101 | 6 |
| 0 | E1 | weighted | 36 | 1.0000 | 0.0020 | 1.0772 | 0.0037 | 0.7814 | 0 |
| 0 | E2 | unweighted | 36 | 0.7857 | 0.7507 | 1.1799 | 1.5652 | 0.7505 | 25 |
| 0 | E2 | weighted | 36 | 1.0000 | 0.0000 | 0.6014 | 0.0000 | 0.0673 | 0 |
| 0.5 | E0 | unweighted | 36 | 0.9241 | 0.8063 | 1.4814 | 1.2976 | 0.5663 | 9 |
| 0.5 | E0 | weighted | 36 | 1.0000 | 0.0053 | 0.9340 | 0.0291 | 0.3980 | 0 |
| 0.5 | E1 | unweighted | 36 | 0.9330 | 0.7315 | 1.4156 | 1.1633 | 0.6350 | 6 |
| 0.5 | E1 | weighted | 36 | 1.0000 | 0.0042 | 0.8022 | 0.0117 | 0.0787 | 0 |
| 0.5 | E2 | unweighted | 36 | 0.7812 | 0.5317 | 1.1892 | 1.1959 | 0.5058 | 18 |
| 0.5 | E2 | weighted | 36 | 1.0000 | 0.0001 | 0.6182 | 0.0004 | 0.0531 | 0 |
| 0.9 | E0 | unweighted | 36 | 0.9643 | 0.7037 | 1.1970 | 0.9390 | 0.6141 | 2 |
| 0.9 | E0 | weighted | 36 | 0.8839 | 0.3101 | 0.8897 | 0.9662 | 0.1257 | 8 |
| 0.9 | E1 | unweighted | 36 | 0.7768 | 0.8456 | 1.2129 | 1.6654 | 0.5948 | 24 |
| 0.9 | E1 | weighted | 36 | 0.9688 | 0.1267 | 0.7536 | 0.3183 | 0.1413 | 4 |
| 0.9 | E2 | unweighted | 36 | 0.7500 | 0.7410 | 1.1965 | 1.5467 | 0.5467 | 23 |
| 0.9 | E2 | weighted | 36 | 1.0000 | 0.0050 | 0.7649 | 0.0319 | 0.0884 | 0 |

## Table 3. Leakage per (h, encoder)

| h | encoder | probe | class-only | leakage | n |
|---:|---|---:|---:|---:|---:|
| 0 | E0 | 0.3524 | 0.3433 | 0.0090 | 12 |
| 0 | E1 | 0.3802 | 0.3433 | 0.0368 | 12 |
| 0 | E2 | 0.3714 | 0.3433 | 0.0281 | 12 |
| 0.5 | E0 | 0.6682 | 0.6683 | -0.0001 | 12 |
| 0.5 | E1 | 0.6755 | 0.6683 | 0.0071 | 12 |
| 0.5 | E2 | 0.6478 | 0.6683 | -0.0206 | 12 |
| 0.9 | E0 | 0.9318 | 0.9319 | -0.0001 | 12 |
| 0.9 | E1 | 0.9039 | 0.9319 | -0.0280 | 12 |
| 0.9 | E2 | 0.8589 | 0.9319 | -0.0730 | 12 |

## Table 4. Mean data-weighted S_2 of R2

| h | encoder | Sw2(R2) | n |
|---:|---|---:|---:|
| 0 | E0 | 1.0903 | 4 |
| 0 | E1 | 1.0717 | 4 |
| 0 | E2 | 0.5667 | 4 |
| 0.5 | E0 | 1.0983 | 4 |
| 0.5 | E1 | 0.8142 | 4 |
| 0.5 | E2 | 0.5618 | 4 |
| 0.9 | E0 | 1.2208 | 4 |
| 0.9 | E1 | 0.8158 | 4 |
| 0.9 | E2 | 0.8850 | 4 |

## Checks

- h = 0: data-weighted detector AUC >= 0.95 for each of E0, E1, E2. **met** (E0=1.000000, E1=1.000000, E2=1.000000)
- h = 0.5: data-weighted detector AUC >= 0.9 for each of E0, E1, E2. **met** (E0=1.000000, E1=1.000000, E2=1.000000)
- h = 0.9: data-weighted detector AUC >= 0.9 for each of E0, E1, E2. **not met** (E0=0.883929, E1=0.968750, E2=1.000000)
- The leakage is above 0.05 for E1 or E2 at some h. **not met** (max leakage=0.036829 at h=0, E1)
- For each encoder, the mean data-weighted S_2 of R2 at h = 0.9 is at least half of its value at h = 0. **met** (E0: h0=1.090345, h0.9=1.220780, ratio=1.119628, E1: h0=1.071681, h0.9=0.815838, ratio=0.761270, E2: h0=0.566702, h0.9=0.885002, ratio=1.561671)
- Every (h, encoder, rule) reaches test balanced accuracy >= 0.9. **met** (h=0/E0/R1=0.996124(min 0.992248), h=0/E0/R2=0.975058(min 0.966803), h=0/E0/R3=0.993142(min 0.991508), h=0/E1/R1=1.000000(min 1.000000), h=0/E1/R2=0.993589(min 0.982376), h=0/E1/R3=0.997836(min 0.996394), h=0/E2/R1=1.000000(min 1.000000), h=0/E2/R2=0.957976(min 0.912084), h=0/E2/R3=0.928875(min 0.916812), h=0.5/E0/R1=0.995321(min 0.993523), h=0.5/E0/R2=0.995724(min 0.993695), h=0.5/E0/R3=0.988832(min 0.974693), h=0.5/E1/R1=0.999838(min 0.999676), h=0.5/E1/R2=0.982320(min 0.931317), h=0.5/E1/R3=0.994829(min 0.986522), h=0.5/E2/R1=0.967872(min 0.931047), h=0.5/E2/R2=0.972847(min 0.944040), h=0.5/E2/R3=0.985717(min 0.976935), h=0.9/E0/R1=0.992916(min 0.987914), h=0.9/E0/R2=0.991328(min 0.988771), h=0.9/E0/R3=0.992557(min 0.989613), h=0.9/E1/R1=0.991998(min 0.970070), h=0.9/E1/R2=0.990245(min 0.965643), h=0.9/E1/R3=0.996877(min 0.995735), h=0.9/E2/R1=0.988650(min 0.974549), h=0.9/E2/R2=0.998239(min 0.992958), h=0.9/E2/R3=0.997959(min 0.995317))

## Unfinished or uncertain

Nothing unfinished. Detector AUC pools -S_k over R1, R2, R3 and all seeds (36 points in the full run: 3 rules x 3 cuts x 2 data seeds x 2 model seeds). Balanced-accuracy check uses the mean over seeds for each (h, encoder, rule) pair. rho_k is the mean outer product over the balanced training tuples, not all training walks. The class-only baseline uses all training walks, matching the leakage probe split. The leakage check uses the Table 3 mean over rules and seeds for each (h, encoder); that mean never exceeds 0.05, though some individual (rule, seed) runs do (max single-run leakage 0.0906 for E2, h=0, R2, data_seed=0, model_seed=0).

## Verbatim stdout of the final full run

```
G3c homophily experiment
quick=False
cfg={'n_ent': 1500, 'n_classes': 3, 'per_class': 500, 'out_deg': 2, 'fdim': 8, 'd': 4, 'hidden': 8, 'K': 4, 'chi': 4, 'q': 2, 'm': 2, 'feat_noise': 0.5, 'emb_noise': 0.3, 'steps': 2000, 'log_every': 500, 'lr_pred': 0.03, 'lr_enc': 0.01, 'betas': (0.0,), 'h_values': (0.0, 0.5, 0.9), 'data_seeds': (0, 1), 'model_seeds': (0, 1), 'probe_steps': 400, 'probe_lr': 0.1, 'quick': False}
planned runs=108

[world data_seed=0 h=0] n_walks=12000 n_train_walks=8400 n_test_walks=3600 realized_h=0.3243 n_same_edges=973 in_deg min=0 max=9 mean=2.000 n_in0=213
  class-only baseline acc=0.350278
  rule R1: frac_pos=0.100083 train_pos=874 train_neg_avail=7526 train_used_each=874 train_used=1748 test_n=3600 test_pos=327 test_neg=3273

=== [1/108] h=0 enc=E0 rule=R1 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.477803  train_acc=0.5000  Gmean=0.0627
    step  500/2000  loss=0.133347  train_acc=0.9977  Gmean=0.4121
    step 1000/2000  loss=0.132225  train_acc=0.9971  Gmean=0.4094
    step 1500/2000  loss=0.132105  train_acc=0.9971  Gmean=0.4096
    step 2000/2000  loss=0.132042  train_acc=0.9971  Gmean=0.4097
    DONE acc=1.0000 bacc=1.0000 Gpos=0.7994 Gneg=0.0279 S=[1.4362, 0.4518, 1.0786] Sw=[1.0989, 0.0101, 1.0932] erank=['2.994', '2.995', '2.991', '2.993'] probe=0.3500 class_only=0.3503 leak=-0.0003 time=9.53s

=== [2/108] h=0 enc=E1 rule=R1 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.461849  train_acc=0.5000  Gmean=0.0667
    step  500/2000  loss=0.095778  train_acc=1.0000  Gmean=0.4333
    step 1000/2000  loss=0.095744  train_acc=1.0000  Gmean=0.4334
    step 1500/2000  loss=0.095705  train_acc=1.0000  Gmean=0.4336
    step 2000/2000  loss=0.095763  train_acc=1.0000  Gmean=0.4332
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8467 Gneg=0.0225 S=[1.1846, 0.4257, 1.0817] Sw=[1.0965, 0.0010, 1.0930] erank=['2.998', '2.988', '2.992', '2.989'] probe=0.3592 class_only=0.3503 leak=0.0089 time=8.01s

=== [3/108] h=0 enc=E2 rule=R1 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.468295  train_acc=0.5000  Gmean=0.0663
    step  500/2000  loss=0.005069  train_acc=1.0000  Gmean=0.4965
    step 1000/2000  loss=0.000886  train_acc=1.0000  Gmean=0.4993
    step 1500/2000  loss=0.000185  train_acc=1.0000  Gmean=0.4999
    step 2000/2000  loss=0.000122  train_acc=1.0000  Gmean=0.4999
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9997 Gneg=0.0001 S=[1.4453, 0.4778, 1.3112] Sw=[1.0969, 0.0000, 1.0934] erank=['2.999', '2.999', '2.997', '2.996'] probe=0.3503 class_only=0.3503 leak=0.0000 time=9.60s

=== [4/108] h=0 enc=E0 rule=R1 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.598385  train_acc=0.5000  Gmean=0.0467
    step  500/2000  loss=0.132575  train_acc=0.9983  Gmean=0.4099
    step 1000/2000  loss=0.132320  train_acc=0.9977  Gmean=0.4096
    step 1500/2000  loss=0.132216  train_acc=0.9977  Gmean=0.4096
    step 2000/2000  loss=0.132155  train_acc=0.9971  Gmean=0.4098
    DONE acc=1.0000 bacc=1.0000 Gpos=0.7992 Gneg=0.0281 S=[1.4088, 0.4965, 1.0638] Sw=[1.0972, 0.0052, 1.0934] erank=['2.994', '2.995', '2.991', '2.993'] probe=0.3500 class_only=0.3503 leak=-0.0003 time=7.78s

=== [5/108] h=0 enc=E1 rule=R1 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.626762  train_acc=0.5000  Gmean=0.0469
    step  500/2000  loss=0.096043  train_acc=1.0000  Gmean=0.4338
    step 1000/2000  loss=0.095679  train_acc=1.0000  Gmean=0.4338
    step 1500/2000  loss=0.095667  train_acc=1.0000  Gmean=0.4339
    step 2000/2000  loss=0.095657  train_acc=1.0000  Gmean=0.4339
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8474 Gneg=0.0231 S=[1.4002, 0.6319, 1.0607] Sw=[1.0965, 0.0014, 1.0932] erank=['2.996', '2.983', '2.987', '2.985'] probe=0.3592 class_only=0.3503 leak=0.0089 time=7.98s

=== [6/108] h=0 enc=E2 rule=R1 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.488945  train_acc=0.5000  Gmean=0.0631
    step  500/2000  loss=0.002760  train_acc=1.0000  Gmean=0.4979
    step 1000/2000  loss=0.000536  train_acc=1.0000  Gmean=0.4996
    step 1500/2000  loss=0.000288  train_acc=1.0000  Gmean=0.4998
    step 2000/2000  loss=0.000183  train_acc=1.0000  Gmean=0.4999
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9997 Gneg=0.0001 S=[1.2970, 0.4670, 1.0685] Sw=[1.0969, 0.0000, 1.0934] erank=['2.999', '2.999', '2.997', '2.996'] probe=0.3497 class_only=0.3503 leak=-0.0006 time=9.61s
  rule R2: frac_pos=0.033083 train_pos=295 train_neg_avail=8105 train_used_each=295 train_used=590 test_n=3600 test_pos=102 test_neg=3498

=== [7/108] h=0 enc=E0 rule=R2 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.481633  train_acc=0.5000  Gmean=0.0640
    step  500/2000  loss=0.121998  train_acc=0.9966  Gmean=0.4158
    step 1000/2000  loss=0.116295  train_acc=0.9932  Gmean=0.4191
    step 1500/2000  loss=0.115773  train_acc=0.9932  Gmean=0.4215
    step 2000/2000  loss=0.115134  train_acc=0.9932  Gmean=0.4228
    DONE acc=0.9750 bacc=0.9824 Gpos=0.8221 Gneg=0.0430 S=[1.3773, 1.4115, 0.9447] Sw=[1.0689, 1.0693, 0.9265] erank=['2.963', '2.975', '2.978', '2.986'] probe=0.3506 class_only=0.3503 leak=0.0003 time=5.48s

=== [8/108] h=0 enc=E1 rule=R2 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.444683  train_acc=0.5000  Gmean=0.0675
    step  500/2000  loss=0.203324  train_acc=0.9373  Gmean=0.4652
    step 1000/2000  loss=0.087993  train_acc=1.0000  Gmean=0.4443
    step 1500/2000  loss=0.080976  train_acc=0.9966  Gmean=0.4437
    step 2000/2000  loss=0.080241  train_acc=0.9966  Gmean=0.4433
    DONE acc=0.9750 bacc=0.9824 Gpos=0.8684 Gneg=0.0355 S=[1.2473, 1.3620, 0.9101] Sw=[0.7814, 1.0144, 0.8800] erank=['2.989', '2.975', '2.992', '2.976'] probe=0.3875 class_only=0.3503 leak=0.0372 time=5.70s

=== [9/108] h=0 enc=E2 rule=R2 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.485846  train_acc=0.5000  Gmean=0.0636
    step  500/2000  loss=0.084335  train_acc=0.9661  Gmean=0.4959
    step 1000/2000  loss=0.066645  train_acc=0.9746  Gmean=0.4923
    step 1500/2000  loss=0.057567  train_acc=0.9797  Gmean=0.4941
    step 2000/2000  loss=0.074009  train_acc=0.9814  Gmean=0.4811
    DONE acc=0.8939 bacc=0.9121 Gpos=0.8780 Gneg=0.1055 S=[0.8553, 1.3844, 0.9239] Sw=[0.0919, 0.0858, 0.0831] erank=['2.377', '2.222', '2.194', '2.152'] probe=0.4408 class_only=0.3503 leak=0.0906 time=7.31s

=== [10/108] h=0 enc=E0 rule=R2 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.546236  train_acc=0.5000  Gmean=0.0483
    step  500/2000  loss=0.132882  train_acc=0.9864  Gmean=0.4303
    step 1000/2000  loss=0.119660  train_acc=0.9949  Gmean=0.4151
    step 1500/2000  loss=0.120271  train_acc=0.9932  Gmean=0.4218
    step 2000/2000  loss=0.115119  train_acc=0.9932  Gmean=0.4230
    DONE acc=0.9753 bacc=0.9825 Gpos=0.8223 Gneg=0.0437 S=[1.4760, 1.5908, 0.9649] Sw=[1.0344, 1.0702, 0.9249] erank=['2.959', '2.972', '2.976', '2.985'] probe=0.3517 class_only=0.3503 leak=0.0014 time=5.48s

=== [11/108] h=0 enc=E1 rule=R2 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.678489  train_acc=0.5000  Gmean=0.0452
    step  500/2000  loss=0.090836  train_acc=0.9966  Gmean=0.4377
    step 1000/2000  loss=0.082555  train_acc=0.9983  Gmean=0.4384
    step 1500/2000  loss=0.081801  train_acc=0.9983  Gmean=0.4449
    step 2000/2000  loss=0.081658  train_acc=1.0000  Gmean=0.4464
    DONE acc=0.9886 bacc=0.9941 Gpos=0.8697 Gneg=0.0348 S=[1.5966, 1.8799, 1.3071] Sw=[1.0130, 1.0909, 1.0901] erank=['2.984', '2.969', '2.987', '2.970'] probe=0.4311 class_only=0.3503 leak=0.0808 time=5.72s

=== [12/108] h=0 enc=E2 rule=R2 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.530305  train_acc=0.5000  Gmean=0.0588
    step  500/2000  loss=0.017153  train_acc=1.0000  Gmean=0.4928
    step 1000/2000  loss=0.002963  train_acc=1.0000  Gmean=0.4975
    step 1500/2000  loss=0.001420  train_acc=1.0000  Gmean=0.4988
    step 2000/2000  loss=0.000807  train_acc=1.0000  Gmean=0.4993
    DONE acc=0.9886 bacc=0.9941 Gpos=0.9975 Gneg=0.0124 S=[1.4381, 1.4884, 1.0168] Sw=[0.7926, 1.0342, 1.0342] erank=['2.992', '2.992', '2.996', '2.993'] probe=0.3550 class_only=0.3503 leak=0.0047 time=7.32s
  rule R3: frac_pos=0.033333 train_pos=266 train_neg_avail=8134 train_used_each=266 train_used=532 test_n=3600 test_pos=134 test_neg=3466

=== [13/108] h=0 enc=E0 rule=R3 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.538001  train_acc=0.5000  Gmean=0.0596
    step  500/2000  loss=0.135597  train_acc=0.9981  Gmean=0.4484
    step 1000/2000  loss=0.110686  train_acc=0.9981  Gmean=0.4272
    step 1500/2000  loss=0.109907  train_acc=0.9944  Gmean=0.4299
    step 2000/2000  loss=0.108568  train_acc=0.9962  Gmean=0.4349
    DONE acc=0.9906 bacc=0.9915 Gpos=0.8289 Gneg=0.0353 S=[0.6402, 1.7837, 1.2987] Sw=[0.0020, 1.3001, 1.2615] erank=['2.004', '2.983', '2.973', '2.964'] probe=0.3533 class_only=0.3503 leak=0.0031 time=5.37s

=== [14/108] h=0 enc=E1 rule=R3 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.525594  train_acc=0.5000  Gmean=0.0626
    step  500/2000  loss=0.081169  train_acc=1.0000  Gmean=0.4416
    step 1000/2000  loss=0.079000  train_acc=1.0000  Gmean=0.4445
    step 1500/2000  loss=0.077131  train_acc=0.9962  Gmean=0.4497
    step 2000/2000  loss=0.076099  train_acc=0.9981  Gmean=0.4514
    DONE acc=0.9931 bacc=0.9964 Gpos=0.8634 Gneg=0.0237 S=[0.3369, 1.6168, 1.1582] Sw=[0.0017, 1.1738, 1.0925] erank=['1.988', '2.966', '2.948', '2.947'] probe=0.3625 class_only=0.3503 leak=0.0122 time=5.63s

=== [15/108] h=0 enc=E2 rule=R3 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.539075  train_acc=0.5000  Gmean=0.0611
    step  500/2000  loss=0.020322  train_acc=0.9925  Gmean=0.4962
    step 1000/2000  loss=0.011594  train_acc=0.9962  Gmean=0.4994
    step 1500/2000  loss=0.006069  train_acc=0.9981  Gmean=0.4983
    step 2000/2000  loss=0.005393  train_acc=0.9981  Gmean=0.4986
    DONE acc=0.9111 bacc=0.9287 Gpos=0.9384 Gneg=0.0896 S=[0.8427, 1.4059, 0.7762] Sw=[0.0000, 0.1653, 0.1653] erank=['1.784', '1.903', '1.934', '1.948'] probe=0.4131 class_only=0.3503 leak=0.0628 time=7.17s

=== [16/108] h=0 enc=E0 rule=R3 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.638129  train_acc=0.5000  Gmean=0.0445
    step  500/2000  loss=0.111254  train_acc=0.9962  Gmean=0.4215
    step 1000/2000  loss=0.108045  train_acc=0.9962  Gmean=0.4349
    step 1500/2000  loss=0.107708  train_acc=0.9962  Gmean=0.4368
    step 2000/2000  loss=0.108778  train_acc=0.9962  Gmean=0.4365
    DONE acc=0.9919 bacc=0.9958 Gpos=0.8297 Gneg=0.0364 S=[0.9946, 1.8286, 1.2734] Sw=[0.0015, 1.3848, 1.1667] erank=['2.002', '2.980', '2.970', '2.960'] probe=0.3494 class_only=0.3503 leak=-0.0008 time=5.36s

=== [17/108] h=0 enc=E1 rule=R3 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.680086  train_acc=0.5000  Gmean=0.0447
    step  500/2000  loss=0.076583  train_acc=0.9981  Gmean=0.4513
    step 1000/2000  loss=0.076084  train_acc=0.9981  Gmean=0.4517
    step 1500/2000  loss=0.076025  train_acc=0.9981  Gmean=0.4516
    step 2000/2000  loss=0.076016  train_acc=0.9981  Gmean=0.4516
    DONE acc=0.9933 bacc=0.9965 Gpos=0.8637 Gneg=0.0238 S=[0.3042, 1.5915, 1.1391] Sw=[0.0020, 1.1768, 1.1056] erank=['1.988', '2.968', '2.950', '2.948'] probe=0.3619 class_only=0.3503 leak=0.0117 time=5.60s

=== [18/108] h=0 enc=E2 rule=R3 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.526089  train_acc=0.5000  Gmean=0.0603
    step  500/2000  loss=0.034151  train_acc=0.9906  Gmean=0.4940
    step 1000/2000  loss=0.011126  train_acc=0.9944  Gmean=0.4982
    step 1500/2000  loss=0.008017  train_acc=0.9962  Gmean=0.4991
    step 2000/2000  loss=0.008349  train_acc=0.9962  Gmean=0.5000
    DONE acc=0.9089 bacc=0.9168 Gpos=0.9188 Gneg=0.0929 S=[1.3412, 1.5942, 1.0333] Sw=[0.0000, 0.1669, 0.1668] erank=['1.776', '1.909', '1.929', '1.938'] probe=0.3739 class_only=0.3503 leak=0.0236 time=7.15s

[world data_seed=0 h=0.5] n_walks=12000 n_train_walks=8400 n_test_walks=3600 realized_h=0.6567 n_same_edges=1970 in_deg min=0 max=9 mean=2.000 n_in0=188
  class-only baseline acc=0.657778
  rule R1: frac_pos=0.424667 train_pos=3552 train_neg_avail=4848 train_used_each=3552 train_used=7104 test_n=3600 test_pos=1544 test_neg=2056

=== [19/108] h=0.5 enc=E0 rule=R1 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.425490  train_acc=0.5000  Gmean=0.0718
    step  500/2000  loss=0.156770  train_acc=0.9955  Gmean=0.4072
    step 1000/2000  loss=0.156567  train_acc=0.9952  Gmean=0.4065
    step 1500/2000  loss=0.156489  train_acc=0.9954  Gmean=0.4075
    step 2000/2000  loss=0.156450  train_acc=0.9956  Gmean=0.4076
    DONE acc=0.9953 bacc=0.9945 Gpos=0.7781 Gneg=0.0450 S=[1.2915, 0.4698, 1.0752] Sw=[1.0983, 0.0291, 1.0915] erank=['2.997', '2.998', '2.997', '2.993'] probe=0.6578 class_only=0.6578 leak=0.0000 time=18.33s

=== [20/108] h=0.5 enc=E1 rule=R1 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.553571  train_acc=0.5000  Gmean=0.0560
    step  500/2000  loss=0.102501  train_acc=0.9996  Gmean=0.4405
    step 1000/2000  loss=0.102273  train_acc=0.9996  Gmean=0.4404
    step 1500/2000  loss=0.102276  train_acc=0.9996  Gmean=0.4404
    step 2000/2000  loss=0.102074  train_acc=0.9996  Gmean=0.4404
    DONE acc=0.9997 bacc=0.9997 Gpos=0.8534 Gneg=0.0354 S=[1.2104, 0.4243, 1.0870] Sw=[1.0983, 0.0071, 1.0901] erank=['2.989', '2.997', '2.996', '2.993'] probe=0.6578 class_only=0.6578 leak=0.0000 time=18.66s

=== [21/108] h=0.5 enc=E2 rule=R1 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.455727  train_acc=0.5000  Gmean=0.0633
    step  500/2000  loss=0.127839  train_acc=0.9414  Gmean=0.4973
    step 1000/2000  loss=0.114949  train_acc=0.9455  Gmean=0.4968
    step 1500/2000  loss=0.110995  train_acc=0.9444  Gmean=0.5013
    step 2000/2000  loss=0.109487  train_acc=0.9464  Gmean=0.4986
    DONE acc=0.9367 bacc=0.9404 Gpos=0.9118 Gneg=0.0819 S=[0.5058, 0.0060, 0.8492] Sw=[0.3771, 0.0001, 0.3275] erank=['2.455', '2.403', '2.382', '2.410'] probe=0.6889 class_only=0.6578 leak=0.0311 time=20.33s

=== [22/108] h=0.5 enc=E0 rule=R1 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.563740  train_acc=0.5000  Gmean=0.0523
    step  500/2000  loss=0.156596  train_acc=0.9952  Gmean=0.4056
    step 1000/2000  loss=0.156556  train_acc=0.9952  Gmean=0.4057
    step 1500/2000  loss=0.156486  train_acc=0.9951  Gmean=0.4057
    step 2000/2000  loss=0.156522  train_acc=0.9951  Gmean=0.4058
    DONE acc=0.9944 bacc=0.9935 Gpos=0.7764 Gneg=0.0432 S=[1.4756, 0.6398, 1.3082] Sw=[1.0991, 0.0064, 1.0910] erank=['2.997', '2.997', '2.996', '2.993'] probe=0.6578 class_only=0.6578 leak=0.0000 time=18.33s

=== [23/108] h=0.5 enc=E1 rule=R1 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.679249  train_acc=0.5000  Gmean=0.0448
    step  500/2000  loss=0.102392  train_acc=0.9996  Gmean=0.4406
    step 1000/2000  loss=0.102130  train_acc=0.9996  Gmean=0.4405
    step 1500/2000  loss=0.102138  train_acc=0.9996  Gmean=0.4406
    step 2000/2000  loss=0.101892  train_acc=0.9996  Gmean=0.4406
    DONE acc=0.9997 bacc=0.9997 Gpos=0.8533 Gneg=0.0355 S=[1.2862, 0.4109, 1.3760] Sw=[1.1011, 0.0117, 1.0902] erank=['2.987', '2.996', '2.996', '2.993'] probe=0.6578 class_only=0.6578 leak=0.0000 time=18.71s

=== [24/108] h=0.5 enc=E2 rule=R1 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.463373  train_acc=0.5000  Gmean=0.0636
    step  500/2000  loss=0.137624  train_acc=0.9433  Gmean=0.4950
    step 1000/2000  loss=0.110564  train_acc=0.9462  Gmean=0.4965
    step 1500/2000  loss=0.104118  train_acc=0.9478  Gmean=0.4971
    step 2000/2000  loss=0.100870  train_acc=0.9478  Gmean=0.4967
    DONE acc=0.9283 bacc=0.9310 Gpos=0.9216 Gneg=0.0842 S=[0.5170, 0.0193, 0.8499] Sw=[0.3882, 0.0004, 0.4104] erank=['2.494', '2.388', '2.367', '2.403'] probe=0.6906 class_only=0.6578 leak=0.0328 time=20.52s
  rule R2: frac_pos=0.276750 train_pos=2340 train_neg_avail=6060 train_used_each=2340 train_used=4680 test_n=3600 test_pos=981 test_neg=2619

=== [25/108] h=0.5 enc=E0 rule=R2 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.406835  train_acc=0.5000  Gmean=0.0740
    step  500/2000  loss=0.142427  train_acc=0.9944  Gmean=0.4095
    step 1000/2000  loss=0.142324  train_acc=0.9949  Gmean=0.4100
    step 1500/2000  loss=0.142285  train_acc=0.9947  Gmean=0.4107
    step 2000/2000  loss=0.141768  train_acc=0.9949  Gmean=0.4133
    DONE acc=0.9950 bacc=0.9937 Gpos=0.7936 Gneg=0.0390 S=[1.7586, 1.9031, 1.4498] Sw=[1.1087, 1.1135, 1.0737] erank=['2.983', '2.984', '2.984', '2.986'] probe=0.6578 class_only=0.6578 leak=0.0000 time=13.63s

=== [26/108] h=0.5 enc=E1 rule=R2 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.554075  train_acc=0.5000  Gmean=0.0559
    step  500/2000  loss=0.089170  train_acc=0.9998  Gmean=0.4367
    step 1000/2000  loss=0.088746  train_acc=0.9998  Gmean=0.4366
    step 1500/2000  loss=0.088691  train_acc=0.9998  Gmean=0.4369
    step 2000/2000  loss=0.088668  train_acc=0.9998  Gmean=0.4370
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8620 Gneg=0.0182 S=[2.1469, 1.7598, 1.3419] Sw=[1.0713, 1.0659, 1.0659] erank=['2.991', '2.994', '2.996', '2.994'] probe=0.6578 class_only=0.6578 leak=0.0000 time=13.86s

=== [27/108] h=0.5 enc=E2 rule=R2 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.463534  train_acc=0.5000  Gmean=0.0630
    step  500/2000  loss=0.137632  train_acc=0.9509  Gmean=0.4978
    step 1000/2000  loss=0.102356  train_acc=0.9566  Gmean=0.5000
    step 1500/2000  loss=0.093568  train_acc=0.9585  Gmean=0.5016
    step 2000/2000  loss=0.090313  train_acc=0.9603  Gmean=0.5046
    DONE acc=0.9433 bacc=0.9473 Gpos=0.9196 Gneg=0.0682 S=[1.0831, 1.0172, 0.8549] Sw=[0.0613, 0.0612, 0.0636] erank=['2.300', '2.181', '2.207', '2.311'] probe=0.6869 class_only=0.6578 leak=0.0292 time=15.59s

=== [28/108] h=0.5 enc=E0 rule=R2 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.558630  train_acc=0.5000  Gmean=0.0521
    step  500/2000  loss=0.159788  train_acc=0.9940  Gmean=0.4079
    step 1000/2000  loss=0.142421  train_acc=0.9957  Gmean=0.4115
    step 1500/2000  loss=0.142313  train_acc=0.9944  Gmean=0.4111
    step 2000/2000  loss=0.142196  train_acc=0.9949  Gmean=0.4120
    DONE acc=0.9958 bacc=0.9943 Gpos=0.7915 Gneg=0.0389 S=[1.8805, 1.9815, 1.2186] Sw=[1.1095, 1.1028, 1.0710] erank=['2.984', '2.985', '2.985', '2.986'] probe=0.6578 class_only=0.6578 leak=0.0000 time=13.58s

=== [29/108] h=0.5 enc=E1 rule=R2 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.725101  train_acc=0.5000  Gmean=0.0434
    step  500/2000  loss=0.232978  train_acc=0.9241  Gmean=0.4680
    step 1000/2000  loss=0.224041  train_acc=0.9267  Gmean=0.4705
    step 1500/2000  loss=0.222155  train_acc=0.9295  Gmean=0.4724
    step 2000/2000  loss=0.222174  train_acc=0.9299  Gmean=0.4719
    DONE acc=0.9144 bacc=0.9313 Gpos=0.7972 Gneg=0.1377 S=[1.5756, 1.0130, 0.6350] Sw=[0.0942, 0.0790, 0.0787] erank=['2.209', '2.127', '2.112', '2.148'] probe=0.7106 class_only=0.6578 leak=0.0528 time=13.87s

=== [30/108] h=0.5 enc=E2 rule=R2 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.481639  train_acc=0.5000  Gmean=0.0627
    step  500/2000  loss=0.120197  train_acc=0.9511  Gmean=0.4997
    step 1000/2000  loss=0.098664  train_acc=0.9571  Gmean=0.4986
    step 1500/2000  loss=0.091860  train_acc=0.9571  Gmean=0.5006
    step 2000/2000  loss=0.088279  train_acc=0.9575  Gmean=0.4984
    DONE acc=0.9367 bacc=0.9440 Gpos=0.9271 Gneg=0.0699 S=[0.9903, 1.2375, 0.9058] Sw=[0.0531, 0.0531, 0.0535] erank=['2.323', '2.164', '2.201', '2.302'] probe=0.6814 class_only=0.6578 leak=0.0236 time=15.54s
  rule R3: frac_pos=0.145333 train_pos=1244 train_neg_avail=7156 train_used_each=1244 train_used=2488 test_n=3600 test_pos=500 test_neg=3100

=== [31/108] h=0.5 enc=E0 rule=R3 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.320909  train_acc=0.5000  Gmean=0.0789
    step  500/2000  loss=0.102008  train_acc=0.9928  Gmean=0.4550
    step 1000/2000  loss=0.101454  train_acc=0.9916  Gmean=0.4559
    step 1500/2000  loss=0.100680  train_acc=0.9924  Gmean=0.4575
    step 2000/2000  loss=0.100429  train_acc=0.9928  Gmean=0.4582
    DONE acc=0.9942 bacc=0.9924 Gpos=0.8627 Gneg=0.0484 S=[0.9581, 1.7751, 1.0748] Sw=[0.0003, 0.5737, 0.3980] erank=['2.169', '2.644', '2.641', '2.615'] probe=0.6572 class_only=0.6578 leak=-0.0006 time=9.12s

=== [32/108] h=0.5 enc=E1 rule=R3 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.417467  train_acc=0.5000  Gmean=0.0617
    step  500/2000  loss=0.069454  train_acc=0.9972  Gmean=0.4668
    step 1000/2000  loss=0.068378  train_acc=0.9972  Gmean=0.4647
    step 1500/2000  loss=0.067218  train_acc=0.9956  Gmean=0.4673
    step 2000/2000  loss=0.067152  train_acc=0.9956  Gmean=0.4676
    DONE acc=0.9969 bacc=0.9974 Gpos=0.9051 Gneg=0.0287 S=[1.1403, 1.7767, 1.3416] Sw=[0.0016, 0.3806, 0.3764] erank=['2.201', '2.686', '2.668', '2.646'] probe=0.6572 class_only=0.6578 leak=-0.0006 time=9.50s

=== [33/108] h=0.5 enc=E2 rule=R3 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.500654  train_acc=0.5000  Gmean=0.0614
    step  500/2000  loss=0.043719  train_acc=0.9827  Gmean=0.5004
    step 1000/2000  loss=0.025355  train_acc=0.9904  Gmean=0.4987
    step 1500/2000  loss=0.022663  train_acc=0.9908  Gmean=0.5008
    step 2000/2000  loss=0.021250  train_acc=0.9912  Gmean=0.4980
    DONE acc=0.9747 bacc=0.9769 Gpos=0.9710 Gneg=0.0277 S=[1.1260, 1.5568, 0.8554] Sw=[0.0001, 0.6853, 0.6853] erank=['1.955', '2.090', '2.092', '2.085'] probe=0.5092 class_only=0.6578 leak=-0.1486 time=11.14s

=== [34/108] h=0.5 enc=E0 rule=R3 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.529248  train_acc=0.5000  Gmean=0.0537
    step  500/2000  loss=0.111078  train_acc=0.9891  Gmean=0.4566
    step 1000/2000  loss=0.101230  train_acc=0.9916  Gmean=0.4585
    step 1500/2000  loss=0.100729  train_acc=0.9932  Gmean=0.4583
    step 2000/2000  loss=0.100733  train_acc=0.9928  Gmean=0.4590
    DONE acc=0.9936 bacc=0.9938 Gpos=0.8616 Gneg=0.0504 S=[1.0669, 1.7701, 1.2604] Sw=[0.0001, 0.5872, 0.5323] erank=['2.176', '2.653', '2.648', '2.622'] probe=0.6572 class_only=0.6578 leak=-0.0006 time=9.18s

=== [35/108] h=0.5 enc=E1 rule=R3 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.732601  train_acc=0.5000  Gmean=0.0428
    step  500/2000  loss=0.068056  train_acc=0.9976  Gmean=0.4711
    step 1000/2000  loss=0.067412  train_acc=0.9964  Gmean=0.4685
    step 1500/2000  loss=0.069219  train_acc=0.9952  Gmean=0.4649
    step 2000/2000  loss=0.067857  train_acc=0.9960  Gmean=0.4656
    DONE acc=0.9975 bacc=0.9977 Gpos=0.9028 Gneg=0.0267 S=[1.1633, 1.8470, 1.3011] Sw=[0.0010, 0.3810, 0.3760] erank=['2.205', '2.703', '2.684', '2.661'] probe=0.6578 class_only=0.6578 leak=0.0000 time=9.50s

=== [36/108] h=0.5 enc=E2 rule=R3 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.473440  train_acc=0.5000  Gmean=0.0635
    step  500/2000  loss=0.046233  train_acc=0.9827  Gmean=0.5035
    step 1000/2000  loss=0.020292  train_acc=0.9936  Gmean=0.4985
    step 1500/2000  loss=0.012995  train_acc=0.9960  Gmean=0.4986
    step 2000/2000  loss=0.012243  train_acc=0.9964  Gmean=0.4964
    DONE acc=0.9764 bacc=0.9821 Gpos=0.9781 Gneg=0.0274 S=[1.1959, 1.7583, 1.1688] Sw=[0.0000, 0.6856, 0.6854] erank=['1.958', '2.090', '2.095', '2.089'] probe=0.5856 class_only=0.6578 leak=-0.0722 time=11.09s

[world data_seed=0 h=0.9] n_walks=12000 n_train_walks=8400 n_test_walks=3600 realized_h=0.9367 n_same_edges=2810 in_deg min=0 max=7 mean=2.000 n_in0=210
  class-only baseline acc=0.935000
  rule R1: frac_pos=0.872750 train_pos=7354 train_neg_avail=1046 train_used_each=1046 train_used=2092 test_n=3600 test_pos=3119 test_neg=481

=== [37/108] h=0.9 enc=E0 rule=R1 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.305804  train_acc=0.5000  Gmean=0.0911
    step  500/2000  loss=0.178446  train_acc=0.9756  Gmean=0.4158
    step 1000/2000  loss=0.146351  train_acc=0.9981  Gmean=0.4201
    step 1500/2000  loss=0.138786  train_acc=0.9971  Gmean=0.4283
    step 2000/2000  loss=0.138404  train_acc=0.9971  Gmean=0.4284
    DONE acc=0.9947 bacc=0.9952 Gpos=0.8015 Gneg=0.0518 S=[1.2620, 0.6054, 1.0835] Sw=[1.0425, 0.3674, 1.0675] erank=['2.982', '2.992', '2.988', '2.984'] probe=0.9350 class_only=0.9350 leak=0.0000 time=8.33s

=== [38/108] h=0.9 enc=E1 rule=R1 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.438288  train_acc=0.5000  Gmean=0.0640
    step  500/2000  loss=0.063982  train_acc=1.0000  Gmean=0.4726
    step 1000/2000  loss=0.060017  train_acc=1.0000  Gmean=0.4764
    step 1500/2000  loss=0.057604  train_acc=1.0000  Gmean=0.4760
    step 2000/2000  loss=0.060230  train_acc=1.0000  Gmean=0.4770
    DONE acc=0.9997 bacc=0.9990 Gpos=0.9189 Gneg=0.0375 S=[1.2468, 0.5231, 1.0693] Sw=[1.0446, 0.3047, 1.0618] erank=['2.899', '2.914', '2.934', '2.909'] probe=0.9350 class_only=0.9350 leak=0.0000 time=8.62s

=== [39/108] h=0.9 enc=E2 rule=R1 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.461765  train_acc=0.5000  Gmean=0.0604
    step  500/2000  loss=0.144485  train_acc=0.9799  Gmean=0.4343
    step 1000/2000  loss=0.046790  train_acc=0.9833  Gmean=0.5000
    step 1500/2000  loss=0.043637  train_acc=0.9833  Gmean=0.4987
    step 2000/2000  loss=0.042830  train_acc=0.9833  Gmean=0.4974
    DONE acc=0.9700 bacc=0.9800 Gpos=0.9658 Gneg=0.0381 S=[1.4342, 0.6909, 0.6902] Sw=[0.3121, 0.0002, 0.3350] erank=['2.184', '1.981', '2.201', '1.986'] probe=0.9353 class_only=0.9350 leak=0.0003 time=10.24s

=== [40/108] h=0.9 enc=E0 rule=R1 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.422058  train_acc=0.5000  Gmean=0.0699
    step  500/2000  loss=0.144896  train_acc=0.9962  Gmean=0.4244
    step 1000/2000  loss=0.138761  train_acc=0.9924  Gmean=0.4332
    step 1500/2000  loss=0.136725  train_acc=0.9909  Gmean=0.4385
    step 2000/2000  loss=0.136583  train_acc=0.9904  Gmean=0.4390
    DONE acc=0.9897 bacc=0.9879 Gpos=0.8145 Gneg=0.0579 S=[1.3577, 0.9267, 1.2245] Sw=[1.2567, 0.9662, 1.2060] erank=['2.984', '2.994', '2.990', '2.987'] probe=0.9350 class_only=0.9350 leak=0.0000 time=8.38s

=== [41/108] h=0.9 enc=E1 rule=R1 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.577830  train_acc=0.5000  Gmean=0.0544
    step  500/2000  loss=0.064038  train_acc=1.0000  Gmean=0.4751
    step 1000/2000  loss=0.062654  train_acc=1.0000  Gmean=0.4749
    step 1500/2000  loss=0.058904  train_acc=1.0000  Gmean=0.4766
    step 2000/2000  loss=0.058696  train_acc=1.0000  Gmean=0.4764
    DONE acc=0.9997 bacc=0.9990 Gpos=0.9198 Gneg=0.0340 S=[1.4434, 0.6828, 1.0364] Sw=[1.0461, 0.3183, 1.0599] erank=['2.905', '2.914', '2.939', '2.907'] probe=0.9350 class_only=0.9350 leak=0.0000 time=8.60s

=== [42/108] h=0.9 enc=E2 rule=R1 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.457542  train_acc=0.5000  Gmean=0.0690
    step  500/2000  loss=0.005461  train_acc=1.0000  Gmean=0.4984
    step 1000/2000  loss=0.000911  train_acc=1.0000  Gmean=0.4998
    step 1500/2000  loss=0.000454  train_acc=1.0000  Gmean=0.4999
    step 2000/2000  loss=0.000274  train_acc=1.0000  Gmean=0.4999
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9997 Gneg=0.0002 S=[1.0976, 0.0029, 1.0749] Sw=[1.0890, 0.0000, 1.0881] erank=['2.991', '2.998', '2.999', '2.986'] probe=0.9350 class_only=0.9350 leak=0.0000 time=10.17s
  rule R2: frac_pos=0.814417 train_pos=6862 train_neg_avail=1538 train_used_each=1538 train_used=3076 test_n=3600 test_pos=2911 test_neg=689

=== [43/108] h=0.9 enc=E0 rule=R2 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.302938  train_acc=0.5000  Gmean=0.0920
    step  500/2000  loss=0.108453  train_acc=0.9925  Gmean=0.4476
    step 1000/2000  loss=0.106196  train_acc=0.9932  Gmean=0.4457
    step 1500/2000  loss=0.107310  train_acc=0.9945  Gmean=0.4435
    step 2000/2000  loss=0.106126  train_acc=0.9948  Gmean=0.4472
    DONE acc=0.9958 bacc=0.9924 Gpos=0.8485 Gneg=0.0403 S=[1.3718, 1.2809, 1.0827] Sw=[1.0840, 1.2979, 1.0704] erank=['2.986', '2.996', '2.992', '2.978'] probe=0.9350 class_only=0.9350 leak=0.0000 time=10.33s

=== [44/108] h=0.9 enc=E1 rule=R2 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.440501  train_acc=0.5000  Gmean=0.0643
    step  500/2000  loss=0.164190  train_acc=0.9889  Gmean=0.4625
    step 1000/2000  loss=0.046801  train_acc=0.9997  Gmean=0.4700
    step 1500/2000  loss=0.045884  train_acc=0.9997  Gmean=0.4712
    step 2000/2000  loss=0.045797  train_acc=0.9997  Gmean=0.4713
    DONE acc=0.9994 bacc=0.9991 Gpos=0.9266 Gneg=0.0157 S=[1.9392, 1.7356, 1.2309] Sw=[1.0058, 1.0077, 1.0018] erank=['2.879', '2.915', '2.919', '2.879'] probe=0.9350 class_only=0.9350 leak=0.0000 time=10.47s

=== [45/108] h=0.9 enc=E2 rule=R2 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.467941  train_acc=0.5000  Gmean=0.0601
    step  500/2000  loss=0.062394  train_acc=0.9769  Gmean=0.4973
    step 1000/2000  loss=0.039984  train_acc=0.9938  Gmean=0.4886
    step 1500/2000  loss=0.032317  train_acc=0.9945  Gmean=0.4907
    step 2000/2000  loss=0.030083  train_acc=0.9954  Gmean=0.4904
    DONE acc=0.9886 bacc=0.9930 Gpos=0.9561 Gneg=0.0152 S=[0.8522, 0.9281, 0.7995] Sw=[0.0886, 0.0902, 0.0884] erank=['2.201', '2.244', '2.236', '2.071'] probe=0.9375 class_only=0.9350 leak=0.0025 time=12.10s

=== [46/108] h=0.9 enc=E0 rule=R2 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.416894  train_acc=0.5000  Gmean=0.0694
    step  500/2000  loss=0.120949  train_acc=0.9977  Gmean=0.4320
    step 1000/2000  loss=0.114691  train_acc=0.9948  Gmean=0.4373
    step 1500/2000  loss=0.111232  train_acc=0.9941  Gmean=0.4416
    step 2000/2000  loss=0.110492  train_acc=0.9932  Gmean=0.4447
    DONE acc=0.9953 bacc=0.9888 Gpos=0.8426 Gneg=0.0425 S=[1.3404, 1.3467, 1.0950] Sw=[1.0936, 1.2449, 1.0755] erank=['2.982', '2.992', '2.990', '2.977'] probe=0.9350 class_only=0.9350 leak=0.0000 time=10.22s

=== [47/108] h=0.9 enc=E1 rule=R2 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.595524  train_acc=0.5000  Gmean=0.0545
    step  500/2000  loss=0.050694  train_acc=1.0000  Gmean=0.4708
    step 1000/2000  loss=0.046617  train_acc=0.9993  Gmean=0.4723
    step 1500/2000  loss=0.051296  train_acc=0.9993  Gmean=0.4688
    step 2000/2000  loss=0.045480  train_acc=0.9993  Gmean=0.4742
    DONE acc=0.9994 bacc=0.9991 Gpos=0.9298 Gneg=0.0193 S=[1.7094, 1.5134, 1.2262] Sw=[0.9086, 0.8822, 0.8505] erank=['2.901', '2.935', '2.938', '2.900'] probe=0.9350 class_only=0.9350 leak=0.0000 time=10.49s

=== [48/108] h=0.9 enc=E2 rule=R2 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.464891  train_acc=0.5000  Gmean=0.0706
    step  500/2000  loss=0.003303  train_acc=1.0000  Gmean=0.4992
    step 1000/2000  loss=0.000793  train_acc=1.0000  Gmean=0.4999
    step 1500/2000  loss=0.000347  train_acc=1.0000  Gmean=0.4999
    step 2000/2000  loss=0.000191  train_acc=1.0000  Gmean=0.4999
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9997 Gneg=0.0002 S=[1.5401, 1.6746, 1.1670] Sw=[1.0750, 1.2437, 1.0712] erank=['2.992', '2.998', '2.996', '2.979'] probe=0.9350 class_only=0.9350 leak=0.0000 time=12.10s
  rule R3: frac_pos=0.278250 train_pos=2336 train_neg_avail=6064 train_used_each=2336 train_used=4672 test_n=3600 test_pos=1003 test_neg=2597

=== [49/108] h=0.9 enc=E0 rule=R3 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.582084  train_acc=0.5000  Gmean=0.0791
    step  500/2000  loss=0.067109  train_acc=0.9946  Gmean=0.4978
    step 1000/2000  loss=0.066757  train_acc=0.9944  Gmean=0.4977
    step 1500/2000  loss=0.065186  train_acc=0.9964  Gmean=0.4940
    step 2000/2000  loss=0.063739  train_acc=0.9979  Gmean=0.4936
    DONE acc=0.9969 bacc=0.9970 Gpos=0.9306 Gneg=0.0537 S=[0.9098, 1.5011, 1.0314] Sw=[0.0093, 0.4302, 0.2094] erank=['2.358', '2.430', '2.434', '2.469'] probe=0.9342 class_only=0.9350 leak=-0.0008 time=13.34s

=== [50/108] h=0.9 enc=E1 rule=R3 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.424015  train_acc=0.5000  Gmean=0.0658
    step  500/2000  loss=0.032763  train_acc=0.9966  Gmean=0.4968
    step 1000/2000  loss=0.030611  train_acc=0.9972  Gmean=0.4983
    step 1500/2000  loss=0.030387  train_acc=0.9966  Gmean=0.4985
    step 2000/2000  loss=0.030216  train_acc=0.9964  Gmean=0.4988
    DONE acc=0.9953 bacc=0.9964 Gpos=0.9691 Gneg=0.0262 S=[1.0691, 1.3935, 0.6325] Sw=[0.1120, 0.6534, 0.5722] erank=['1.919', '1.930', '1.927', '1.934'] probe=0.6853 class_only=0.9350 leak=-0.2497 time=13.68s

=== [51/108] h=0.9 enc=E2 rule=R3 beta=0 data_seed=0 model_seed=0 ===
    step    1/2000  loss=1.546750  train_acc=0.5000  Gmean=0.0584
    step  500/2000  loss=0.008022  train_acc=0.9987  Gmean=0.5004
    step 1000/2000  loss=0.005011  train_acc=0.9987  Gmean=0.5007
    step 1500/2000  loss=0.003996  train_acc=0.9987  Gmean=0.5007
    step 2000/2000  loss=0.003542  train_acc=0.9987  Gmean=0.5007
    DONE acc=0.9989 bacc=0.9992 Gpos=0.9975 Gneg=0.0025 S=[1.5467, 1.4982, 0.8119] Sw=[0.0004, 0.6883, 0.6884] erank=['1.992', '2.000', '2.001', '2.003'] probe=0.6464 class_only=0.9350 leak=-0.2886 time=15.30s

=== [52/108] h=0.9 enc=E0 rule=R3 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.103887  train_acc=0.5000  Gmean=0.0916
    step  500/2000  loss=0.072248  train_acc=0.9940  Gmean=0.4965
    step 1000/2000  loss=0.074969  train_acc=0.9938  Gmean=0.4851
    step 1500/2000  loss=0.069381  train_acc=0.9942  Gmean=0.4916
    step 2000/2000  loss=0.071416  train_acc=0.9925  Gmean=0.4885
    DONE acc=0.9922 bacc=0.9909 Gpos=0.9226 Gneg=0.0541 S=[0.6828, 1.3338, 0.8772] Sw=[0.0179, 0.3093, 0.1471] erank=['2.430', '2.516', '2.518', '2.555'] probe=0.9342 class_only=0.9350 leak=-0.0008 time=13.43s

=== [53/108] h=0.9 enc=E1 rule=R3 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.669413  train_acc=0.5000  Gmean=0.0485
    step  500/2000  loss=0.078806  train_acc=0.9863  Gmean=0.4711
    step 1000/2000  loss=0.032207  train_acc=0.9987  Gmean=0.4967
    step 1500/2000  loss=0.030844  train_acc=0.9991  Gmean=0.4958
    step 2000/2000  loss=0.029830  train_acc=0.9991  Gmean=0.4959
    DONE acc=0.9989 bacc=0.9992 Gpos=0.9645 Gneg=0.0235 S=[1.6654, 1.8222, 1.0754] Sw=[0.0456, 0.4049, 0.3559] erank=['2.264', '2.335', '2.340', '2.362'] probe=0.9350 class_only=0.9350 leak=0.0000 time=13.68s

=== [54/108] h=0.9 enc=E2 rule=R3 beta=0 data_seed=0 model_seed=1 ===
    step    1/2000  loss=1.734534  train_acc=0.5000  Gmean=0.0586
    step  500/2000  loss=0.007812  train_acc=0.9987  Gmean=0.5006
    step 1000/2000  loss=0.004762  train_acc=0.9987  Gmean=0.5008
    step 1500/2000  loss=0.003690  train_acc=0.9987  Gmean=0.5007
    step 2000/2000  loss=0.002566  train_acc=0.9987  Gmean=0.5004
    DONE acc=0.9989 bacc=0.9992 Gpos=0.9977 Gneg=0.0017 S=[0.6213, 1.1530, 0.5467] Sw=[0.0006, 0.6899, 0.6870] erank=['2.009', '2.011', '2.011', '2.016'] probe=0.6172 class_only=0.9350 leak=-0.3178 time=15.23s

[world data_seed=1 h=0] n_walks=12000 n_train_walks=8400 n_test_walks=3600 realized_h=0.3337 n_same_edges=1001 in_deg min=0 max=8 mean=2.000 n_in0=205
  class-only baseline acc=0.336389
  rule R1: frac_pos=0.108500 train_pos=915 train_neg_avail=7485 train_used_each=915 train_used=1830 test_n=3600 test_pos=387 test_neg=3213

=== [55/108] h=0 enc=E0 rule=R1 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.739562  train_acc=0.5000  Gmean=0.0388
    step  500/2000  loss=0.139777  train_acc=0.9967  Gmean=0.4074
    step 1000/2000  loss=0.139699  train_acc=0.9967  Gmean=0.4070
    step 1500/2000  loss=0.139622  train_acc=0.9967  Gmean=0.4072
    step 2000/2000  loss=0.139543  train_acc=0.9967  Gmean=0.4074
    DONE acc=0.9983 bacc=0.9922 Gpos=0.7775 Gneg=0.0302 S=[1.2804, 0.3967, 1.1084] Sw=[1.0941, 0.0057, 1.0893] erank=['2.994', '2.993', '2.992', '2.988'] probe=0.3547 class_only=0.3364 leak=0.0183 time=7.88s

=== [56/108] h=0 enc=E1 rule=R1 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.456102  train_acc=0.5000  Gmean=0.0649
    step  500/2000  loss=0.175975  train_acc=0.9863  Gmean=0.4520
    step 1000/2000  loss=0.102135  train_acc=1.0000  Gmean=0.4331
    step 1500/2000  loss=0.102132  train_acc=1.0000  Gmean=0.4332
    step 2000/2000  loss=0.102999  train_acc=1.0000  Gmean=0.4332
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8257 Gneg=0.0299 S=[1.2906, 0.4579, 1.3812] Sw=[1.0961, 0.0029, 1.0879] erank=['2.993', '2.975', '2.976', '2.970'] probe=0.3656 class_only=0.3364 leak=0.0292 time=8.10s

=== [57/108] h=0 enc=E2 rule=R1 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.701564  train_acc=0.5000  Gmean=0.0401
    step  500/2000  loss=0.005466  train_acc=1.0000  Gmean=0.4963
    step 1000/2000  loss=0.001137  train_acc=1.0000  Gmean=0.4993
    step 1500/2000  loss=0.000272  train_acc=1.0000  Gmean=0.4998
    step 2000/2000  loss=0.000144  train_acc=1.0000  Gmean=0.4999
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9997 Gneg=0.0001 S=[1.2882, 0.6330, 1.0471] Sw=[1.0924, 0.0000, 1.0871] erank=['2.997', '2.998', '2.996', '2.995'] probe=0.3361 class_only=0.3364 leak=-0.0003 time=9.76s

=== [58/108] h=0 enc=E0 rule=R1 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.650076  train_acc=0.5000  Gmean=0.0526
    step  500/2000  loss=0.271818  train_acc=0.9044  Gmean=0.4701
    step 1000/2000  loss=0.139857  train_acc=0.9967  Gmean=0.4073
    step 1500/2000  loss=0.139687  train_acc=0.9967  Gmean=0.4071
    step 2000/2000  loss=0.139636  train_acc=0.9967  Gmean=0.4072
    DONE acc=0.9983 bacc=0.9922 Gpos=0.7774 Gneg=0.0301 S=[1.5694, 0.7166, 1.3322] Sw=[1.0926, 0.0026, 1.0894] erank=['2.995', '2.994', '2.993', '2.989'] probe=0.3550 class_only=0.3364 leak=0.0186 time=7.99s

=== [59/108] h=0 enc=E1 rule=R1 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.565699  train_acc=0.5000  Gmean=0.0535
    step  500/2000  loss=0.144543  train_acc=0.9962  Gmean=0.4646
    step 1000/2000  loss=0.103804  train_acc=0.9995  Gmean=0.4316
    step 1500/2000  loss=0.102564  train_acc=0.9995  Gmean=0.4315
    step 2000/2000  loss=0.102530  train_acc=0.9995  Gmean=0.4314
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8244 Gneg=0.0270 S=[1.2141, 0.2577, 1.1763] Sw=[1.0940, 0.0037, 1.0888] erank=['2.997', '2.988', '2.989', '2.984'] probe=0.3525 class_only=0.3364 leak=0.0161 time=8.15s

=== [60/108] h=0 enc=E2 rule=R1 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.500469  train_acc=0.5000  Gmean=0.0591
    step  500/2000  loss=0.014770  train_acc=1.0000  Gmean=0.4928
    step 1000/2000  loss=0.001269  train_acc=1.0000  Gmean=0.4992
    step 1500/2000  loss=0.000349  train_acc=1.0000  Gmean=0.4998
    step 2000/2000  loss=0.000185  train_acc=1.0000  Gmean=0.4999
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9996 Gneg=0.0001 S=[1.2540, 0.3169, 1.0600] Sw=[1.0924, 0.0000, 1.0871] erank=['2.997', '2.998', '2.996', '2.995'] probe=0.3364 class_only=0.3364 leak=0.0000 time=9.77s
  rule R2: frac_pos=0.039000 train_pos=338 train_neg_avail=8062 train_used_each=338 train_used=676 test_n=3600 test_pos=130 test_neg=3470

=== [61/108] h=0 enc=E0 rule=R2 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.699312  train_acc=0.5000  Gmean=0.0398
    step  500/2000  loss=0.140543  train_acc=0.9896  Gmean=0.4275
    step 1000/2000  loss=0.123737  train_acc=0.9911  Gmean=0.4299
    step 1500/2000  loss=0.123051  train_acc=0.9896  Gmean=0.4312
    step 2000/2000  loss=0.122859  train_acc=0.9911  Gmean=0.4319
    DONE acc=0.9503 bacc=0.9668 Gpos=0.8134 Gneg=0.0697 S=[1.0027, 1.5103, 1.2546] Sw=[0.7595, 1.1180, 1.0417] erank=['2.997', '2.991', '2.986', '2.996'] probe=0.3508 class_only=0.3364 leak=0.0144 time=5.69s

=== [62/108] h=0 enc=E1 rule=R2 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.489414  train_acc=0.5000  Gmean=0.0620
    step  500/2000  loss=0.183436  train_acc=0.9364  Gmean=0.4766
    step 1000/2000  loss=0.084883  train_acc=0.9985  Gmean=0.4392
    step 1500/2000  loss=0.084166  train_acc=1.0000  Gmean=0.4418
    step 2000/2000  loss=0.082306  train_acc=1.0000  Gmean=0.4468
    DONE acc=0.9964 bacc=0.9981 Gpos=0.8376 Gneg=0.0340 S=[1.5242, 1.7486, 1.2473] Sw=[1.1235, 1.0891, 1.0871] erank=['2.979', '2.953', '2.941', '2.933'] probe=0.3961 class_only=0.3364 leak=0.0597 time=5.93s

=== [63/108] h=0 enc=E2 rule=R2 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.726402  train_acc=0.5000  Gmean=0.0389
    step  500/2000  loss=0.007522  train_acc=1.0000  Gmean=0.4979
    step 1000/2000  loss=0.001708  train_acc=1.0000  Gmean=0.4988
    step 1500/2000  loss=0.000806  train_acc=1.0000  Gmean=0.4994
    step 2000/2000  loss=0.000479  train_acc=1.0000  Gmean=0.4996
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9977 Gneg=0.0006 S=[1.5619, 1.6948, 1.0617] Sw=[1.0794, 1.0794, 1.0794] erank=['2.999', '2.993', '2.993', '2.997'] probe=0.3444 class_only=0.3364 leak=0.0081 time=7.54s

=== [64/108] h=0 enc=E0 rule=R2 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.690847  train_acc=0.5000  Gmean=0.0484
    step  500/2000  loss=0.128072  train_acc=0.9956  Gmean=0.4176
    step 1000/2000  loss=0.124472  train_acc=0.9926  Gmean=0.4253
    step 1500/2000  loss=0.123302  train_acc=0.9941  Gmean=0.4296
    step 2000/2000  loss=0.123008  train_acc=0.9926  Gmean=0.4318
    DONE acc=0.9536 bacc=0.9685 Gpos=0.8124 Gneg=0.0687 S=[1.2400, 1.6903, 1.2515] Sw=[0.7716, 1.1039, 1.0473] erank=['2.998', '2.993', '2.987', '2.996'] probe=0.3547 class_only=0.3364 leak=0.0183 time=5.68s

=== [65/108] h=0 enc=E1 rule=R2 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.581961  train_acc=0.5000  Gmean=0.0525
    step  500/2000  loss=0.184072  train_acc=0.9334  Gmean=0.4733
    step 1000/2000  loss=0.089246  train_acc=0.9985  Gmean=0.4405
    step 1500/2000  loss=0.084815  train_acc=0.9985  Gmean=0.4411
    step 2000/2000  loss=0.089631  train_acc=1.0000  Gmean=0.4416
    DONE acc=0.9994 bacc=0.9997 Gpos=0.8301 Gneg=0.0336 S=[1.4040, 1.3373, 1.0336] Sw=[1.1693, 1.0923, 1.0906] erank=['2.985', '2.958', '2.951', '2.940'] probe=0.3692 class_only=0.3364 leak=0.0328 time=5.93s

=== [66/108] h=0 enc=E2 rule=R2 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.512204  train_acc=0.5000  Gmean=0.0591
    step  500/2000  loss=0.086315  train_acc=0.9689  Gmean=0.4966
    step 1000/2000  loss=0.058056  train_acc=0.9793  Gmean=0.4969
    step 1500/2000  loss=0.053688  train_acc=0.9822  Gmean=0.4935
    step 2000/2000  loss=0.047242  train_acc=0.9837  Gmean=0.4975
    DONE acc=0.8853 bacc=0.9257 Gpos=0.9434 Gneg=0.1170 S=[0.9192, 1.0361, 0.7505] Sw=[0.0673, 0.0673, 0.0673] erank=['2.070', '2.063', '2.034', '2.101'] probe=0.3986 class_only=0.3364 leak=0.0622 time=7.53s
  rule R3: frac_pos=0.038250 train_pos=321 train_neg_avail=8079 train_used_each=321 train_used=642 test_n=3600 test_pos=138 test_neg=3462

=== [67/108] h=0 enc=E0 rule=R3 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.704659  train_acc=0.5000  Gmean=0.0396
    step  500/2000  loss=0.117980  train_acc=0.9907  Gmean=0.4325
    step 1000/2000  loss=0.117231  train_acc=0.9938  Gmean=0.4346
    step 1500/2000  loss=0.116298  train_acc=0.9953  Gmean=0.4366
    step 2000/2000  loss=0.116143  train_acc=0.9953  Gmean=0.4366
    DONE acc=0.9933 bacc=0.9931 Gpos=0.8261 Gneg=0.0402 S=[1.3271, 1.6050, 1.2590] Sw=[0.0032, 1.1936, 1.1798] erank=['2.091', '2.950', '2.959', '2.921'] probe=0.3553 class_only=0.3364 leak=0.0189 time=5.59s

=== [68/108] h=0 enc=E1 rule=R3 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.418310  train_acc=0.5000  Gmean=0.0691
    step  500/2000  loss=0.117345  train_acc=0.9657  Gmean=0.4748
    step 1000/2000  loss=0.083135  train_acc=1.0000  Gmean=0.4495
    step 1500/2000  loss=0.115875  train_acc=0.9704  Gmean=0.4726
    step 2000/2000  loss=0.083321  train_acc=1.0000  Gmean=0.4484
    DONE acc=0.9997 bacc=0.9999 Gpos=0.8601 Gneg=0.0290 S=[1.1629, 1.9385, 1.2306] Sw=[0.0012, 1.1189, 1.0097] erank=['2.071', '2.790', '2.779', '2.740'] probe=0.3897 class_only=0.3364 leak=0.0533 time=5.85s

=== [69/108] h=0 enc=E2 rule=R3 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.708935  train_acc=0.5000  Gmean=0.0390
    step  500/2000  loss=0.037462  train_acc=0.9875  Gmean=0.5007
    step 1000/2000  loss=0.021787  train_acc=0.9922  Gmean=0.5015
    step 1500/2000  loss=0.013224  train_acc=0.9953  Gmean=0.4999
    step 2000/2000  loss=0.013265  train_acc=0.9953  Gmean=0.4996
    DONE acc=0.9289 bacc=0.9526 Gpos=0.9706 Gneg=0.0743 S=[1.5652, 1.7397, 0.9727] Sw=[0.0000, 0.1471, 0.1471] erank=['1.829', '1.890', '1.852', '1.887'] probe=0.3847 class_only=0.3364 leak=0.0483 time=7.44s

=== [70/108] h=0 enc=E0 rule=R3 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.746375  train_acc=0.5000  Gmean=0.0469
    step  500/2000  loss=0.121870  train_acc=0.9969  Gmean=0.4269
    step 1000/2000  loss=0.116992  train_acc=0.9922  Gmean=0.4335
    step 1500/2000  loss=0.116856  train_acc=0.9922  Gmean=0.4335
    step 2000/2000  loss=0.115917  train_acc=0.9938  Gmean=0.4340
    DONE acc=0.9917 bacc=0.9922 Gpos=0.8263 Gneg=0.0366 S=[0.8395, 1.6188, 1.1857] Sw=[0.0026, 1.3301, 1.0585] erank=['2.087', '2.930', '2.937', '2.899'] probe=0.3528 class_only=0.3364 leak=0.0164 time=5.63s

=== [71/108] h=0 enc=E1 rule=R3 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.617558  train_acc=0.5000  Gmean=0.0528
    step  500/2000  loss=0.087389  train_acc=0.9984  Gmean=0.4543
    step 1000/2000  loss=0.082811  train_acc=1.0000  Gmean=0.4507
    step 1500/2000  loss=0.084525  train_acc=0.9984  Gmean=0.4462
    step 2000/2000  loss=0.082669  train_acc=0.9984  Gmean=0.4509
    DONE acc=0.9972 bacc=0.9986 Gpos=0.8630 Gneg=0.0283 S=[0.2737, 1.4751, 1.2596] Sw=[0.0016, 1.1077, 1.1090] erank=['2.073', '2.849', '2.844', '2.801'] probe=0.4275 class_only=0.3364 leak=0.0911 time=5.85s

=== [72/108] h=0 enc=E2 rule=R3 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.535182  train_acc=0.5000  Gmean=0.0571
    step  500/2000  loss=0.046763  train_acc=0.9875  Gmean=0.4922
    step 1000/2000  loss=0.020898  train_acc=0.9953  Gmean=0.4968
    step 1500/2000  loss=0.014264  train_acc=0.9953  Gmean=0.4977
    step 2000/2000  loss=0.014435  train_acc=0.9953  Gmean=0.4979
    DONE acc=0.9281 bacc=0.9174 Gpos=0.9075 Gneg=0.0734 S=[0.3617, 0.8120, 0.7997] Sw=[0.0000, 0.2709, 0.3081] erank=['1.771', '2.259', '2.461', '2.658'] probe=0.3742 class_only=0.3364 leak=0.0378 time=7.50s

[world data_seed=1 h=0.5] n_walks=12000 n_train_walks=8400 n_test_walks=3600 realized_h=0.6810 n_same_edges=2043 in_deg min=0 max=8 mean=2.000 n_in0=217
  class-only baseline acc=0.678889
  rule R1: frac_pos=0.475667 train_pos=4000 train_neg_avail=4400 train_used_each=4000 train_used=8000 test_n=3600 test_pos=1708 test_neg=1892

=== [73/108] h=0.5 enc=E0 rule=R1 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.706811  train_acc=0.5000  Gmean=0.0436
    step  500/2000  loss=0.219420  train_acc=0.9768  Gmean=0.4185
    step 1000/2000  loss=0.144071  train_acc=0.9966  Gmean=0.4147
    step 1500/2000  loss=0.144025  train_acc=0.9966  Gmean=0.4146
    step 2000/2000  loss=0.144008  train_acc=0.9966  Gmean=0.4146
    DONE acc=0.9967 bacc=0.9965 Gpos=0.7853 Gneg=0.0409 S=[1.3731, 0.3875, 1.3179] Sw=[1.0963, 0.0008, 1.0899] erank=['2.999', '2.998', '2.995', '2.997'] probe=0.6789 class_only=0.6789 leak=0.0000 time=19.86s

=== [74/108] h=0.5 enc=E1 rule=R1 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.379426  train_acc=0.5000  Gmean=0.0723
    step  500/2000  loss=0.095669  train_acc=0.9999  Gmean=0.4490
    step 1000/2000  loss=0.095337  train_acc=0.9999  Gmean=0.4488
    step 1500/2000  loss=0.095061  train_acc=0.9999  Gmean=0.4486
    step 2000/2000  loss=0.095085  train_acc=0.9999  Gmean=0.4488
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8588 Gneg=0.0367 S=[1.4949, 0.7091, 1.0512] Sw=[1.0984, 0.0041, 1.0906] erank=['2.990', '2.996', '2.994', '2.996'] probe=0.6792 class_only=0.6789 leak=0.0003 time=20.11s

=== [75/108] h=0.5 enc=E2 rule=R1 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.489839  train_acc=0.5000  Gmean=0.0707
    step  500/2000  loss=0.003843  train_acc=1.0000  Gmean=0.4987
    step 1000/2000  loss=0.000724  train_acc=1.0000  Gmean=0.4997
    step 1500/2000  loss=0.000280  train_acc=1.0000  Gmean=0.4999
    step 2000/2000  loss=0.000321  train_acc=1.0000  Gmean=0.4998
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9996 Gneg=0.0001 S=[1.6650, 0.4373, 1.0666] Sw=[1.0970, 0.0000, 1.0913] erank=['3.000', '2.998', '2.995', '2.998'] probe=0.6789 class_only=0.6789 leak=0.0000 time=21.74s

=== [76/108] h=0.5 enc=E0 rule=R1 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.506024  train_acc=0.5000  Gmean=0.0563
    step  500/2000  loss=0.144215  train_acc=0.9970  Gmean=0.4155
    step 1000/2000  loss=0.144022  train_acc=0.9968  Gmean=0.4147
    step 1500/2000  loss=0.144011  train_acc=0.9968  Gmean=0.4146
    step 2000/2000  loss=0.144000  train_acc=0.9969  Gmean=0.4146
    DONE acc=0.9969 bacc=0.9968 Gpos=0.7853 Gneg=0.0409 S=[1.3405, 0.4827, 1.0645] Sw=[1.0963, 0.0011, 1.0898] erank=['2.999', '2.998', '2.995', '2.997'] probe=0.6789 class_only=0.6789 leak=0.0000 time=19.78s

=== [77/108] h=0.5 enc=E1 rule=R1 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.539977  train_acc=0.5000  Gmean=0.0545
    step  500/2000  loss=0.095623  train_acc=0.9999  Gmean=0.4490
    step 1000/2000  loss=0.095280  train_acc=0.9999  Gmean=0.4490
    step 1500/2000  loss=0.095334  train_acc=0.9999  Gmean=0.4490
    step 2000/2000  loss=0.095199  train_acc=0.9999  Gmean=0.4490
    DONE acc=1.0000 bacc=1.0000 Gpos=0.8590 Gneg=0.0370 S=[1.2995, 0.4766, 1.2894] Sw=[1.0986, 0.0050, 1.0905] erank=['2.991', '2.996', '2.994', '2.997'] probe=0.6792 class_only=0.6789 leak=0.0003 time=20.10s

=== [78/108] h=0.5 enc=E2 rule=R1 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.468593  train_acc=0.5000  Gmean=0.0628
    step  500/2000  loss=0.006601  train_acc=1.0000  Gmean=0.4982
    step 1000/2000  loss=0.001414  train_acc=1.0000  Gmean=0.4996
    step 1500/2000  loss=0.000695  train_acc=1.0000  Gmean=0.4998
    step 2000/2000  loss=0.000419  train_acc=1.0000  Gmean=0.4999
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9994 Gneg=0.0003 S=[1.1587, 0.2239, 1.0929] Sw=[1.0970, 0.0000, 1.0913] erank=['3.000', '2.998', '2.996', '2.998'] probe=0.6789 class_only=0.6789 leak=0.0000 time=21.72s
  rule R2: frac_pos=0.321083 train_pos=2708 train_neg_avail=5692 train_used_each=2708 train_used=5416 test_n=3600 test_pos=1145 test_neg=2455

=== [79/108] h=0.5 enc=E0 rule=R2 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.694607  train_acc=0.5000  Gmean=0.0436
    step  500/2000  loss=0.128752  train_acc=0.9961  Gmean=0.4167
    step 1000/2000  loss=0.128431  train_acc=0.9965  Gmean=0.4157
    step 1500/2000  loss=0.127570  train_acc=0.9969  Gmean=0.4166
    step 2000/2000  loss=0.127560  train_acc=0.9970  Gmean=0.4167
    DONE acc=0.9972 bacc=0.9975 Gpos=0.8025 Gneg=0.0286 S=[1.8595, 1.9195, 1.4065] Sw=[1.0375, 1.1069, 1.0210] erank=['2.995', '2.994', '2.994', '2.996'] probe=0.6789 class_only=0.6789 leak=0.0000 time=14.74s

=== [80/108] h=0.5 enc=E1 rule=R2 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.370711  train_acc=0.5000  Gmean=0.0734
    step  500/2000  loss=0.099164  train_acc=0.9993  Gmean=0.4348
    step 1000/2000  loss=0.079400  train_acc=0.9994  Gmean=0.4426
    step 1500/2000  loss=0.079271  train_acc=0.9994  Gmean=0.4426
    step 2000/2000  loss=0.079253  train_acc=0.9994  Gmean=0.4427
    DONE acc=0.9986 bacc=0.9990 Gpos=0.8671 Gneg=0.0164 S=[1.8469, 1.9354, 1.3675] Sw=[1.0556, 1.0560, 1.0558] erank=['2.978', '2.984', '2.985', '2.990'] probe=0.6792 class_only=0.6789 leak=0.0003 time=14.95s

=== [81/108] h=0.5 enc=E2 rule=R2 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.496331  train_acc=0.5000  Gmean=0.0706
    step  500/2000  loss=0.009366  train_acc=0.9996  Gmean=0.4965
    step 1000/2000  loss=0.001622  train_acc=1.0000  Gmean=0.4992
    step 1500/2000  loss=0.000785  train_acc=1.0000  Gmean=0.4996
    step 2000/2000  loss=0.000456  train_acc=1.0000  Gmean=0.4998
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9992 Gneg=0.0003 S=[1.5596, 1.5571, 1.1949] Sw=[1.0664, 1.0664, 1.0664] erank=['2.998', '2.997', '2.995', '2.997'] probe=0.6789 class_only=0.6789 leak=0.0000 time=16.59s

=== [82/108] h=0.5 enc=E0 rule=R2 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.502756  train_acc=0.5000  Gmean=0.0572
    step  500/2000  loss=0.129979  train_acc=0.9967  Gmean=0.4138
    step 1000/2000  loss=0.129004  train_acc=0.9974  Gmean=0.4141
    step 1500/2000  loss=0.128891  train_acc=0.9976  Gmean=0.4143
    step 2000/2000  loss=0.128397  train_acc=0.9982  Gmean=0.4161
    DONE acc=0.9978 bacc=0.9974 Gpos=0.8016 Gneg=0.0294 S=[1.9000, 2.0489, 1.2779] Sw=[1.0521, 1.0701, 1.0333] erank=['2.995', '2.994', '2.994', '2.996'] probe=0.6789 class_only=0.6789 leak=0.0000 time=14.70s

=== [83/108] h=0.5 enc=E1 rule=R2 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.546443  train_acc=0.5000  Gmean=0.0548
    step  500/2000  loss=0.094702  train_acc=0.9993  Gmean=0.4479
    step 1000/2000  loss=0.079452  train_acc=0.9994  Gmean=0.4427
    step 1500/2000  loss=0.079320  train_acc=0.9994  Gmean=0.4423
    step 2000/2000  loss=0.079289  train_acc=0.9994  Gmean=0.4422
    DONE acc=0.9986 bacc=0.9990 Gpos=0.8666 Gneg=0.0160 S=[1.6293, 1.6130, 1.2096] Sw=[1.0555, 1.0560, 1.0560] erank=['2.979', '2.984', '2.986', '2.990'] probe=0.6792 class_only=0.6789 leak=0.0003 time=14.96s

=== [84/108] h=0.5 enc=E2 rule=R2 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.476905  train_acc=0.5000  Gmean=0.0625
    step  500/2000  loss=0.005683  train_acc=1.0000  Gmean=0.4983
    step 1000/2000  loss=0.001685  train_acc=1.0000  Gmean=0.4993
    step 1500/2000  loss=0.000887  train_acc=1.0000  Gmean=0.4996
    step 2000/2000  loss=0.000529  train_acc=1.0000  Gmean=0.4998
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9992 Gneg=0.0004 S=[1.6535, 1.6859, 1.0316] Sw=[1.0667, 1.0667, 1.0667] erank=['2.998', '2.997', '2.995', '2.997'] probe=0.6789 class_only=0.6789 leak=0.0000 time=16.61s
  rule R3: frac_pos=0.155250 train_pos=1305 train_neg_avail=7095 train_used_each=1305 train_used=2610 test_n=3600 test_pos=558 test_neg=3042

=== [85/108] h=0.5 enc=E0 rule=R3 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.698495  train_acc=0.5000  Gmean=0.0430
    step  500/2000  loss=0.101141  train_acc=0.9958  Gmean=0.4520
    step 1000/2000  loss=0.098107  train_acc=0.9931  Gmean=0.4514
    step 1500/2000  loss=0.097480  train_acc=0.9946  Gmean=0.4522
    step 2000/2000  loss=0.097350  train_acc=0.9946  Gmean=0.4524
    DONE acc=0.9956 bacc=0.9944 Gpos=0.8672 Gneg=0.0375 S=[1.1479, 1.5448, 1.2157] Sw=[0.0008, 0.5118, 0.5032] erank=['2.184', '2.665', '2.656', '2.658'] probe=0.6789 class_only=0.6789 leak=0.0000 time=9.50s

=== [86/108] h=0.5 enc=E1 rule=R3 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.381928  train_acc=0.5000  Gmean=0.0714
    step  500/2000  loss=0.065784  train_acc=0.9989  Gmean=0.4682
    step 1000/2000  loss=0.070643  train_acc=0.9989  Gmean=0.4631
    step 1500/2000  loss=0.062704  train_acc=0.9981  Gmean=0.4701
    step 2000/2000  loss=0.062419  train_acc=0.9981  Gmean=0.4702
    DONE acc=0.9961 bacc=0.9977 Gpos=0.9131 Gneg=0.0290 S=[0.6800, 1.5343, 1.0761] Sw=[0.0020, 0.4898, 0.4834] erank=['2.189', '2.672', '2.665', '2.665'] probe=0.6789 class_only=0.6789 leak=0.0000 time=9.57s

=== [87/108] h=0.5 enc=E2 rule=R3 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.432609  train_acc=0.5000  Gmean=0.0715
    step  500/2000  loss=0.058879  train_acc=0.9812  Gmean=0.5033
    step 1000/2000  loss=0.042951  train_acc=0.9847  Gmean=0.5026
    step 1500/2000  loss=0.030017  train_acc=0.9881  Gmean=0.5013
    step 2000/2000  loss=0.024546  train_acc=0.9908  Gmean=0.5009
    DONE acc=0.9764 bacc=0.9838 Gpos=0.9774 Gneg=0.0295 S=[1.1929, 1.7546, 1.1477] Sw=[0.0001, 0.6886, 0.6884] erank=['1.942', '2.066', '2.068', '2.072'] probe=0.5364 class_only=0.6789 leak=-0.1425 time=11.19s

=== [88/108] h=0.5 enc=E0 rule=R3 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.456832  train_acc=0.5000  Gmean=0.0608
    step  500/2000  loss=0.130292  train_acc=0.9739  Gmean=0.4729
    step 1000/2000  loss=0.130038  train_acc=0.9739  Gmean=0.4726
    step 1500/2000  loss=0.130000  train_acc=0.9739  Gmean=0.4727
    step 2000/2000  loss=0.129789  train_acc=0.9747  Gmean=0.4732
    DONE acc=0.9708 bacc=0.9747 Gpos=0.8722 Gneg=0.0698 S=[1.2976, 1.4213, 0.5663] Sw=[0.0035, 0.7005, 0.6921] erank=['1.889', '2.004', '2.004', '2.004'] probe=0.6786 class_only=0.6789 leak=-0.0003 time=9.45s

=== [89/108] h=0.5 enc=E1 rule=R3 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.606688  train_acc=0.5000  Gmean=0.0511
    step  500/2000  loss=0.105726  train_acc=0.9816  Gmean=0.4829
    step 1000/2000  loss=0.101772  train_acc=0.9824  Gmean=0.4806
    step 1500/2000  loss=0.100213  train_acc=0.9828  Gmean=0.4797
    step 2000/2000  loss=0.099055  train_acc=0.9828  Gmean=0.4799
    DONE acc=0.9772 bacc=0.9865 Gpos=0.8944 Gneg=0.0612 S=[0.8479, 1.4535, 1.1388] Sw=[0.0008, 0.6940, 0.7322] erank=['1.915', '2.032', '2.030', '2.035'] probe=0.7111 class_only=0.6789 leak=0.0322 time=9.55s

=== [90/108] h=0.5 enc=E2 rule=R3 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.455236  train_acc=0.5000  Gmean=0.0629
    step  500/2000  loss=0.048331  train_acc=0.9816  Gmean=0.5000
    step 1000/2000  loss=0.002574  train_acc=1.0000  Gmean=0.4999
    step 1500/2000  loss=0.001273  train_acc=1.0000  Gmean=0.5002
    step 2000/2000  loss=0.000687  train_acc=1.0000  Gmean=0.5001
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9993 Gneg=0.0013 S=[0.0522, 1.4799, 1.1001] Sw=[0.0000, 0.3141, 0.2515] erank=['2.227', '2.745', '2.733', '2.733'] probe=0.6789 class_only=0.6789 leak=0.0000 time=11.22s

[world data_seed=1 h=0.9] n_walks=12000 n_train_walks=8400 n_test_walks=3600 realized_h=0.9310 n_same_edges=2793 in_deg min=0 max=8 mean=2.000 n_in0=201
  class-only baseline acc=0.928889
  rule R1: frac_pos=0.864333 train_pos=7268 train_neg_avail=1132 train_used_each=1132 train_used=2264 test_n=3600 test_pos=3104 test_neg=496

=== [91/108] h=0.9 enc=E0 rule=R1 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.670623  train_acc=0.5000  Gmean=0.0431
    step  500/2000  loss=0.146582  train_acc=0.9973  Gmean=0.4257
    step 1000/2000  loss=0.145408  train_acc=0.9973  Gmean=0.4267
    step 1500/2000  loss=0.145179  train_acc=0.9969  Gmean=0.4266
    step 2000/2000  loss=0.145134  train_acc=0.9969  Gmean=0.4266
    DONE acc=0.9961 bacc=0.9944 Gpos=0.7991 Gneg=0.0601 S=[1.2111, 0.5093, 1.0532] Sw=[1.0894, 0.4354, 1.1074] erank=['2.997', '2.998', '2.993', '2.990'] probe=0.9289 class_only=0.9289 leak=0.0000 time=8.67s

=== [92/108] h=0.9 enc=E1 rule=R1 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.445451  train_acc=0.5000  Gmean=0.0627
    step  500/2000  loss=0.072856  train_acc=1.0000  Gmean=0.4735
    step 1000/2000  loss=0.068366  train_acc=1.0000  Gmean=0.4738
    step 1500/2000  loss=0.067165  train_acc=1.0000  Gmean=0.4745
    step 2000/2000  loss=0.065285  train_acc=1.0000  Gmean=0.4747
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9141 Gneg=0.0357 S=[1.0917, 0.0947, 1.1076] Sw=[1.0984, 0.0635, 1.0852] erank=['2.926', '2.932', '2.936', '2.922'] probe=0.9289 class_only=0.9289 leak=0.0000 time=8.90s

=== [93/108] h=0.9 enc=E2 rule=R1 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.486977  train_acc=0.5000  Gmean=0.0645
    step  500/2000  loss=0.002383  train_acc=1.0000  Gmean=0.4994
    step 1000/2000  loss=0.000621  train_acc=1.0000  Gmean=0.4998
    step 1500/2000  loss=0.000300  train_acc=1.0000  Gmean=0.4999
    step 2000/2000  loss=0.000178  train_acc=1.0000  Gmean=0.5000
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9998 Gneg=0.0001 S=[1.4058, 0.5659, 1.0474] Sw=[1.0914, 0.0319, 1.0855] erank=['2.995', '2.999', '2.998', '2.992'] probe=0.9289 class_only=0.9289 leak=0.0000 time=10.54s

=== [94/108] h=0.9 enc=E0 rule=R1 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.599813  train_acc=0.5000  Gmean=0.0508
    step  500/2000  loss=0.146718  train_acc=0.9982  Gmean=0.4230
    step 1000/2000  loss=0.145766  train_acc=0.9969  Gmean=0.4260
    step 1500/2000  loss=0.145683  train_acc=0.9969  Gmean=0.4266
    step 2000/2000  loss=0.145234  train_acc=0.9969  Gmean=0.4265
    DONE acc=0.9958 bacc=0.9942 Gpos=0.7992 Gneg=0.0600 S=[1.1827, 0.3768, 1.0916] Sw=[1.0820, 0.4172, 1.1036] erank=['2.997', '2.998', '2.993', '2.990'] probe=0.9289 class_only=0.9289 leak=0.0000 time=8.61s

=== [95/108] h=0.9 enc=E1 rule=R1 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.474120  train_acc=0.5000  Gmean=0.0621
    step  500/2000  loss=0.169384  train_acc=0.9704  Gmean=0.4843
    step 1000/2000  loss=0.166312  train_acc=0.9717  Gmean=0.4815
    step 1500/2000  loss=0.166004  train_acc=0.9722  Gmean=0.4816
    step 2000/2000  loss=0.165845  train_acc=0.9726  Gmean=0.4827
    DONE acc=0.9586 bacc=0.9701 Gpos=0.8410 Gneg=0.1278 S=[0.9409, 0.7629, 1.1301] Sw=[0.3112, 0.0812, 0.3538] erank=['2.310', '2.116', '2.350', '2.145'] probe=0.9328 class_only=0.9289 leak=0.0039 time=8.91s

=== [96/108] h=0.9 enc=E2 rule=R1 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.522742  train_acc=0.5000  Gmean=0.0593
    step  500/2000  loss=0.074856  train_acc=0.9757  Gmean=0.4978
    step 1000/2000  loss=0.077372  train_acc=0.9766  Gmean=0.4975
    step 1500/2000  loss=0.073119  train_acc=0.9761  Gmean=0.4962
    step 2000/2000  loss=0.058297  train_acc=0.9770  Gmean=0.4951
    DONE acc=0.9561 bacc=0.9745 Gpos=0.9402 Gneg=0.0434 S=[0.5495, 0.2178, 1.0388] Sw=[0.3240, 0.0051, 0.3654] erank=['2.361', '2.148', '2.405', '2.203'] probe=0.9194 class_only=0.9289 leak=-0.0094 time=10.55s
  rule R2: frac_pos=0.805917 train_pos=6768 train_neg_avail=1632 train_used_each=1632 train_used=3264 test_n=3600 test_pos=2903 test_neg=697

=== [97/108] h=0.9 enc=E0 rule=R2 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.673456  train_acc=0.5000  Gmean=0.0430
    step  500/2000  loss=0.118295  train_acc=0.9982  Gmean=0.4276
    step 1000/2000  loss=0.115385  train_acc=0.9966  Gmean=0.4312
    step 1500/2000  loss=0.113727  train_acc=0.9966  Gmean=0.4330
    step 2000/2000  loss=0.113469  train_acc=0.9969  Gmean=0.4331
    DONE acc=0.9961 bacc=0.9921 Gpos=0.8292 Gneg=0.0439 S=[1.3128, 1.6994, 1.3349] Sw=[1.0563, 1.1012, 1.0402] erank=['2.995', '2.998', '2.997', '2.995'] probe=0.9289 class_only=0.9289 leak=0.0000 time=10.54s

=== [98/108] h=0.9 enc=E1 rule=R2 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.442076  train_acc=0.5000  Gmean=0.0639
    step  500/2000  loss=0.091411  train_acc=1.0000  Gmean=0.4676
    step 1000/2000  loss=0.049192  train_acc=1.0000  Gmean=0.4721
    step 1500/2000  loss=0.048235  train_acc=0.9997  Gmean=0.4735
    step 2000/2000  loss=0.048003  train_acc=0.9994  Gmean=0.4758
    DONE acc=0.9989 bacc=0.9971 Gpos=0.9300 Gneg=0.0237 S=[1.0648, 1.0183, 0.8764] Sw=[1.1581, 1.2176, 1.0789] erank=['2.933', '2.959', '2.952', '2.934'] probe=0.9289 class_only=0.9289 leak=0.0000 time=10.78s

=== [99/108] h=0.9 enc=E2 rule=R2 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.474934  train_acc=0.5000  Gmean=0.0641
    step  500/2000  loss=0.005152  train_acc=1.0000  Gmean=0.4991
    step 1000/2000  loss=0.001085  train_acc=1.0000  Gmean=0.4998
    step 1500/2000  loss=0.000471  train_acc=1.0000  Gmean=0.4999
    step 2000/2000  loss=0.000255  train_acc=1.0000  Gmean=0.4999
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9997 Gneg=0.0002 S=[1.5317, 1.8251, 1.3457] Sw=[1.0891, 1.0927, 1.0887] erank=['2.995', '3.000', '2.998', '2.993'] probe=0.9289 class_only=0.9289 leak=0.0000 time=12.39s

=== [100/108] h=0.9 enc=E0 rule=R2 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.597990  train_acc=0.5000  Gmean=0.0509
    step  500/2000  loss=0.115554  train_acc=0.9972  Gmean=0.4303
    step 1000/2000  loss=0.106111  train_acc=0.9960  Gmean=0.4411
    step 1500/2000  loss=0.105830  train_acc=0.9963  Gmean=0.4409
    step 2000/2000  loss=0.105353  train_acc=0.9960  Gmean=0.4423
    DONE acc=0.9958 bacc=0.9920 Gpos=0.8470 Gneg=0.0447 S=[1.1026, 1.3486, 0.9854] Sw=[1.0380, 1.2390, 1.0369] erank=['2.992', '2.998', '2.998', '2.997'] probe=0.9289 class_only=0.9289 leak=0.0000 time=10.56s

=== [101/108] h=0.9 enc=E1 rule=R2 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.472735  train_acc=0.5000  Gmean=0.0630
    step  500/2000  loss=0.154217  train_acc=0.9638  Gmean=0.4861
    step 1000/2000  loss=0.142703  train_acc=0.9666  Gmean=0.4805
    step 1500/2000  loss=0.142450  train_acc=0.9688  Gmean=0.4806
    step 2000/2000  loss=0.141666  train_acc=0.9718  Gmean=0.4819
    DONE acc=0.9578 bacc=0.9656 Gpos=0.8567 Gneg=0.1127 S=[1.1170, 1.2640, 1.0889] Sw=[0.1413, 0.1559, 0.1563] erank=['2.260', '2.286', '2.308', '2.167'] probe=0.9344 class_only=0.9289 leak=0.0056 time=10.84s

=== [102/108] h=0.9 enc=E2 rule=R2 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.554807  train_acc=0.5000  Gmean=0.0582
    step  500/2000  loss=0.003205  train_acc=1.0000  Gmean=0.4991
    step 1000/2000  loss=0.000832  train_acc=1.0000  Gmean=0.4998
    step 1500/2000  loss=0.000416  train_acc=1.0000  Gmean=0.4999
    step 2000/2000  loss=0.000238  train_acc=1.0000  Gmean=0.4999
    DONE acc=1.0000 bacc=1.0000 Gpos=0.9997 Gneg=0.0002 S=[1.7112, 1.8467, 1.3009] Sw=[1.1020, 1.1135, 1.0894] erank=['2.995', '3.000', '2.998', '2.993'] probe=0.9289 class_only=0.9289 leak=0.0000 time=12.42s
  rule R3: frac_pos=0.282250 train_pos=2366 train_neg_avail=6034 train_used_each=2366 train_used=4732 test_n=3600 test_pos=1021 test_neg=2579

=== [103/108] h=0.9 enc=E0 rule=R3 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.855181  train_acc=0.5000  Gmean=0.0385
    step  500/2000  loss=0.072224  train_acc=0.9924  Gmean=0.4998
    step 1000/2000  loss=0.070419  train_acc=0.9932  Gmean=0.4975
    step 1500/2000  loss=0.070556  train_acc=0.9930  Gmean=0.4973
    step 2000/2000  loss=0.070043  train_acc=0.9922  Gmean=0.4967
    DONE acc=0.9864 bacc=0.9896 Gpos=0.9362 Gneg=0.0606 S=[0.9390, 1.1525, 0.6141] Sw=[0.2012, 0.5209, 0.4077] erank=['2.097', '2.120', '2.123', '2.127'] probe=0.9289 class_only=0.9289 leak=0.0000 time=13.41s

=== [104/108] h=0.9 enc=E1 rule=R3 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.404559  train_acc=0.5000  Gmean=0.0642
    step  500/2000  loss=0.038555  train_acc=0.9960  Gmean=0.4973
    step 1000/2000  loss=0.038342  train_acc=0.9962  Gmean=0.4971
    step 1500/2000  loss=0.041404  train_acc=0.9960  Gmean=0.4958
    step 2000/2000  loss=0.038362  train_acc=0.9962  Gmean=0.4969
    DONE acc=0.9944 bacc=0.9961 Gpos=0.9639 Gneg=0.0335 S=[0.9011, 1.5865, 0.5948] Sw=[0.0007, 0.8651, 0.5798] erank=['1.997', '2.004', '2.005', '2.006'] probe=0.9336 class_only=0.9289 leak=0.0047 time=13.64s

=== [105/108] h=0.9 enc=E2 rule=R3 beta=0 data_seed=1 model_seed=0 ===
    step    1/2000  loss=1.255491  train_acc=0.5000  Gmean=0.0759
    step  500/2000  loss=0.007586  train_acc=0.9985  Gmean=0.5004
    step 1000/2000  loss=0.004779  train_acc=0.9985  Gmean=0.5006
    step 1500/2000  loss=0.003571  train_acc=0.9989  Gmean=0.5007
    step 2000/2000  loss=0.002308  train_acc=0.9994  Gmean=0.5003
    DONE acc=0.9958 bacc=0.9953 Gpos=0.9940 Gneg=0.0048 S=[0.8382, 1.5480, 0.8839] Sw=[0.0006, 0.6834, 0.6834] erank=['2.018', '2.022', '2.023', '2.023'] probe=0.9328 class_only=0.9289 leak=0.0039 time=15.33s

=== [106/108] h=0.9 enc=E0 rule=R3 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.505002  train_acc=0.5000  Gmean=0.0524
    step  500/2000  loss=0.074330  train_acc=0.9934  Gmean=0.4938
    step 1000/2000  loss=0.071277  train_acc=0.9958  Gmean=0.4929
    step 1500/2000  loss=0.070079  train_acc=0.9956  Gmean=0.4925
    step 2000/2000  loss=0.069451  train_acc=0.9943  Gmean=0.4934
    DONE acc=0.9908 bacc=0.9927 Gpos=0.9339 Gneg=0.0574 S=[0.6796, 1.2782, 0.9604] Sw=[0.0666, 0.4271, 0.1257] erank=['2.454', '2.546', '2.551', '2.559'] probe=0.9289 class_only=0.9289 leak=0.0000 time=13.43s

=== [107/108] h=0.9 enc=E1 rule=R3 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.475026  train_acc=0.5000  Gmean=0.0622
    step  500/2000  loss=0.036416  train_acc=0.9964  Gmean=0.4957
    step 1000/2000  loss=0.034929  train_acc=0.9958  Gmean=0.4966
    step 1500/2000  loss=0.034382  train_acc=0.9958  Gmean=0.4970
    step 2000/2000  loss=0.034406  train_acc=0.9958  Gmean=0.4970
    DONE acc=0.9939 bacc=0.9957 Gpos=0.9704 Gneg=0.0286 S=[1.0660, 1.3576, 0.6495] Sw=[0.0876, 0.4834, 0.5591] erank=['1.938', '1.949', '1.947', '1.946'] probe=0.8283 class_only=0.9289 leak=-0.1006 time=13.63s

=== [108/108] h=0.9 enc=E2 rule=R3 beta=0 data_seed=1 model_seed=1 ===
    step    1/2000  loss=1.450956  train_acc=0.5000  Gmean=0.0591
    step  500/2000  loss=0.014184  train_acc=0.9985  Gmean=0.5003
    step 1000/2000  loss=0.006804  train_acc=0.9985  Gmean=0.5005
    step 1500/2000  loss=0.005830  train_acc=0.9985  Gmean=0.5004
    step 2000/2000  loss=0.003960  train_acc=0.9989  Gmean=0.5005
    DONE acc=0.9972 bacc=0.9981 Gpos=0.9979 Gneg=0.0046 S=[1.4440, 1.3831, 0.8161] Sw=[0.0012, 0.6875, 0.6865] erank=['2.013', '2.019', '2.018', '2.018'] probe=0.6617 class_only=0.9289 leak=-0.2672 time=15.30s

all runs finished in 1235.9s

========== TABLE 1: mean over seeds ==========
h    enc  rule  frac   acc    bacc   Gpos   Gneg   S1     S2     S3     Sw1    Sw2    Sw3
0    E0   R1   0.1043 0.9992 0.9961 0.7884 0.0291 1.4237 0.5154 1.1457 1.0957 0.0059 1.0913
0    E0   R2   0.0360 0.9635 0.9751 0.8175 0.0563 1.2740 1.5507 1.1039 0.9086 1.0903 0.9851
0    E0   R3   0.0358 0.9919 0.9931 0.8277 0.0371 0.9503 1.7090 1.2542 0.0023 1.3021 1.1666
0    E1   R1   0.1043 1.0000 1.0000 0.8361 0.0256 1.2724 0.4433 1.1750 1.0958 0.0023 1.0907
0    E1   R2   0.0360 0.9899 0.9936 0.8514 0.0345 1.4430 1.5819 1.1245 1.0218 1.0717 1.0370
0    E1   R3   0.0358 0.9958 0.9978 0.8625 0.0262 0.5194 1.6555 1.1969 0.0016 1.1443 1.0792
0    E2   R1   0.1043 1.0000 1.0000 0.9997 0.0001 1.3211 0.4737 1.1217 1.0947 0.0000 1.0903
0    E2   R2   0.0360 0.9419 0.9580 0.9541 0.0589 1.1936 1.4009 0.9382 0.5078 0.5667 0.5660
0    E2   R3   0.0358 0.9192 0.9289 0.9338 0.0825 1.0277 1.3880 0.8955 0.0000 0.1875 0.1968
0.5  E0   R1   0.4502 0.9958 0.9953 0.7813 0.0425 1.3701 0.4950 1.1914 1.0975 0.0094 1.0906
0.5  E0   R2   0.2989 0.9965 0.9957 0.7973 0.0340 1.8496 1.9633 1.3382 1.0769 1.0983 1.0498
0.5  E0   R3   0.1503 0.9885 0.9888 0.8659 0.0515 1.1176 1.6278 1.0293 0.0012 0.5933 0.5314
0.5  E1   R1   0.4502 0.9999 0.9998 0.8561 0.0362 1.3228 0.5052 1.2009 1.0991 0.0070 1.0904
0.5  E1   R2   0.2989 0.9779 0.9823 0.8482 0.0471 1.7997 1.5803 1.1385 0.8191 0.8142 0.8141
0.5  E1   R3   0.1503 0.9919 0.9948 0.9038 0.0364 0.9578 1.6529 1.2144 0.0013 0.4863 0.4920
0.5  E2   R1   0.4502 0.9663 0.9679 0.9581 0.0416 0.9616 0.1716 0.9646 0.7398 0.0001 0.7301
0.5  E2   R2   0.2989 0.9700 0.9728 0.9613 0.0347 1.3216 1.3744 0.9968 0.5619 0.5618 0.5625
0.5  E2   R3   0.1503 0.9819 0.9857 0.9814 0.0215 0.8918 1.6374 1.0680 0.0000 0.5934 0.5777
0.9  E0   R1   0.8685 0.9941 0.9929 0.8036 0.0574 1.2534 0.6046 1.1132 1.1176 0.5465 1.1211
0.9  E0   R2   0.8102 0.9958 0.9913 0.8418 0.0428 1.2819 1.4189 1.1245 1.0680 1.2208 1.0557
0.9  E0   R3   0.2802 0.9916 0.9926 0.9309 0.0565 0.8028 1.3164 0.8708 0.0738 0.4219 0.2225
0.9  E1   R1   0.8685 0.9895 0.9920 0.8984 0.0587 1.1807 0.5159 1.0858 0.8751 0.1919 0.8902
0.9  E1   R2   0.8102 0.9889 0.9902 0.9108 0.0429 1.4576 1.3828 1.1056 0.8035 0.8158 0.7719
0.9  E1   R3   0.2802 0.9956 0.9969 0.9670 0.0279 1.1754 1.5400 0.7380 0.0615 0.6017 0.5168
0.9  E2   R1   0.8685 0.9815 0.9886 0.9764 0.0205 1.1218 0.3694 0.9628 0.7041 0.0093 0.7185
0.9  E2   R2   0.8102 0.9972 0.9982 0.9888 0.0039 1.4088 1.5686 1.1533 0.8387 0.8850 0.8344
0.9  E2   R3   0.2802 0.9977 0.9980 0.9968 0.0034 1.1125 1.3956 0.7646 0.0007 0.6873 0.6863

========== TABLE 2: detector AUC (-S_k vs separable) ==========
h    enc  spectrum    n  auc     meanS_sep  meanS_non  maxS_sep  minS_non  n_non_below
0    E0   unweighted  36  0.9286  0.7329     1.3516     1.3271    0.9447    14
0    E0   weighted    36  1.0000  0.0041     1.0914     0.0101    0.7595    0
0    E1   unweighted  36  0.9732  0.4814     1.3499     1.1629    0.9101    6
0    E1   weighted    36  1.0000  0.0020     1.0772     0.0037    0.7814    0
0    E2   unweighted  36  0.7857  0.7507     1.1799     1.5652    0.7505    25
0    E2   weighted    36  1.0000  0.0000     0.6014     0.0000    0.0673    0
0.5  E0   unweighted  36  0.9241  0.8063     1.4814     1.2976    0.5663    9
0.5  E0   weighted    36  1.0000  0.0053     0.9340     0.0291    0.3980    0
0.5  E1   unweighted  36  0.9330  0.7315     1.4156     1.1633    0.6350    6
0.5  E1   weighted    36  1.0000  0.0042     0.8022     0.0117    0.0787    0
0.5  E2   unweighted  36  0.7812  0.5317     1.1892     1.1959    0.5058    18
0.5  E2   weighted    36  1.0000  0.0001     0.6182     0.0004    0.0531    0
0.9  E0   unweighted  36  0.9643  0.7037     1.1970     0.9390    0.6141    2
0.9  E0   weighted    36  0.8839  0.3101     0.8897     0.9662    0.1257    8
0.9  E1   unweighted  36  0.7768  0.8456     1.2129     1.6654    0.5948    24
0.9  E1   weighted    36  0.9688  0.1267     0.7536     0.3183    0.1413    4
0.9  E2   unweighted  36  0.7500  0.7410     1.1965     1.5467    0.5467    23
0.9  E2   weighted    36  1.0000  0.0050     0.7649     0.0319    0.0884    0

========== TABLE 3: leakage (probe - class-only baseline) ==========
h    enc  probe   class   leak    n
0    E0   0.3524 0.3433 0.0090 12
0    E1   0.3802 0.3433 0.0368 12
0    E2   0.3714 0.3433 0.0281 12
0.5  E0   0.6682 0.6683 -0.0001 12
0.5  E1   0.6755 0.6683 0.0071 12
0.5  E2   0.6478 0.6683 -0.0206 12
0.9  E0   0.9318 0.9319 -0.0001 12
0.9  E1   0.9039 0.9319 -0.0280 12
0.9  E2   0.8589 0.9319 -0.0730 12

========== TABLE 4: mean data-weighted S_2 of R2 ==========
h    enc  Sw2_R2  n
0    E0   1.0903 4
0    E1   1.0717 4
0    E2   0.5667 4
0.5  E0   1.0983 4
0.5  E1   0.8142 4
0.5  E2   0.5618 4
0.9  E0   1.2208 4
0.9  E1   0.8158 4
0.9  E2   0.8850 4

========== CHECKS ==========
h=0 weighted AUC E0,E1,E2=[1.0, 1.0, 1.0]  met=True
h=0.5 weighted AUC E0,E1,E2=[1.0, 1.0, 1.0]  met=True
h=0.9 weighted AUC E0,E1,E2=[0.8839285714285714, 0.96875, 1.0]  met=False
leakage > 0.05 for E1 or E2 at some h: met=False max=0.0368 where={'h': 0.0, 'encoder': 'E1'}
R2 Sw2 h=0.9 >= half of h=0 for each encoder: met=True
  E0: h0=1.0903 h09=1.2208 ratio=1.1196 met=True
  E1: h0=1.0717 h09=0.8158 ratio=0.7613 met=True
  E2: h0=0.5667 h09=0.8850 ratio=1.5617 met=True
bacc all (h,encoder,rule) mean>=0.9: True
bacc all (h,encoder,rule) min>=0.9: True
  h=0 E0 R1: mean_bacc=0.9961 min_bacc=0.9922 n=4
  h=0 E0 R2: mean_bacc=0.9751 min_bacc=0.9668 n=4
  h=0 E0 R3: mean_bacc=0.9931 min_bacc=0.9915 n=4
  h=0 E1 R1: mean_bacc=1.0000 min_bacc=1.0000 n=4
  h=0 E1 R2: mean_bacc=0.9936 min_bacc=0.9824 n=4
  h=0 E1 R3: mean_bacc=0.9978 min_bacc=0.9964 n=4
  h=0 E2 R1: mean_bacc=1.0000 min_bacc=1.0000 n=4
  h=0 E2 R2: mean_bacc=0.9580 min_bacc=0.9121 n=4
  h=0 E2 R3: mean_bacc=0.9289 min_bacc=0.9168 n=4
  h=0.5 E0 R1: mean_bacc=0.9953 min_bacc=0.9935 n=4
  h=0.5 E0 R2: mean_bacc=0.9957 min_bacc=0.9937 n=4
  h=0.5 E0 R3: mean_bacc=0.9888 min_bacc=0.9747 n=4
  h=0.5 E1 R1: mean_bacc=0.9998 min_bacc=0.9997 n=4
  h=0.5 E1 R2: mean_bacc=0.9823 min_bacc=0.9313 n=4
  h=0.5 E1 R3: mean_bacc=0.9948 min_bacc=0.9865 n=4
  h=0.5 E2 R1: mean_bacc=0.9679 min_bacc=0.9310 n=4
  h=0.5 E2 R2: mean_bacc=0.9728 min_bacc=0.9440 n=4
  h=0.5 E2 R3: mean_bacc=0.9857 min_bacc=0.9769 n=4
  h=0.9 E0 R1: mean_bacc=0.9929 min_bacc=0.9879 n=4
  h=0.9 E0 R2: mean_bacc=0.9913 min_bacc=0.9888 n=4
  h=0.9 E0 R3: mean_bacc=0.9926 min_bacc=0.9896 n=4
  h=0.9 E1 R1: mean_bacc=0.9920 min_bacc=0.9701 n=4
  h=0.9 E1 R2: mean_bacc=0.9902 min_bacc=0.9656 n=4
  h=0.9 E1 R3: mean_bacc=0.9969 min_bacc=0.9957 n=4
  h=0.9 E2 R1: mean_bacc=0.9886 min_bacc=0.9745 n=4
  h=0.9 E2 R2: mean_bacc=0.9982 min_bacc=0.9930 n=4
  h=0.9 E2 R3: mean_bacc=0.9980 min_bacc=0.9953 n=4
wrote results.json
wall_seconds=1235.917
```
