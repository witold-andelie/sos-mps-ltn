# G6 summary: exact vs count-weighted sampled walk marginals

Primary sampled test metrics are **exact** test-time marginals (`exact_eval`).
Native sampled test-time metrics are listed separately when present.

## Per mode

### exact

- n seeds: 5 [0, 1, 2, 3, 4]
- test F1: 0.077420 ± 0.009698 (n=5)
- test PR-AUC: 0.045932 ± 0.004919 (n=5)
- test ROC-AUC: 0.946211 ± 0.004001 (n=5)
- best step: 294.00 ± 146.56 (n=5)
- stop reasons: {'patience': 4, 'max_steps': 1}
- mean step time (s): 37.8908 ± 10.9614 (n=5)
- total train time (s): 14822.5313 ± 3845.4630 (n=5)

| seed | F1 | precision | recall | PR-AUC | ROC-AUC | best step | stop |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0.062069 | 0.081596 | 0.050083 | 0.045085 | 0.946835 | 220 | patience |
| 1 | 0.085567 | 0.083333 | 0.087924 | 0.045714 | 0.949584 | 160 | patience |
| 2 | 0.073770 | 0.072464 | 0.075125 | 0.038732 | 0.939308 | 540 | max_steps |
| 3 | 0.081860 | 0.099443 | 0.069560 | 0.052301 | 0.947223 | 300 | patience |
| 4 | 0.083835 | 0.079208 | 0.089037 | 0.047830 | 0.948104 | 250 | patience |

### norule

- n seeds: 5 [0, 1, 2, 3, 4]
- test F1: 0.065749 ± 0.000794 (n=5)
- test PR-AUC: 0.027429 ± 0.000289 (n=5)
- test ROC-AUC: 0.935286 ± 0.000188 (n=5)
- best step: 122.00 ± 8.37 (n=5)
- stop reasons: {'patience': 5}
- mean step time (s): 0.0286 ± 0.0005 (n=5)
- total train time (s): 15.3313 ± 0.5891 (n=5)

| seed | F1 | precision | recall | PR-AUC | ROC-AUC | best step | stop |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0.066298 | 0.038142 | 0.253200 | 0.027557 | 0.935189 | 130 | patience |
| 1 | 0.066032 | 0.037083 | 0.301057 | 0.026955 | 0.935617 | 110 | patience |
| 2 | 0.064428 | 0.037618 | 0.224263 | 0.027470 | 0.935250 | 120 | patience |
| 3 | 0.066364 | 0.038411 | 0.243740 | 0.027731 | 0.935212 | 120 | patience |
| 4 | 0.065621 | 0.037733 | 0.251530 | 0.027431 | 0.935161 | 130 | patience |

### sampled_S8

- n seeds: 5 [0, 1, 2, 3, 4]
- test F1: 0.082490 ± 0.010198 (n=5)
- test PR-AUC: 0.050996 ± 0.006285 (n=5)
- test ROC-AUC: 0.945853 ± 0.003651 (n=5)
- best step: 364.00 ± 187.83 (n=5)
- stop reasons: {'patience': 4, 'max_steps': 1}
- mean step time (s): 0.4571 ± 0.0002 (n=5)
- total train time (s): 258.5721 ± 92.9707 (n=5)
- sampled-eval test F1: 0.087207 ± 0.010075 (n=5)
- sampled-eval test PR-AUC: 0.050353 ± 0.005865 (n=5)
- sampled-eval test ROC-AUC: 0.945664 ± 0.003643 (n=5)

| seed | F1 | precision | recall | PR-AUC | ROC-AUC | best step | stop |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0.066733 | 0.082114 | 0.056205 | 0.045538 | 0.948268 | 210 | patience |
| 1 | 0.083584 | 0.090909 | 0.077351 | 0.048727 | 0.948448 | 150 | patience |
| 2 | 0.080229 | 0.082693 | 0.077908 | 0.045282 | 0.939919 | 600 | max_steps |
| 3 | 0.087934 | 0.108306 | 0.074012 | 0.057499 | 0.944714 | 490 | patience |
| 4 | 0.093968 | 0.103196 | 0.086255 | 0.057933 | 0.947915 | 370 | patience |

## Paired exact minus sampled

- seeds present in both: [0, 1, 2, 3, 4]
- F1 difference mean ± sd: -0.005069 ± 0.004429 (n=5)
- F1 difference 95% t CI: [-0.010569, 0.000431]
- PR-AUC difference mean ± sd: -0.005063 ± 0.003643 (n=5)
- PR-AUC difference 95% t CI: [-0.009587, -0.000540]
- F1 difference vs sampled-eval: -0.009786 ± 0.002980 (n=5), CI [-0.013486, -0.006086]
- PR-AUC difference vs sampled-eval: -0.004420 ± 0.002811 (n=5), CI [-0.007911, -0.000930]

| seed | F1 exact | F1 sampled | F1 diff | PR-AUC exact | PR-AUC sampled | PR-AUC diff |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.062069 | 0.066733 | -0.004664 | 0.045085 | 0.045538 | -0.000453 |
| 1 | 0.085567 | 0.083584 | 0.001983 | 0.045714 | 0.048727 | -0.003013 |
| 2 | 0.073770 | 0.080229 | -0.006459 | 0.038732 | 0.045282 | -0.006550 |
| 3 | 0.081860 | 0.087934 | -0.006074 | 0.052301 | 0.057499 | -0.005198 |
| 4 | 0.083835 | 0.093968 | -0.010132 | 0.047830 | 0.057933 | -0.010103 |

