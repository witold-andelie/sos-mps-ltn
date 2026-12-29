# G6 summary: exact vs count-weighted sampled walk marginals

Primary sampled test metrics are **exact** test-time marginals (`exact_eval`).
Native sampled test-time metrics are listed separately when present.

## Per mode

### exact

- n seeds: 2 [0, 1]
- test F1: 0.009405 ± 0.001057 (n=2)
- test PR-AUC: 0.022912 ± 0.000100 (n=2)
- test ROC-AUC: 0.693871 ± 0.012507 (n=2)
- best step: 60.00 ± 0.00 (n=2)
- stop reasons: {'max_steps': 2}
- mean step time (s): 1.8623 ± 0.0018 (n=2)
- total train time (s): 126.7187 ± 0.4160 (n=2)

| seed | F1 | precision | recall | PR-AUC | ROC-AUC | best step | stop |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0.008658 | 0.005376 | 0.022222 | 0.022841 | 0.685027 | 60 | max_steps |
| 1 | 0.010152 | 0.006579 | 0.022222 | 0.022982 | 0.702715 | 60 | max_steps |

### norule

- n seeds: 1 [0]
- test F1: 0.002364 (n=1, sd undefined)
- test PR-AUC: 0.001709 (n=1, sd undefined)
- test ROC-AUC: 0.776116 (n=1, sd undefined)
- best step: 60.00 (n=1, sd undefined)
- stop reasons: {'max_steps': 1}
- mean step time (s): 0.0033 (n=1, sd undefined)
- total train time (s): 0.6193 (n=1, sd undefined)

| seed | F1 | precision | recall | PR-AUC | ROC-AUC | best step | stop |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0.002364 | 0.001185 | 0.511111 | 0.001709 | 0.776116 | 60 | max_steps |

### sampled_S8

- n seeds: 2 [0, 1]
- test F1: 0.009327 ± 0.000675 (n=2)
- test PR-AUC: 0.017348 ± 0.007763 (n=2)
- test ROC-AUC: 0.692892 ± 0.011322 (n=2)
- best step: 60.00 ± 0.00 (n=2)
- stop reasons: {'max_steps': 2}
- mean step time (s): 0.0736 ± 0.0001 (n=2)
- total train time (s): 5.4835 ± 0.0307 (n=2)
- sampled-eval test F1: 0.009351 ± 0.000709 (n=2)
- sampled-eval test PR-AUC: 0.017348 ± 0.007763 (n=2)
- sampled-eval test ROC-AUC: 0.692859 ± 0.011210 (n=2)

| seed | F1 | precision | recall | PR-AUC | ROC-AUC | best step | stop |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0.008850 | 0.005525 | 0.022222 | 0.022837 | 0.684886 | 60 | max_steps |
| 1 | 0.009804 | 0.006289 | 0.022222 | 0.011859 | 0.700898 | 60 | max_steps |

## Paired exact minus sampled

- seeds present in both: [0, 1]
- F1 difference mean ± sd: 0.000078 ± 0.000382 (n=2)
- F1 difference 95% t CI: [-0.003352, 0.003509]
- PR-AUC difference mean ± sd: 0.005564 ± 0.007863 (n=2)
- PR-AUC difference 95% t CI: [-0.065080, 0.076207]
- F1 difference vs sampled-eval: 0.000054 ± 0.000348 (n=2), CI [-0.003069, 0.003178]
- PR-AUC difference vs sampled-eval: 0.005564 ± 0.007863 (n=2), CI [-0.065081, 0.076209]

| seed | F1 exact | F1 sampled | F1 diff | PR-AUC exact | PR-AUC sampled | PR-AUC diff |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.008658 | 0.008850 | -0.000192 | 0.022841 | 0.022837 | 0.000004 |
| 1 | 0.010152 | 0.009804 | 0.000348 | 0.022982 | 0.011859 | 0.011123 |

