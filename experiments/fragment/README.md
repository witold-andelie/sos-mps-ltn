# Exact quantifiers of composed sentences, and what a sampled batch reports instead

This folder extends the exact quantifier from one Form S atom to quantifier-free formulas over product connectives, guards, clauses, and nested
quantifiers, and measures when a batch of groundings is an adequate substitute. Statements and proofs are in `fragment_math.md`.

Rule of thumb from the results below: measure the batch size `B_eq` whose training step costs as much as an exact step, and compute the effective share `s_eff` of violated groundings. If `B_eq * s_eff` is well
above 10, a cheaper batch is sufficient; if it is below about 1, no cheaper uniform batch is (importance sampling: `../importance`). In between, a batch with a moving average of the batch means can be sufficient; it was with about two effectively violated
groundings per batch.

## Results in short

| Question | Result | File |
|---|---|---|
| Does the construction equal enumeration? | 391 random sentences: values to 1.6e-14, gradients to 3.4e-14 (relative) | `test_fragment.out` |
| Would a mistake be noticed? | 175 of 176 deliberate errors detected | `test_mutations.out` |
| Are the example sentences of the LTN paper covered? | all with several variables, once binary networks are replaced by a matrix-product predicate | `ltn_examples.out` |
| Does Form S contain the simpler forms? | yes for the squared amplitude (Form P) and the non-negative matrix product (FormN) | `test_containment.out` |
| Are the bounds for sampled quantifiers correct? | 600 random cases with all batches enumerated | `test_sampling_law.out` |
| Do the statements on Form S, Form P and the walk estimators hold? | 120 random cases each for the predicates, 60 temporal graphs with all random choices enumerated | `test_predicates.out` |
| What does one exact value with gradient cost on AML HI-Small? | clause 0.032 s, Form S atom 2.0 s on 3,047,007 edges (27,440,166 walks) | `aml_sentences.out` |
| Does the cost depend on the number of walks? | no: 0.069 s for the clause over 21,731,249,007 walks of length five on 5,078,345 edges | `aml_fullgraph.out` |
| When is enumeration faster? | below about a million walks on this graph | `aml_crossover.out` |
| How does the cost grow with the bond dimension? | whole graph, K = 3: value 0.59, 0.81, 1.65 s for chi = 2, 4, 8; the gradient for chi = 8 exceeds 8 GB | `aml_chi.out` |
| What does training with a clause gain from exactness? | only for p = 6: Sat +0.025 [0.017, 0.034] against no clause; batches of 1,024 to 65,536 walks lose 0.067 to 0.023 | `clause_summary.out` |
| Is the batch size of Corollary 4 of `fragment_math.md` sufficient, and is a batch that is much smaller than 1/s' too small? | yes in 3,000 random cases with all batches enumerated; negative controls fail as they should | `test_batch_size.out` |
| How much of the violation does a batch report? | decided by B times s_eff, the effective share of violated groundings | `kappa_law.out` |
| Does sampled training lose because its objective is shifted or because its gradients are noisy? | both: the shift alone costs 38 % and 23 % at B s_eff of about 0.1 and less than 5 % above 1; the noise alone costs 8 % to 30 % up to 7.4 (increase of 1 - Sat) | `shift_noise_summary.out` |
| Is exact training still ahead when both methods get the same time? | single batches end with more violation: 16 % to 38 % more for B s_eff < 0.5 after 10,000 steps, 7 % and 9 % more with the largest batches at the end of 5,000 exact steps; with a moving average of the batch means the largest batches (B s_eff > 1) end within 6 % on either side, no difference detectable, and the smallest (about 0.1) end 5 % and 92 % above exact training | `equal_time_summary.out`, `long_time.out` |
| Would another weight of the moving average help the smallest batches? | no: with the weights 0.1 and 0.001 they end 77 % and 76 % above exact training on the clause (0.01: 92 %) and 6.9 % and 5.1 % on the guard (0.01: 5.3 %) | `long_time_weights.out` |
| Why do the smallest batches of the clause drift late in training? | because of the noise of the batches: with the exact mean in place of the average the runs drift in the same way and end 84 % [54, 113] above exact training. The average does not give the clause too much weight, and the fall of B s_eff from 0.17 to 0.002 belongs to the drift, since s_eff falls by a factor of 3 only under exact training | `late_weight.out` |
| How much does s_eff change during training? | exact training: clause from 1/5,600 at step 100 to 1/15,600 at step 5,000, guard between 1/570 and 1/650 throughout; largest batches with the moving average: B s_eff at least 1.4 at every mark | `share_over_time.out` |
| Do sampled steps followed by exact steps combine the advantages? | no: nowhere detectably better than sampling with the moving average, 3 % to 15 % more violation than exact training in four of six settings | `sample_then_exact.out` |
| When does a sampled step cost as much as an exact one? | clause, p = 6: 51 ms for the exact step, the same for a batch of about 1.3 million walks; clause with four premises: 71 ms, about 1.1 million walks | `batch_cost.out`, `long_clause_cost.out` |
| How often are the conclusions of the clauses true when the premises are? | true labels of the training graph: 61 % of 587 walks with two premises, 78 % of 980 walks with four, 74 % of 1,843 walks with six | `clause_confidence.out` |
| Is exact training better when no affordable batch is large enough? | clause with four premises, 55,587,346 walks, B_eq s_eff between 0.4 and 2.4: exact training ends with a lower mean violation than every sampled variant (0.1220 after 5,000 steps, 354 s); at equal time the batch that costs as much as an exact step (B = 1,048,576, B s_eff = 1.3) ends +15 % [5, 26] above it with single batches and +18 % [-3, 38] with the moving average; B = 65,536: +38 % [8, 68] and +70 % [38, 102]; B = 1,024: +108 % [49, 166] and +100 % [64, 136]; training without the clause ends at 0.1303, 0.0083 [-0.0019, 0.0186] in Sat below exact training; truth value of the clause itself, exact minus the other: single batches of equal cost +0.028 [+0.010, +0.046], the same with the moving average +0.033 [+0.018, +0.047], no clause +0.088 [+0.077, +0.099]; labeled laundering transfers, exact minus no clause -0.085 [-0.141, -0.029] | `long_clause.out`, `results_long_clause.json` |
| Should the clause be in the training at all, if the time is limited? | for the same time the labels alone end with a lower violation of the whole theory than exact training with the clause, -14 % [-21, -6] (four premises, five seeds) and -8 % [-15, -1] (two, ten seeds); the clause itself holds better with exact training, +0.072 [0.055, 0.089] and +0.079 [0.049, 0.109], and the sentence on the labeled laundering transfers less well, -0.091 [-0.149, -0.033] and -0.131 [-0.175, -0.088]. With two premises the first five seeds had given -9 % [-16, -3], +0.064 [0.001, 0.127] and -0.114 [-0.209, -0.020], close to zero, so five more were added once | `no_clause_equal_time.out`, `more_seeds.out` |
| Does it help to spend half of the time on the labels first? | the total is not detectably different from that of the labels alone; the clause gains +0.015 [0.002, 0.028] with four premises and nothing detectable with two; with batches of the same cost in the second half the violation ends 31 % [2, 60] (single) and 31 % [-8, 70] (moving average) above that with exact steps for four premises, and the same within the interval for two | `labels_first_summary.out` |
| Do the detectors become better with long exact training? | no: test PR-AUC after 5,000 exact steps 0.0294 (two premises) and 0.0276 (four), against 0.0270 on the labels alone after 1,000 steps and 0.0210 after the same time; no difference between exact training and the labels alone after 1,000 steps or after the same time is detectable (+0.0024 [-0.0079, 0.0127], +0.0006 [-0.0100, 0.0112]; +0.0084 [-0.0025, 0.0193], +0.0066 [-0.0014, 0.0146]) | `detection_long.out`, `results_detection_long.json` |
| How far apart do two exact runs with the same seed end? | up to 0.012 in Sat with two premises and 0.003 with four after 5,000 steps, because sums over walks on the GPU are not reproducible bit by bit; training on the labels alone repeats exactly. Every comparison was recomputed for each choice of one run per seed: with four premises all choices agree against the labels alone, with two premises five seeds did not settle whether zero is excluded, which is why five were added; with ten seeds zero is excluded in 84 of the 108 choices | `repeated_runs.out`, `repeat_choices.out` |
| Are the differences of prefix sums accurate enough? | in exact training yes: relative error below 8e-12 for the mean and 2e-9 for the gradient; no when the violations of all walks have become tiny (two of ten runs with B = 1,024: negative difference); sums without a subtraction take 31 and 44 times as long | `test_window_sums_gpu.out`, `test_window_sums_time.out` |

`kappa` in the scripts is `1 / s_eff` of the paper.

## Files

| File | What it is |
|---|---|
| `mpform.py`, `formulas.py` | matrix-product functions, their algebra and exact sums; compilation of formulas (written for clarity, small domains) |
| `clause_walks.py` | scalar recursion for clauses on large temporal graphs |
| `test_*.py` | tests listed above; CPU, a few minutes in total |
| `ltn_examples.py` | the sentences of Section 4 of the LTN paper, with negative controls |
| `aml_*.py` | cost measurements and the clause training on AML HI-Small; GPU with 8 GB |
| `explore_rules.py` | support and confidence of the chain rules on the training labels; the clause with the highest confidence was used |
| `clause_summary.py`, `kappa_law.py` | summaries recomputed from the saved networks |
| `shift_noise.py`, `shift_noise_summary.py` | training runs that separate the shifted objective from gradient noise (`--check`: the mean of many gradients against the exact one, `shift_noise_check.out`), and their summary |
| `equal_time.py`, `equal_time_summary.py` | the same comparison continued to 5,000 exact and 10,000 sampled steps, for equal training time, and its summary |
| `long_time.py` | the largest and the smallest batches trained for as long as 5,000 exact steps |
| `long_time_weights.py` | the smallest batches with two other weights of the moving average |
| `late_weight.py` | what happens to the smallest batches of the clause late in training: B s_eff, the weight of the clause, and a control with the exact mean in the factor |
| `share_over_time.py` | the effective share at several steps of exact and of sampled training, three seeds |
| `sample_then_exact.py` | 5,000 sampled steps followed by 400 exact steps, compared at equal time |
| `running_lag.py` | how far the moving average of the batch means lags behind the exact mean |
| `batch_cost.py`, `batch_cost_guard.py` | time and memory of a training step against the batch size, for the clause and for the synthetic guard |
| `clause_confidence.py` | support and confidence of the clause with two, four and six premises on the true labels |
| `long_clause.py` | the clause with four premises on 55,587,346 walks: check, cost, training at equal time, summary; the design was fixed before the first run and is written at the top of the file |
| `no_clause_equal_time.py` | training on the label sentences alone for as long as 5,000 exact steps take, for the clauses with two and four premises |
| `more_seeds.py` | five more seeds of exact training and of training on the labels alone for the clause with two premises; the rule for the decision was fixed before the runs and stands at the top of the file |
| `labels_first.py` | half of that time on the label sentences alone, the other half with the clause, exact or sampled at the same cost |
| `exact_networks.py`, `detection_long.py` | the exact runs of 5,000 steps once more, with their networks kept (truth values in `results_exact_networks.json`), and the test PR-AUC of all networks after long training |
| `repeated_runs.py`, `repeat_choices.py` | the largest difference between exact runs with the same seed, from the recorded results of five programs, and all comparisons for every choice of one exact run per seed |
| `clause_every_m.py`, `clause_reuse.py` | two trials with one seed that led to `labels_first.py`: the clause at every 23rd step only, with 23 times its weight, and with its gradient reused in between; the first ended above the other trainings, the second became unstable |
| `anytime.py` | the clause with four premises at earlier end points than the end of the exact runs, from the stored curves |
| `bound_example.py` | how far apart the lower bound for a sampled quantifier and the reported value can be, from the stored results |
| `labels_per_seed.py` | number of labeled transfers for every seed |
| `small_batch.py` | the two runs with four premises and B = 1,024 whose exact value was nan at the last mark, repeated with sums that contain no subtraction |
| `window_sums.py`, `test_window_sums.py` | sums over the predecessors of an edge without a subtraction, and the accuracy of the differences of prefix sums that all other programs use |
| `pilot/` | `pilot_share.py`: effective share of clauses with two, four and six premises for the same three networks, computed before the study with four premises was designed; it shows how much larger a batch has to be with further premises. `pilot_seed100.json`, `smoke.json`: one seed (100) with the settings of the study, run to check the program; not part of the results |
| `results_*.json`, `*.out` | numbers as used in the paper, and the printed logs |

The saved networks are in `ckpt/` (`aml_clause_train.py`) and in `../../work/longclause/` (the longer studies). Sums over walks on a GPU are not reproducible bit by bit, so a repeated training ends
close to these networks and not at them.

## How to run

The AML scripts use the data prepared by `../g4a/aml_prep.py` (see `../../data/SOURCES.md`), which they read from `../axw/prep/aml.npz`, and the walk index of `../axw/aml_walks.py`.

```
python test_fragment.py ; python test_mutations.py ; python test_numerics.py ; python test_containment.py ; python test_sampling_law.py ; python test_batch_size.py ; python test_predicates.py
python ltn_examples.py
python aml_sentences.py ; python aml_crossover.py ; python aml_fullgraph.py ; python aml_chi.py
python explore_rules.py ; python aml_clause_train.py ; python clause_summary.py ; python kappa_law.py
python shift_noise.py --check ; python shift_noise.py ; python shift_noise_summary.py
python equal_time.py ; python equal_time_summary.py ; python long_time.py ; python long_time_weights.py ; python late_weight.py ; python share_over_time.py ; python sample_then_exact.py
python running_lag.py ; python batch_cost.py ; python batch_cost_guard.py ; python clause_confidence.py
python long_clause.py --check ; python long_clause.py --cost ; python long_clause.py ; python long_clause.py --summary
python no_clause_equal_time.py ; python small_batch.py plugin 4 ; python small_batch.py running 2 ; python small_batch.py --merge
python test_window_sums.py --cpu ; python test_window_sums.py ; python test_window_sums.py --time
python labels_first.py exact ; python labels_first.py sampled ; python labels_first.py --summary
python exact_networks.py ; python detection_long.py ; python repeated_runs.py ; python repeat_choices.py
python more_seeds.py
python anytime.py ; python bound_example.py ; python labels_per_seed.py
```
