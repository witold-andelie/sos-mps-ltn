# Task G4a-2: exact vs sampled quantification of a learned walk rule on the IBM AML graph

## Rules (read first)

- Work only inside the current directory. Use relative paths only. Never touch anything outside it.
- Use file tools to read, search and write. The ONLY shell commands you may run are these,
  typed exactly as written (no extra arguments, no pipes, no redirection, no `cd`):
  - `py -3.13 -X utf8 g4a2_test.py`
  - `py -3.13 -X utf8 g4a2_train.py --quick`
  - `py -3.13 -X utf8 g4a2_train.py --mode exact --seed 0`
  - `py -3.13 -X utf8 g4a2_train.py --mode norule --seed 0`
  - `py -3.13 -X utf8 g4a2_train.py --mode sampled --S 8 --seed 0`
  - `py -3.13 -X utf8 g4a2_train.py --mode sampled --S 1 --seed 0`
  - `py -3.13 -X utf8 g4a2_train.py --mode exact --seed 1`
  - `py -3.13 -X utf8 g4a2_train.py --mode sampled --S 8 --seed 1`
  - `py -3.13 -X utf8 g4a2_grad.py`
  - `py -3.13 -X utf8 g4a2_gbt.py`
  Any other command ends the whole run immediately. Do not run a command "to wait"; use the
  tool's own command-status mechanism.
- Run them in this order of priority and stop adding runs when time runs short:
  test, quick, exact 0, norule 0, sampled S=8 0, grad, gbt, exact 1, sampled S=8 1, sampled S=1 0.
  Total time budget: 3 hours. Every single command must finish in under 25 minutes.
- `import torch` works and CUDA works (RTX 4060 8 GB; stay under 6 GB GPU memory and print
  `torch.cuda.max_memory_allocated()` at the end of every script). Host RAM is scarce: stay
  under 3 GB. `torch.set_num_threads(4)`. Do not add any DLL workaround.
- Every script: fixed seeds, complete stdout also written to `<script>_<mode/seed>.log`,
  progress printed regularly, results written to JSON so that later scripts can read them.
- Report raw numbers. Do not soften, explain away or round off a result that looks bad. No
  choice may use the test split; choose on validation and say what was tried.
- Verified reference code (copy and import freely, do not change their behaviour):
  `aml_walks.py` (`TemporalWalkIndex`, `neighbor_sum`, `forward_backward`, `count_walks`;
  exact, differentiable, checked against brute force), `ref_g1_models.py` (`FormS`),
  `aml_baselines.py` (`build_edge_features`, `find_best_f1_threshold`, `eval_test_metrics`,
  `fit_hgb_val_early_stop`). `prep\aml.npz` holds the data (edges sorted by time; arrays
  `src, dst, t, amt_paid, amt_recv, cur_pay, cur_recv, fmt, same_bank, label, pat_type, pat_id,
  orig_row` and the code tables); read it with `allow_pickle=False`.

## Why this task exists

The paper's claim is: an LTN rule over temporal transaction walks, quantified **exactly** with
the operator-form MPS, trains better than the same rule quantified by **sampling** walks, and
its per-edge walk truth values are useful features for a strong detector. This task tests both.

## Protocol (as in Multi-GNN, Egressy et al. 2024)

Split by position in the time-sorted order: train = first 60 % of edges, validation = next
20 %, test = last 20 %. Three graphs: `G_train` = train edges, `G_val` = train + validation
edges, `G_test` = all edges. Walk quantities for train edges are computed on `G_train`, for
validation edges on `G_val`, for test edges on `G_test`; only the split's own edges are scored.
Window D = 1440 minutes, K = 3 (precedence and walks exactly as in `aml_walks.py`).

## Model (all modes share it)

- Edge features `x_e` = `build_edge_features(...)` with training statistics.
- Encoder: `u_e = normalize(MLP(x_e))`, MLP with one hidden layer of 32 (ReLU), output d = 8.
- Walk predicate W = `FormS(K=3, d=8, chi_list=[1,4,4,4], q=2, m=2)`; `G(w)` in [0, 1].
- Per edge e and position k = 1..3, with `c_k(e)` the number of walks that have e at position k
  (from `count_walks`, fixed) and `M_k(e)` the sum of G over those walks:
  `a_k(e) = log(1e-6 + M_k(e))`, `b_k(e) = M_k(e) / c_k(e)` (0 when `c_k(e) = 0`),
  `n_k(e) = log1p(c_k(e))`.
- Head: one linear layer on `[x_e, a_1..a_3, b_1..b_3, n_1..n_3]`, sigmoid.
- Modes:
  - `exact`: `M_k(e)` from `forward_backward` (differentiable) on the split's graph.
  - `sampled --S s`: `M_k(e)` replaced by the unbiased estimate `c_k(e) * mean of G over s walks`
    drawn **uniformly among the walks that have e at position k** (draw the edges before e
    backwards with probability proportional to their forward walk counts, the edges after e
    forwards proportional to their backward walk counts; both counts from the same recursion
    as `count_walks`). Fresh walks at every training step. For validation and test, report
    both: features from the same estimator with the same s, and features from exact
    `forward_backward` (to separate the effect on training from the effect at inference).
  - `norule`: the head without `a` and `b` (only `x_e` and `n`), same training. This isolates
    what the learned walk predicate adds.
- Training: Adam, learning rate 1e-2, full model trained jointly (encoder, W, head). Each step
  uses all training positives and 100,000 training negatives drawn fresh at each step (the
  same draws for every mode, from a generator seeded by the step number); loss = binary
  cross-entropy with positive weight chosen on validation from {10, 100} in `--quick` mode with
  exact mode and then fixed for all modes. The number of steps is the same for all modes:
  choose it from the timing of exact mode so that one run fits in 22 minutes including
  evaluations, at least 30 steps. Evaluate validation PR-AUC every 5 steps and keep the best
  step. Record wall time per step for every mode.

## `g4a2_test.py`: sampler correctness (CPU, float64)

On random multigraphs (30 accounts, 250 edges, times 0..60) and on one slice of the real
graph (1500 edges): (1) every sampled walk is a valid temporal walk containing e at position
k; (2) for a fixed random W, the mean of the sampled estimate over 4000 draws matches the exact
`M_k(e)` for every (e, k) within 4 standard errors (print the largest z-score); (3) on a graph
small enough to enumerate, the empirical frequency of each walk through a chosen (e, k) is
uniform (chi-square p-value).

## `g4a2_grad.py`: gradient quality

At the initial parameters and at the best checkpoint of `exact` seed 0: the exact gradient of
the training loss (one fixed draw of negatives) with respect to all parameters, and 20 sampled
gradients for each s in {1, 8, 64}. Report per s: mean and minimum cosine with the exact
gradient, mean relative norm error, separately for the parameters of W, the encoder and the
head. Also report the fraction of training positives with `c_k(e) > 0` for each k.

## `g4a2_gbt.py`: does the rule layer help a strong detector?

`HistGradientBoostingClassifier` as in `aml_baselines.py` (3 seeds, early stopping on
validation, F1 threshold chosen on validation). Feature sets:
B2 `x_e`; B3 `x_e` + `n` (counts on the protocol graphs); B5 `x_e` + `n` + `a`, `b` from the
best `exact` model (seed 0); B6 the same from the best `sampled S=8` model (seed 0, sampled
features). Report test F1, precision, recall, PR-AUC, ROC-AUC (mean and std over seeds) and
the recall per pattern type (`pat_type`) and on laundering edges with `pat_type == -1`.
Print next to them the published Multi-GNN numbers for this dataset (HI-Small, minority-class
F1 %): LightGBM+GFs 62.86, XGBoost+GFs 63.23, Multi-GIN+EU 64.79, Multi-PNA+EU 68.16.

## Deliverables

`g4a2_*.py`, logs, `results_*.json`, best checkpoints in `ckpt\`, and `REPORT.md` with:
1. Sampler test results.
2. Training table: mode, seed, steps, s per step, test F1 / precision / recall / PR-AUC
   (end-to-end model, threshold chosen on validation), and for sampled modes both evaluation
   variants; validation PR-AUC curve every 5 steps for each run.
3. Gradient table.
4. GBT table and per-pattern recall table.
5. For each statement, "met" or "not met" with the numbers, nothing more:
   - The sampler passes all three tests.
   - `exact` beats `norule` in test F1 by at least 0.02 (seed 0).
   - `exact` beats `sampled S=8` in test F1 by at least 0.02 at the same number of steps
     (mean over the seeds that were run; sampled with its own sampled evaluation features).
   - `exact` takes less wall time per step than `sampled S=8`.
   - At the best exact checkpoint, the mean cosine between the S=8 sampled gradient of W and
     the exact gradient of W is below 0.5.
   - B5 beats B2 in test F1 by at least 0.05.
   - B5 beats B3 in test F1 by at least 0.02.
   - B5 beats B6 in test F1.
   - B5 has a higher recall than B2 on at least 5 of the 8 pattern types.
6. Anything unfinished or uncertain.
Keep `REPORT.md` under 200 lines; do not paste whole logs into it.
