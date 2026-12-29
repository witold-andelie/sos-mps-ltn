# Task G5: when does exact walk quantification matter? A regime map on the IBM AML graph

## Rules (read first)

- Work only inside the current directory. Use relative paths only. Never touch anything outside it.
- Use file tools to read, search and write. The ONLY shell commands you may run are these,
  typed exactly as written (no extra arguments, no pipes, no redirection, no `cd`):
  - `py -3.13 -X utf8 g5_test.py`
  - `py -3.13 -X utf8 g5_regime.py --quick`
  - `py -3.13 -X utf8 g5_regime.py --K 3 --part 1`
  - `py -3.13 -X utf8 g5_regime.py --K 3 --part 2`
  - `py -3.13 -X utf8 g5_regime.py --K 4 --part 1`
  - `py -3.13 -X utf8 g5_regime.py --K 4 --part 2`
  Any other command ends the whole run immediately. Do not run a command "to wait"; use the
  tool's own command-status mechanism.
- Run them in the order listed; stop adding runs when time runs short. Total time budget:
  3 hours. Every single command must finish in under 25 minutes (design the sample counts and
  repeats so that it does; print elapsed time per stage).
- `import torch` works and CUDA works (RTX 4060 8 GB; stay under 6 GB GPU memory and print
  `torch.cuda.max_memory_allocated()` at the end of every script). Host RAM is scarce: stay
  under 3 GB. `torch.set_num_threads(4)`. Do not add any DLL workaround.
- Every script: fixed seeds, complete stdout also written to `<script>_<args>.log`, progress
  printed regularly, results written to `results_<args>.json`.
- Report raw numbers. Do not soften, explain away or round off a result that looks bad.
- Verified reference code (import freely, do not change their behaviour): `aml_walks.py`
  (`TemporalWalkIndex(src, dst, t, D, device)`, `forward_backward(model, U, index)` returning
  `(Z, marginals (K, E))`, differentiable, `count_walks(index, K)` returning float64 `(K, E)`),
  `ref_g1_models.py` (`FormS`), `g4a2_common.py` (`load_aml_npz`, `WalkSampler(index, K)` with
  `.sample_walks(edge_ids, k, S, generator)` -> `(B, S, K)` uniform over the walks through edge
  e at 0-indexed position k; `WalkClassifier`), `aml_baselines.py`. `prep\aml.npz` holds the
  data. `ckpt\best_exact_seed0.pt` is a trained `WalkClassifier(feat_dim, mode="exact", K=3)`
  (keys `state_dict`, `feat_dim`, ...).

## Why this task exists

An earlier experiment found that, on this graph with K = 3 and window D = 1440 minutes, a
per-edge stratified walk sampler trains a walk rule as well as exact quantification, because
each edge lies on only 6-8 walks (median). That sampler needs the exact walk counts c_k(e),
which come from the same forward-backward recursion (with bond dimension 1). The paper now
asks: across window lengths and walk lengths, how do exact quantification and the realistic
sampling estimators compare **at equal wall-clock time**, and which estimators work at all
without the recursion?

## Setup

- Graph: G_train = the first 60 % of edges in time order (as in `load_aml_npz`). Precedence and
  walks exactly as in `aml_walks.py`.
- Sweep: K in {3, 4}; D in {60, 360, 1440} minutes (part 1) and {4320, 10080} (part 2).
  `--quick`: the first 200,000 edges, K = 3, D in {60, 1440}, few repeats; for checking only.
- Truth function: encoder and walk predicate from `ckpt\best_exact_seed0.pt` for K = 3
  (U = the trained encoder applied to the edge features). For K = 4 use the same U and
  `FormS(K=4, d=8, chi_list=[1,4,4,4,4], q=2, m=2)` with `torch.manual_seed(0)`; say clearly in
  the report that the K = 4 predicate is random.

## Target quantities

- Q1 (global quantifier): `Z = sum over all K-walks of G(w)`, its relative value
  `Z / N_walks`, and the gradient of Z with respect to the walk-predicate parameters.
- Q2 (local, per edge): `M_k(e)` for each position k (the marginals returned by
  `forward_backward`), on edges with c_k(e) > 0; report separately for the laundering
  (label 1) edges.

## Estimators

1. EX: exact, `forward_backward`. Time it without and with gradient. Also time `count_walks`
   alone (the recursion with bond dimension 1).
2. ST: stratified, needs the exact counts. Q1: draw walks uniformly from all walks (position-1
   edge with probability proportional to c_1(e), then `sample_walks` at k = 0); estimate
   `N_walks * mean G`. Q2: S walks per edge via `sample_walks`; estimate `c_k(e) * mean G`.
   Its time must include `count_walks` once (report both with and without it).
3. KN: Knuth-style random-walk estimator, no recursion. Q1: start edge uniform over all edges,
   then step forward choosing a successor uniformly among the valid successors; weight =
   E * product of the successor counts along the walk (0 if the walk dies). Unbiased for Z.
   Q2: from edge e at position k, extend backward and forward the same way; weight = product of
   the predecessor and successor counts. The neighbour counts may be read from the
   `TemporalWalkIndex` (degrees in the window, not walk counts).
4. CT: Cartesian tuple sampling, the default LTN grounding. Q1 only: draw K edges independently
   and uniformly; estimate `E^K * mean(valid(w) * G(w))`. Report the fraction of valid tuples.

For every sampled estimator and every (K, D): choose sample sizes so that its wall time is
about 0.1x and 1x the EX time with gradient (state the sample sizes). Repeat 20 times with
different seeds (fewer only if the 25-minute limit forces it; say so). Report: relative RMSE
and bias of the Q1 estimate; cosine between the sampled and exact gradient of Q1 (gradient via
autograd through G on the sampled walks); for Q2, median and 90th-percentile relative error over
edges with c > 0, and the same over laundering edges; the share of laundering edges with
relative error above 0.5.

Also report, per (K, D): number of walks; quantiles 50 / 90 / 99 / 99.9 % and maximum of
c_k(e) over edges with c > 0; share of edges and of laundering edges with any walk; the
variance of G across walks, and the max over walks of G divided by its mean.

## Tests (`g5_test.py`, run first)

On small random temporal graphs (at least 5 graphs, 30-80 edges, several D, K = 3 and 4) with
brute-force enumeration of all walks: (a) ST is uniform over walks (chi-square or exact
frequency check); (b) KN and CT are unbiased for Z: mean over 200,000 draws within 4 standard
errors of the brute-force value; (c) the Q2 version of KN is unbiased for M_k(e) on every edge
checked. Print every number checked and PASS / FAIL.

## Deliverables

`g5_test.py`, `g5_regime.py`, their logs and JSON files, and `REPORT.md` with one table per K:
rows D, columns for the walk statistics, the EX time, and per estimator and budget the Q1 error,
gradient cosine and Q2 errors. End the report with a short factual list of where each estimator
fails, with the numbers. Do not write any conclusion about the paper.
