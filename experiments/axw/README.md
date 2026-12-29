# AXW: exact versus sampled training of guarded p = 2 axioms on the AML walk domain

One of the paper's four studies of exact against sampled quantifiers: a guarded pair of sentences is trained on a
large structured graph. The guard tests of this folder support the statement that a guarded sum needs only
recursions along the edges. The full runs are done on Google Colab (`axw_colab.ipynb`); the code was written and tested on the local machine.

## Setting (fixed before any full run)

- Domain: all temporal 3-walks (D = 1,440 minutes) of the AML training graph G_train (first 3,047,007
  edges; N_w = 27,440,166). Guard S = walks with at least one laundering edge (|S| = 40,376, 1.47e-3 of W).
- Predicate: the encoder and Form S predicate of the AML experiments (`g4a2_common.WalkClassifier`,
  d = 8, chi = 4, q = 2, m = 2), initialised from the seed.
- Axioms (p = 2): A1 = for all w in S: P(w); A2 = for all w not in S: not P(w); loss = 1 - (A1 + A2) / 2.
- Methods: exact (two-copy walk recursion for the total, explicit enumeration of S; `axw_math.md`);
  uniform (uniform walk sampling, an axiom without walks in the batch is dropped from that step), B = 1024
  and 8192; stratified (half the batch from S, half from the rest), B = 1024. Adam, learning rate 0.01,
  1000 steps (planned as 300; changed to 1000 on 2026-11-16 after the L4 timing of 10.7 s per exact step and
  before any full run, because the 800,000-edge smoke check was still improving at step 30 and the P2B
  runs used 1000 steps); seeds 0 to 4; exact A1, A2, Sat every 10 steps; at the end, per-edge exact walk marginals of P as laundering
  scores on the validation and test edges (PR-AUC, ROC-AUC).

## Files

| File | What it is |
|---|---|
| `axw_math.md` | the derivation |
| `axw_core.py` | S enumeration, exact axioms, samplers, plug-in estimators, edge scores |
| `axw_test.py` | 19 checks against brute-force walk enumeration (values, gradients, samplers, real counts) |
| `axw_train.py` | one run = one (method, seed); checkpoint every 10 steps and resume |
| `axw_time.py` | times 3 exact steps on the full G_train (first cell to run on Colab) |
| `axw_colab.ipynb`, `make_colab_nb.py` | the Colab notebook and its generator |
| `aml_walks.py`, `p2_walks.py`, `ref_g1_models.py`, `g4a2_common.py`, `aml_baselines.py` | verified reference code (unchanged copies) |
| `check800k/`, `check800k_*.out` | coordinator smoke check on the first 800,000 edges (|S| = 354), 30 steps, seed 0 |
| `rerun_test2.out` | coordinator test run (19 PASS) |
| `axw_guard_recursion.py`, `.out`, `guard_recursion.json` | guarded axioms by recursions only (no enumeration of S): the walks without a laundering edge are the walks of the subgraph without laundering edges, so A1, A2, Sat follow from the recursions on G_train and on that subgraph; matches the enumeration to 9.3e-8 on exact_s0, uniform_B1024_s0, stratified_B1024_s2 (2026-11-17, paper Remark "Guarded quantifiers over walks") |
| `axw_guard_tests.py`, `axw_guard_tests_AC.out`, `axw_guard_tests_B.out`, `guard_tests.json` | values and gradients of the recursion-only route against brute force: (A) 12 random small graphs, float64 within 5.2e-13 (values) and 2.5e-13 (gradients), float32 up to 2.5e-4 / 9.9e-5; (B) first 800,000 training edges, float64 within 1.0e-10 / 1.0e-8, float32 gradients off by up to 5.8e-3; (C) full graph, float32 A1 off by up to 1.3e-4. The guard sums are differences of two large sums and need float64 |
| `BRIEF.md`, `REPORT.md`, `agent/` | task given to the sub-agent, its report and its own test and smoke output |

Speed fix (coordinator, after the first Colab timing: 323 s per exact step on an L4): 96 % of the step
time was the float64 prefix sum inside `aml_walks._neighbor_sum_raw`, which scanned along dim 0 over
2 to 8 columns at a time and ran almost sequentially on the GPU. The copy of `aml_walks.py` in this
folder computes the same float64 prefix sums in a transposed layout (`prof_axw.py` profiles it). On the
first 800,000 edges one exact step went from 31.3 s to 2.3 s; new and old neighbour sums agree to
4e-14 relative in float64 and 2e-8 in float32; the 19 checks pass (`rerun_test3.out`); after 30 Adam
steps the smoke values differ by at most 4e-4 (`check800k_v2/`), the size of float32 rounding drift.
The other experiments keep their own unchanged copies of `aml_walks.py`.

One coordinator change after the sub-agent's run: in `axw_test.py` values below 1e-6 in magnitude are
judged by absolute error (two degenerate cases with G = 1 everywhere had A2 = -5e-10 and a meaningless
relative error); see the comment in `rel_err`.

## Full runs (Google Colab, NVIDIA L4, commit 4a5b12c, 2026-11-16/17)

The commit belongs to the development history, which this repository does not contain. The programs used for the runs are the ones in
this folder and have not been changed since; only `axw_analyze.py`, `axw_verify_bf.py`, `axw_guard_recursion.py` and
`axw_guard_tests.py` were added afterwards.

`runs/` holds the 20 runs (4 methods x seeds 0 to 4) as downloaded from Drive (result.json, curve.csv,
log.txt, stdout.txt, commit.txt, ckpt.pt at step 1000). exact_s3 was resumed once from its step-710
checkpoint after a disconnect. `axw_analyze.py` checks every run (commit, steps, curve vs result, checkpoint
step, absent-axiom fractions) and writes means and paired 95 % t intervals to `results_axw.json`
(`axw_analyze.out`). `axw_verify_bf.py` recomputes, from each checkpoint and without the recursion or the S
enumeration, A1, A2, Sat (all 27,440,166 training walks enumerated, |S| = 40,376 found from the labels) and
the validation and test PR-AUC and ROC-AUC (all walks of the validation prefix and of the full graph): largest
difference to the Colab values 6.3e-8 in Sat and 6.1e-5 in PR-AUC (`axw_verify_bf.out`, `verify_bf.json`);
the successor lists of the walk index matched a numpy brute force on 2,000 random edges.

## Local smoke check (first 800,000 edges, 30 steps, seed 0, RTX 4060 Laptop)

| method | A1 | Sat | absent-axiom steps | test PR-AUC | s/step |
|---|---|---|---|---|---|
| exact | 0.696 | 0.705 | 0 | 0.0183 | 31.3 |
| uniform, B = 1024 | 0.001 | 0.500 | 47 % | 0.0025 | 0.005 |
| stratified, B = 1024 | 0.639 | 0.677 | 0 | 0.0087 | 0.005 |

This is a smoke check, not a result: one seed, 30 steps, a prefix of the graph.

## Data

`prep/aml.npz` is built by `../g4a/aml_prep.py` and is not in the repository; on Colab it is read from
Google Drive (`MyDrive/ltn_axw/prep/aml.npz`).
