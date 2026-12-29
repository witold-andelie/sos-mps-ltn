# Task G3b: does message passing confound the entropy detector?

## Rules (read first)

- Work only inside the current directory. Use relative paths only. Never read or write outside it.
- The only programs you may run are Python scripts you wrote in this directory, as
  `py -3.13 -X utf8 <script>.py`. No network, no installs, no git, no other tools.
- `import torch` works. Do not add any DLL workaround.
- Every script must: call `torch.set_num_threads(2)`, use float64, fix all seeds, use under
  3 GB RAM, finish in under 30 minutes, and tee its complete stdout to a log file next to it.
  Give the main script a `--quick` mode and develop with it; run the full version once.
- Start writing code early. Report raw numbers; do not soften or explain away a bad result.
- Reference code (verified by an independent re-run; build on it, keep its definitions):
  `ref_g3_common.py` (form-S dense operator, cut spectra, data-weighted spectra, Gram-based
  Renyi-2 regularizer, training helpers, AUC) and `ref_g1_models.py` (torch `FormS`).

## Background

In the previous experiment (`ref_g3_common.py`) entity embeddings were fixed and independent,
and the entropy S_k of the operator Schmidt spectrum at cut k detected perfectly whether a
planted 4-ary rule is separable at that cut. In the real system the embeddings come from a
graph encoder with message passing, and the tuples are walks on the same graph, so the
embedding of one tuple member already contains information about its neighbours in the tuple.
The question: does the detector still work, and in which direction does it fail?

## Setting

Graph: 300 nodes, hidden class in {0,1,2} (100 each), each node has exactly 4 distinct
out-neighbours chosen uniformly at random (no self-loops, independent of class).
Features f_x in R^8: prototype_class + eps, 3 random orthonormal prototypes,
eps ~ N(0, (0.5^2 / 8) I).
Tuples: all walks (x1 -> x2 -> x3 -> x4), 300 * 4^3 = 19200 of them. Split the walks 70 / 30
into train and test at random. For each rule, train on all training positives plus an equal
number of training negatives (sampled once); evaluate on all test walks (report accuracy,
balanced accuracy, mean G on positives and on negatives).

Encoder variants (all trained jointly with the predicate), output u_x = normalize(h_x) in R^4:
- E0: h_x = W f_x.
- E1: h_x = W f_x + W_in mean_{y -> x} f_y + W_out mean_{x -> y} f_y (one round over in- and
  out-neighbours; a node with no in-neighbour uses zero for that term).
- E2: two such rounds with a tanh in between (hidden width 8).
- F: fixed embeddings as in the previous experiment, u_x = normalize(p_class + eps') with
  3 orthonormal prototypes in R^4 and eps' ~ N(0, (0.3^2 / 4) I), no encoder. This is the
  control that should reproduce the earlier result on walk tuples.

Predicate: form S, K = 4, d = 4, chi = 4, q = 2, m = 2. Adam, 2000 full-batch steps,
learning rate 0.03 for the predicate and 0.01 for the encoder, BCE on clamp(G, 1e-6, 1-1e-6).
Regularizer beta in {0, 0.03} (Renyi-2 over the three cuts, Gram-based, unweighted).
Seeds: 2 graph/data seeds x 2 model seeds.

Rules (same(a,b) = equal hidden class):
- R1: same(x1,x2) and same(x3,x4).                 Separable at cut 2 only.
- R2: all four in the same class.                    Separable at no cut.
- R3: class(x1) = 0 and same(x2,x3) and same(x3,x4). Separable at cut 1 only.

Data-weighted spectra use rho_k = the mean of u u^T over the k-th members of the training
tuples, computed from the final embeddings.

## Deliverables

`g3b_confound.py`, its log, `results.json`, and `REPORT.md`.

For every (encoder, rule, beta, seed): test accuracy and balanced accuracy, mean G on test
positives and negatives, and at each cut the entropy S_k and leading weight p_1, unweighted
and data-weighted. Also the effective rank of each rho_k, and for E1/E2 a leakage probe: the
test accuracy of a logistic regression (your own few lines of torch, no sklearn needed) that
predicts class(x1) from the final embedding of x2 over the training walks, against the same
probe for E0 and F (chance is 1/3).

Tables in REPORT.md:
1. Per (encoder, rule, beta), mean over seeds: accuracy, S_1, S_2, S_3 unweighted and weighted.
2. Per (encoder, beta, spectrum): detector AUC of "-S_k" for "cut is separable" pooled over
   R1, R2, R3 (36 points), with the mean S on separable and on non-separable cuts, and the
   number of non-separable cuts whose S is below the largest separable-cut S.
3. Leakage probe accuracy per encoder.

Then, for each statement, "met" or "not met" with the numbers, nothing more:
- F (control): detector AUC >= 0.95 for the data-weighted spectrum at beta = 0.
- E0: detector AUC >= 0.95 for some (beta, spectrum) variant (say which).
- E1: detector AUC >= 0.9 for some variant (say which).
- E2: detector AUC >= 0.9 for some variant (say which).
- For R2, the mean data-weighted S_2 under E1 and under E2 is at least half of its value
  under E0 (i.e. message passing does not make the coupled rule look separable).
- Every (encoder, rule) reaches test balanced accuracy >= 0.9 at beta = 0.
Finally: anything unfinished or uncertain, and the verbatim stdout of the final full run.
