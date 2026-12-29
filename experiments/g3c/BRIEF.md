# Task G3c: the entropy detector on homophilous graphs

## Rules (read first)

- Work only inside the current directory. Use relative paths only. Never read or write outside it.
- The only programs you may run are Python scripts you wrote in this directory, as
  `py -3.13 -X utf8 <script>.py`. No network, no installs, no git, no other tools.
- `import torch` works. Do not add any DLL workaround.
- Every script must: call `torch.set_num_threads(2)`, use float64, fix all seeds, use under
  3 GB RAM, finish in under 30 minutes, and tee its complete stdout to a log file next to it.
  Give the main script a `--quick` mode and develop with it; run the full version once.
- Report raw numbers; do not soften or explain away a bad result.
- Reference code (verified by an independent re-run): `ref_g3b_confound.py` is the previous
  experiment, complete and working. Copy it to `g3c_homophily.py` and change only what this
  brief changes. `ref_g3_common.py` and `ref_g1_models.py` are its dependencies.

## Why this task exists

In `ref_g3b_confound.py` the edges were independent of the classes, and the leakage probe
(predict class(x1) from the embedding of x2) stayed at chance, so message passing was never
really able to carry a neighbour's class into a node's embedding. This task makes the edges
class-dependent, so that it can.

## Changes with respect to `ref_g3b_confound.py`

- Graph: 1500 nodes, 3 classes (500 each), each node has exactly 2 distinct out-neighbours.
  Homophily h in {0.0, 0.5, 0.9}: each out-edge goes to a uniformly random other node of the
  same class with probability h, otherwise to a uniformly random other node of any class.
- Tuples: all 1500 * 2^3 = 12000 walks, 70 / 30 split. Train on min(#positives, #negatives)
  of each label (sampled once); evaluate on all test walks.
- Encoders: E0, E1, E2 only (no F).
- beta = 0 only.
- Seeds: 2 graph/data seeds x 2 model seeds, for every (h, encoder, rule).
- Leakage: besides the probe accuracy (class(x1) from the embedding of x2), report the
  accuracy of the best predictor that sees only the true class of x2 (for each class of x2,
  predict the most frequent class of x1 among training walks). Leakage = probe - that baseline.
- For every (h, rule) also report the fraction of positive walks.
Everything else (features, form S sizes, optimiser, rules R1, R2, R3 and their ground-truth
separable cuts, spectra, data-weighted rho_k) stays exactly as in the reference script.

## Deliverables

`g3c_homophily.py`, its log, `results.json`, `REPORT.md` with:
1. Table per (h, encoder, rule), mean over seeds: fraction of positives, accuracy, balanced
   accuracy, S_1..S_3 unweighted and data-weighted.
2. Table per (h, encoder, spectrum): detector AUC of "-S_k" pooled over R1, R2, R3 (36
   points), mean S on separable and non-separable cuts, max S on separable cuts, min S on
   non-separable cuts, number of non-separable cuts below the max separable S.
3. Table per (h, encoder): probe accuracy, class-only baseline, leakage.
4. Table: mean data-weighted S_2 of R2 per (h, encoder).
5. For each statement, "met" or "not met" with the numbers, nothing more:
   - h = 0: data-weighted detector AUC >= 0.95 for each of E0, E1, E2.
   - h = 0.5: data-weighted detector AUC >= 0.9 for each of E0, E1, E2.
   - h = 0.9: data-weighted detector AUC >= 0.9 for each of E0, E1, E2.
   - The leakage is above 0.05 for E1 or E2 at some h.
   - For each encoder, the mean data-weighted S_2 of R2 at h = 0.9 is at least half of its
     value at h = 0.
   - Every (h, encoder, rule) reaches test balanced accuracy >= 0.9.
6. Anything unfinished or uncertain, then the verbatim stdout of the final full run.
