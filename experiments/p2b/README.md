# P2B: exact versus sampled p = 2 guarded quantifiers (bias and training)

Answers a referee point on the paper: the p = 2 universal quantifier (the LTN default p-mean error)
was never tested in a learning experiment. It is now one of the paper's four studies of exact against sampled
quantifiers (guarded sentences on synthetic Cartesian domains).

## Setting

- Shared domain of N entities in C classes with fixed embeddings (class centres on the unit sphere plus
  Gaussian noise with standard deviation 0.5 / sqrt(d) per coordinate, normalized, data seed 1234); a Form S predicate (d = 8, chi = 4, q = 2, m = 2) is trained, embeddings are not.
- Two guarded axioms with the p = 2 quantifier: A1 = for all same-class tuples P, A2 = for all mixed tuples
  not P; Sat = (A1 + A2) / 2, loss = 1 - Sat.
- cfgA: K = 3, C = 4, N = 120 (same-class tuples 1/16 of the domain). cfgB: K = 4, C = 8, N = 64 (1/512).
- Methods: exact contraction (p2b_math.md); uniform-masked sampling, the usual LTN mini-batch practice
  (an axiom with no tuple in the batch is dropped from that step's loss); stratified sampling (half the
  batch from each axiom's domain). B in {64, 256, 1024}; 5 seeds, the same initial parameters for all
  methods within a seed; Adam, learning rate 0.01, 1000 steps; all settings fixed before the runs.
- Evaluation: exact A1, A2, Sat of the trained predicate on the whole domain, and ROC-AUC of G for
  same-class against mixed tuples (brute force over all tuples).

## Results (exact - method, paired by seed, 95% t intervals, n = 5)

- cfgB, uniform-masked: Sat +0.138 [+0.130, +0.146] at B = 64, +0.110 at B = 256, +0.040 [+0.024, +0.057]
  at B = 1024; ROC-AUC 0.944 (exact) vs 0.508, 0.558, 0.805. At B = 64, 88% of steps have no same-class
  tuple, the rare axiom drops out of the loss and A1 collapses to 0.0001.
- cfgB, stratified: all intervals include 0.
- cfgA: uniform-masked B = 64 Sat +0.016 [+0.005, +0.028]; stratified B = 64 +0.005 [+0.000, +0.010];
  all other intervals include 0.
- Bias of the plug-in truth value 1 - sqrt(r_hat): present but small (stratified, B = 16: at most +0.008
  on an axiom), near 0 for B >= 256; the stratified radicands are unbiased.
- Per-step time: exact 14.7 ms (cfgA) and 33.7 ms (cfgB), sampled about 3 ms.

Reading: exactness removes the failure of standard mini-batch training on rare guarded axioms; a sampler
built with knowledge of the guard (stratified) closes the gap; the Jensen bias of p = 2 itself is small here.

## Files

| File | What it is |
|---|---|
| `p2b_math.md` | the derivation (exact guarded p = 2 values from class-restricted C1 and two-copy C4b contractions) |
| `p2b_core.py` | exact contraction, data, samplers, plug-in estimators, brute force, ROC-AUC |
| `p2b_test.py`, `p2b_test.log`, `results_test.json` | 54 checks against brute force (values, gradients, samplers, both configurations): all pass |
| `p2b_train.py`, `p2b_train.log`, `results_train.json`, `curves_train.csv` | the 70 training runs |
| `p2b_bias.py`, `p2b_bias.log`, `results_bias.json`, `summary_bias.md` | estimator and gradient bias at seed-0 checkpoints (steps 0, 100, 1000), R = 2000 batches |
| `ref_g1_models.py` | the reference Form S implementation (unchanged copy) |
| `BRIEF.md`, `REPORT.md` | the task given to the sub-agent that wrote the code, and its report |
| `agent/` | the sub-agent's own run; the coordinator's rerun above is identical in every non-timing value |

Not included: `ckpt/` (rebuilt by `p2b_train.py`) and the `rerun_*.out` files (identical to the logs).

## Reproduce

```bash
python p2b_test.py     # about 30 s
python p2b_train.py    # about 9 minutes on an RTX 4060 Laptop GPU
python p2b_bias.py     # about 6 minutes; needs ckpt/ from p2b_train.py
```
