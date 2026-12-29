# Task P2B: exact versus sampled p = 2 quantifiers (bias and training) on a guarded Cartesian rule

## Rules (read first)
- Work only inside the current directory; relative paths only. Never touch anything outside it.
- Use file tools to read, search and write. The ONLY shell commands you may run, typed exactly
  (no extra arguments, no pipes, no redirection, no `cd`):
  - `py -3.13 -X utf8 p2b_test.py`
  - `py -3.13 -X utf8 p2b_train.py --quick`
  - `py -3.13 -X utf8 p2b_train.py`
  - `py -3.13 -X utf8 p2b_bias.py --quick`
  - `py -3.13 -X utf8 p2b_bias.py`
  Any other command ends the whole run immediately. Do not run a command "to wait".
- Time budget: 2.5 hours in total; every command must finish in under 40 minutes.
- `import torch` works and CUDA works (RTX 4060, 8 GB). Stay under 7 GB GPU memory and 4 GB host RAM.
  `torch.set_num_threads(4)`. No DLL workaround.
- Every script: fixed seeds, full stdout also written to `<script>.log` (`<script>_quick.log` for
  --quick), results written to JSON, `torch.cuda.max_memory_allocated()` printed at the end.
- Report raw numbers. Never soften a bad or surprising result. If a check fails, say so in REPORT.md
  and do not change the test or the protocol to make it pass. All settings below are fixed in
  advance: do not tune them after seeing results.
- Verified reference code, import it and do not change it: `ref_g1_models.py` (`FormS`, with
  `forward_indexed(U_list, idx_list)` giving G for index tuples). `p2_walks.py` and `aml_walks.py`
  are here only as examples of a two-copy channel implementation; you need not use them.

## The mathematics
`p2b_math.md` is the derivation you implement. Do not change it; if you find an error, stop and
describe it in REPORT.md with a counterexample.

## What to build
1. `p2b_core.py`: exact `mu(D)` and `nu(D)` for a Cartesian domain (p2b_math.md), the exact guarded
   r1, r2, A1, A2, Sat (differentiable), the class data generator, the two samplers (uniform-masked,
   stratified) and their plug-in r1_hat, r2_hat, A1_hat, A2_hat, Sat_hat (differentiable), using
   `FormS.forward_indexed` for G on drawn tuples.
2. `p2b_test.py` (float64, CPU is fine), print one line per case and a final PASS/FAIL count, write
   `results_test.json`:
   - Brute force by enumerating all tuples: mu, nu, r1, r2, A1, A2, Sat for at least 30 cases over
     N in {6, 8, 12}, C in {2, 3}, K in {2, 3, 4}, chi in {1, 2, 3}, q in {1, 2}, d in {2, 3, 4},
     m in {1, 2} (keep N^K <= 30,000). Relative error below 1e-10.
   - Gradients of Sat with respect to every Theta_k: exact contraction vs autograd through the brute
     force, relative error below 1e-8, on at least 10 cases.
   - Samplers: on 3 cases, the mean of r1_hat and r2_hat for the stratified sampler over 20,000
     batches (B = 16) equals r1, r2 within 4 standard errors; the uniform sampler draws tuples in S with
     frequency |S| / N^K within 4 standard errors.
   - At the two experiment configurations below (float64): exact r1, r2 vs brute force over all tuples
     (chunks on the GPU), relative error below 1e-9.
3. Configurations (fixed):
   - data: class centres c_1..c_C drawn uniformly on the unit sphere in R^d; entity x of class y gets
     u_x = normalize(c_y + 0.5 * xi / sqrt(d)), xi ~ N(0, I_d); equal class sizes; embeddings fixed
     (not trained); data seed 1234 for both configurations.
   - cfgA: K = 3, C = 4, N = 120 (30 per class), |S| / N^K = 1/16.
   - cfgB: K = 4, C = 8, N = 64 (8 per class), |S| / N^K = 1/512.
   - predicate: FormS(K, d = 8, chi_list = [1, 4, ..., 4], q = 2, m = 2), float32 for training.
   Print per configuration the mean within-class and between-class cosine of the embeddings.
4. `p2b_train.py`: for each configuration, seeds 0..4, methods
   exact; uniform-masked with B in {64, 256, 1024}; stratified with B in {64, 256, 1024}
   (7 methods). Within a seed every method starts from the same initial Theta (seeded) and the
   samplers use their own seeded generator. Adam, learning rate 0.01, 1000 steps, loss = 1 - Sat
   (exact) or 1 - Sat_hat (sampled). Every 20 steps and at the end record the EXACT A1, A2, Sat of the
   current predicate (no gradient) and, for sampled methods, the fraction of steps so far in which an
   axiom was absent. At the end also record the ROC-AUC of G for separating S from M over all
   tuples (brute force in chunks), the median wall time per step and the total time. Save the
   final Theta of every run and the exact-method Theta of seed 0 at steps 0, 100 and 1000 to
   `ckpt/` (needed by p2b_bias.py). `--quick`: seeds 0..1, 100 steps, cfgA only. Write
   `results_train.json` (all curves and final values) and `curves_train.csv`.
5. `p2b_bias.py`: for each configuration, at the three exact-method checkpoints of seed 0 (steps 0,
   100, 1000), for each sampler and B in {16, 64, 256, 1024}, draw R = 2000 independent batches and
   report: exact A1, A2, Sat; mean, standard deviation and RMSE of A1_hat, A2_hat, Sat_hat; bias =
   mean - exact (and bias / standard error); for the radicands r1_hat, r2_hat the same (stratified
   should be unbiased); the fraction of batches with an absent axiom (uniform-masked); and for the
   gradient of Sat_hat with respect to all Theta (flattened): cosine between the MEAN gradient over
   the R batches and the exact gradient, relative error ||mean grad - exact grad|| / ||exact grad||,
   and the mean per-batch cosine. Batches with an absent axiom use the loss defined in p2b_math.md.
   `--quick`: R = 200, cfgA only. Write `results_bias.json` and a readable `summary_bias.md`.
6. `REPORT.md`: what was implemented, every deviation, the full PASS/FAIL list of the tests, and
   tables: final exact Sat, A1, A2, AUC per configuration and method (mean +/- sample standard
   deviation over 5 seeds, plus paired differences exact - method with 95% t intervals over seeds),
   and the bias table. State plainly where exact training did and did not differ from sampling.

Order: p2b_test.py first (stop and report if it fails), then p2b_train.py --quick, p2b_train.py,
p2b_bias.py --quick, p2b_bias.py.
