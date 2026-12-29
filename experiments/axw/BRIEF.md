# Task AXW: exact versus sampled training of guarded p = 2 axioms on the AML walk domain

The full runs will be done later on Google Colab (Linux, one NVIDIA A100 or L4 GPU, PyTorch preinstalled)
by the coordinator. Your job: write the code, test it here on small inputs, and make it Colab-ready.

## Rules (read first)
- Work only inside the current directory; relative paths only. Never touch anything outside it.
- Use file tools to read, search and write. The ONLY shell commands you may run, typed exactly
  (no extra arguments, no pipes, no redirection, no `cd`):
  - `py -3.13 -X utf8 axw_test.py`
  - `py -3.13 -X utf8 axw_train.py --local-smoke`
  Any other command ends the whole run immediately. Do not run a command "to wait".
- Time budget: 2 hours in total; every command must finish in under 30 minutes.
- This machine: RTX 4060 Laptop, 8 GB, shared with another job: stay under 3 GB GPU memory and 4 GB
  host RAM in your commands. `torch.set_num_threads(4)`. No DLL workaround.
- Verified reference code, import it and do not change it: `aml_walks.py` (`TemporalWalkIndex`,
  `forward_backward`, `count_walks`), `p2_walks.py` (`forward_p2`, `forall2`, `enumerate_temporal_walks`,
  `brute_force_temporal`), `ref_g1_models.py` (`FormS`), `g4a2_common.py` (`load_aml_npz`,
  `WalkClassifier`, `WalkSampler`), `aml_baselines.py`. Data: `prep/aml.npz` (via `load_aml_npz`).
- Report raw numbers; never soften a result; do not change a test to make it pass. All settings below
  are fixed in advance.

## The mathematics
`axw_math.md` is what you implement. Do not change it; if you find an error, stop and describe it in
REPORT.md with a counterexample.

## What to build
1. `axw_core.py`: enumeration of S (walks containing a laundering edge) for a given edge prefix; the exact
   differentiable r1, r2, A1, A2, Sat (axw_math.md); the uniform walk sampler and the stratified sampler;
   plug-in estimators; `edge_scores(model, prefix)`: per-edge exact p = 1 walk marginals of P on an edge
   prefix (`forward_backward`), score(e) = mean over k of M_k(e) / c_k(e) over positions with c_k(e) > 0
   (0 if none).
2. `axw_test.py` (float64; CPU, or GPU under 3 GB): print one line per case, final PASS/FAIL count, write
   `results_test.json`:
   - On at least 12 small random temporal graphs (|E| in {20, 40, 80}, random labels with 10 % to 30 %
     positives, D in {2, 5, inf}, random FormS with chi in {1, 2, 3}, q in {1, 2}, d in {2, 3}, m in
     {1, 2}): enumerate all walks with `enumerate_temporal_walks` and check |S|, r1, r2, A1, A2, Sat of
     axw_core against brute force (relative error < 1e-10), and the gradient of Sat w.r.t. every
     parameter (< 1e-8).
   - Uniform sampler: on 3 graphs, the empirical frequency of every walk over 200,000 draws is uniform
     (chi-square test p > 0.001); the stratified sampler draws only S walks in its S half.
   - On the real data: |S| and N_w for the first 300,000 edges, checked by brute-force enumeration of
     all walks of that prefix; and for G_train (n_train edges) print N_w and |S| (expected 27,440,166 and
     40,376).
3. `axw_train.py`: one run = one (method, seed). Arguments: `--method {exact, uniform, stratified}`,
   `--B` (sampled methods), `--seed`, `--steps` (default 300), `--prefix` (number of edges; default
   n_train), `--out DIR` (all output of the run goes here), `--ckpt-every` (default 10), `--device`.
   Protocol (fixed): the predicate and encoder of `WalkClassifier` with parameters initialised from
   `torch.manual_seed(seed)` exactly as in `WalkClassifier.__init__` (so all methods share the
   initialisation within a seed); Adam, learning rate 0.01, `--steps` steps, loss = 1 - Sat (exact) or
   1 - Sat_hat (sampled); float32. Every 10 steps record the EXACT A1, A2, Sat of the current predicate
   (no gradient) and the step time; for sampled methods also the fraction of steps with an absent axiom.
   At the end: exact A1, A2, Sat on the training prefix; edge scores on the validation prefix (first
   n_val edges) and the test prefix (all edges), and PR-AUC / ROC-AUC of the scores against the labels
   on the validation edges and on the test edges; GPU name, torch version, peak GPU memory, median
   step time. Write `DIR/result.json`, `DIR/curve.csv`, `DIR/log.txt`.
   Resume: save model + optimizer + RNG states + curve to `DIR/ckpt.pt` every `--ckpt-every` steps
   (write to a temporary file, then rename); if `DIR/ckpt.pt` exists at start, continue from it; if
   `DIR/result.json` exists, exit at once. A resumed run must give the same numbers as an uninterrupted
   one (test this in `--local-smoke`).
   Memory: chunk the recursions (chunk size argument) so that the full G_train fits in 40 GB at chi = 4
   with gradients; print `torch.cuda.max_memory_allocated()`.
   `--local-smoke`: on the first 200,000 edges, 20 steps, for exact, uniform (B = 1024) and stratified
   (B = 1024), seed 0, output under `smoke/`; also run exact for 10 steps, stop, resume to 20 steps, and
   check that the result equals the uninterrupted run (print PASS/FAIL).
4. `axw_time.py` (do not run it here): times 3 exact steps on the full G_train at chi = 4 with gradients
   and prints s/step and peak memory; used first on Colab to plan the budget.
5. `REPORT.md`: what was implemented, every deviation, the test PASS/FAIL list, the smoke results, and
   anything the coordinator must know before running on Colab (memory, expected time per step).
