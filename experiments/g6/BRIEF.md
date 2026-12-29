# Task AML6: converged, multi-seed protocol for exact vs count-weighted sampled walk marginals

## Rules (read first)
- Work only inside the current directory; relative paths only. Never touch anything outside it.
- The ONLY shell commands you may run, typed exactly:
  - `py -3.13 -X utf8 g6_train.py --quick --mode exact --seed 0`
  - `py -3.13 -X utf8 g6_train.py --quick --mode exact --seed 1`
  - `py -3.13 -X utf8 g6_train.py --quick --mode sampled --S 8 --seed 0`
  - `py -3.13 -X utf8 g6_train.py --quick --mode sampled --S 8 --seed 1`
  - `py -3.13 -X utf8 g6_train.py --quick --mode norule --seed 0`
  - `py -3.13 -X utf8 g6_summary.py --selftest`
  - `py -3.13 -X utf8 g6_summary.py --quick`
  Anything else ends the run. Do NOT run full-size training: another job is using the GPU, and the
  coordinator runs the long jobs later. Do not measure or report timings from your quick runs.
- Time budget 90 minutes. `import torch` and CUDA work; keep GPU memory under 1.5 GB in quick mode.
  Host RAM: under 3 GB. `torch.set_num_threads(4)`. No DLL workaround.
- Do not change the behaviour of the verified reference code: `aml_walks.py`, `ref_g1_models.py`,
  `aml_baselines.py`, `g4a2_common.py`. `g4a2_train.py` is the previous training script (30 steps);
  copy it to `g6_train.py` and change only what this brief asks for. `prep/aml.npz` is the data.
- Report raw numbers; nothing chosen on the test split.

## Why
The paper's previous run stopped at step 30 while validation PR-AUC was still rising, with 2 seeds
for exact and sampled marginals. The claim to test: does the same model trained with exact walk
marginals and with count-weighted (ST, S = 8) sampled walk marginals reach the same test F1 and
PR-AUC after training has converged? Everything except the marginal computation must be identical.

## What g6_train.py must do (in addition to g4a2_train.py)
1. Arguments `--max-steps` (default 600), `--eval-every` (default 10), `--patience` (default 100
   steps: stop when validation PR-AUC has not improved for this many steps), `--lr` (default 1e-2),
   `--pos-weight` (default 100.0, the value chosen on validation in the previous run; do not
   re-select it), `--out` (results JSON path, default `results_g6_<mode>[_S<S>]_seed<seed>.json`),
   `--ckpt` (best-checkpoint path), and `--quick` (first 600,000 edges, max-steps 60,
   eval-every 5, patience 20).
2. Matched seeds: with the same `--seed`, the encoder and predicate initial parameters must be
   bit-identical across modes (exact, sampled, norule-encoder part). Initialise the model before any
   mode-specific random draw; use a separate `torch.Generator` seeded from `seed` for walk sampling.
   Print a hash (e.g. sum of squares of all initial parameters, 12 digits) so this can be checked.
3. Every step: training loss, step wall time (CUDA-synchronised). Every eval: validation loss,
   validation PR-AUC, validation F1 at its best threshold, eval wall time. Save the full curves in
   the results JSON.
4. Stop reason recorded: "patience" (converged by the criterion) or "max_steps".
5. At the best-validation checkpoint: test F1 (threshold chosen on validation), precision, recall,
   PR-AUC, ROC-AUC; for sampled mode, both with sampled and with exact test-time marginals (as in
   g4a2_train.py). Also total training wall time, mean step time excluding step 1, total eval time,
   one-off costs (index construction, walk counts) reported separately, peak GPU memory.
6. Keep all mode-specific logic of g4a2_train.py otherwise unchanged (features, encoder, FormS
   configuration, splits, graphs per split, S semantics).

## g6_summary.py
Reads all `results_g6_*.json` (or the quick ones with `--quick`) and writes `summary_g6.json` and
`summary_g6.md`:
- per mode: n seeds, mean and unbiased sample sd of test F1, PR-AUC, ROC-AUC, best step, stop
  reasons, mean step time, total train time;
- paired over seeds present in both: exact minus sampled differences of test F1 and PR-AUC per seed,
  their mean, sd, and a 95 % t confidence interval (scipy.stats.t);
- `curves_g6.csv`: mode, seed, step, train loss, val PR-AUC (for figures).
`--selftest` runs on synthetic JSON files it creates in a temporary subfolder of the current
directory and checks the statistics against hand-computed values; delete that subfolder after.

## Report
`REPORT.md`: what changed relative to g4a2_train.py (with line references), the evidence that
initial parameters match across modes (the hashes from the quick runs), the quick-run results
(numbers only, no timings), and the exact command lines the coordinator should run for the full
protocol (5 seeds x exact, sampled S = 8, norule).
