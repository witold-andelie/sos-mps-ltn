# G6: exact vs sampled walk marginals on AML, trained to convergence (5 matched seeds)

This experiment supports the paper's appendix on laundering classifiers with walk marginals as inputs (one of the
tasks on which exact quantification brought no gain). It replaces the 30-step comparison in `../g4a2/`, including
its block on gradient-boosted trees.

## Protocol

- Data: IBM AML HI-Small, temporal 3-walks with window D = 1,440 (prepared by `../g4a/aml_prep.py`,
  see `../../data/SOURCES.md`).
- Three modes: `exact` (exact walk quantification), `sampled` (straight-through sampled marginals,
  S = 8), `norule` (no rule term).
- Seeds 0 to 4. For each seed, `exact` and `sampled` start from the same initial parameters
  (`init_hash` in the results), and all modes see the same negative batches.
- At most 600 steps, validation every 10 steps, stop when the best validation PR-AUC is 100 steps old; the best-validation
  checkpoint is restored and the decision threshold is chosen by validation F1.
- `sampled` is validated with sampled marginals; test metrics use exact marginals
  (`exact_eval`); the sampled-at-test metrics are reported separately.

## Results (from `summary_g6.md`)

| Mode | Test F1 | Test PR-AUC | Mean step time (s) |
|---|---|---|---|
| exact | 0.0774 ± 0.0097 | 0.0459 ± 0.0049 | 37.9 |
| sampled S = 8 | 0.0825 ± 0.0102 | 0.0510 ± 0.0063 | 0.457 |
| no rule | 0.0657 ± 0.0008 | 0.0274 ± 0.0003 | 0.029 |

This is a negative result for exact quantification as a training signal: the exact runs do not train a
better classifier than the sampled runs (paired PR-AUC difference exact − sampled is negative), at
72.2 times the median step time. Both rule modes beat the no-rule baseline on PR-AUC. Seed 2 reached the
600-step limit in both rule modes and has a much lower validation PR-AUC; it is kept in all averages.
The paired confidence intervals are in `summary_g6.json`.

## Files

| File | What it is |
|---|---|
| `g6_train.py` | training and evaluation of one run (`--mode`, `--seed`, `--S`, protocol flags) |
| `g4a2_common.py`, `aml_walks.py`, `aml_baselines.py`, `ref_g1_models.py` | shared code, identical copies of the files in `../g4a2/` |
| `run_all.sh`, `run_all.log` | the 15 runs in the order they were executed, with start and end times |
| `g6_summary.py`, `summary_g6.md`, `summary_g6.json`, `summary.out` | aggregation, paired differences and confidence intervals |
| `curves_g6.csv` | training and validation curves of all runs |
| `results_g6_<mode>_seed<s>.json` | per-run results: settings, curves, test metrics, timings |
| `g6_train_<mode>_seed<s>.log` | per-run console log |
| `ckpt/best_g6_<mode>_seed<s>.pt` | best-validation parameters of each run (2 to 14 KB each) |
| `g6_gbt.py`, `results_g6_gbt.json`, `summary_g6_gbt.{md,json}`, `g6_gbt.log` | gradient-boosted trees (B2, B3, B5, B6) with walk marginals of the converged predicates, 5 predicate seeds x 3 GBT seeds |
| `g6_gbt_sens.py`, `results_g6_gbt_sens_{logloss,prauc,full}.json`, `summary_g6_gbt_sens_*.{md,json}`, `g6_gbt_sens.log` | the same boosters truncated by three stopping rules (validation log loss = main protocol, validation PR-AUC, all 300 trees) |
| `aborted_g6_train_exact_seed3_20261115.log` | first attempt of exact seed 3, interrupted at step 145; no results file was written and the run was restarted from scratch with the same seed (see `run_all.log`). Not used. |
| `BRIEF.md`, `REPORT.md` | the task description given to the sub-agent that wrote the code, and its report |

Not included: `prep/aml.npz` (213 MB, rebuilt by `../g4a/aml_prep.py`), the smoke-test runs
(`--quick`), and `run_*.out` files that are byte-identical copies of the per-run logs.

## Reproduce

```bash
# 1. build prep/aml.npz with ../g4a/aml_prep.py and copy (or link) its prep/ folder here
# 2. all 15 runs and the summary (one GPU job at a time; the exact runs take 3 to 6 hours each)
bash run_all.sh
# or a single run
python g6_train.py --mode exact --seed 0
python g6_summary.py
```

The runs used Python 3.13 with PyTorch on an NVIDIA RTX 4060 Laptop GPU (8 GB). Local absolute paths
were removed from `run_all.sh` and `run_all.log`.

## GBT with the converged predicates

Under the main stopping rule (validation log loss) walk marginals change GBT test F1 by less than the spread; the sign of that change depends on the stopping rule (paired B5 - B2 F1 from -0.013 with validation PR-AUC stopping to +0.044 with all 300 trees). Exact and sampled marginals show no detectable difference under any rule (B5 - B6 intervals include 0). GBT is unstable on this temporal split: validation PR-AUC stopping keeps one tree in 30 of 36 fits. B2 and B3 reproduce `../g4a2/results_gbt.json` exactly.

```bash
python g6_gbt.py && python g6_gbt.py --summary          # about 30 minutes
python g6_gbt_sens.py && python g6_gbt_sens.py --summary    # about 45 minutes
```
