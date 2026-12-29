# AML6 report: converged exact vs count-weighted sampled walk marginals

`g6_train.py` is a copy of `g4a2_train.py` with the protocol below. Reference modules (`aml_walks.py`, `ref_g1_models.py`, `aml_baselines.py`, `g4a2_common.py`) are unchanged. `pos_weight=100.0` is the value chosen on validation in G4a2; it is not re-selected.

## What changed relative to `g4a2_train.py`

Training loop, batching, FormS, encoder, splits, graphs per split, and sampled `S` semantics are the same as G4a2 (`make_batch_indices`, `forward_backward` / `compute_sampled_ab_for_chunk`, `predict_split_*`, `eval_test_metrics`).

1. **CLI and budgets** (`g6_train.py` 440–466; replaces `g4a2_train.py` 380–386 and the `--quick` pos-weight grid / full-data timing probe at 405–461). New flags: `--max-steps` (default 600), `--eval-every` (10), `--patience` (100 steps without a validation PR-AUC improvement), `--lr` (1e-2), `--pos-weight` (100.0), `--out`, `--ckpt`. `--quick` uses the first 600,000 edges, `max_steps=60`, `eval_every=5`, `patience=20`. Default JSON is `results_g6_<mode>[_S<S>]_seed<seed>.json` (with a `quick_` infix under `--quick`).

2. **Matched initialisation** (`g6_train.py` 57–62, 120–138 vs `g4a2_train.py` 109–110, which built the model *after* the walk index/sampler). After `set_all_seeds(seed)`, a `WalkClassifier(mode="exact")` is constructed *before* any index, sampler, or walk draw. Exact and sampled train that object (`model.mode` set to the requested mode). Norule consumes the same encoder + FormS initialisers, then builds its smaller head. Two hashes are printed (sum of squares, 12 digits): `init_hash` over encoder+FormS+walk-head, `encoder_pred_hash` over encoder+FormS only. Walk sampling still uses a separate `torch.Generator` seeded from `(seed, step)` (`g6_train.py` 207, same formula as `g4a2_train.py` 145).

3. **Curves** (`g6_train.py` 237, 251–267 vs `g4a2_train.py` 187–189). Every step records train loss and CUDA-synchronised step wall time. Every eval records validation loss (BCE with `pos_weight`), validation PR-AUC, validation F1 at its best threshold (`find_best_f1_threshold`), and eval wall time.

4. **Early stop** (`g6_train.py` 178, 279–281). `stop_reason` is `"patience"` if `step - best_step >= patience` at an eval, otherwise `"max_steps"`.

5. **Checkpoint test metrics and accounting** (`g6_train.py` 311–399 vs `g4a2_train.py` 224–314). Best-validation checkpoint is restored; test F1 uses the validation-chosen threshold; sampled mode still reports both sampled and exact test-time marginals. JSON also stores total train-loop time, mean step time excluding step 1 (392–393; G4a2 line 300 averaged all steps), total eval time, one-off index / walk-count / sampler / test-index costs (150–165), and peak GPU memory.

`g6_summary.py` is new: it reads `results_g6_*.json` (or `results_g6_quick_*` with `--quick`), writes `summary_g6.json`, `summary_g6.md`, and `curves_g6.csv`, and `--selftest` checks mean / unbiased sd / 95% t CI against hand-computed values.

## Initial-parameter hashes (quick runs)

Printed `init_hash` / `encoder_pred_hash` (sum of squares of the shared encoder+FormS+walk-head / encoder+FormS).

| seed | mode | init_hash | encoder_pred_hash |
| ---: | --- | --- | --- |
| 0 | exact | 3.946209642910e+01 | 3.915279938335e+01 |
| 0 | sampled S=8 | 3.946209642910e+01 | 3.915279938335e+01 |
| 0 | norule | 3.946209642910e+01 | 3.915279938335e+01 |
| 1 | exact | 3.624279819221e+01 | 3.595301150415e+01 |
| 1 | sampled S=8 | 3.624279819221e+01 | 3.595301150415e+01 |

Same seed ⇒ bit-identical encoder and predicate initialisers across all three modes. Exact and sampled also share the walk-mode head initialisers (`init_hash` matches). Seed 0 and seed 1 differ, as required.

## Quick-run results (600,000-edge prefix; no timings)

Protocol: `max_steps=60`, `eval_every=5`, `patience=20`, `lr=1e-2`, `pos_weight=100.0`. Data: E=600,000; train=360,000 (29 positives); val=120,000; test=120,000. Validation PR-AUC rose at every eval through step 60 in every run, so every run stopped with `stop_reason=max_steps` and `best_step=60`. These prefix numbers are a protocol smoke test; they are not a converged full-data comparison.

### Exact

| seed | best val PR-AUC | best val F1 | test F1 | precision | recall | PR-AUC | ROC-AUC | stop |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0.0007274419259800638 | 0.012738853503184714 | 0.008658008658008658 | 0.005376344086021506 | 0.022222222222222223 | 0.022840824036738823 | 0.6850274408458727 | max_steps |
| 1 | 0.000828874729299163 | 0.014285714285714285 | 0.01015228426395939 | 0.006578947368421052 | 0.022222222222222223 | 0.022982343595722418 | 0.7027152774883174 | max_steps |

Thresholds (chosen on validation): seed 0 = 0.16251684725284576; seed 1 = 0.2290404736995697.

### Sampled, S=8 (test-time exact marginals, then sampled marginals)

| seed | eval | best val PR-AUC | test F1 | precision | recall | PR-AUC | ROC-AUC |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | exact | 0.0007314413657987747 | 0.008849557522123894 | 0.0055248618784530384 | 0.022222222222222223 | 0.022837083046179943 | 0.6848864620528995 |
| 0 | sampled | (same run) | 0.008849557522123894 | 0.0055248618784530384 | 0.022222222222222223 | 0.02283718240335493 | 0.6849324978348362 |
| 1 | exact | 0.0008216219604968685 | 0.00980392156862745 | 0.006289308176100629 | 0.022222222222222223 | 0.011859036520101134 | 0.7008976514341025 |
| 1 | sampled | (same run) | 0.009852216748768473 | 0.006329113924050633 | 0.022222222222222223 | 0.011858937065130241 | 0.7007863133860384 |

Both seeds: `stop_reason=max_steps`, `best_step=60`. Seed 0 threshold (val, both evals) = 0.1628042757511139. Seed 1 sampled-eval threshold = 0.22857312858104706.

### Norule

| seed | best val PR-AUC | best val F1 | test F1 | precision | recall | PR-AUC | ROC-AUC | stop |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0.0014256143551300523 | 0.005376344086021506 | 0.0023635803103483712 | 0.0011845290209610134 | 0.5111111111111111 | 0.001708775624907656 | 0.7761163213983021 | max_steps |

Threshold (validation) = 0.14325787127017975.

### Paired exact minus sampled (test-time exact marginals)

| seed | F1 exact | F1 sampled | F1 diff | PR-AUC exact | PR-AUC sampled | PR-AUC diff |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.008658008658008658 | 0.008849557522123894 | −0.00019154886411523568 | 0.022840824036738823 | 0.022837083046179943 | 0.000003740990558880053 |
| 1 | 0.01015228426395939 | 0.00980392156862745 | 0.0003483626953319392 | 0.022982343595722418 | 0.011859036520101134 | 0.011123307075621284 |

F1 diff mean 0.00007840691560835177, unbiased sd 0.00038177512492610114, 95% t CI [−0.0033517064913427146, 0.003508520322559418]. PR-AUC diff mean 0.005563524033090082, unbiased sd 0.007862720582599576, 95% t CI [−0.06508021759545472, 0.0762072656616349]. n=2, so the interval is wide.

`g6_summary.py --selftest` passed. `g6_summary.py --quick` wrote `summary_g6.json`, `summary_g6.md`, and `curves_g6.csv`.

## Full protocol for the coordinator

Five seeds `{0,1,2,3,4}` × exact, sampled S=8, and norule (15 jobs). Defaults: 600 steps, eval every 10, patience 100, lr 1e-2, pos_weight 100.0, full `prep/aml.npz`. Then summarise without `--quick`.

```
py -3.13 -X utf8 g6_train.py --mode exact --seed 0
py -3.13 -X utf8 g6_train.py --mode exact --seed 1
py -3.13 -X utf8 g6_train.py --mode exact --seed 2
py -3.13 -X utf8 g6_train.py --mode exact --seed 3
py -3.13 -X utf8 g6_train.py --mode exact --seed 4
py -3.13 -X utf8 g6_train.py --mode sampled --S 8 --seed 0
py -3.13 -X utf8 g6_train.py --mode sampled --S 8 --seed 1
py -3.13 -X utf8 g6_train.py --mode sampled --S 8 --seed 2
py -3.13 -X utf8 g6_train.py --mode sampled --S 8 --seed 3
py -3.13 -X utf8 g6_train.py --mode sampled --S 8 --seed 4
py -3.13 -X utf8 g6_train.py --mode norule --seed 0
py -3.13 -X utf8 g6_train.py --mode norule --seed 1
py -3.13 -X utf8 g6_train.py --mode norule --seed 2
py -3.13 -X utf8 g6_train.py --mode norule --seed 3
py -3.13 -X utf8 g6_train.py --mode norule --seed 4
py -3.13 -X utf8 g6_summary.py
```

Outputs: `results_g6_exact_seed{0-4}.json`, `results_g6_sampled_S8_seed{0-4}.json`, `results_g6_norule_seed{0-4}.json`, checkpoints under `ckpt/best_g6_*.pt`, then `summary_g6.json`, `summary_g6.md`, `curves_g6.csv`.
