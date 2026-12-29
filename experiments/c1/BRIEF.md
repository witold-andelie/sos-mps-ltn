# Task C1: one-day go/no-go - matrix product state (MPS) models vs LSTM for remaining useful life on NASA C-MAPSS FD001

## Rules (read first)

- Work only inside the current directory, with relative paths. Never read or write anything
  outside it. Do not install anything (no pip). Do not use git.
- Python: always `py -3.13 -X utf8 <script>.py ...` (numpy, scipy, torch, matplotlib available;
  `import torch` works as is; do not add any DLL workaround; never use `py -I`).
- Another experiment is using the same machine. Hard limits for every process: GPU memory under
  1.5 GB (print `torch.cuda.max_memory_allocated()` at the end), host RAM under 2 GB,
  `torch.set_num_threads(4)`. Every single command must finish in under 30 minutes. Total time
  budget: 5 hours. Never start a process in the background and never kill processes.
- Network: only to obtain the dataset (step 0) and to open the pages of the published baseline
  papers you cite. No other downloads.
- Fixed seeds; every script writes its complete stdout to a `.log` file and results to JSON.
- No choice may use the test set. Choose everything on the validation split and write down what
  was tried. Report raw numbers; do not soften or explain away a bad result.

## Why this task exists

A paper idea: learn an MPS joint distribution over sensor windows and remaining useful life
(RUL), so that the same model gives an RUL estimate and, later, exact probabilities of temporal
logic formulas. This only makes sense if the MPS is not much worse than a standard LSTM at RUL.
This task decides that. A negative answer is a valid and useful result.

## Step 0: data

Download the C-MAPSS turbofan data (NASA Open Data Portal, "CMAPSS Jet Engine Simulated Data";
find the official download link) into `data/`. Use only `train_FD001.txt`, `test_FD001.txt`,
`RUL_FD001.txt`. Check and print: train 100 engines and 20,631 rows, test 100 engines and
13,096 rows, 100 RUL values, 26 columns (unit, cycle, 3 settings, 21 sensors). If any check
fails, stop and report. Write `data/SOURCE.md` with the URL, the date, the file sizes and the
SHA-256 of each file.

## Common protocol (all models)

- Sensors: the 14 non-constant sensors s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17,
  s20, s21; settings dropped. Min-max (or z) scaling fitted on the training engines only.
- Target: piecewise-linear RUL capped at 125 cycles.
- Windows: length 30, stride 1, on training engines (pad nothing; engines shorter than 30 in the
  test set: left-pad with the first row and say how many).
- Split: engines 1-80 train, 81-100 validation (engine-level). Model selection on validation
  RMSE. Then retrain the selected configuration on all 100 training engines with the selected
  number of epochs, and evaluate on the test set: the last window of each test engine against
  `RUL_FD001.txt` (true RUL capped at 125, and also uncapped; report both).
- Metrics: RMSE and the PHM08 score (s = exp(-d/13)-1 for d < 0, exp(d/10)-1 for d >= 0,
  d = predicted - true, summed). Three seeds per final model; report mean and standard deviation
  and every seed.

## Models

1. **LSTM** (baseline): two LSTM layers (try hidden 32/64 and 64/64), dropout, a small dense
   head; Adam; early stopping on validation. Also look up the published LSTM result on FD001 of
   Zheng et al., "Long Short-Term Memory Network for Remaining Useful Life Estimation" (IEEE
   ICPHM 2017) and one or two other published FD001 RMSEs, from pages you actually opened; give
   the URLs. If you cannot open a source, say so and do not quote the number.
2. **G-MPS (generative Born MPS, the model the paper needs)**: a normalized MPS joint
   `p(x, y) = |psi(x, y)|^2 / Z` over discrete variables. Inputs: average the 30-step window in 6
   blocks of 5 steps -> 6 x 14 = 84 values; discretize each into 10 quantile bins (bins fitted on
   training engines). Order of sites: time-block major, sensor minor. Target y: RUL in 25 bins of
   width 5 over [0, 125]. Site of y: try at the end of the chain and in the middle; choose on
   validation. Train by maximum likelihood of the joint (exact Z by contraction every step, or
   in a canonical form - your choice, but Z must be exact). Bond dimension chi in {8, 16, 32}
   (more only if time allows). Prediction: the conditional mean E[y | x] from the exact
   conditional distribution (bin centres); also report the median. Also report validation and
   test negative log-likelihood of the true y bin under p(y | x) and a simple calibration check
   (coverage of the central 80 % interval of p(y | x)).
3. **N-MPS (non-negative ablation)**: identical to G-MPS but with non-negative tensor entries
   and `p = psi / Z` (no square), i.e. an HMM-like tensor train. Same chi grid.
4. **D-MPS (discriminative reference)**: an MPS regressor on the same 84 discretized inputs (or a
   continuous local feature map, your choice, say which) with the output at one site, trained
   with MSE. This shows how much is lost by insisting on a joint model.

Before training anything, write `test_mps.py`: on a chain of 6 sites with local dimension 3 and
random tensors, check by brute-force enumeration that your Z, your joint and your conditional
p(y | x) are exact (both G-MPS and N-MPS), and print PASS / FAIL with the maximum error.

## Decision rule (state it in the report, then apply it)

Let R_LSTM and R_G be the mean test RMSE (capped truth) of the LSTM and of the best G-MPS
(chosen on validation). GO if R_G <= 1.15 * R_LSTM, otherwise NO-GO. Report also the same ratio
on validation, and the N-MPS and D-MPS numbers.

## Deliverables

`data/SOURCE.md`, `test_mps.py`, the training scripts, all logs and JSON, and `REPORT.md`: data
checks; what was tried on validation for each model; final table (model, chi / size, parameters,
val RMSE, test RMSE capped and uncapped mean +- std, PHM score, test NLL and 80 % coverage for
the generative models, training time); the published numbers with URLs; GO / NO-GO by the rule.
No conclusions about the paper beyond the rule.
