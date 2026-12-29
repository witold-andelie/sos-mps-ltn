# G4b — n-ary link prediction (partial; written by the coordinator)

The Grok run hit its 170-minute wall-clock limit (exit 124) before writing a report; part B
(cut entropy vs split loss) was not run. Its token use was not recorded (the result file was
empty). This file collects the results it left in `results/`.

Verification: `verify_g4b.py` parses the raw GETD files itself, builds its own filter and ranks
every candidate by scoring the full tuple with `score_true`. On JF17K-4 it reproduces the
agent's test metrics for form S and n-CP to 1e-11 (`verify_g4b.log`). The other rows were not
re-checked.

## Test MRR (filtered, one seed, hyper-parameters searched on JF17K-4 validation only)

| Dataset | form S | FormN | n-CP (ours) | MLP | n-CP (pub.) | GETD (pub.) |
|---|---|---|---|---|---|---|
| JF17K-3 | 0.299 | 0.288 | 0.677 | – | 0.700 | 0.732 |
| JF17K-4 | 0.335 | 0.307 | 0.779 | 0.686 | 0.787 | 0.810 |
| WikiPeople-3 | 0.126 | – | 0.287 | – | 0.330 | 0.373 |
| WikiPeople-4 | 0.106 | – | 0.093 | – | 0.265 | 0.386 |

Parameters (JF17K-4): form S 226 k (d = 32, d_r = 16, chi = 8, q = 2, m = 4), n-CP 1.67 M (rank 64),
MLP 440 k. Form S used 40–50 epochs; JF17K-3 needed about 100 s per epoch.

Split models (JF17K-3, form S, 15 epochs): cut 1 0.253, cut 2 0.215 (full model 0.299, 40 epochs).

## Statements

- Pipeline n-CP within 0.03 MRR of published on ≥ 3 of 4 datasets: **not met** (JF17K-3 −0.023 and
  JF17K-4 −0.008 met; WikiPeople-3 −0.043 and WikiPeople-4 −0.172 not met).
- Form S ≥ 90 % of GETD MRR on ≥ 2 of 4 datasets: **not met** (41 %, 41 %, 34 %, 27 %).
- Form S > FormN: met on the two datasets run (JF17K-3, JF17K-4), by 0.01–0.03.
- Form S > MLP: **not met** on JF17K-4 (0.335 vs 0.686); not run elsewhere.
- Part B correlations: not run.

## Reading

Form S reaches less than half of n-CP's MRR in the same pipeline, with 7× fewer parameters
and a bounded truth value. This agrees with G1: the operator form's capacity is limited by
the rank budget and is below an MLP at equal size. The non-negative MPS does slightly worse.
Whether the gap is a capacity, normalisation (unit-norm entity vectors) or training issue was
not tested. The WikiPeople n-CP numbers show the pipeline is not yet tuned for those sets.
