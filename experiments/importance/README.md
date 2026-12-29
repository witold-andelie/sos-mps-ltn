# Importance sampling, a falling learning rate, and the walks on which all premises hold

Two clauses on the AML training graph with `p = 6`:

- two premises, `Susp(e1) ∧ Susp(e3) → Susp(e2)`, on 27,440,166 walks;
- four premises, `Susp(e1) ∧ Susp(e2) ∧ Susp(e4) ∧ Susp(e5) → Susp(e3)`, on 55,587,346 walks.

Network, labels, optimizer, initial parameters and seeds are those of `../fragment`, and every training takes as long as 5,000 exact
steps. These runs were added after the other results were known. Their design and the rules for reading them were fixed before the
first run (`DESIGN.md`); `RESULTS.md` reads the results by these rules. All 44 runs are listed, none failed and none was left out.

## Method

Half of the 1,024 walks of a batch are drawn uniformly, the other half in proportion to their violation under the network of the last
refresh. The recursion that sums over all walks also gives these probabilities (`walks_by_weight.py`). It runs at every tenth step.
Weights keep the batch mean unbiased, also between two refreshes, and no weight exceeds 2.

## Results in short

Intervals are 95 % t intervals of paired differences over five seeds. "Violation" is `1 - Sat` of the whole theory (the clause and two
sentences on labeled transfers).

| Question | Result | File |
|---|---|---|
| Does the sampler draw with the right probabilities? | equal to enumeration to within 2.3e-14 on 19 small graphs | `test_sampler.out` |
| Is the weighted batch mean correct with an old proposal? | average of 400 batch means within 0.2 % and two standard errors of the exact mean, proposals up to 100 steps old | `final_runs_check.out` |
| What does a step cost? | 7.2 ms with four premises and 6.3 ms with two, against 71.4 ms and 51.6 ms for an exact step | `cost.json` |
| Four premises, constant learning rate | kept up with exact training: violation -7 % [-29, 14]. After a tenth of the time it was already at 0.123, against 0.122 for exact training at the end | `summary.out`, `extra_numbers.md` |
| Two premises, constant learning rate | fell behind exact training: violation +16 % [7, 24] | `summary.out` |
| Four premises, learning rate falling to zero | against exact training with the same schedule: moving average with 1,048,576 walks +20 % [7, 32], with 65,536 walks +10 % [-10, 30], importance sampling -19 % [-38, -0.5]; on a logarithmic scale the last interval includes zero, -0.23 [-0.48, 0.02] | `summary.out` |
| Is the clause satisfied only because its premises fail? | not with four premises: after exact training all premises hold on 911 walks (true labels: 980), and the conclusion holds on 96 % of them. After batches of equal cost the share is 82 % (single) and 76 % (moving average), after training on the labels alone 35 % of 151 walks. With two premises the share is only 6 % of 7,881 walks (true labels: 61 % of 587) | `tables.out` |
| What does importance sampling lose? | fewer walks on which all premises hold: 240 at the constant and 280 at the falling learning rate, against 911 and 1,438 after exact training | `tables.out` |
| Do these walks agree with the true labels? | partly with four premises: 58 % [39, 77] of the walks found after exact training are among the 980 of the true labels, and they cover 51 % [39, 63] of the 980. Hardly with two: 3 % [2, 4] are among the 587, and they cover 36 % [22, 51] of the 587. All four are means of the shares in the five runs | `true_premises.out` |
| Does the threshold of 0.5 matter? | no: at 0.3 and 0.7, and with the product of the premises as a weight, the share is higher after exact training than after batches of equal cost as well | `thresholds.json` |
| Does it matter which of several exact runs with the same seed is used? | no: with importance sampling at the constant rate the interval includes zero in all 32 choices (four premises) and excludes it in all 108 (two premises) | `repeats_new.out` |
| Are the final values correct? | recomputed from the saved networks by listing every walk, without the recursion; largest difference 1.1e-16 | `verify_final.out` |

## Files

| File | What it is |
|---|---|
| `DESIGN.md`, `RESULTS.md` | design and rules, fixed before the runs; results read by these rules |
| `walks_by_weight.py`, `test_sampler.py` | drawing walks in proportion to a product of weights, and its test against enumeration (CPU) |
| `final_runs.py` | check, cost, pilot (seed 100, not evaluated) and the runs A, B, C; `final_runs.out`, `final_runs_check.out`, `cost.json`, `results.json` |
| `store_exact.py` | the same values for the saved exact networks and the networks trained on the labels alone: `exact_stored.json`, `labels_stored.json` |
| `summary.py`, `extra_numbers.py` | paired comparisons at the end and at a tenth of the time |
| `activation.py`, `activation2.py` | walks on which all premises hold, for the networks of `../fragment`; `activation2.py` also times the clause in single and double precision |
| `thresholds.py`, `true_premises.py` | the same count at other thresholds, and its agreement with the true labels |
| `tables.py` | prints the rows of the two tables of the paper that these runs feed |
| `repeats_new.py`, `verify_final.py` | dependence on the recorded exact run; recomputation of all final values by listing every walk |
| `nets/` | the 44 networks at the end of training |

## How to run

The scripts read the data from `../axw/prep/aml.npz` (see `../../data/SOURCES.md`), the programs in `../fragment`, and the saved networks
in `../fragment/ckpt` and `../../work/longclause`.

```
python test_sampler.py ; python tables.py ; python summary.py ; python extra_numbers.py ; python repeats_new.py      # CPU, from the stored results
python final_runs.py check ; python final_runs.py cost                                                               # 8 GB GPU
python final_runs.py pilot ; python final_runs.py B ; python final_runs.py A ; python final_runs.py C                 # 44 runs, 4.9 h; finished runs are kept
python store_exact.py ; python thresholds.py ; python true_premises.py ; python activation.py ; python verify_final.py  # saved networks only
```
