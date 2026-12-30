# Exact Quantification in Logic Tensor Networks

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)
![PyTorch 2.12](https://img.shields.io/badge/PyTorch-2.12-ee4c2c.svg)
![Status](https://img.shields.io/badge/paper-submitted-lightgrey.svg)

Code, experiment logs and result files for the paper

> **Exact Quantification in Logic Tensor Networks: Which Sentences, at What Cost, and When Sampling Suffices**
> Wentao Ma, Czech University of Life Sciences Prague, and Shuyang Yu, University of Innsbruck.
> Manuscript submitted to the *International Journal of Approximate Reasoning*.

**Development history.** This repository is a clean release, made on 29 December 2026 for the submission, so its own history
is short. The work has been recorded since 13 November 2026 in
[sos-mps-ltn-archive](https://github.com/witold-andelie/sos-mps-ltn-archive) (27 commits, the last on 27 December 2026). All
913 files of its last state are contained here, 904 of them unchanged. The final trainings of 28 December 2026
(`experiments/importance`), the saved networks (`work/longclause`, `experiments/fragment/ckpt`) and some smaller checks
(in `fragment`, `symmetric`, `qalg`, `g1` and `g5`) were added with this release.

Logic Tensor Networks (LTN) turn logical sentences into training objectives. A predicate is a neural network with truth
values in [0, 1], and a quantified sentence is scored by a generalized mean with exponent `p` over **all** its
groundings. The number of groundings multiplies with every variable, so quantifiers are usually evaluated on random
batches. This repository answers three questions about that practice:

1. **Which sentences** can be evaluated exactly, value and gradient, without listing their groundings?
2. **At what cost**, and what does the cost depend on?
3. **When is a batch good enough**, and when is exact evaluation better?

<p align="center"><img src="docs/figures/framework.png" width="820" alt="Object-process diagram of the framework: a theory and a domain enter the evaluation of a quantifier; the sentence is compiled to a matrix-product form, which gives the exact value and the effective share of violated groundings; the effective share decides between a batch and exact evaluation; the truth value with its gradient updates the predicates"><br>
<em>The framework as an object-process diagram: rectangles are objects, ellipses are processes. Section numbers refer to the
paper.</em></p>

## Short answers

- **Scope.** Every quantifier-free formula built with the product connectives is covered, for both quantifiers and every
  positive integer `p`, if each atom is unary (any neural network) or has a matrix-product form. Clauses over unary
  atoms are covered for every real `p >= 1`, and so is their largest violation. Guards that a finite automaton can check
  and nested quantifiers are covered as well. The minimum and the Łukasiewicz conjunction are not: no state of fixed
  size exists for them.
- **Cost.** Linear in the number of elements and related pairs (for temporal walks, in the number of edges) and
  independent of the number of groundings. What drives the cost is the state passed from one variable to the next: one
  number for a clause over unary atoms, a larger state for relations. For a relation in operator form with bond dimension
  `χ` it grows as `χ^(2p)`.
- **Sampling.** For `p > 1` a batch under-reports the violation. By how much is decided by `B * s_eff`, the effective
  number of violated groundings in a batch of size `B`. Let `B_eq` be the batch whose training step costs as much as an
  exact step. If `B_eq * s_eff` is well above 10, a cheaper batch is enough. Down to about 2, a batch with a moving average
  of the batch means can be enough. Below that we recommend exact evaluation, or importance sampling that runs the exact
  recursion at every tenth step. On a clause with four premises it kept up with exact training with steps ten times cheaper,
  though the premises of the clause then held on fewer walks.
- **What it does not buy.** Exact quantification gives a higher truth value of the quantified sentence itself. We found
  no task on which better satisfaction improved accuracy, for example in the detection of money laundering.

<p align="center"><img src="docs/figures/overview.png" width="760" alt="From a quantified sentence to its truth value: every part of the sentence has small dimensions, the violation of one grounding is a product of small matrices, and the sum over all groundings follows from one pass over the domain or is estimated from a batch"></p>

## Which sentences are covered

| Sentence | Exponent `p` | Values passed per element |
|---|---|---|
| clause over unary atoms, e.g. `Susp(e1) ∧ Susp(e3) → Susp(e2)` | every real `p >= 1`, and the maximum | 1 |
| any formula with `n` unary atoms | integer | `(p + 1)^n` |
| clause with one relation of state size `r` in the antecedent | integer | `r^p` |
| clause with one relation of state size `r` in the consequent | integer | `1 + r + ... + r^p` |
| any formula with `n` atoms in matrix-product form | integer | product of `1 + r_i + ... + r_i^p` over the atoms |
| the same with a guard that a finite automaton checks | as above | times the number of live states (2 for "contains a marked element") |
| nested quantifiers, e.g. `Susp(e1) → ∃(e2, e3). P(e1, e2, e3)` | as above | as for the inner sentence, plus a backward pass |
| **not covered:** minimum or Łukasiewicz conjunction | | at least the size of the domain |
| **not covered:** a network that reads all arguments jointly | | all truth values are needed |

A relation in operator form ("Form S", bond dimension `χ`) has `r = χ²`. The groundings may be a Cartesian product, the
walks of a graph, or the time-ordered walks of a temporal graph. Statements and proofs are in
[`experiments/fragment/fragment_math.md`](experiments/fragment/fragment_math.md).

Many of the values in the state of a relation coincide. `C(r + p, p)` distinct ones are enough, for Form S with
`r = χ(χ + 1)/2`. With `χ = 4` and `p = 1, 2, 3` these are 11, 66 and 286 values instead of 17, 273 and 4,369
([`experiments/symmetric`](experiments/symmetric/README.md)).

## Which evaluation to use

The first row that applies decides. Every row after the first one assumes that the sentence itself has to hold.

| Situation in training | Evaluation | Why |
|---|---|---|
| only the mean truth value of all sentences counts, and the sentence is costly | leave it out or add it late | lower violation of the whole theory in the same time |
| fewer than about a million groundings | enumeration | faster than the recursion |
| the violation lies inside a known rare guard | half of the batch drawn from the guard | within 0.022 of exact training on 27 million walks, at about 1/1,400 of the time per step |
| a relation whose state does not fit into memory | batch | for `χ = 4`, `p = 2` the training graph needs 12.6 GB, with the symmetric state 4.3 GB |
| `p = 1` | one batch | unbiased; no loss detected |
| `p > 1`, a batch cheaper than an exact step has `B * s_eff >= 10` | one batch | misses at most 5 % (`p = 2`) or 8.3 % (`p = 6`) of the violation |
| `p > 1`, a batch cheaper than an exact step has `B * s_eff >= 2` | batch with a moving average | kept up with exact training in both settings tried (`B * s_eff` of 1.6 and 7.4) |
| `p > 1`, `B_eq * s_eff` is smaller | exact, or importance sampling | less violation than one batch of equal cost on the clause with four premises |

For a trained model the exact value takes 0.01 to 0.7 s for 27 million walks, so there is no reason to estimate it. The
break-even batch `B_eq` depends on the hardware; the numbers here are for an RTX 4060 Laptop GPU.

## What the experiments show

Intervals are 95 % t intervals of paired differences over five seeds unless stated otherwise. AML is the IBM
anti-money-laundering graph HI-Small (5,078,345 transfers; 3,047,007 in the training graph).

| Question | Finding | Folder |
|---|---|---|
| Does the construction equal enumeration? | Yes, in 391 random sentences (formulas, guarded sentences, clauses, nested quantifiers) to 1.6e-14 in values and 3.4e-14 in gradients (relative). Of 176 deliberate errors, 175 were detected. | `fragment` |
| What does an exact value with its gradient cost? | Clause: 0.032 s for 27,440,166 walks, and 0.069 s for 21,731,249,007 walks of length five on the whole graph. A ternary Form S atom: 2.0 s and 7.5 s. Below about a million walks enumeration is faster. | `fragment`, `g4a` |
| What limits it? | The memory for the state: with `p = 2`, a Form S atom with `χ = 4` passes 273 values per edge, and the training graph does not fit into 8 GB. With the 66 distinct values the gradient takes 6.4 s and 4.3 GB. | `fragment`, `p2w`, `symmetric` |
| What does a sampled batch lose after equal steps? | For `p > 1`, 22 % to 90 % more violation if `B * s_eff < 1`, 3 % to 32 % between 1 and 10, and less than 10 % above. For `p = 1`, nothing detectable. | `fragment`, `p2b`, `axw` |
| And at equal time? | Clause with two premises and a rare synthetic guard: batches with `B * s_eff` of 7.4 and 1.6 and a moving average keep up. Clause with four premises on 55,587,346 walks: exact training ends with a lower mean violation than every batch. A batch as expensive as an exact step ends 15 % [5, 26] above it, and 18 % [-3, 38] with the moving average. | `fragment` |
| Does importance sampling close the gap? | On the clause with four premises it kept up with exact training: violation -7 % [-29, 14], with 7.2 ms per step against 71.4 ms. On the clause with two premises, where a batch is enough, it fell behind: +16 % [7, 24]. | `importance` |
| Does the learning rate matter? | With a rate that falls to zero (four premises), batches as expensive as an exact step end 20 % [7, 32] above exact training with the moving average, batches of 65,536 walks 10 % [-10, 30] above it, and importance sampling 19 % [0.5, 38] below it. On a logarithmic scale the last interval includes zero. | `importance` |
| Does the clause hold only because its premises fail? | Not with four premises: after exact training all premises hold on 911 walks (true labels: 980), and the conclusion holds on 96 % of them, against 82 % and 76 % after batches of equal cost. 58 % of these walks are among the 980, and they cover 51 % of the 980. With two premises the conclusion holds on 6 % of such walks only (true labels: 61 %); 3 % of them are among the 587 walks of the true labels, and they cover 36 % of the 587. | `importance` |
| What if the guard is known? | Drawing half of the batch from the guard comes within 0.022 [0.002, 0.042] of exact training on AML and within 0.006 on synthetic domains; uniform batches of 1,024 lose the guarded sentence. | `axw`, `p2b` |
| What if the clause is left out and the time goes to the labels? | The violation of the whole theory ends lower without the clause: 14 % [6, 21] with four premises and 8 % [1, 15] with two (ten seeds). The clause itself holds better with exact training, by 0.072 [0.055, 0.089] and 0.079 [0.049, 0.109], at the price of a less good fit to the labeled laundering transfers. | `fragment` |
| Is the operator form needed? | On a theory without a trivial model, the simpler squared amplitude (Form P) stays at a satisfaction of 0.61 to 0.67, while Form S reaches 0.90 to 0.98 and generalizes to unseen entities. | `g1d`, `g1`, `g1c` |
| Does higher satisfaction give better detection? | No. All detectors stay far below published graph neural networks, also after 5,000 exact steps. | `fragment`, `axw` |
| Other tasks without a gain | Walk marginals as inputs of classifiers, link prediction in four knowledge graphs, memorization of random triples, training with few labels. | `g6`, `g4b`, `g1`, `g1b` |

<p align="center">
<img src="docs/figures/cost.png" width="760" alt="Time for one exact value with its gradient is flat in the number of walks, while enumeration grows with it"><br>
<em>Time for one exact value with its gradient against the number of temporal walks: (a) a clause over unary atoms, p = 2; (b) a ternary Form S atom, p = 1. Filled marks: training graph; open marks: whole graph.</em>
</p>
<p align="center">
<img src="docs/figures/equal_time.png" width="760" alt="Violation against training time for exact and sampled quantifiers in three settings"><br>
<em>Violation (exact value, mean over five seeds) against training time; lower is better. In (a) and (b) the largest batches with a moving average keep up with exact training; in (c) no batch does. Dotted lines: training on the labels alone.</em>
</p>

## Installation

```bash
git clone https://github.com/witold-andelie/sos-mps-ltn.git
cd sos-mps-ltn
python -m pip install -r requirements.txt     # numpy, scipy, torch, scikit-learn (versions used: see the file)
```

Python 3.13 was used throughout. The tests of the general result run on a CPU in about a minute. The AML experiments
need a CUDA GPU: 8 GB is enough for all of them except `axw`, which needs about 13 GB (an NVIDIA L4 on Google Colab was
used).

A first check that everything works:

```bash
cd experiments/fragment
python test_fragment.py        # 391 random sentences against enumeration
python test_mutations.py       # deliberate errors that the comparison has to detect
```

## Data

The raw data are not in the repository. `data/SOURCES.md` lists sources and licences, `data/MANIFEST.tsv` the file
sizes and SHA-256 checksums, and `data/_download_scripts/` the download scripts.

| Data set | Source | Licence | Used in |
|---|---|---|---|
| IBM AML HI-Small (5,078,345 transfers) | Kaggle, `ealtman2019/ibm-transactions-for-anti-money-laundering-aml` | CDLA-Sharing-1.0 | `fragment`, `importance`, `symmetric`, `g4a`, `g5`, `g6`, `p2w`, `axw` |
| JF17K-3/4, WikiPeople-3/4 (GETD splits) | GETD release (Liu et al., 2020) | MIT (GETD release) | `g4b` |
| NASA C-MAPSS FD001 | NASA Open Data Portal, "CMAPSS Jet Engine Simulated Data" | see `data/cmapss/SOURCE.md` | `c1` (side study) |

Preprocessing: `experiments/g4a/aml_prep.py` builds `prep/aml.npz` (213 MB). Copy it into the `prep/` folder of `g5`,
`g6`, `p2w` and `axw`; `fragment`, `importance` and `symmetric` read the copy in `axw/prep/`.
`experiments/g4b/kg_prep.py --data_dir ../../data/nary_fixed --out_dir prep` builds the knowledge-graph arrays. All
synthetic data are generated by the scripts from fixed seeds.

## Reproducing the paper

Run each script from its own folder (`cd experiments/<folder>`). Each folder has a `README.md` or `REPORT.md` with the
exact settings, the logs of the runs that produced the paper's numbers, and the result files (`results*.json`). For
`fragment`, the times of the training studies are the training times summed over all runs.

| Part of the paper | Folder | Commands | Hardware (measured time) |
|---|---|---|---|
| Tests of the general result, the sampling bounds and the statements on predicates | `fragment` | `python test_fragment.py`, `test_mutations.py`, `test_numerics.py`, `test_containment.py`, `test_sampling_law.py`, `test_batch_size.py`, `test_predicates.py`, `ltn_examples.py` | CPU (about 1 min in total) |
| Cost of five kinds of sentences; cost against the number of walks | `fragment` | `python aml_sentences.py`, `aml_crossover.py`, `aml_fullgraph.py`, `aml_chi.py` | 8 GB GPU (about 30 min) |
| Reported violation and training against `B * s_eff`, equal steps | `fragment` | `python aml_clause_train.py`, `clause_summary.py`, `kappa_law.py` | 8 GB GPU |
| Equal training time: guard, clause with two premises | `fragment` | `python equal_time.py`, `equal_time_summary.py`, `long_time.py`, `long_time_weights.py` | 8 GB GPU (1.2 h, 1.8 h and 1.7 h) |
| Equal training time: clause with four premises | `fragment` | `python long_clause.py --check`, `--cost`, no option, `--summary`; `python small_batch.py ...` | 8 GB GPU (3.8 h and about 15 min) |
| The same time without the clause; divided time; ten seeds | `fragment` | `python no_clause_equal_time.py`, `labels_first.py ...`, `more_seeds.py` | 8 GB GPU (0.8 h, 2.2 h and 0.7 h) |
| Shifted objective against noisy gradients | `fragment` | `python shift_noise.py --check`, no option, `python shift_noise_summary.py` | 8 GB GPU (about 30 min) |
| Detection after long training; repeated runs | `fragment` | `python exact_networks.py`, `detection_long.py`, `repeated_runs.py`, `repeat_choices.py` | 8 GB GPU (about 50 min) |
| Importance sampling, falling learning rate, walks on which all premises hold | `importance` | `python test_sampler.py`, `python final_runs.py check`, `cost`, `pilot`, `B`, `A`, `C`, `python tables.py`; evaluation of the saved networks: see the folder | 8 GB GPU (44 runs, 4.9 h) |
| Symmetric states of relations; two free variables | `symmetric` | `python reduced_state.py test`, `python reduced_state.py`, `python check_prop15.py`, `check_prop15b.py`, `check_two_free.py` | CPU and 8 GB GPU (about 5 min) |
| Guarded sentences on synthetic domains | `p2b` | `python p2b_test.py`, `python p2b_train.py`, `python p2b_bias.py` | 8 GB GPU (training about 9 min, bias about 6 min) |
| Guarded sentences on AML walks | `axw` | `axw_colab.ipynb` (20 runs), then `python axw_analyze.py`, `python axw_verify_bf.py` | L4 GPU (exact runs about 2.7 h each, sampled about 5 min each) |
| Guards by recursions only | `axw` | `python axw_guard_recursion.py exact_s0`, `python axw_guard_tests.py A B C` | 8 GB GPU (about 1.5 to 2.5 min per checkpoint on the full graph) |
| Earlier tests of the Form S recursions; `p = 2` on walks | `g2`, `p2w` | `python g2_contraction.py`; `python p2_test.py`, `python p2_scale.py` | CPU or 8 GB GPU |
| Samplers for sums over tuples and walks | `g2`, `g5` | `python g2_contraction.py`; `python g5_regime.py`; from its results `regime_equal_time.py`, `regime_robust.py` | CPU (`g2`), 8 GB GPU (`g5`) |
| Expressivity, collapse of the embeddings, theories with and without a trivial model | `g1`, `g1c`, `g1d` | `python g1_expressivity.py`, `check_ceiling.py`, `check_ceiling_test.py`; `python g1c_axiom.py`; `python g1d_theories.py` | CPU (`g1d`: 280 runs, about 12 min) |
| Laundering classifiers with walk marginals as inputs | `g6` | `bash run_all.sh`, `python g6_gbt.py && python g6_gbt.py --summary`, `python g6_gbt_sens.py && python g6_gbt_sens.py --summary` | 8 GB GPU (exact runs 3 to 6 h each; boosted trees about 30 and 45 min) |
| Link prediction in knowledge graphs | `g4b` | `python kg_prep.py ...`, `python kg_uniform.py` | 8 GB GPU (64 runs, at most 60 min each) |

Runs that are long are checkpointed and resume after an interruption. The full list of the `fragment` programs with the
options is in [`experiments/fragment/README.md`](experiments/fragment/README.md).

## Verification

- **Enumeration.** Every exact value is compared with an explicit enumeration of all groundings or walks in float64,
  including gradients (`fragment/test_fragment.py`, `g2/test_core.py`, `p2w/p2_test.py`, `p2b/p2b_test.py`,
  `axw/axw_test.py`, `axw/axw_guard_tests.py`, and `long_clause.py --check` for the clause on all walks).
- **Mutations.** `fragment/test_mutations.py` builds deliberate errors into the construction and checks that the tests
  notice them. One of the 176 cases stays unnoticed: all truth values of its sentence are below 0.003, so that the wrong
  exponent changes the result by 2e-7 only.
- **Bounds.** The bounds for sampled quantifiers are checked in random cases in which all possible batches are
  enumerated (`fragment/test_sampling_law.py`, `fragment/test_batch_size.py`).
- **Independent recomputation.** Results produced with the help of an agent or on Colab were rerun or recomputed by a
  different route before use (`verify_*.py`, `rerun*.out` and `rerun/` in the experiment folders). For `axw`, all
  reported values were recomputed from the saved checkpoints by enumerating every walk (largest difference 6.3e-8 in
  satisfaction and 6.1e-5 in PR-AUC).
- **Every walk listed.** The final values of the 40 evaluated runs in `importance` were recomputed from the saved networks by
  listing every walk, without the recursion (`importance/verify_final.out`, largest difference 1.1e-16).
- **Repeated runs.** Sums over walks on a GPU are not reproducible bit by bit. How far two runs with the same seed end
  apart, and whether a conclusion depends on the run, is reported in `fragment/repeated_runs.out`,
  `fragment/repeat_choices.out` and `importance/repeats_new.out`. The networks of the clause studies are kept in
  `fragment/ckpt`, `importance/nets` and `work/longclause`.

## Limitations

- The large-graph experiments use one data set, which is synthetic, and on it one guarded pair of sentences and one
  family of clauses.
- The variables of a sentence have to be related along a chain. A relation that closes a cycle needs one recursion per
  element of the first domain.
- Exponents other than positive integers are covered for clauses over unary atoms only. The state of a relation in operator
  form grows as `χ^(2p)`, also with the symmetric states.
- Importance sampling was tested with one batch size, and the falling learning rate with four premises only.
- Better satisfaction did not improve laundering detection, label efficiency or link prediction in our experiments.
  Within the same training time, the labels alone gave a lower violation of the whole theory than exact training with
  the clause. What exactness adds is the truth value of the quantified sentence itself and a way to tell whether a batch
  is large enough.

## Repository structure

```
architecture/       OPM diagram of the project as of November 2026, kept for the record
data/               sources, licences, checksums and download scripts (no raw data)
docs/figures/       figures shown in this README
experiments/
  fragment          general result: which sentences, cost, sampling law, training at equal time, proofs and tests
  importance        importance sampling, falling learning rate, walks on which all premises of a clause hold
  symmetric         smaller states for relations, two free variables under an inner quantifier
  qalg              small checks of quantifier identities and of further statements
  g1, g1b, g1c      expressivity, embedding collapse, label efficiency
  g1d               collapse under a universal theory with and without a trivial model
  g2                exact Cartesian and walk contractions against enumeration and against sampling
  p2w               exact p = 2 quantifier on walk domains
  g4a               exact quantification over temporal walks of IBM AML HI-Small; baselines
  g5                exact evaluation against sampling estimators at equal wall time
  p2b               guarded p = 2 sentences on synthetic domains
  axw               guarded p = 2 sentences on all AML training walks (Colab), recomputation and tests
  g6                AML classifiers with walk marginals, five seeds, and gradient-boosted trees
  g4a2              first exact against sampled AML training (superseded by g6)
  g4b               n-ary knowledge-graph link prediction (one-protocol rerun in results_uniform/)
  g3, g3b, g3c      side study, not in the paper: rule splitting by operator Schmidt spectra
  c1                side study, not in the paper: MPS models for remaining useful life on C-MAPSS (no-go)
work/               coordination scripts and verification notes used during the project; saved networks (longclause)
```

Experiment folders that were written with the help of an agent keep the task text (`BRIEF.md`) and the agent's report
(`REPORT.md`); the separate reruns and checks are documented next to them.

### Side studies (not in the paper)

- **Rule splitting** (`g3`, `g3b`, `g3c`): operator Schmidt spectra of a learned predicate as a diagnostic of where a
  rule can be split (AUC 1.000 on planted synthetic rules). Schmidt rank 1 across a cut is sufficient for the truth
  function to factorize there, not necessary (`g3/FACTORABILITY.md`). It is a different question from exact
  quantification and was tested on synthetic data only.
- **C-MAPSS** (`c1`): MPS joint distributions for remaining useful life; stopped, because the test RMSE was 19.3 against
  15.0 for an LSTM and 12.8 for an MLP on the same input.

## Citation

The paper has been submitted; until it is published, please cite the repository as:

```bibtex
@unpublished{ma2026exact,
  author = {Ma, Wentao and Yu, Shuyang},
  title  = {Exact Quantification in {Logic Tensor Networks}: Which Sentences, at What Cost, and When Sampling Suffices},
  note   = {Manuscript submitted for publication; code at https://github.com/witold-andelie/sos-mps-ltn},
  year   = {2026}
}
```

## License

The code is released under the Apache License 2.0 (`LICENSE`). The data sets are not redistributed here and remain
under their own licences (see `data/SOURCES.md`).

## Acknowledgements

The first author thanks Professor Vojtěch Merunka (Faculty of Economics and Management, Czech University of Life Sciences
Prague) for his guidance on the Object-Process Methodology (OPM) framework.
