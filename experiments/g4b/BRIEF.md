# Task G4b: the operator-form MPS predicate on n-ary knowledge graphs (accuracy and structure)

## Rules (read first)

- Work only inside the current directory
  (`D:\AI_Models\Neuro-symbolic-research\quantum\work\sub\g4b-grok`). Never read or write
  outside it. No network, no installs, no git.
- The only programs you may run are Python scripts you wrote in this directory:
  `py -3.13 -X utf8 <script>.py [arguments]` for everything that imports torch, and
  `py -3.13 -I -X utf8 kg_prep.py` for the one script that reads the raw files in `data\`.
  `kg_prep.py` may use only numpy and the standard library and writes `prep\<dataset>.npz`
  (loadable with `allow_pickle=False`); every other script reads only the npz files.
  Files in `data\` are downloaded data: only read them, never execute or import anything there.
- `import torch` works and CUDA works (RTX 4060, 8 GB, shared with another job: stay under
  2.5 GB of GPU memory and print `torch.cuda.max_memory_allocated()` at the end of each
  script). Host RAM: stay under 2.5 GB. `torch.set_num_threads(4)`. Do not add DLL workarounds.
- Every script: fixed seeds, complete stdout also written to a log file next to it, progress
  printed regularly, a `--quick` mode for development. No single run of a script may take more
  than 25 minutes; split the work over several runs (per dataset) and save results as JSON and
  checkpoints so that nothing has to be recomputed. Total budget for this task: 2.5 hours
  wall clock. If time runs short, drop work in this order: seeds beyond the first, the FormN
  and MLP baselines on the WikiPeople sets, WikiPeople-4 in part B, JF17K-4 in part B.
- Report raw numbers; do not soften or explain away a bad result. No tuning on the test split:
  choose every hyper-parameter on validation MRR and say what was tried.
- Reference code (verified by independent re-runs): `ref_g1_models.py` (torch `FormS`,
  `FormN`, `FormM`), `ref_g3_common.py` (cut spectra of the operator computed from Gram
  matrices: `gram_GL_GR`, `spectrum_from_grams`, `efficient_spectrum_at_cut`, `_physical_C`,
  which accept a per-site weighting matrix rho). Copy what you need, keep their index
  conventions, and check your batched code against `FormS.forward` on random tuples.

## Data

`data\JF17K-3`, `data\JF17K-4`, `data\WikiPeople-3`, `data\WikiPeople-4`, each with
`train.txt`, `valid.txt`, `test.txt` from the GETD repository. One fact per line, relation
first, then K entities (K = 3 or 4); the "-3" sets are space-separated, the "-4" sets
tab-separated. Expected sizes (train / valid / test, entities, relations):
JF17K-3 27635 / 3454 / 3455, 11541, 104; JF17K-4 7607 / 951 / 951, 6536, 23;
WikiPeople-3 20656 / 2582 / 2582, 12270, 66; WikiPeople-4 12150 / 1519 / 1519, 9528, 50.
`kg_prep.py` must print the same numbers.

Published results on exactly these splits (GETD paper, arXiv 2007.03988, Tables 4-5;
MRR / Hits@10 / Hits@3 / Hits@1):
- JF17K-3: n-CP 0.700 / 0.827 / 0.736 / 0.635; n-TuckER 0.727 / 0.852 / 0.761 / 0.664; GETD 0.732 / 0.856 / 0.764 / 0.669
- JF17K-4: n-CP 0.787 / 0.890 / 0.821 / 0.733; n-TuckER 0.804 / 0.902 / 0.841 / 0.748; GETD 0.810 / 0.913 / 0.844 / 0.755
- WikiPeople-3: n-CP 0.330 / 0.496 / 0.356 / 0.250; n-TuckER 0.365 / 0.548 / 0.400 / 0.274; GETD 0.373 / 0.558 / 0.401 / 0.284
- WikiPeople-4: n-CP 0.265 / 0.445 / 0.315 / 0.169; n-TuckER 0.362 / 0.570 / 0.432 / 0.246; GETD 0.386 / 0.596 / 0.462 / 0.265

Evaluation protocol (same as GETD): for every test fact and every entity position, replace the
entity by every entity, rank the true one, filtered (candidates that form a fact present in
train, valid or test are removed, except the true one); report MRR and Hits@1/3/10 averaged
over all positions and facts. Rank with "number of candidates scoring strictly higher + 1".

## Model: form S with a relation site

Sites 0..K. Site 0 is the relation with a unit vector `v_r` in R^{d_r}; sites 1..K are the
entity positions with unit vectors `u_e` in R^d (one shared entity table, rows normalised).
`FormS` with K+1 sites and physical dimension d_r at site 0, d elsewhere (generalise the class
to per-site physical dimensions), `chi_list = [1, chi, ..., chi]`, Kraus dimension q, and
truth value `G(r, e_1..e_K) = trace(P_m sigma_K)` in [0, 1], where `P_m` has ones in the
first m diagonal places.
Notation: `T4_k[b, s, a, i]` of shape `(chi_k, q, chi_{k-1}, d_k)`,
`M_k(u)[b, s, a] = sum_i T4_k[b,s,a,i] u[i]`,
`Phi_k(S, u) = sum_s M_k(u)[:, s, :] S M_k(u)[:, s, :]^T`,
`PhiAdj_k(B, u) = sum_s M_k(u)[:, s, :]^T B M_k(u)[:, s, :]`.
Scoring all candidates for position j of a query in one go: left density `sigma_{j-1}` from
sites 0..j-1; right operator `beta_j` from `beta_K = P_m`, `beta_{k-1} = PhiAdj_k(beta_k, u_k)`
down to j; then `G(candidate c) = trace(beta_j Phi_j(sigma_{j-1}, u_c)) = u_c^T A u_c` with a
d x d positive semidefinite matrix A per query. Check this against `FormS.forward`.

Training: 1-vs-all over entities for every position of every training fact, Adam. Two losses to
compare on validation: (L1) binary cross-entropy on G with multi-label targets and label
smoothing; (L2) cross-entropy over candidates on `G / tau` (tau in {0.02, 0.05, 0.1}). Search on
JF17K-4 only, small: d in {32, 64}, chi in {8, 16}, q = 2, m in {1, 4}, d_r = 16, learning
rate in {1e-3, 3e-3}, early stopping on validation MRR. Then use the chosen setting on all
four datasets (one further adjustment per dataset on validation is allowed; report it).

Baselines in the same pipeline (same batches, same loss family, same evaluation code):
- n-CP: score = sum_j w_r[j] prod_k e^{(k)}[j] with position-specific entity tables; this is a
  check of the pipeline against the published n-CP numbers.
- FormN: the non-negative MPS from the reference file with a relation site.
- MLP: an MLP on the concatenated vectors (relation, K entities), output sigmoid, scored
  1-vs-all (chunk the candidates).
Give each baseline the same small search budget as form S on JF17K-4.

## Part A: accuracy

For each dataset and model: test MRR, Hits@1/3/10 (mean over seeds when more than one),
number of parameters, training time, chosen hyper-parameters, next to the published rows.

## Part B: does the cut entropy say where a relation can be split?

Use the trained form-S model of part A (best seed) of JF17K-3, WikiPeople-3, JF17K-4,
WikiPeople-4 (in this order of priority).
1. For every relation r with at least 30 training facts and at least 10 test facts, and every
   cut c between entity positions c and c+1 (c = 1..K-1): the operator on the entity sites
   obtained by fixing site 0 to `v_r` (equivalently, weighting site 0 with `v_r v_r^T`), its
   von Neumann entropy `S` and Renyi-2 entropy `S2` at the cut, (i) unweighted and (ii)
   data-weighted with `rho_k^{(r)}` = mean of `u u^T` over the entities at position k in the
   training facts of r. Use the Gram-matrix method of the reference file (the dense operator
   does not fit). Check the Gram result against a dense computation on a tiny model
   (K = 3, d = 4).
2. Split models: for each cut c, train `G = G_left(r, e_1..e_c) * G_right(r, e_{c+1}..e_K)`,
   two form-S chains, each with its own relation site, same recipe and same total training
   budget as the full model. Evaluate with the same protocol, and per relation.
3. Per (relation, cut): `loss = (MRR_full - MRR_split) / MRR_full` on the test facts of that
   relation. Report the Spearman correlation (with p-value and number of points) between the
   data-weighted `S2` at that cut and `loss`, the same for unweighted `S2`, and the same
   restricted to each dataset; a table of the 10 lowest-entropy and 10 highest-entropy
   (relation, cut) pairs with their loss; overall test MRR of each split model.
4. A model-free reference: for the same (relation, cut) pairs, the fraction of test facts of r
   whose left block `(e_1..e_c)` appears in a training fact of r with a different right block
   or whose right block appears with a different left block; report its Spearman correlation
   with `loss` too (it shows whether the entropy says more than a simple count does).

## Deliverables

`kg_prep.py`, model / training / evaluation / structure scripts, logs, `results_*.json`,
checkpoints of the final models (form S full and split) in `ckpt\`, and `REPORT.md` with:
the part A table; the search that was done; the part B tables; then for each statement
"met" or "not met" with the numbers, nothing more:
- The pipeline's n-CP is within 0.03 MRR of the published n-CP on at least 3 of 4 datasets.
- Form S reaches at least 90 % of the published GETD MRR on at least 2 of 4 datasets.
- Form S has a higher MRR than FormN on at least 3 of 4 datasets (or on all that were run).
- Form S has a higher MRR than the MLP on at least 3 of 4 datasets (or on all that were run).
- Spearman correlation between data-weighted S2 and split loss, pooled: at least 0.3 with
  p < 0.05.
- The data-weighted S2 correlates with the split loss at least as strongly as the
  unweighted S2.
Then anything unfinished or uncertain, and the exact commands of the final runs.
Keep `REPORT.md` under 250 lines; do not paste whole logs into it.
