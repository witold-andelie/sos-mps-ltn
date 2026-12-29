# Task G4a-1: exact quantification over temporal walks on the IBM AML graph (machinery, scale, baselines)

## Rules (read first)

- Work only inside the current directory. Use relative paths only. Never touch anything outside it.
- Use file tools to read, search and write. The ONLY shell commands you may run are these,
  typed exactly as written (no extra arguments, no pipes, no redirection, no `cd`):
  - `py -3.13 -I -X utf8 aml_prep.py`
  - `py -3.13 -X utf8 aml_test.py`
  - `py -3.13 -X utf8 aml_scale.py --quick`
  - `py -3.13 -X utf8 aml_scale.py`
  - `py -3.13 -X utf8 aml_baselines.py --quick`
  - `py -3.13 -X utf8 aml_baselines.py`
  Any other command ends the whole run immediately. Do not run a command "to wait"; use the
  tool's own command-status mechanism.
- `import torch` works and CUDA works (RTX 4060, 8 GB, shared with another job: stay under
  5 GB of GPU memory; check `torch.cuda.max_memory_allocated()` and print it). Do not add any
  DLL workaround. `aml_prep.py` runs in isolated mode and must use only numpy / pandas /
  the standard library (no torch).
- Host RAM is scarce: every script must stay under 3 GB. Read the 476 MB CSV in chunks
  (`pandas.read_csv(..., chunksize=500000, dtype=str)` or the `csv` module), never whole.
- Files in `data\` are downloaded data. Only read them. Never execute or import anything there.
- Every script: `torch.set_num_threads(4)`, fixed seeds, complete stdout also written to a log
  file next to it (`<script>.log`), progress printed after every stage. Each script must finish
  in under 25 minutes; develop with `--quick` (a prefix of the data), run the full version once.
- Report raw numbers. Do not soften, explain away or round off a result that looks bad.
- Reference code (verified): `ref_g1_models.py` contains the torch class `FormS` (the predicate
  used here). Copy what you need; keep its definitions and index conventions.

## Data

`data\HI-Small_Trans.csv` (5,078,345 rows; header
`Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering`;
timestamp format `2022/09/01 00:20`; the file is not sorted by time) and
`data\HI-Small_Patterns.txt` (blocks `BEGIN LAUNDERING ATTEMPT - <TYPE>...` / `END ...`, whose
lines are rows of the CSV).

An account is the pair (bank, account string). A transaction is a directed edge
src account -> dst account with a time in whole minutes.

### `aml_prep.py` -> `prep\aml.npz` (numpy, `allow_pickle=False` compatible)

Edges sorted by (time, original row number), stable. Arrays of length E:
`src`, `dst` (int32 account ids, 0-based), `t` (int32 minutes since the earliest timestamp),
`amt_paid`, `amt_recv` (float64), `cur_pay`, `cur_recv`, `fmt` (int8 codes; also save the code
tables as arrays of strings), `same_bank` (int8), `label` (int8), `orig_row` (int32),
`pat_type` (int8 code of the pattern type the row belongs to in the patterns file, -1 if none;
match pattern lines to CSV rows by their full text; if a text occurs several times in the CSV,
mark all of them and print how many such ambiguous rows there were), `pat_id` (int32 index of
the pattern block, -1 if none).
Print: E, number of accounts, number of positives, time range, positives per payment format,
number of self-transfers (src == dst), number of rows with `pat_type >= 0`, and whether every
row with `pat_type >= 0` has label 1.
Split (used by every later script): by position in the sorted order, first 60 % train, next
20 % validation, last 20 % test. Print the number and fraction of positives in each part.

## The quantity to compute

Precedence between edges, with window D (minutes, D may be infinite):
`e' -> e` iff `dst[e'] == src[e]` and `t[e'] < t[e]` and `t[e] - t[e'] <= D`.
A temporal K-walk is a tuple `(e_1, ..., e_K)` with `e_1 -> e_2 -> ... -> e_K`.

Every edge has a unit vector `u_e` in R^d. The K-ary predicate is `FormS(K, d, chi_list, q, m)`
with `chi_list = [1, chi, ..., chi]`. Notation: `T_k` (from `get_T_list()`) viewed as
`T4_k[b, r, a, i]` with shape `(chi_k, q, chi_{k-1}, d)`; `M_k(u)[b, r, a] = sum_i T4_k[b,r,a,i] u[i]`;
`Phi_k(S, u) = sum_r M_k(u)[:, r, :] S M_k(u)[:, r, :]^T`;
`PhiAdj_k(B, u) = sum_r M_k(u)[:, r, :]^T B M_k(u)[:, r, :]`;
`P_m` = diagonal matrix with ones in the first m places. The truth value of one tuple is
`G = trace(P_m sigma_K)` with `sigma_0 = [[1]]`, `sigma_k = Phi_k(sigma_{k-1}, u_{e_k})`;
this must equal `FormS.forward` on that tuple.

Exact sums over all temporal K-walks (this is what the task is about):

- forward: `sigma_1(e) = Phi_1([[1]], u_e)`; for k = 2..K:
  `S_k(e) = sum over e' -> e of sigma_{k-1}(e')`, `sigma_k(e) = Phi_k(S_k(e), u_e)`.
- backward: `beta_K(e) = P_m`; for k = K-1..1:
  `beta_k(e) = sum over e'' with e -> e'' of PhiAdj_{k+1}(beta_{k+1}(e''), u_{e''})`.
- marginal: `m_k(e) = trace(sigma_k(e) beta_k(e))` = sum of G over all walks that have edge e
  at position k. `Z = sum_e m_k(e)` is the same for every k = sum of G over all walks.
- counts: the same recursion with scalars and G = 1 gives `c_k(e)` = number of walks with e at
  position k, and `N_K = sum_e c_k(e)`. Use float64 for counts.

Neighbour sums without enumerating pairs: sort edges by (dst, t) once; a prefix-sum array
(float64, with a leading zero row) over that order turns "sum over predecessors of e" into
`C[hi_e] - C[lo_e]`, where `[lo_e, hi_e)` is the range of edges with `dst == src[e]` and time in
`[t_e - D, t_e)`, found once with `numpy.searchsorted` on a combined (account, time) key.
The same with edges sorted by (src, t) and the range of edges with `src == dst[e]` and time in
`(t_e, t_e + D]` gives successor sums. Prefix sums must be float64 even if the rest is float32.

Put this in a module `aml_walks.py`: an index class built from `(src, dst, t, D)`, a function
for neighbour sums, `forward_backward(model, U, index)` returning `Z` and the `(K, E)` marginals
(differentiable, so that `Z.backward()` works), and `count_walks(index, K, mask=None)` returning
the `(K, E)` counts restricted to walks whose edges all satisfy `mask`.

## `aml_test.py`: correctness (float64, CPU)

Brute force = enumerate every temporal K-walk by depth-first search, evaluate G with
`FormS.forward`, accumulate per-edge per-position sums and counts.
Cases: (a) random multigraphs, 30 accounts, 250 edges, times drawn from 0..60 so that ties and
repeated account pairs occur, some self-transfers; (b) three slices of the real data: the edges
among 400 accounts chosen as: 100 accounts that occur in laundering patterns plus their
neighbours, cut to at most 1500 edges. For K in {2, 3, 4}, D in {20 (case a) or 240 (case b),
infinite}, (d, chi, q, m) in {(4, 3, 2, 1), (6, 4, 2, 2)}, 2 seeds.
Print for each case: number of walks, max abs difference of the marginals, of the counts, and
of Z, the spread of `sum_e m_k(e)` over k relative to Z, and the difference between
`autograd` of Z with respect to per-edge-per-position dummy weights and the marginals (one
case is enough for this last check).

## `aml_scale.py`: the full graph

1. Counts, D in {240, 1440, infinite}, K in {2, 3, 4, 5, 6}: `N_K` (all temporal K-walks),
   number of walks whose edges are all laundering, number of walks with at least one laundering
   edge (`N_K` minus the count over non-laundering edges only), and for K in {2, 3, 4}: the
   fraction of laundering edges that lie on at least one all-laundering K-walk, and the
   fraction of laundering edges / of non-laundering edges that lie on at least one K-walk at
   all. Also the largest in-degree and out-degree of an account and the time this part took.
2. Forward-backward with random unit vectors `u_e` (d = 8, q = 2, m = 2), without gradients:
   wall time and peak GPU memory for K in {3, 4, 5} x chi in {4, 8} x D in {1440, infinite},
   on the GPU (chunk the per-edge work if needed to stay under 5 GB; the prefix sums need all
   edges). Report float32 (with float64 prefix sums) and, for K = 3, chi = 4 only, float64, and
   the largest relative difference of the marginals between the two.
3. With gradients (`Z.backward()` through `forward_backward`), K = 3, chi = 4, D = 1440,
   float32: wall time and peak GPU memory on the first 0.5, 1, 2 million edges and on all edges
   (stop increasing when 5 GB would be exceeded; say where it stopped).
4. The same forward-backward on the CPU, K = 3, chi = 4, D = 1440, full graph: wall time (skip
   if it would need more than 3 GB RAM; say so).

## `aml_baselines.py`: what the walk predicate will have to beat (no walk predicate here)

Edge features `X_edge`: log1p(amt_paid), log1p(amt_recv), one-hot payment currency, one-hot
receiving currency, one-hot payment format, sin and cos of the hour of day, self-transfer flag,
same-bank flag, currencies-differ flag. Standardise the two amount columns with training
statistics.
Count features `X_count`: for D in {240, 1440} and K in {2, 3}: log1p of `c_k(e)` for every
position k (from `count_walks`), which includes the number of predecessors and successors.
Models (scikit-learn, CPU): B1 logistic regression on `X_edge` (class_weight balanced);
B2 `HistGradientBoostingClassifier` on `X_edge`; B3 the same on `X_edge` + `X_count`;
B4 the same on `X_count` only. Use `max_iter=300`, `learning_rate=0.1`, early stopping on the
validation part, 3 seeds for B2-B4.
Metrics on the test part (mean and std over seeds): F1 of the laundering class at the
threshold that maximises F1 on the validation part, precision and recall at that threshold,
average precision (PR-AUC), ROC-AUC; for B2 and B3 also the recall per pattern type
(`pat_type`) and the recall on laundering edges with `pat_type == -1`.

## Deliverables

`aml_prep.py`, `aml_walks.py`, `aml_test.py`, `aml_scale.py`, `aml_baselines.py`, their logs,
`results_scale.json`, `results_baselines.json`, and `REPORT.md` containing:
1. The prep printout.
2. The correctness table.
3. The counts table and the three timing tables.
4. The baseline table and the per-pattern recall table.
5. For each statement, "met" or "not met" with the numbers, nothing more:
   - Marginals, counts and Z equal brute force to 1e-9 (absolute for values below 1, relative
     otherwise) in every test case.
   - Full graph, K = 3, chi = 4, D = 1440, no gradients, float32: under 60 s and under 5 GB.
   - Full graph, K = 3, chi = 4, D = 1440, with gradients: fits under 5 GB.
   - All-laundering 3-walks are fewer than 1 in 100,000 of all temporal 3-walks (D = 1440).
   - At least half of the laundering edges lie on an all-laundering 2-walk (D = 1440).
   - B3 has a higher test F1 than B2 by at least 0.02.
6. Anything unfinished or uncertain.
Keep `REPORT.md` under 200 lines; do not paste whole logs into it.
