# Task P2W: exact p = 2 quantifier on walk domains (two-copy recursion)

## Rules (read first)
- Work only inside the current directory; relative paths only. Never touch anything outside it.
- Use file tools to read, search and write. The ONLY shell commands you may run, typed exactly
  (no extra arguments, no pipes, no redirection, no `cd`):
  - `py -3.13 -X utf8 p2_test.py`
  - `py -3.13 -X utf8 p2_scale.py --quick`
  - `py -3.13 -X utf8 p2_scale.py`
  Any other command ends the whole run immediately. Do not run a command "to wait".
- Time budget: 2.5 hours in total; every command must finish in under 40 minutes.
- `import torch` works and CUDA works (RTX 4060, 8 GB). Stay under 7 GB GPU memory; catch
  `torch.cuda.OutOfMemoryError`, record it as a result ("OOM") and continue with the next
  configuration. Host RAM is scarce: stay under 4 GB. `torch.set_num_threads(4)`. No DLL workaround.
- Every script: fixed seeds, full stdout also written to `<script>.log` (and `<script>_quick.log`),
  results written to JSON, `torch.cuda.max_memory_allocated()` printed at the end.
- Report raw numbers. Never soften or round off a bad result. If a check fails, say so in REPORT.md
  and do not "fix" the test to make it pass.
- Verified reference code, import it, do not change its behaviour: `aml_walks.py`
  (`TemporalWalkIndex`, `neighbor_sum`, `forward_backward`, `count_walks`; exact p = 1 recursion,
  checked against brute force), `ref_g1_models.py` (`FormS`). Data: `prep/aml.npz`
  (`np.load(..., allow_pickle=False)`; edges sorted by time; arrays `src, dst, t, ...`).

## The mathematics
`p2_walks.md` is the derivation you implement. Do not change it; if you find an error in it, stop
and describe it in REPORT.md with a counterexample.

## What to build
1. `p2_walks.py`: `forward_p2(model, U, index, chunk_size=...)` returning
   `(Z2, N_w)` with `Z2 = sum_w G_S(w)^2` computed by the two-copy forward recursion of p2_walks.md
   (Omega_k(e) of shape chi_k^2 x chi_k^2, neighbour sums with the existing `neighbor_sum` so the
   index and the autograd adjoint are reused), and `forall2(model, U, index)` returning
   `1 - sqrt(1 - 2 Z/N_w + Z2/N_w)` with Z from `forward_backward`. Apply the two-copy channel as two
   successive one-copy channels (cost O(chi^5 q) per edge, see p2_walks.md), not by forming
   (K⊗K) explicitly. Process edges in chunks to bound memory. Also a static-graph-walk version
   `forward_p2_graph(...)` for walks on a small directed graph (vertices with embeddings, walks of K
   vertices along arcs), with its own brute force.
2. `p2_test.py` (float64, CPU is fine):
   - Brute force: enumerate all temporal K-walks of small random temporal graphs and compute
     sum_w G_S(w)^2 and forall_2 directly from `FormS` truth values.
   - Grid: |E| in {12, 30, 60}, random timestamps with ties, window D in {2, 5, inf},
     K in {2, 3, 4}, chi in {1, 2, 3}, q in {1, 2}, d in {2, 3, 4}, m in {1, 2}; at least 40 cases
     in total, including cases with N_w = 0 (forall_2 undefined; must be reported, not crash).
   - Values: relative error of Z2 and of forall_2 below 1e-10.
   - Gradients: d forall_2 / d Theta_k and d / d u_e by autograd through the recursion vs autograd
     through the brute force, relative error below 1e-8, on at least 10 of the cases.
   - Consistency: with chi = 1 trivial predicate (G = 1) Z2 = N_w; Z2 <= Z (since 0 <= G <= 1);
     Z^2 <= N_w Z2 (Cauchy-Schwarz).
   - Static graph walks: at least 10 cases, values and gradients as above.
   - Print one line per case and a final PASS/FAIL count; write `results_test.json`.
3. `p2_scale.py` on the full AML graph (5,078,345 edges), window D = 1440, K = 3, float32, random
   unit embeddings (seed 0, d = 8) and `FormS(K=3, d=8, chi_list=[1, chi, chi, chi], q=2, m=2)`
   (torch.manual_seed(134)), as in the p = 1 timing of the paper:
   - For chi in {2, 4}: (a) value only (no grad), (b) value with backward of forall_2 w.r.t. all
     model parameters and U. Report wall time (after one warm-up on 100,000 edges), peak GPU memory,
     Z, Z2, N_w, forall_1 = Z / N_w, forall_2. Also the p = 1 `forward_backward` time for the same
     model, measured the same way, for the ratio.
   - If a configuration does not fit in 7 GB, try chunk sizes, then fall back to edge subsets
     500,000 / 1,000,000 / 2,000,000 and report how far it got.
   - `--quick`: the first 200,000 edges only.
   Run `p2_test.py` first; only if all checks pass, run `p2_scale.py --quick`, then `p2_scale.py`.

## Report
`REPORT.md`: what was implemented (file and function), the test grid and its PASS/FAIL count with
the largest errors, the scale table (chi, grad or not, time, peak memory, values), the ratio to p = 1,
and anything that did not work. No interpretation beyond the numbers.
