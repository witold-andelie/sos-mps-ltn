# Task G3: does the operator Schmidt spectrum recover planted rule structure?

## Rules (read first)

- Work only inside the current directory. Use relative paths only. Never read or write outside it.
- The only programs you may run are Python scripts you wrote in this directory, as
  `py -3.13 -X utf8 <script>.py`. No network, no installs, no git, no other tools.
- `import torch` works (CPU and autograd; the earlier DLL problem is fixed in the environment).
  Do not add any DLL workaround.
- Every script must: call `torch.set_num_threads(2)`, use float64, fix all seeds, use under
  3 GB RAM, finish in under 30 minutes, and tee its complete stdout to a log file next to it.
  Give each long script a `--quick` mode (tiny subset) and develop with it; run the full
  version once at the end.
- Start writing code early. Report raw numbers; do not soften or explain away a bad result.
- Reference code (already verified, read-only inputs, copy what you need):
  `ref_g1_models.py` (torch `FormS`: the predicate below, with QR parameterization) and
  `ref_form_s.py` (numpy contraction routines). Your dense-operator code must agree with
  `FormS.forward` to 1e-10 on random tuples; print that check.

## Background

Predicate form S gives a truth value G(u_1..u_K) in [0,1] for unit vectors u_k in R^d. For each
site k: Theta_k with (chi_k * q) rows and (chi_{k-1} * d) columns, chi_0 = 1; T_k has operator
norm 1 (rows <= columns: T_k = Q^T from the reduced QR of Theta_k^T; else Q from the reduced
QR of Theta_k). Density propagation: sigma_0 = [[1]];
X = kron(sigma_{k-1}, u_k u_k^T) (bond, then physical); Y = T_k X T_k^T (bond, then Kraus index
of size q); sigma_k = partial trace over the Kraus index. G = sum of the first m diagonal
entries of sigma_K. Equivalently G = w^T E w with w = u_1 x ... x u_K and a symmetric operator
0 <= E <= I on R^(d^K).

Operator Schmidt spectrum at cut k (sites 1..k | k+1..K): view E as a tensor with row indices
i_1..i_K and column indices j_1..j_K, reshape to a matrix with rows (i_1..i_k, j_1..j_k) and
columns (i_{k+1}..i_K, j_{k+1}..j_K), take its singular values s_j, p_j = s_j^2 / sum s^2.
Entropy S_k = -sum p_j ln p_j; purity = sum p_j^2 (computable without an SVD); Renyi-2 entropy
= -ln purity. If the Schmidt rank at cut k is 1 then E = L x R and G is a product of a truth
value on sites 1..k and one on sites k+1..K.

Data-weighted variant: with rho_k = (1/N) sum_x u_x u_x^T over the entities at position k,
E~ = (rho_1^(1/2) x ... x rho_K^(1/2)) E (rho_1^(1/2) x ... x rho_K^(1/2)); same spectrum
definition on E~.

## Setting

K = 4, d = 4. One shared set of 30 entities, hidden class in {0,1,2} (10 each), prototypes =
3 random orthonormal vectors in R^4, embedding u_x = normalize(p_class + eps),
eps ~ N(0, (0.3^2 / d) I). Embeddings are fixed. Model: form S with chi = 4, q = 2, m = 2.
Training: 4000 positive + 4000 negative tuples (for soft targets: 8000 tuples sampled so that
half have target >= 0.5), full-batch Adam, 2000 steps, learning rate 0.03, binary cross-entropy
on clamp(G, 1e-6, 1-1e-6) against the target. Test on 4000 + 4000 other tuples.
Seeds: 2 data seeds x 2 model seeds = 4 runs per condition.

Target rules (same(a,b) means equal hidden class):
- R1: same(x1,x2) and same(x3,x4).            Separable at cut 2 only.
- R2: all four in the same class.              Separable at no cut.
- R3: class(x1) = 0 and same(x2,x3) and same(x3,x4).   Separable at cut 1 only.
- R4: same(x1,x4) and same(x2,x3).             Separable at no cut in this order.
- R4p: R4 with the argument order permuted to (x1, x4, x2, x3) before the model sees it.
       Separable at cut 2 only.
- L(lam), lam in {0.25, 0.5, 0.75}: soft target (1 - lam) * R1 + lam * R2.
       Coupling at cut 2 grows with lam (lam = 0 is R1, lam = 1 is R2).

Regularizer: beta * sum over the three cuts of the Renyi-2 entropy of the (unweighted)
operator Schmidt spectrum, added to the loss. beta in {0, 0.03}.

## Deliverables

### `g3_check.py`
1. Dense E from a random form-S model agrees with `FormS.forward` (max abs difference).
2. Hand-built product operator E = E_A x E_B (any two random form-S models on 2 sites each):
   entropy at cut 2 is < 1e-10 and G equals G_A * G_B on random tuples.
3. Purity formula without SVD agrees with the SVD-based one, and is differentiable (compare
   the autograd gradient with finite differences on one small instance).

### `g3_structure.py` (Part A, structure recovery)
For every rule, beta and seed: test accuracy, mean G on test positives and negatives (for
L(lam): mean absolute error against the soft target), and at each cut k = 1, 2, 3 the entropy
S_k, the leading weight p_1, and the same two numbers for the data-weighted operator.
Then, pooling (rule, cut, seed) over R1, R2, R3, R4, R4p: the AUC of "-S_k" as a detector of
"cut is separable" (ground truth above), separately for beta = 0 and 0.03 and for unweighted
and data-weighted spectra (four AUCs). Also print, for L(lam) including the end points R1 and
R2, the mean S_2 per lam for each of the four variants.

### `g3_split.py` (Parts B and C, uses models trained as in Part A; retrain or save/load)
Part B, split error. For each trained model and each cut: replace E by its best rank-1
operator-Schmidt approximation at that cut (s_1 L_1 x R_1). On the test tuples report mean and
max |G' - G|, the test accuracy before and after, and the bound ||E||_F * sqrt(1 - p_1); state
how many (model, cut) cases violate max |G' - G| <= bound (expected: none).
Part C, truncation criteria. For rules R2 and R4 at cut 2 and ranks r in {1, 2, 4}: compare
(a) truncating E to operator-Schmidt rank r and (b) truncating E~ to rank r and mapping back
with (rho + 1e-6 I)^(-1/2) on every site. Report mean and max |G' - G| on the test tuples for
both, per rule, r, beta.

### Optional, last: `g3_efficient.py`
Compute the cut spectra without building the dense operator, from the Gram matrices of the
left and right operator blocks (cost polynomial in chi, d, q), and check against the dense
spectra (max abs difference in p_j). Then time it for K = 8, d = 8, chi = 4, q = 2.

### `results.json` and `REPORT.md`
REPORT.md: (1) files and deviations; (2) verbatim stdout of the final full runs; (3) the
tables above; (4) for each statement write "met" or "not met" with the numbers, nothing more:
- Part A, beta = 0, unweighted: detector AUC >= 0.9.
- Part A: some variant reaches detector AUC >= 0.95 (say which).
- Part A: mean S_2 is non-decreasing in lam for at least one variant (say which).
- R4 has no cut with mean S_k below the smallest separable-cut mean S_k of R1, R3, R4p
  (i.e. the chain cannot see the non-adjacent structure), and R4p's cut 2 is detected.
- Part B: no bound violation; and for cuts that are separable in the ground truth, the test
  accuracy drop after the split is <= 0.02.
- Part C: data-weighted truncation has lower mean |G' - G| than unweighted in a majority of
  the (rule, r, beta) cases.
(5) anything unfinished or uncertain.
