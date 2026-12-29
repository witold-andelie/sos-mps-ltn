# Exact p = 2 guarded universal quantifiers on a Cartesian domain (editor's derivation, 2026-11-16)

Notation follows `ref_g1_models.FormS` (do not change that class).

## Predicate
Site maps T_k (from `FormS.get_T_list()`), bond dimensions chi_0 = 1, chi_1..chi_K, Kraus dimension q,
readout rank m. For an entity embedding u in R^d define the Kraus blocks
  A_{k,kappa}(u) = sum_i T_k[(beta, kappa), (alpha, i)] u_i   in R^{chi_k x chi_{k-1}},  kappa = 1..q
(exactly the `Mk_ent` blocks of `FormS.forward_indexed`). For a grounding x = (x_1,...,x_K):
  sigma_0 = [1],   sigma_k(x) = sum_kappa A_{k,kappa}(u_{x_k}) sigma_{k-1}(x) A_{k,kappa}(u_{x_k})^T,
  G(x) = sum_{a < m} sigma_K(x)[a, a]   in [0, 1].
At the last site only the first m output rows are used, as in `forward_indexed`.

## Cartesian means (p = 1 and the second moment)
Let D = D_1 x ... x D_K with finite entity sets D_k (here all D_k are the same set).
(i) mu(D) = mean_{x in D} G(x):
  s_0 = [1],  s_k = mean_{u in D_k} sum_kappa A_{k,kappa}(u) s_{k-1} A_{k,kappa}(u)^T,  mu = sum_{a<m} s_K[a,a].
(ii) nu(D) = mean_{x in D} G(x)^2: since G(x)^2 = sum_{a,b<m} (sigma_K(x) ⊗ sigma_K(x))[(a,b),(a,b)] and
  sigma_k ⊗ sigma_k = sum_{kappa,lambda} (A_kappa ⊗ A_lambda)(sigma_{k-1} ⊗ sigma_{k-1})(A_kappa ⊗ A_lambda)^T,
  with independence of the sites under the uniform product measure:
  W_0 = [1],  W_k = mean_{u in D_k} sum_{kappa,lambda} (A_{k,kappa}(u) ⊗ A_{k,lambda}(u)) W_{k-1} (A_{k,kappa}(u) ⊗ A_{k,lambda}(u))^T,
  nu = sum_{a,b<m} W_K[(a,b),(a,b)],   W_k in R^{chi_k^2 x chi_k^2}.
  Apply the two-copy map as two successive one-copy maps on a 4-index tensor W[a,b,a',b'] (first copy on
  (a,a'), then second copy on (b,b')); never form A ⊗ A explicitly. Cost per site O(|D_k| q^2 chi^5)-ish;
  everything here is small.

## Guarded p = 2 quantifiers
Shared domain X of N entities with class labels y(x) in {1..C} and class sizes n_c. Groundings X^K.
Same-class set S = union_c C_c^K (|S| = sum_c n_c^K), mixed set M = X^K \ S.
Axioms (LTN guarded quantification, p-mean error with p = 2, the LTN default for "forall"):
  A1 = forall x in S: P(x)        truth 1 - sqrt(r1 + eps),  r1 = mean_{x in S} (1 - G(x))^2
  A2 = forall x in M: not P(x)    truth 1 - sqrt(r2 + eps),  r2 = mean_{x in M} G(x)^2
  Sat = (A1 + A2) / 2,  loss = 1 - Sat,  eps = 1e-9 (the same eps everywhere).
Exact values, with mu_c = mu(C_c^K), nu_c = nu(C_c^K), nu_all = nu(X^K), w_c = n_c^K / sum_c' n_c'^K:
  r1 = sum_c w_c (1 - 2 mu_c + nu_c)
  r2 = (N^K nu_all - sum_c n_c^K nu_c) / (N^K - sum_c n_c^K)
Both are differentiable in Theta through the QR maps (autograd).

## Sampled plug-in estimators (what LTN does with mini-batches)
- uniform-masked (standard LTN practice): draw B tuples uniformly from X^K (independent uniform entity per
  position). r1_hat = mean of (1 - G)^2 over the drawn tuples that lie in S; r2_hat = mean of G^2 over those
  in M. If no drawn tuple lies in S (or in M), that axiom is absent from this step's loss, and
  loss = 1 - (mean of the axiom truths that are present). Record how often this happens.
- stratified (best case for sampling): draw B/2 tuples uniformly from S (class c with probability w_c, then a
  uniform tuple from C_c^K) and B/2 uniformly from M (rejection sampling from X^K). r1_hat, r2_hat are the
  plug-in means over the two halves. Here E[r_hat] = r exactly, but E[1 - sqrt(r_hat)] >= 1 - sqrt(r)
  (Jensen): the plug-in truth value is biased upward and so is its gradient scale, more strongly when r is
  small (the axiom is nearly satisfied) and B is small.
