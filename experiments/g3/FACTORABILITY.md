# Operator factorability vs grounding factorability

The G3 detector reads the operator Schmidt spectrum of the Form S operator E across a cut. What a rule needs is
that its truth function G(u_1, ..., u_K) = u_{1:K}^T E u_{1:K} factorizes across that cut. These are different
properties:

- **Sufficient.** If E has operator Schmidt rank 1 across the cut, E = A (x) B, then G is the product of the truth
  functions of A and B on all unit inputs.
- **Not necessary.** G only sees E on symmetric product vectors, so an entangled operator can induce a product (even
  constant) truth function. Example (K = 2, d = 2, q = 1, chi_1 = chi_2 = 2, m = 2): T1 = I_2,
  T2 = (1/sqrt 2) [[1, 0, 0, 1], [0, 1, -1, 0]]. Both site maps are isometries, E = T2^T T2 has eigenvalues
  {0, 0, 1, 1}, the cut singular values are (1, 1) with entropy ln 2, and G = 1/2 on every pair of unit vectors.

So a low cut entropy certifies that a rule can be split there; a high cut entropy does not show that it cannot.
The G3 results (AUC 1.000 on planted rules) are about learned operators on planted data and are not affected, but
the diagnostic should be described as operator-level and sufficient only.

Test: `test_operator_vs_grounding_factorability.py`, output in `test_operator_vs_grounding_factorability.out`
(5 positive trials with |G - product| <= 3.3e-16; the counterexample as above; ALL PASS).
