# Exact p = 2 quantifier on walk domains (editor's derivation, 2026-11-15)

Notation as in sections/03_predicates.tex and 04_quantification.tex (v1).

## Claim
For a temporal (or static-graph) walk domain W_K,
  Z^(2) := sum_{w in W_K} G_S(w)^2
is computed exactly by the forward recursion of Prop. temporal-fb applied to a two-copy state.

Two-copy channel, for Omega in R^{chi_{k-1}^2 x chi_{k-1}^2}:
  Phi_k^{(2)}(Omega; u) = sum_{kappa,kappa'=1}^q (K_k^{(kappa)}(u) ⊗ K_k^{(kappa')}(u)) Omega (K_k^{(kappa)}(u) ⊗ K_k^{(kappa')}(u))^T
so that Phi_k^{(2)}(Delta ⊗ Delta'; u) = Phi_k(Delta; u) ⊗ Phi_k(Delta'; u)  (mixed-product property),
and Phi_k^{(2)} is linear in Omega.

Forward recursion:
  Omega_1(e) = Phi_1^{(2)}(1; u_e) = Sigma_1-state ⊗ itself  (= sigma_1(u_e) ⊗ sigma_1(u_e)),
  Omega_k(e) = Phi_k^{(2)}( sum_{e' in N_in(e)} Omega_{k-1}(e'); u_e ),  k = 2..K.
Readout:
  Z^(2) = sum_e tr( (P_m ⊗ P_m) Omega_K(e) ).

Proof (induction): Omega_k(e) = sum over prefixes (e_1 ≺ ... ≺ e_k = e) of sigma_k(prefix) ⊗ sigma_k(prefix),
where sigma_k(prefix) is the Form S bond state of eq. form-s-rec along the prefix. k = 1: definition.
Step: linearity of Phi^{(2)} moves the sum over e' inside; the mixed-product property gives
Phi_k^{(2)}(sigma ⊗ sigma; u_e) = Phi_k(sigma; u_e) ⊗ Phi_k(sigma; u_e). Readout:
tr((P ⊗ P)(sigma_K ⊗ sigma_K)) = tr(P sigma_K)^2 = G_S(w)^2.

Then with N_w > 0 and Z from Prop. temporal-fb:
  G(forall_2) = 1 - sqrt( 1 - 2 Z / N_w + Z^(2) / N_w ).

Equivalent view: G_S(u_{1:K})^2 = (u_{1:K} ⊗ u_{1:K})^T (E ⊗ E) (u_{1:K} ⊗ u_{1:K}) up to a fixed permutation of
tensor factors, and E ⊗ E is again an operator MPS with bond chi_k^2, Kraus rank q^2, 0 ⪯ E ⊗ E ⪯ I.
So the squared predicate is itself a Form S predicate on the embeddings u_e ⊗ u_e.

## Cost (uniform chi, per edge and position)
- Build the q Kraus matrices K^{(kappa)}(u_e): O(chi^2 q d) (shared with p = 1).
- Apply Phi^{(2)} as two successive one-copy channels: reshape Omega to [b1, b2, b1', b2'];
  copy 1 acts on (b1, b1') with (b2, b2') as a batch of chi^2: O(chi^2 * chi^3 q) = O(chi^5 q); copy 2 likewise.
  (Order matters for intermediates: copy 1 maps chi_{k-1} -> chi_k on its indices first.)
- Total time O(K |E| (chi^2 q d + chi^5 q)), memory O(|E| chi^4) per stored position
  (O(K |E| chi^4) with gradients by reverse-mode differentiation), independent of N_w.
- Only the forward pass is needed for the value Z^(2); gradients by autograd through the forward pass
  (the adjoint of the predecessor neighbour sum is the successor sum, as for p = 1).
- Static graph walks (C2): same argument with Sigma_k(v) over vertices.

## Remark (not to be claimed beyond this)
Integer p >= 2: p-fold tensor power of the state, memory chi^{2p}; sum (1-G)^p by the binomial
expansion over Z^(j), j <= p. Exact but with cancellation; not implemented or tested.

## To verify (sub-agent, then coordinator re-run)
1. Brute force vs recursion for Z^(2) and G(forall_2) on small random temporal graphs
   (several |E|, D, K = 2..4, chi in {1,2,3}, q in {1,2}, d in {2,3,4}, float64): rel. err < 1e-10.
2. Gradients wrt Theta_k and u_e: autograd of the recursion vs autograd of brute force, rel. err < 1e-8.
3. Static graph walks (C2) likewise on a small graph.
4. Timing and peak memory on the AML HI-Small graph (5,078,345 edges), K = 3, D = 1440, with and
   without gradient, for chi in {2, 4} (q, d, m as in the p = 1 timing of tab:exactness); report OOM honestly.
