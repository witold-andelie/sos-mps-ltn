# Which Real Logic sentences can be quantified exactly at a cost independent of the number of groundings

Statements and proofs behind `experiments/fragment/`. Every statement is checked numerically in `test_fragment.py`
(T1 to T7), `test_numerics.py` (N1 to N4), `test_sampling_law.py` (L1 to L7) or `test_batch_size.py` (S1 to S10); the reference values there enumerate all groundings. Two independent
checks (2026-12-26) led to the corrections listed at the end. The algebra (sums and products of matrix-product forms, sums over chains) is standard:
weighted automata, tensor trains, semiring aggregation over acyclic joins. What is specific here is which Real Logic sentences it covers, which it does
not, and what sampling does to the value of a quantifier.

## 0. Setting

Positions 1, ..., K. Position k ranges over a finite non-empty set X_k with N_k elements. The groundings of a tuple of variables
form a set I, one of

- the Cartesian product X_1 x ... x X_K;
- the chain domain of relations R_1, ..., R_{K-1}: all tuples with (x_k, x_{k+1}) in R_k for every k < K. Graph walks
  (X_k = nodes, R_k = adjacency) and temporal walks (X_k = edges, R_k = "the next edge starts where this one ends, later and
  within the time window") are chain domains, and the Cartesian product is the chain domain with full relations.

Real Logic (Badreddine et al. 2022) in its product configuration:

    not a = 1 - a,   a and b = a b,   a or b = a + b - a b,   a -> b = 1 - a + a b.

The stable version uses pi0(a) = (1 - eps) a + eps and pi1(a) = (1 - eps) a with a small eps in [0, 1): `and` applies pi0 to both
arguments, `or` applies pi1 to both, `->` applies pi0 to the antecedent and pi1 to the consequent, `not` is unchanged. With
t_phi(x) in [0, 1], for short t(x), the truth value of a quantifier-free formula phi at the grounding x and a real p >= 1,

    G(forall_p x in I. phi) = 1 - ( (1/|I|) sum_{x in I} (1 - t(x))^p )^(1/p),
    G(exists_p x in I. phi) =     ( (1/|I|) sum_{x in I} t(x)^p )^(1/p).

A relativized quantifier (guarded quantifier in the LTN paper) replaces I by the subset S of groundings that satisfy a crisp
guard. Over an empty set, forall returns 1 and exists returns 0; no division by |I| or |S| takes place in that case.

Below, (x) is the Kronecker product, vec stacks the columns of a matrix, and A <= B for symmetric matrices means that B - A is positive semidefinite.

## 1. Matrix-product truth functions

**Definition 1.** f : X_1 x ... x X_K -> R has a matrix-product form of dimensions (D_1, ..., D_K) if there are matrices
M_k(x) in R^{D_k x D_{k-1}} for x in X_k, with D_0 = 1, and a vector l in R^{D_K} such that

    f(x_1, ..., x_K) = l^T M_K(x_K) ... M_2(x_2) M_1(x_1)      for all x.

Examples.
(a) A function of one position, f(x) = g(x_k): D_j = 1 for all j. The function g is arbitrary (for example a neural network).
(b) Form S. Each position has a matrix T_k in R^{q chi_k x chi_{k-1} d} with T_k^T T_k <= I and chi_0 = 1; an element x has a unit
    vector u_x in R^d; K_k^kappa(u) in R^{chi_k x chi_{k-1}}, kappa = 1, ..., q, are the q blocks of T_k (I (x) u); sigma_0 = 1,
    sigma_k = sum_kappa K_k^kappa(u_{x_k}) sigma_{k-1} K_k^kappa(u_{x_k})^T and G(x) = tr(P_m sigma_K) with P_m the projection onto the
    first m coordinates, 1 <= m <= chi_K. Here D_k = chi_k^2, M_k = sum_kappa K_k^kappa (x) K_k^kappa and l = vec(P_m).
(c) Form P, the square of a matrix-product amplitude: f(x) = (A_1(x_1) ... A_K(x_K))^2 / Z with A_k(x) in R^{chi_{k-1} x chi_k}, chi_0 = chi_K = 1 and a
    constant Z > 0: D_k = chi_k^2. FormN, a non-negative matrix product f(x) = l^T M_K(x_K) ... M_1(x_1) with non-negative chi_k x chi_{k-1} matrices: D_k = chi_k.
(d) The indicator of the tuples accepted by a deterministic automaton with s states that reads x_1, ..., x_K. Let Q_k(x) be the 0/1 matrix
    with entry (i', i) = 1 iff reading x at position k leads from state i to state i'. Then D_k = s, M_k(x) = Q_k(x) for k >= 2, M_1(x) is the
    column of Q_1(x) that belongs to the start state, and l is the indicator of the accepting states. Examples, r >= 0: at least one marked
    element (s = 2), exactly r marked elements (s = r + 2), at least r marked elements (s = r + 1).
(e) An atom that uses only some of the positions: 1 x 1 ones before its first position, identity matrices between and after its
    positions. The atom must read its positions in increasing order; if they decrease, transpose the matrices (l moves into the
    first one). Other orders have a form as well, with larger dimensions.

**Lemma 1 (algebra).** Let f and g have forms of dimensions D_k and D'_k. Then c f has dimensions D_k, f + g has D_k + D'_k,
f g has D_k D'_k, and a constant has 1.
*Proof.* Scale l; take block-diagonal matrices (stacked at k = 1) and stacked l; take Kronecker products, using
(A (x) A')(B (x) B') = (AB) (x) (A'B'); take all matrices equal to 1 and l = c. []

**Lemma 2 (sums).** Let f have a form of dimensions D_k and let I be the chain domain of R_1, ..., R_{K-1}. Put

    v_1(x) = M_1(x),     v_k(x) = M_k(x) sum_{x' : (x', x) in R_{k-1}} v_{k-1}(x')      (k = 2, ..., K).

Then sum_{x in I} f(x) = sum_{x in X_K} l^T v_K(x). With b_K(x) = l and
b_{k-1}(x) = sum_{x' : (x, x') in R_{k-1}} M_k(x')^T b_k(x'), the sum of f over the tuples of I with x_k = e equals
b_k(e)^T v_k(e), for all k and e.
*Proof.* v_k(x) is the sum of M_k(x_k) ... M_1(x_1) over the chains (x_1, ..., x_k) that end in x_k = x, by induction on k;
b_k(x) is the sum of (l^T M_K(x_K) ... M_{k+1}(x_{k+1}))^T over the chains (x_k = x, x_{k+1}, ..., x_K), by induction from
k = K. Distributivity gives both claims. []

Cost: O(sum_k N_k D_k D_{k-1} + sum_{k>=2} |R_{k-1}| D_{k-1}) operations. It grows with the sizes of the domains and relations and not with the number
|I| of their combinations; for K = 1, and for K = 2 on a chain domain, where |I| = |R_1|, there is nothing to gain. For the Cartesian product the sum
over neighbours is one vector for all x, so the state is one vector of length D_k and the second term is absent. For temporal walks the predecessors
of an edge are a contiguous range after sorting, and differences of prefix sums replace |R_{k-1}| by the number of edges.

## 2. Quantifier-free formulas

**Theorem 1.** Let phi be a quantifier-free formula built from atoms by the connectives of (stable) product Real Logic, with n
atom occurrences, where occurrence i has a matrix-product form of dimensions D_{i,k}. Let p >= 1 be an integer. Then
(1 - t_phi)^p and t_phi^p have matrix-product forms with dimensions at most prod_{i=1}^n (1 + D_{i,k} + ... + D_{i,k}^p).
Consequently G(forall_p x in I. phi) and G(exists_p x in I. phi) are obtained from two recursions of Lemma 2, one for the sum
and one with f = 1 for |I|, at the cost stated after Lemma 2 (if |I| = 0, the convention for empty sets applies). Where the matrices of the atoms are
computed from the parameters by differentiable elementary operations and the sum is positive (or p = 1), reverse-mode differentiation gives the
gradient at a constant multiple of the cost of the whole forward computation, atoms included.
*Proof.* Every connective, stable or not, is affine in each of its arguments. An atom occurrence lies in exactly one argument
at each connective above it, and a composition of affine maps is affine, so t_phi is affine in the truth value a_i of each
occurrence when the others are fixed. Hence t_phi = sum_{S subset of {1, ..., n}} c_S prod_{i in S} a_i, and (1 - t_phi)^p and t_phi^p
are polynomials of degree at most p in each a_i. The monomial prod_i a_i^{j_i} has dimensions prod_i D_{i,k}^{j_i} by Lemma 1,
and the sum over all j in {0, ..., p}^n has at most the stated dimension. Only monomials with non-zero coefficients are needed. Lemma 2 gives the
values; they are a composition of arithmetic operations and y -> y^(1/p), which is differentiable for y > 0 (everywhere if p = 1), so the cheap-gradient
principle of reverse-mode differentiation applies. []

The coefficients c_S follow from the 2^n values of t_phi at a in {0, 1}^n by Moebius inversion. An atom that occurs twice counts as
two occurrences; its powers can also be merged, which only lowers the dimension.

**Corollary 1 (guards).** If the guard is recognised by a deterministic automaton with s states, the sums over S are the sums
over I of the products with the indicator, so all dimensions are multiplied by s, and |S| is the sum of the indicator (if it is 0,
the convention for empty sets applies). At position k only the states that are possible after k elements and from which acceptance is still possible have
to be kept; for the addition of numbers with any number of digits these are at most 11 (carry plus digit). More generally, a soft guard g : X_1 x ... x X_K -> [0, 1] with a matrix-product form gives the weighted
quantifiers 1 - (sum_I g (1 - t)^p / sum_I g)^(1/p) and (sum_I g t^p / sum_I g)^(1/p) in the same way (1 and 0 if sum_I g = 0); a product of
per-position weights leaves the dimensions unchanged.

**Proposition 1 (clauses).** Let phi = (A_1 and ... and A_a) -> (B_1 or ... or B_b) in product Real Logic with the plain connectives,
a + b >= 1; an empty antecedent is true and is dropped, an empty consequent is false, so that phi = not (A_1 and ... and A_a). Then
1 - t_phi = prod_i A_i prod_j (1 - B_j).
(i) If every atom depends on one position, 1 - t_phi(x) = prod_k f_k(x_k), where f_k(e) in [0, 1] is the product of the factors
    at position k (1 if there is none). Then (1 - t_phi)^p has dimension 1 for every real p >= 1, and the sum over a chain domain
    is the scalar recursion v_1 = f_1^p, v_k(e) = f_k(e)^p sum_{e'} v_{k-1}(e').
(ii) Let I be non-empty. Put v_1 = f_1; for k >= 2 let b_k(e) be the maximum of v_{k-1} over the predecessors of e that are not marked unreachable; mark e
    unreachable if there is none, otherwise v_k(e) = f_k(e) b_k(e). Then the maximum of v_K over the reachable e is max_x (1 - t_phi(x)), the limit of
    1 - G(forall_p) for p -> infinity, and following a predecessor that attains each maximum gives a grounding that attains it.
(iii) If all atom occurrences but one depend on one position and the remaining occurrence, C, has dimensions D_k, then for integer p >= 1 the dimensions
    of (1 - t_phi)^p are D_k^p if that occurrence is in the antecedent and 1 + D_k + ... + D_k^p if it is in the consequent.
*Proof.* The implication has 1 - (1 - a + a b) = a (1 - b), the conjunction is the product, and
1 - (b_1 or ... or b_b) = prod_j (1 - b_j). The factors that depend on one position multiply M_k(x) by a number, which leaves
the dimensions unchanged. (ii) By induction, e is reachable iff a chain ends in it, and v_k(e) is then the largest product f_1(x_1) ... f_k(x_k) over these
chains, because multiplication by f_k(e) >= 0 commutes with the maximum of a non-empty set. With M = max_x (1 - t_phi(x)),
|I|^(-1/p) M <= 1 - G(forall_p) <= M. In (iii) expand (1 - C)^p by the binomial formula and use Lemma 1. []

## 3. Nested quantifiers

**Proposition 2 (one free variable).** Let phi be as in Theorem 1, k a position and psi(e) the value of a quantifier forall_p or
exists_p over the groundings of I with x_k = e. One forward and one backward recursion for the form of Theorem 1, and one of each for f = 1, give psi(e) for
every e in X_k (with the convention for empty sets where no grounding has x_k = e). The function psi depends on one position; it can therefore be used as an
atom (dimension 1) of another formula. If an outer quantifier binds only x_k, any aggregation function can be used for it, because its
|X_k| arguments are available one by one.
*Proof.* Lemma 2 (marginals) applied to the form of Theorem 1 and to f = 1. []

**Proposition 3 (nested quantifiers of one kind).** Let R_k(x) = {y : (x, y) in R_k} be the set of successors of x in X_k, deg_k(x) = |R_k(x)|, and let the
nested sentence be forall_p x_1 in X_1. forall_p x_2 in R_1(x_1). ... forall_p x_K in R_{K-1}(x_{K-1}). phi with one real p >= 1. Its value is

    1 - ( sum_{x in I} (1 - t_phi(x))^p / (N_1 prod_{k<K} deg_k(x_k)) )^(1/p),

and for exists_p it is ( sum_{x in I} t_phi(x)^p / (N_1 prod_{k<K} deg_k(x_k)) )^(1/p).
*Proof.* For K = 1 the claim is the definition. For K >= 2 let psi_{K-1} be the value of the innermost quantifier. If x_{K-1} has successors,
(1 - psi_{K-1})^p = (1/deg_{K-1}(x_{K-1})) sum_{x_K} (1 - t_phi)^p; otherwise psi_{K-1} = 1 by the convention for empty sets, so x_{K-1}
contributes 0, as if it were left out of the sum. Substituting this into the next quantifier and repeating the step gives the claim;
for exists_p replace 1 - t_phi by t_phi and use the value 0 of the empty case. []

The weights w_k(x) = 1/deg_k(x) (0 where deg_k(x) = 0; no tuple of I passes there) depend on one position, so for integer p the dimensions are those of
Theorem 1. The nested sentence weighs a walk by the probability that a uniform start and uniform steps produce it (the weights sum to
less than 1 if some walks end early), whereas the tuple quantifier weighs all walks equally; on Cartesian products the two agree.

## 4. What the construction cannot do

**Proposition 4 (other t-norms).** Let K = 2, X_1 = X_2 = {1, ..., N}, A(i) = i/N, B(j) = j/N. The matrix of the truth values of
A(i) and B(j) has rank 1 for the product conjunction and rank N for the Goedel conjunction min(a, b) and for the Lukasiewicz
conjunction max(0, a + b - 1). Every matrix-product form of the latter two has D_1 >= N.
*Proof.* A form of dimension D_1 writes the matrix as a product of an N x D_1 and a D_1 x N matrix, so its rank is at most D_1.
N min(i/N, j/N) = min(i, j) is L L^T with L the lower triangular matrix of ones, which is invertible. N max(0, i/N + j/N - 1) =
max(0, i + j - N) vanishes for i + j <= N and equals 1 for i + j = N + 1; with its columns in reverse order it is lower triangular with
ones on the diagonal, hence invertible. []

This excludes the construction, not every algorithm: for the minimum of two unary functions on a Cartesian product, sorting is fast.

**Remark (why structure is needed at all).** A deterministic algorithm that sees t only through its values at chosen groundings must
evaluate all |I| of them: run it on t = 1; if it skips x, changing t(x) to 0 changes G(forall_p) from 1 to 1 - |I|^(-1/p) but not the run.

## 5. Gradients and numerics

**Proposition 5.** Let b in [0, 1]^N, m = ((1/N) sum_j b_j^p)^(1/p) > 0, p >= 1. Then dm/db_j = (1/N) (b_j / m)^(p-1) >= 0 (with 0^0 = 1),
sum_j dm/db_j <= 1 and max_j dm/db_j <= N^(-1/p). Let I be non-empty and phi a quantifier-free formula of (stable) product Real Logic whose n atom
occurrences a_1, ..., a_n have values in [0, 1] and are differentiable in parameters theta. Then
|| grad_theta G(Q_p x in I. phi) || <= sum_{i=1}^n max_{x in I} || grad_theta a_i(x) || for Q in {forall, exists} wherever the generalized mean m is
positive (and everywhere if p = 1).
*Proof.* Differentiate. The power-mean inequality gives (1/N) sum b_j^(p-1) <= m^(p-1). From b_j^p <= N m^p, (b_j/m)^(p-1) <= N^(1-1/p).
By the proof of Theorem 1, t_phi is affine in each a_i, so its slope is t_phi(a_i = 1) - t_phi(a_i = 0), a difference of two truth values, hence in [-1, 1]. The chain rule and the
triangle inequality give the bound. []

So the quantifier never amplifies the gradient of the atoms, and a rule with n occurrences has at most n times the largest atom
gradient. For p > 1 and N >= 2 the generalized mean is not differentiable at b = 0, that is m = 0 (forall: every grounding satisfied; exists: none): as b
tends to 0 the partial derivatives stay in [0, N^(-1/p)] but have no limit, and a program that applies the chain rule at m = 0 evaluates 0 times infinity. A small constant inside the root avoids
this. Close to m = 0, a rounding error eta in the mean of b^p changes the value by about eta / (p m^(p-1)).

**Proposition 6 (Form S without the large subtraction).** With the notation of example (b), let R_k(u) = I - sum_kappa K_k^kappa(u)^T K_k^kappa(u),
which is positive semidefinite for unit u because v^T (sum_kappa K^T K) v = || T_k (v (x) u) ||^2 <= ||v||^2. With l_0 = 0 and
l_k = l_{k-1} + tr(sigma_{k-1} R_k(u_{x_k})),

    1 - G(x) = l_K + tr((I - P_m) sigma_K),

and all K + 1 terms of the right-hand side are non-negative. 1 - G has dimensions chi_k^2 + 1 (state (sigma_k, l_k)) and (1 - G)^2 has
dimensions chi_k^4 + chi_k^2 + 1 (state (sigma_k (x) sigma_k, l_k sigma_k, l_k^2)).
*Proof.* tr(sigma_{k-1}) - tr(sigma_k) = tr(sigma_{k-1} R_k), so l_k + tr(sigma_k) = tr(sigma_0) = 1 for every k, and
G = tr(sigma_K) - tr((I - P_m) sigma_K). For the square, sigma_k and l_k are linear in (sigma_{k-1}, l_{k-1}), and the products
sigma (x) l and l (x) sigma are equal, so one copy is enough. []

The usual expansion |I| - 2 sum G + sum G^2 subtracts numbers of the size of |I| and loses the digits of the violation when it is near
the rounding error of |I|. The form above sums the violations themselves. (Single entries of sigma_k can be negative, so this is not a
statement about every addition inside the recursion.)

**Proposition 8 (Form S contains the two simpler classes).** Let the inputs be unit vectors.
(i) Form P in the version used here has the amplitude psi(u) = A_1(u_1) ... A_K(u_K) with matrices A_k(u) = sum_i u_i A_k[:, i, :] that are linear in u,
    not identically zero, and the value psi(u)^2 / Z with Z = ||psi||^2, the squared Euclidean norm of the tensor psi (any Z >= ||psi||^2 works as well).
    Every such predicate is a Form S predicate with q = chi_K = m = 1 and bond dimensions that are not larger. A constant Z below ||psi||^2 can give
    values in [0, 1] too, but not a Form S predicate: (u_1^T u_2)^2 on the unit circle has ||psi||^2 = 2 and needs an operator E with E not <= I.
(ii) FormN in the version used here has site tensors B_k in R^{chi_{k-1} x d x chi_k} with non-negative entries and sum_b B_k[a, i, b] = 1, a readout
    r in [0, 1]^{chi_K} and the value sum_b v_K[b] r_b, where v_0 = 1 and v_k[b] = sum_{a, i} v_{k-1}[a] (u_k)_i^2 B_k[a, i, b]. Every such predicate is a
    Form S predicate with the same chi_1, ..., chi_{K-1}, final bond dimension 2, m = 1 and Kraus dimensions q_k = chi_{k-1} d (Form S with one q for all
    sites: q = max_k q_k, unused rows zero).
*Proof.* (i) Write the amplitude vector psi / ||psi|| as a chain of maps with orthonormal rows (QR decompositions from left to right, the triangular factor
passed on; the last factor is +1 or -1, and of modulus below 1 if Z > ||psi||^2, which keeps T_K^T T_K <= I). These maps are site maps with q = 1, and tr(P_1 sigma_K) is the squared amplitude. (ii) Replace B_K by the two-valued
map with B'_K[a, i, 1] = sum_b B_K[a, i, b] r_b and B'_K[a, i, 2] = 1 - B'_K[a, i, 1], and let T_k send the basis vector (a, i) to
sum_b sqrt(B_k[a, i, b]) |b> (x) |kappa = (a, i)>. The images are orthonormal, so T_k^T T_k = I. Since the Kraus index records (a, i),
sigma_k = sum_{a, i} (sigma_{k-1})_{aa} (u_k)_i^2 beta_{a,i} beta_{a,i}^T with beta_{a,i}[b] = sqrt(B_k[a, i, b]); its diagonal follows the recursion of v_k,
and the readout is its first diagonal entry. []

Without the bound T^T T <= I the inclusions are known for locally purified states (Glasser et al. 2019). Checked in `test_containment.py`.

## 6. What sampling does to a quantifier

Let I be non-empty, p >= 1 real and B >= 1 an integer. Let v(x) = (1 - t_phi(x))^p for x in I, or more generally any v : I -> [0, infinity) whose mean
r = E[v] > 0 under the uniform distribution on I defines the violation m = r^(1/p) (for a sentence relativized to a non-empty S, (1 - t_phi)^p is
multiplied by the indicator of S and by |I|/|S|). Let r_B be the mean of v over B independent uniform draws and m_B = r_B^(1/p) the sampled violation.

**Proposition 7.** (i) E[r_B] = r and Var(r_B) / r^2 = (kappa - 1) / B with kappa = E[v^2] / E[v]^2.
(ii) If v vanishes outside a subset with share s of I, then kappa >= 1/s, with equality iff v is constant on the subset.
(iii) E[m_B] <= m, and if v vanishes outside a subset with share s, E[m_B] <= P(r_B > 0)^(1-1/p) m <= min(1, B s)^(1-1/p) m.
(iv) E[m_B] >= (1 + (kappa - 1) / B)^(-(1-1/p)) m.
(v) If a subset H of share h carries the fraction 1 - delta of the violation, sum_{x in H} v(x) = (1 - delta) sum_{x in I} v(x), then
    E[m_B] <= ( (1 - delta)^(1/p) min(1, B h)^(1-1/p) + delta^(1/p) ) m.
*Proof.* (i) is the variance of a mean of independent draws. (ii) Cauchy-Schwarz on the subset gives E[v]^2 <= s E[v^2]. (iii) With
P = P(r_B > 0), Jensen's inequality for the concave function y -> y^(1/p) under the conditional distribution gives
E[m_B] = P E[r_B^(1/p) | r_B > 0] <= P (r / P)^(1/p) = P^(1-1/p) m, and P <= 1 - (1 - s)^B <= min(1, B s).
(iv) For p = 1 this is E[r_B] = r. For p > 1 the logarithm of E[X^c] is convex in c > 0 for a non-negative X with E[X] > 0 (Lyapunov). With
X = r_B and 1 = lambda / p + 2 (1 - lambda), lambda = p / (2p - 1), this gives E[X] <= E[X^(1/p)]^lambda E[X^2]^(1-lambda), hence
E[X^(1/p)] >= E[X]^(2-1/p) E[X^2]^(-(1-1/p)); insert E[X] = r and, by (i), E[X^2] = r^2 (1 + (kappa - 1) / B).
(v) Split v into its parts on H and outside, with means (1 - delta) r and delta r, and use (a + b)^(1/p) <= a^(1/p) + b^(1/p). Part (iii)
bounds the expectation of the first term, Jensen's inequality that of the second. []

s_eff = 1/kappa is the share of the groundings that effectively carry the violation (the paper uses s_eff; |I| s_eff = (sum v)^2 / sum v^2 is Kish's effective
sample size of the weights v), and B s_eff is the expected number of such groundings in a batch. For integer p, and for every real p >= 1 in the case of
Proposition 1 (i), kappa = |I| sum v^2 / (sum v)^2 follows from the sums of the exact construction with exponents p and 2p and the count |I|. A relative error eps of r needs about (kappa - 1) / eps^2 draws. When the training loss is
affine in the value of the quantifier, training on samples optimizes E[m_B] in place of m: for p > 1 and B s < 1 the violation of a rule that is violated
on a share s of the domain enters with at most (B s)^(1-1/p) of its size, which is sqrt(B s) for p = 2; for p = 1 the sampled value is unbiased.

**Corollary 2 (a decision rule).** (a) If eps > 0 and B >= (kappa - 1) / eps, the relative standard error of r_B is at most sqrt(eps) and
E[m_B] >= (1 - (1 - 1/p) eps) m. (b) If the violation sits on a share s of the domain and B s <= eps < 1, then E[m_B] <= eps^(1-1/p) m.
(c) If v is constant on its support and s is the share of the support, then kappa = 1/s, and the bound min(1, B s)^(1-1/p) m of (iii) and the bound (iv)
differ by a factor of at most 2^(1-1/p) for every B.
*Proof.* (a) (1 + y)^(-c) >= 1 - c y for c in [0, 1], y >= 0. (b) is (iii). (c) The quotient of the bounds is
(min(1, B s) (1 + (1/s - 1) / B))^(1-1/p); for B s <= 1 the base is B s + 1 - s <= 2, and for B s >= 1 it is 1 + (1 - s) / (B s) <= 2. []

**Corollary 3 (masked mean, the usual treatment of guards).** Let S be a guard of share s > 0, let v = (1 - t_phi)^p without the
factor |I|/|S| and E_S[v] > 0, and put kappa_S = E_S[v^2] / E_S[v]^2 and m = E_S[v]^(1/p) for the uniform distribution on S. Draw B groundings from I, let n be
the number that satisfy the guard, use the violation ((1/n) sum of v over these n)^(1/p), and leave the sentence out of the step (violation 0) if n = 0. The sampled violation m~_B then satisfies, for every p >= 1 including p = 1,

    m E[ 1{n > 0} (1 + (kappa_S - 1) / n)^(-(1-1/p)) ]  <=  E[m~_B]  <=  (1 - (1 - s)^B) m  <=  min(1, B s) m.

*Proof.* Given n >= 1 the accepted groundings are independent uniform draws from S; apply (iv) and Jensen's inequality, and take the mean over n. []

On the whole domain, v multiplied by the indicator of S has kappa = kappa_S / s, so B / kappa = B s / kappa_S: the number of guarded draws per
batch divided by kappa_S. Sampling inside the guard (stratified sampling) replaces kappa by kappa_S.

**Remark (what sampled training optimizes).** For a fixed B the distribution of the batches does not depend on theta, and there are finitely many
batches. Where m_B is differentiable for each of them, grad E[m_B] = E[grad m_B]: a step with the sampled value is an unbiased stochastic gradient
step for E[m_B], not for m; the same holds for a loss that is affine in the values of several quantifiers, such as 1 minus the mean satisfaction, but not for a
non-linear aggregation of them, which adds a bias of its own even for p = 1. The bounds above therefore bound the objective that is trained. They say
nothing about the additional effect of the gradient noise on an optimizer such as Adam. Objectives of this kind, a non-linear function of an expectation, are known from stochastic
compositional optimization (Wang, Fang, Liu 2017).

## 7. How large a batch has to be, and what the exact cost depends on

Additions of 2026-12-26, tested in `test_batch_size.py`; the statements on batch sizes also with every batch enumerated in `../qalg/statement_checks.py`.

**Corollary 4 (batch size).** Let p > 1 and E[v] > 0; write s_eff = 1 / kappa.
(i) For theta in (0, 1) and B >= (1 - 1/p) / (theta s_eff) a batch reports on average at least the fraction 1 - theta of the violation, E[m_B] >= (1 - theta) m.
(ii) If a set H of groundings of share h carries all but a fraction xi in [0, 1) of E[v], then E[m_B] <= ( (B h)^(1-1/p) + xi^(1/p) ) m.
(iii) Let phi be a clause over unary atoms with the plain connectives on a Cartesian product, f_k the product of the violation factors at position k (Proposition 1),
and s_eff,k = E[f_k^p]^2 / E[f_k^(2p)] for x_k uniform on X_k. Then s_eff = prod_k s_eff,k.
*Proof.* (i) (1 + y)^(-c) >= 1 - c y for c in [0, 1], y >= 0, applied to Proposition 7 (iv) with c = 1 - 1/p and y = (1/s_eff - 1) / B, gives a fraction of at least
1 - (1 - 1/p) / (B s_eff). (ii) Proposition 7 (v) with 1 - delta <= 1. (iii) v = prod_k f_k(x_k)^p, and the coordinates of a uniform grounding are independent and uniform, so
E[v] and E[v^2] are products. []

*What (i) to (iii) say.* B s_eff = 10 is enough to miss at most 5 % (p = 2) or 8.3 % (p = 6) of the violation on average. Every further premise on a variable of its own multiplies the sufficient
batch by the inverse effective share of that premise, while the recursion needs one more pass over the elements. On walks the positions are not independent and (iii) does not hold
(control S7), but the tendency is the same: with p = 6 on the AML walks 1/s_eff was about 8,800 for two premises and 440,000 to 3.1 million for four. Part (ii) is needed for
neural predicates: a sigmoid is never exactly 0 or 1, so every grounding is violated a little, the share s of violated groundings is 1, and Proposition 7 (iii) says nothing.

**Remark (exponent).** For fixed truth values s_eff = E[v0^p]^2 / E[v0^(2p)], v0 = 1 - t, does not increase with p: with L(tau) = log E[v0^tau], which is convex (Lyapunov), log s_eff = 2 L(p) - L(2p) has the
derivative 2 L'(p) - 2 L'(2p) <= 0. A further premise on a variable that already occurs can raise or lower s_eff.

**Remark (importance sampling).** A single draw x with probability q(x) = v(x) / sum v, weighted by 1 / (|I| q(x)), returns E[v] without error, but q needs the sum that the exact recursion computes. Draws in proportion to
the violation 1 - t itself can leave a large variance for p > 1.

**Remark (break-even batch).** Let B_eq be the batch size at which a training step with a batch costs as much as an exact step. If B_eq s_eff is well above 10, a batch that is cheaper than the exact
evaluation is sufficient by (i). If B_eq s_eff is below about 1, every cheaper batch contains less than one effectively violated grounding and Proposition 7 (iv) guarantees little. It is not a proof
that sampling fails; see the example at the end of this file.

**Remark (a batch cannot diagnose itself).** The estimate of B s_eff from the batch, (sum_j v_j)^2 / sum_j v_j^2, is at least 1 whenever some v_j > 0, because all v_j >= 0. So it cannot show that
B s_eff is below 1. The exact recursion gives s_eff (exponents p and 2p).

**Remark (constant in the root).** With (r + delta)^(1/p) in place of r^(1/p), delta > 0, the derivative is finite at r = 0 and the reported violation grows by at most delta^(1/p), since y -> y^(1/p) is
subadditive; the bound is attained at r = 0. The training programs use delta = 1e-9 with p = 2 (3.2e-5) in the studies with guarded sentences and 1e-30 with p = 1, 2, 6 (at most 1.0e-5) in those with clauses.

**Remark (connectives).** A function of two arguments that is affine in each of them is determined by its values at the four corners. So the product connectives are the only connectives of this kind that agree
with Boolean logic. Polynomial connectives of higher degree would also be covered by Theorem 1, with larger dimensions; for the minimum and the Lukasiewicz conjunction see Proposition 4.

**Remark (cost for dimensions of at most D on temporal walks).** Given the matrices, the recursion of Lemma 2 takes O(K |E| D^2) operations on |E| edges, and reverse mode stores O(K |E| D) numbers if the
matrices are formed again in the backward pass. For one Form S atom with integer p the state has chi^(2p) entries, but a site acts on one copy of the bond state after the other, which takes
O(p chi^(2p+1) q) operations per edge and position instead of chi^(4p). Sizes for chi = 4: 16, 256, 4,096 (atom in the antecedent of a clause) and 17, 273, 4,369 (atom alone or in the
consequent) for p = 1, 2, 3.

## Corrections after the independent checks

First check (gemini-4-hydrogen-high): occurrences instead of atoms in Proposition 5; empty consequent, empty maximum and the binomial step in Proposition 1;
dead ends in the weights of Proposition 3; conventions for empty sets in Corollary 1 and Proposition 2; the definition of the stable connectives; the
definition of Form S and the start column of the automaton; the wording of Proposition 6 (not every addition is of non-negative numbers); the
normalization of guarded sentences and part (iii) in Section 6.

Second check (gemini-4-carbon-high, on the version before parts (iv), (v) of Proposition 7, Corollaries 2 and 3 and the last remark were added): the product
0 times minus infinity and the missing proof in Proposition 1 (ii); occurrences instead of atoms in Proposition 1 (iii) (an atom that occurs twice in a
clause gives rank 5 where the old wording claimed 4); the class of formulas in Proposition 5 and the case N = 1; the range of v for guarded sentences and
the condition on the loss in Section 6; what the cost depends on, and K = 1, 2, after Lemma 2; real instead of integer p in Proposition 3; the number of
recursions in Proposition 2; definitions of Form P and FormN; the domain of a soft guard; notation.

Third check (gemini-4-carbon-high, all statements, with the parts that were new): Propositions 1 to 7, both lemmas, the theorem, Corollary 1 and the remarks were
confirmed. Corrected: the definition of Form P in Proposition 8 (i) (linear site matrices and Z >= ||psi||^2 were not stated); integer p for the computation of kappa;
positive share and violation of the guard in Corollary 3; eps > 0 and the bound that is meant in Corollary 2. The check also gave the simplest case in which
B s_eff is small and the violation is not suppressed: one grounding with violation 1 among 10^6 with violation 0.01 has, for p = 2 and B = 1, B s_eff = 0.01 and
E[m_1] / m = 0.995, because the many mild violations carry most of m.
