# Task G2: exact quantifier contraction versus brute force and versus sampling

## Rules (read first)

- Work only inside the current directory. Use relative paths only. Never read or write outside it.
- The only programs you may run are Python scripts you wrote in this directory, as
  `py -3.13 -X utf8 <script>.py`. No network, no installs, no git, no other tools.
- Start writing code early; iterate against the brute-force ground truth.
- Python 3.13 has numpy, scipy, torch (CPU), opt_einsum, networkx.
- Every script must: call `torch.set_num_threads(2)`, use float64, fix all seeds, finish in
  under 15 minutes, use under 2 GB RAM, and write its complete stdout to a log file next to it.
- The source of truth is brute-force enumeration. Every identity below must be checked against
  it and the maximum absolute difference printed. Report raw numbers; never describe a check
  as passing without the printed difference.

## Background

A K-ary predicate gets a truth value in [0,1] for a tuple of entities (x_1..x_K). The entity at
position k has a unit vector u in R^d.

### Predicate form S

For each site k an unconstrained matrix Theta_k with (chi_k * q) rows and (chi_{k-1} * d)
columns, chi_0 = 1. On every forward pass turn it into T_k with operator norm 1: if
rows <= columns, T_k = Q^T with Q from the reduced QR of Theta_k^T; otherwise T_k = Q from the
reduced QR of Theta_k.
Density propagation: sigma_0 = [[1]]. For k = 1..K:
  X = kron(sigma_{k-1}, R_k)        (index order: bond, then physical)
  Y = T_k X T_k^T                   (index order: bond, then Kraus index of size q)
  sigma_k = partial trace of Y over the Kraus index
For one tuple R_k = u_k u_k^T and the truth value is G = sum of the first m diagonal entries of
sigma_K. G is in [0,1].

### Claims to verify

C1. Cartesian mean. Position k has a domain of N entities. The mean of G over all N^K tuples
equals the same propagation with R_k = rho_k = (1/N) sum_x u_x u_x^T.

C2. Walks on a graph. One node set of N nodes with embeddings u_x, a directed graph with edge
set E. A walk is (x_1..x_K) with (x_k, x_{k+1}) in E. The sum S of G over all walks equals a
dynamic programme over nodes: Sigma_1(x) = partial trace of T_1 (u_x u_x^T) T_1^T;
Sigma_{k+1}(y) = partial trace of T_{k+1} kron(sum over x with (x,y) in E of Sigma_k(x), u_y u_y^T) T_{k+1}^T;
S = sum_y of (first m diagonal entries of Sigma_K(y)). The number of walks comes from powers
of the adjacency matrix; mean = S / count.

C2b (optional, do it last). Closed walks, with the extra condition (x_K, x_1) in E: run the
dynamic programme once per start node. Verify on small graphs only.

C4a. Unary factor. For a unary predicate b(x_1) in [0,1], the mean of G(x_1..x_K) * b(x_1) over
the Cartesian domain equals C1 with rho_1 replaced by (1/N) sum_x b(x) u_x u_x^T.

C4b. Product of two K-ary predicates A and B (independent parameters, same K) over the same
tuple. The mean of G_A * G_B over the Cartesian domain equals a joint propagation on the
product bond space with the per-site second moment (1/N) sum_x (u_x u_x^T) kron (u_x u_x^T).
Derive the index ordering yourself; brute force decides. With A = B this gives mean(G^2), so
also verify the p = 2 universal aggregator 1 - sqrt(mean((1 - G)^2)).

## Deliverable: `g2_contraction.py` (one entry point; helper modules allowed)

Part 1, correctness. For each claim, several random instances (at least 5 seeds), sizes small
enough for brute force (at most 2e6 tuples or walks). Use d in {4, 8}, K in {2, 3, 4, 5},
chi in {2, 4}, q in {1, 2}, m in {1, chi}. Graphs: random directed, average out-degree 3,
N in {20, 50}. Print per claim: number of instances, max abs difference, max relative difference.

Part 2, scaling. Wall-clock time of contraction and of brute force (where feasible, else "n/a"):
- C1: N in {8, 16, 32, 64, 256}, K in {2, 3, 4, 5, 6}, d = 8, chi = 4, q = 2.
- C2: N in {50, 200, 1000, 5000}, K in {3, 4, 5, 6}, average out-degree 3, d = 8, chi = 4, q = 2.
  Also print the number of walks.
- C4b: chi in {2, 4, 8}, d in {4, 8}, K = 4, N = 32 (contraction only where brute force is too big).

Part 3, exact versus sampled quantifier. K = 4, d = 8, N = 64 per position (1.68e7 tuples).
Two predicates:
- "rare": T_k = a_k^T (chi = 1, q = 1, m = 1) for fixed random unit vectors a_k, so
  G = prod_k (a_k . u_k)^2. At each position 3 of the 64 entities are special,
  u = normalize(a_k + 0.05 * noise); the others are u = normalize(r - 0.9 (r . a_k) a_k) for
  random r.
- "dense": a random form-S predicate, chi = 4, q = 2, m = 2, all embeddings random unit vectors.
For batch sizes B in {64, 256, 1024, 4096}, 1000 independent batches of B uniformly sampled
tuples each. Report per predicate and B: exact mean (by contraction), mean of the estimates,
relative bias, coefficient of variation of the estimate, fraction of batches containing no
tuple with G > 0.5. Then gradients: treat Theta_k as parameters (torch autograd through the
QR), compute the exact gradient of the mean by contraction and the sampled gradient for 200
batches per B; report mean and minimum cosine similarity to the exact gradient, and the wall
time of one exact gradient versus one sampled gradient.

Write all numbers to `results.json`, print the tables, and tee stdout to `g2_contraction.log`.

## Deliverable: `REPORT.md`

1. What you implemented, file by file, and any deviation from this brief (with the reason).
2. The complete, verbatim stdout of the final run (from the log file).
3. For each claim C1, C2, C2b, C4a, C4b and the p = 2 aggregator: "verified" or "not verified",
   with the max abs difference. If a claim as stated is wrong, say so and give the corrected
   statement that brute force supports.
4. The Part 2 and Part 3 tables.
5. Anything unfinished or uncertain.
