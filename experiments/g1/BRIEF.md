# Task G1: expressivity of three predicate forms (numerical experiment)

## Continuation note (read first)

An earlier run stopped because `import torch` failed with a DLL error. That is fixed in the
environment now: `import torch` works with the two allowed commands, with no change needed in
your scripts. Do not add any DLL workaround. The files `g1_check.py` and `g1_models.py` in this
directory are from the earlier run and have never been executed: review them against this
brief, fix what is wrong, and continue from there.

## Rules (read first)

- Work only inside the current directory. Use relative paths only. Never touch anything outside it.
- Use file tools to read, search and write. The ONLY shell commands you may run are these two,
  typed exactly as written (no extra arguments, no pipes, no redirection, no `cd`):
  - `py -3.13 -X utf8 g1_check.py`
  - `py -3.13 -X utf8 g1_expressivity.py`
  Any other command ends the whole run immediately. Do not run a command "to wait"; use the
  tool's own command-status mechanism.
- Start writing code early. Do not spend the run only reading or reasoning.
- No network, no installs, no git. Python 3.13 has numpy, scipy, torch (CPU), opt_einsum.
- Each script must: call `torch.set_num_threads(2)`, use float64, fix all seeds, finish in under
  15 minutes, use under 2 GB RAM, and write its own complete stdout to a log file
  (`g1_check.log`, `g1_expressivity.log`) in addition to printing it.
- Report raw numbers. Do not soften, explain away or round off a result that looks bad.

## Background

A K-ary logical predicate is given a truth value in [0,1] for a tuple of entities
(x_1, ..., x_K). Each entity at position k has a unit vector u_k in R^d. We compare ways to
parameterize the truth value G(u_1, ..., u_K).

### Form P (pure state)

Tensors A_k of shape (chi_{k-1}, d, chi_k), chi_0 = chi_K = 1.
Amplitude a = M_1 M_2 ... M_K with M_k = sum_i u_k[i] * A_k[:, i, :].
Norm Z = <W|W>, computed by the transfer contraction E_0 = [[1]],
E_k = sum_i A_k[:, i, :]^T E_{k-1} A_k[:, i, :], Z = E_K.
Truth value G = a^2 / Z.

### Form S (sum of squares with operator bound 0 <= E <= I)

For each site k an unconstrained parameter matrix Theta_k with (chi_k * q) rows and
(chi_{k-1} * d) columns, chi_0 = 1. Turn it into T_k with operator norm 1 on every forward pass:
if rows <= columns, T_k = Q^T where Q comes from the reduced QR of Theta_k^T (orthonormal rows);
otherwise T_k = Q from the reduced QR of Theta_k (orthonormal columns).
Density propagation: sigma_0 = [[1]] (1 x 1). For k = 1..K:
  X = kron(sigma_{k-1}, u_k u_k^T)              (index order: bond alpha, then physical i)
  Y = T_k X T_k^T                               (index order: bond beta, then Kraus kappa of size q)
  sigma_k = partial trace of Y over kappa       (chi_k x chi_k)
Truth value G = sum of the first m diagonal entries of sigma_K.
Because each step cannot increase the trace, 0 <= G <= 1. q = 1 gives a plain matrix product
operator; q > 1 lets the rank of E grow.

### Form N (monotone, non-negative)

Features phi_k = u_k squared entrywise (a probability vector). Tensors
B_k[alpha, i, :] = softmax over the last index of unconstrained parameters, shape
(chi_{k-1}, d, chi_k), chi_0 = 1. v_0 = [1]; v_k[beta] = sum_{alpha,i} v_{k-1}[alpha] phi_k[i] B_k[alpha,i,beta].
Readout r = sigmoid(unconstrained vector of length chi_K). G = sum_beta v_K[beta] r[beta].

### Form M (reference)

G = sigmoid(MLP(concatenate(u_1..u_K))) with two hidden layers of 64 ReLU units.

## Deliverable 1: `g1_check.py` (sanity checks, no training)

Print one line per check, starting with `PASS` or `FAIL`, followed by the measured numbers.

1. Form S, d=3, K=3, chi=(3,3,3), q=2, m=2, random Theta. Build the dense 27 x 27 operator E
   explicitly (apply the maps to every basis product state, keeping the Kraus indices, to get
   the dense linear map, then E = map^T Pi map). Check: E symmetric; all eigenvalues in
   [-1e-9, 1+1e-9]; for 1000 random product states, w^T E w (w = u_1 x u_2 x u_3) equals the
   density-propagated G to 1e-10. Print min/max eigenvalue and max abs difference.
2. Forms P, S, N: for 100000 random tuples of unit vectors (d=4, K=3, chi=4), G is in [0,1].
   Print min and max.
3. Form P bound. d in {4, 8}, K in {2, 3}, N = 20 random unit embeddings per position.
   rho_k = (1/N) sum_x u_x u_x^T. For 20 random pure states W (chi = 4) check that the
   brute-force mean of G over all N^K tuples (a) equals <W| rho_1 x ... x rho_K |W> / Z computed
   by contraction, to 1e-10, and (b) is <= prod_k lambda_max(rho_k). Also evaluate the product
   state built from the top eigenvectors of each rho_k and check it attains the bound to 1e-10.
   Print, per (d, K): the bound, the largest mean among the random W, the mean of the product
   state, the max abs difference in (a).

## Deliverable 2: `g1_expressivity.py` (training experiments)

Common settings: K = 3, d = 8, embeddings FIXED (not trained), full-batch Adam, 2000 steps,
binary cross-entropy on clamp(G, 1e-6, 1-1e-6), learning rate chosen from {0.003, 0.01, 0.03}
by final training loss (report which), 3 seeds per configuration.

Configurations:
- P: chi in {2, 4, 8}
- S with q = 1: chi in {4, 8}, m = chi/2
- S with q = 2: chi in {4, 8}, m = chi/2
- S with q = 4: chi in {4, 8}, m = chi/2
- N: chi in {4, 8}
- M
(chi means every internal bond and, for S and N, the last bond too.) Report the number of
trainable parameters of every configuration.

Task A, "same group". One shared set of 60 entities, hidden class c in {0..C-1}, equal class
sizes. Prototypes p_c: C random orthonormal vectors in R^8. Embedding
u_x = normalize(p_c + eps), eps ~ N(0, (0.3^2 / d) I). The predicate is true iff all three
entities have the same class. Train on 2000 positive + 2000 negative tuples drawn at random,
test on 2000 + 2000 other tuples. Run C = 3 and C = 6.
Known check: for Form P the mean G over positives cannot exceed about 1/C (the positives of
different classes are nearly orthogonal). If Form P exceeds it clearly, there is a bug.

Task B, "threshold on a hidden score". 60 entities, hidden score s_x uniform in [0,1].
u_x = normalize([cos(pi s_x / 2), sin(pi s_x / 2), 0.1 * eps]) with eps ~ N(0, I) of length 6.
True iff s_1 + s_2 + s_3 >= 1.8. Train 2000 + 2000, test 2000 + 2000.

Task C, "memorization". 30 random unit embeddings per position (three separate sets). Choose
M random tuples as positives and M as negatives, M in {8, 32, 128}. Train on them; report on
the same tuples.

Metrics for every (task, configuration), mean and standard deviation over seeds:
mean G on positives, mean G on negatives, accuracy at threshold 0.5, AUC, final training loss.
For Tasks A and B report train and test separately.

Write all numbers to `results.json` and print one table per task.

## Deliverable 3: `REPORT.md`

1. What you implemented, file by file, and any deviation from this brief (with the reason).
2. The complete, verbatim stdout of both scripts (from the log files).
3. One table per task with the metrics above.
4. For each of these statements, write "met" or "not met" with the numbers, nothing more:
   - Task A (C=3 and C=6): some Form S configuration reaches test mean G on positives >= 0.8
     and on negatives <= 0.2.
   - Task A: every Form P configuration has mean G on positives <= 1/C + 0.1.
   - Task B: some Form S configuration reaches test accuracy >= 0.9.
   - Task C, M = 128: some Form S configuration reaches accuracy >= 0.95.
5. Anything unfinished or uncertain.
