# Task G1b: embedding collapse and label efficiency under an exact logic loss

## Rules (read first)

- Work only inside the current directory. Use relative paths only. Never touch anything outside it.
- Use file tools to read, search and write. The ONLY shell commands you may run are these two,
  typed exactly as written (no extra arguments, no pipes, no redirection, no `cd`):
  - `py -3.13 -X utf8 g1b_check.py`
  - `py -3.13 -X utf8 g1b_collapse.py`
  Any other command ends the whole run immediately. Do not run a command "to wait"; use the
  tool's own command-status mechanism.
- `import torch` works. Do not add any DLL workaround.
- Start writing code early. Each script must: call `torch.set_num_threads(2)`, use float64, fix
  all seeds, use under 2 GB RAM, finish in under 30 minutes, and write its complete stdout to a
  log file (`g1b_check.log`, `g1b_collapse.log`) in addition to printing it. Print progress
  after every condition so a partial run still leaves data. If your first timing shows the full
  grid will not fit in 30 minutes, cut training steps (not conditions) and say so in the report.
- Report raw numbers. Do not soften, explain away or round off a result that looks bad.
- Reference code (verified; copy what you need): `ref_g1_models.py` has torch `FormP` (pure
  state) and `FormS` (operator form) exactly as defined below.

## Background

A K-ary predicate gives a truth value G(u_1..u_K) in [0,1] for unit vectors u_k in R^d.

Form P (pure state): tensors A_k (chi_{k-1}, d, chi_k), chi_0 = chi_K = 1; amplitude
a = M_1 ... M_K with M_k = sum_i u_k[i] A_k[:, i, :]; G = a^2 / Z with Z = <W|W>.

Form S (operator form): for each site an unconstrained Theta_k with (chi_k * q) rows and
(chi_{k-1} * d) columns, chi_0 = 1, turned into T_k with operator norm 1 by a reduced QR.
sigma_0 = [[1]]; X = kron(sigma_{k-1}, R_k) (bond, then physical); Y = T_k X T_k^T (bond, then
Kraus index of size q); sigma_k = partial trace over the Kraus index. For one tuple
R_k = u_k u_k^T and G = sum of the first m diagonal entries of sigma_K.

Exact quantifier. With N entities and rho = (1/N) sum_x u_x u_x^T, the mean of G over all N^K
tuples is the same propagation with R_k = rho. For a unary truth value b(x) in [0,1], the mean
of G(x_1..x_K) * b(x_1) is the same with R_1 = (1/N) sum_x b(x) u_x u_x^T. For Form P the same
two means are <W| R_1 x ... x R_K |W> / Z. All of these are differentiable.

## Setting

K = 3, d = 8. 60 entities, hidden class in {0,1,2} (20 each). Entity features f_x in R^16:
f_x = prototype_class + eps, 3 random orthonormal prototypes, eps ~ N(0, (0.5^2 / 16) I).
Encoder (trainable): u_x = normalize(W f_x) with W an 8 x 16 matrix. The same 60 entities
serve every position.

Predicates:
- A(x1,x2,x3), true iff all three entities are in class 0. Model: Form P (chi = 4) or
  Form S (chi = 4, q = 2, m = 2).
- B(x), true iff class(x) = 0. Model: b(x) = sigmoid(v . u_x + c).

Labels: for A, 100 positive + 100 negative tuples; for B, 2 entities per class (6 labels).
Everything else is unlabeled.

Rule: for all x1, x2, x3: A(x1,x2,x3) -> B(x1), with the Reichenbach implication
1 - a + a*b and the mean over all 60^3 tuples, so satisfaction
sat = 1 - mean(A) + mean(A * B(x1)).

Loss = BCE(A labels) + BCE(B labels) + alpha * (1 - sat).
Adam, 1500 steps, learning rate 0.01, all parameters trained (encoder, A, B).

Conditions: form in {P, S} x alpha in {0, 0.1, 1, 10} x quantifier in {exact, sampled}
x 5 seeds (seed changes features, label choice and initialization). "exact" computes sat by
contraction; "sampled" estimates it from 256 uniformly sampled tuples, redrawn every step.
(For alpha = 0 run the "exact" variant only.)

## Deliverable 1: `g1b_check.py`

Print one line per check, starting with `PASS` or `FAIL`, with the measured numbers:
1. For Form S and Form P with random parameters and N = 7, K = 3, d = 4: the contraction for
   mean(A) and for mean(A * B(x1)) equals brute force over all 343 tuples (max abs difference).
2. sat by contraction equals brute-force sat on the same instance.
3. The gradient of sat with respect to the encoder matrix W from autograd agrees with central
   finite differences on 20 random entries (max abs difference).

## Deliverable 2: `g1b_collapse.py`

For every condition, mean and standard deviation over seeds, at the end of training:
- accuracy of B on the 54 unlabeled entities (threshold 0.5), and its AUC;
- on 2000 + 2000 held-out tuples: mean A on positives, mean A on negatives, accuracy;
- exact sat; mean of A over all 60^3 tuples (the true fraction of positives is 1/27 = 0.0370);
- effective rank of rho, exp(-sum_i l_i ln l_i) over its eigenvalues l_i, at the start and at
  the end of training; the largest eigenvalue of rho at the end;
- the mean pairwise absolute cosine between entity embeddings of different classes, and of
  the same class, at the end.
Also log the effective rank every 100 steps for seed 0 of every condition.
Write everything to `results.json` and print one table.

## Deliverable 3: `REPORT.md`

1. What you implemented and any deviation from this brief (with the reason).
2. The complete, verbatim stdout of both scripts.
3. The table.
4. For each statement write "met" or "not met" with the numbers, nothing more:
   - Form S, exact: for some alpha > 0 the accuracy of B on unlabeled entities is higher than
     at alpha = 0 by at least 0.05.
   - Form S, exact, every alpha: effective rank of rho at the end is >= 2.0.
   - Form P, exact, alpha = 10: effective rank of rho at the end is below that of Form S at
     alpha = 10.
   - Form S: at alpha = 1 the exact quantifier gives accuracy of B at least as high as the
     sampled one.
   - No condition has mean of A over all tuples below 0.005 (the "A is false everywhere"
     shortcut).
5. Anything unfinished or uncertain.
