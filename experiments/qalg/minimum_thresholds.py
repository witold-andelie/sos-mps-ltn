r"""Two facts about the minimum (enumeration of small cases):
(a) clause with the connectives min, max, 1 - a and the implication max(1 - a, b): the violation of a grounding is the minimum of its factors f_k, and the exact sum of its p-th powers over all
    admissible tuples follows from one scalar recursion per distinct factor value (threshold), each of which counts the tuples with all factors >= t;
(b) for two unary atoms on a Cartesian product, the rank of the matrix of min(i/N, j/N) is N (Proposition 3 of the paper), so no single recursion with fewer than N values does it."""
import itertools

import numpy as np

rng = np.random.default_rng(0)
worst = 0.0
for case in range(300):
    K = int(rng.integers(2, 5))
    n = [int(x) for x in rng.integers(2, 6, K)]
    f = [rng.random(m) if rng.random() < .7 else np.round(rng.random(m), 1) for m in n]        # factors: truth value of a premise or one minus the truth value of the consequent
    R = [rng.random((n[k], n[k + 1])) < rng.choice([.4, 1.0]) for k in range(K - 1)]
    p = float(rng.choice([1, 2, 6, 1.7]))
    brute = sum(min(f[k][x[k]] for k in range(K)) ** p for x in itertools.product(*map(range, n)) if all(R[k][x[k], x[k + 1]] for k in range(K - 1)))
    ts = np.unique(np.concatenate(f))
    total, before = 0.0, 0.0
    for t in ts:                                                                              # ascending; sum of v^p = sum over thresholds of (t^p - t_before^p) * #{v >= t}
        s = (f[0] >= t).astype(float)
        for k in range(1, K):
            s = (f[k] >= t) * (s @ R[k - 1])
        total += (t ** p - before ** p) * s.sum()
        before = t
    worst = max(worst, abs(total - brute))
print("300 random clauses under the minimum, largest difference to enumeration:", worst)
for N in (2, 5, 9, 20):
    i = np.arange(1, N + 1) / N
    print(N, "rank of min(i, j):", np.linalg.matrix_rank(np.minimum.outer(i, i)), " rank of max(0, i + j - 1):", np.linalg.matrix_rank(np.maximum(0, np.add.outer(i, i) - 1)))
