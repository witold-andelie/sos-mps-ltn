"""Exact maximum of the mean truth value of a Form P predicate over the same-class triples, eq. (form-p-class-exact), for the embeddings of the experiment (no training)."""
import functools, numpy as np
import g1_expressivity as g
for C, seed in ((3, 1001), (6, 1002)):
    t = g.make_task_a(C=C, seed=seed)
    U = [np.asarray(v) for v in (t.get('U_list') or t['U'])][0].astype(float)
    n = len(U) // C; R = [U[a * n:(a + 1) * n].T @ U[a * n:(a + 1) * n] / n for a in range(C)]
    M = sum(functools.reduce(np.kron, [r] * 3) for r in R) / C
    ov = max(np.linalg.norm(U[a * n:(a + 1) * n] @ U[b * n:(b + 1) * n].T, 2) for a in range(C) for b in range(a))
    idx, y = t['test_idx'], np.asarray(t['test_y']); k = y > 0
    X = [U[np.asarray(i)[k]] for i in idx]
    T = np.einsum('na,nb,nc->nabc', *X).reshape(k.sum(), -1)
    cos = max(abs(U[a * n:(a + 1) * n] @ U[b * n:(b + 1) * n].T).max() for a in range(C) for b in range(a))
    print(f'C={C}: 1/C = {1/C:.4f}; exact maximum over all same-class triples {np.linalg.eigvalsh(M)[-1]:.4f}; over the 2,000 test triples {np.linalg.eigvalsh(T.T @ T / k.sum())[-1]:.4f}; largest |cosine| between two classes {cos:.3f}; mean within-class lambda_max {np.mean([np.linalg.eigvalsh(r)[-1] for r in R]):.3f}')
