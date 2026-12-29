"""Largest mean truth value of a Form P predicate (a) over all same-class triples, (b) over the same-class test triples on which the table reports the means; independent of check_ceiling.py: power iteration on the tensor and direct search over random and optimized unit tensors."""
import numpy as np
import g1_expressivity as g
rng = np.random.default_rng(3)
for C, seed in ((3, 1001), (6, 1002)):
    t = g.make_task_a(C=C, seed=seed); U = [np.asarray(v) for v in (t.get('U_list') or t['U'])]; print('embeddings per position identical:', all(np.array_equal(U[0], u) for u in U), U[0].shape, 'norms', np.ptp(np.linalg.norm(U[0], axis=1)))
    U = U[0].astype(float); n = len(U) // C
    label = np.repeat(np.arange(C), n); idx, y = [np.asarray(i) for i in t['test_idx']], np.asarray(t['test_y']); k = y > 0
    assert np.array_equal(k, (label[idx[0]] == label[idx[1]]) & (label[idx[1]] == label[idx[2]]))                                         # positive = same class
    full = np.array([(a, b, c) for z in range(C) for a in range(z * n, z * n + n) for b in range(z * n, z * n + n) for c in range(z * n, z * n + n)]); test = np.stack([i[k] for i in idx], 1)
    for name, tr in (('all same-class triples', full), ('same-class test triples', test)):
        X = np.einsum('na,nb,nc->nabc', U[tr[:, 0]], U[tr[:, 1]], U[tr[:, 2]]).reshape(len(tr), -1); v = rng.normal(size=X.shape[1]); v /= np.linalg.norm(v)
        for _ in range(4000):
            w = X.T @ (X @ v) / len(X); lam = np.linalg.norm(w); v = w / lam
        r = rng.normal(size=(200, X.shape[1])); r /= np.linalg.norm(r, axis=1, keepdims=True); assert ((X @ r.T) ** 2).mean(0).max() <= lam
        print(f'C = {C}, {name}: {len(tr)} triples, largest mean {lam:.5f} (attained: {((X @ v) ** 2).mean():.5f}), largest single value there {((X @ v) ** 2).max():.3f}')
