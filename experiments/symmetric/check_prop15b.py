"""Two additions to check_prop15.py: Form S with a first site map with orthonormal rows (weight is lost) and with orthonormal columns (no weight is lost), and the example with two free variables in 80 digits."""
import math
import numpy as np, mpmath as mp
rng = np.random.default_rng(16); C = math.comb
def iso(a, b):                                            # a x b with orthonormal rows (a <= b) or columns (a >= b)
    Q = np.linalg.qr(rng.normal(size=(max(a, b), min(a, b))))[0]; return Q if a >= b else Q.T
def forms(chi, q, d, N, m):
    T1, T2 = iso(chi * q, d), iso(chi * q, chi * d); U = rng.normal(size=(2, N, d)); U /= np.linalg.norm(U, axis=2, keepdims=True)
    A = np.einsum('kai,ni->nka', T1.reshape(q, chi, d), U[0]); S = np.einsum('nka,nkb->nab', A, A); X = np.einsum('kcad,nd->nkca', T2.reshape(q, chi, chi, d), U[1]); return np.einsum('nkca,mab,nkcb->mnc', X, S, X)[:, :, :m].sum(2)
def rank(T, tol=1e-12): s = np.linalg.svd(T, compute_uv=False); return int((s > tol * s[0]).sum())
for chi, q, d in ((2, 2, 8), (3, 2, 10), (4, 2, 16), (2, 3, 5), (3, 3, 8)):
    for p in (1, 2):
        D = chi * (chi + 1) // 2; b, small = C(D + p, p), C(D + p - 1, p); G = forms(chi, q, d, b + 40, 1); k = rank((1 - G) ** p); lost = 'rows' if chi * q < d else 'columns'
        print(f'chi {chi} q {q} d {d} p {p}: first site with orthonormal {lost}: rank {k}, bound of the proposition {b}, without the entry for the constant {small}'); assert k == (b if lost == 'rows' else small)
mp.mp.dps = 80
for N in (9, 17, 33):
    for p in (2, 3, 6):
        T = mp.matrix(N, N)
        for i in range(N):
            for j in range(N): T[i, j] = 1 - mp.power(mp.mpf(i + j + 2) / (2 * N), mp.mpf(1) / p)
        A = mp.matrix(N - 1, N - 1)                        # quadratic form on the differences e_{i+1} - e_i, which span the vectors with sum zero
        for i in range(N - 1):
            for j in range(N - 1): A[i, j] = T[i + 1, j + 1] - T[i + 1, j] - T[i, j + 1] + T[i, j]
        L = mp.cholesky(A); print(f'N {N} p {p}: Cholesky factorization on the vectors with sum zero exists, smallest pivot {mp.nstr(min(L[i, i] for i in range(N - 1)), 3)}, so the rank is at least {N - 1}')
