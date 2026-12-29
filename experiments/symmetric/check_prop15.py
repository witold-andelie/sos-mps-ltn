"""Independent test of Proposition 15 (symmetric states) and of the example with two free variables, by enumeration and by the rank of unfoldings. No code of the experiments is used."""
import itertools, math
import numpy as np
from scipy import integrate
rng = np.random.default_rng(15); C = math.comb
def mpf(r, N, scale=1.0):                                 # random matrix-product function on N^K, r = [1, r1, .., rK]
    H = [rng.normal(size=(N, r[k + 1], r[k])) * scale for k in range(len(r) - 1)]; return H, rng.normal(size=r[-1])
def values(H, h): return np.array([h @ np.linalg.multi_dot([H[k][x[k]] for k in reversed(range(len(H)))] + [np.ones(1)]) if len(H) > 1 else h @ H[0][x[0]] @ np.ones(1) for x in itertools.product(*[range(len(a)) for a in H])])
def kronp(A, p):
    B = np.ones((1, 1))
    for _ in range(p): B = np.kron(B, A)
    return B
def basis(r, p):                                          # orthonormal basis of the symmetric tensors in (R^r)^{(x) p}, one column per multiset
    cols = []
    for m in itertools.combinations_with_replacement(range(r), p):
        v = np.zeros((r,) * p)
        for q in set(itertools.permutations(m)): v[q] = 1
        cols.append(v.ravel() / np.linalg.norm(v))
    return np.array(cols).T.reshape(r ** p, -1)
def unfold_rank(T, k, tol=1e-9):                          # numerical rank of the k-th unfolding
    s = np.linalg.svd(T.reshape(int(np.prod(T.shape[:k])), -1), compute_uv=False); return int((s > tol * s[0]).sum())
err = 0; wrong = 0; n = 0
for _ in range(60):                                       # (i) the matrices of the proof give G^p and (1 - G)^p, and their sizes are the binomials
    K, p = int(rng.integers(1, 4)), int(rng.integers(1, 4)); r = [1] + [int(rng.integers(1, 4)) for _ in range(K)]; H, h = mpf(r, 3); g = values(H, h)
    for comp in (False, True):
        if comp:                                          # 1 - G: block-diagonal with the constant function
            H1 = [np.concatenate([np.concatenate([a, np.zeros((3, a.shape[1], 1))], 2), np.concatenate([np.zeros((3, 1, a.shape[2])), np.ones((3, 1, 1))], 2)], 1) for a in H]
            H1[0] = np.concatenate([H[0], np.ones((3, 1, 1))], 1); r1, HH, hh, target = [1] + [a + 1 for a in r[1:]], H1, np.append(-h, 1), (1 - g) ** p
        else: r1, HH, hh, target = r, H, h, g ** p
        J = [basis(a, p) for a in r1]; M = [np.array([J[k + 1].T @ kronp(HH[k][x], p) @ J[k] for x in range(3)]) for k in range(K)]; f = J[-1].T @ kronp(hh[:, None], p)[:, 0]
        err = max(err, np.max(np.abs(values(M, f) - target) / (1 + np.abs(target)))); n += 1
        assert [m.shape[1] for m in M] == [C(a + p - 1, p) for a in r1[1:]] and (not comp or [m.shape[1] for m in M] == [C(a + p, p) for a in r[1:]])
        if p > 1 and max(r1) > 1:                         # negative control: one column of the basis is left out at the last site
            wrong += np.max(np.abs(values(M[:-1] + [M[-1][:, :-1]], f[:-1]) - target)) > 1e-8
print(f'(i) {n} cases, largest relative error {err:.1e}; control with one basis vector missing: wrong in {wrong} cases')
def forms(chi, q, d, N, m):                               # random Form S atom on two positions, isometric site maps
    T1 = np.linalg.qr(rng.normal(size=(chi * q, chi * q)))[0][:, :d]; T2 = np.linalg.qr(rng.normal(size=(max(chi * q, chi * d),) * 2))[0][:chi * q, :chi * d]
    U = rng.normal(size=(2, N, d)); U /= np.linalg.norm(U, axis=2, keepdims=True); G = np.zeros((N, N))
    for a in range(N):
        A = (T1 @ U[0, a]).reshape(q, chi); S = A.T @ A
        for b in range(N): X = np.einsum('kcad,d->kca', T2.reshape(q, chi, chi, d), U[1, b]); G[a, b] = np.einsum('kca,ab,kcb->c', X, S, X)[:m].sum()
    return G
print('(ii) Form S, rank of the first unfolding of (1 - G)^p against C(chi (chi + 1)/2 + p, p):')
for chi, p in ((2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (4, 1), (4, 2)):
    bound = C(chi * (chi + 1) // 2 + p, p); N = bound + 25; G = forms(chi, 3, 6 if chi < 4 else 8, N, 1); assert G.min() > -1e-12 and G.max() < 1 + 1e-12
    k = unfold_rank((1 - G) ** p, 1, 1e-12); full = sum(chi ** (2 * j) for j in range(p + 1)); print(f'    chi {chi} p {p}: rank {k}, bound {bound}, full state {full}'); assert k <= bound
worst = 0; hit = 0; m = 0
for _ in range(40):                                       # a formula with two atom occurrences: A -> B has 1 - G = A (1 - B)
    p = int(rng.integers(1, 3)); ra, rb = int(rng.integers(1, 3)), int(rng.integers(1, 3)); N = 40
    a, b = (np.einsum('ir,jr->ij', rng.normal(size=(N, r)), rng.normal(size=(N, r))) for r in (ra, rb)); T = (1 - (1 - a * (1 - b))) ** p, (1 - a * (1 - b)) ** p; bd = C(ra + p, p) * C(rb + p, p)
    for t in T: k = unfold_rank(t, 1); worst = max(worst, k / bd); hit += k == bd; m += 1; assert k <= bd
print(f'(i) formula with two atoms: {m} cases, rank never above the bound, equal to it in {hit}; largest quotient {worst:.2f}')
low = 9
for N in (3, 5, 9, 17, 33):                               # two free variables under an inner quantifier
    for p in (2, 3, 6):
        i = np.arange(1, N + 1); T = np.empty((N, N))
        for a, b in itertools.product(range(N), range(N)):
            P1, P3 = 1 - (i[a] / N) ** (1 / p), 1 - (i[b] / N) ** (1 / p); v = [((1 - (1 - P2 * (1 - P1)) * (1 - (1 - P2) * (1 - P3))) ** p) for P2 in (1.0, 0.0)]; T[a, b] = 1 - np.mean(v) ** (1 / p)
        assert np.allclose(T, 1 - ((i[:, None] + i[None]) / (2 * N)) ** (1 / p)); Q = np.linalg.qr(np.eye(N)[:, 1:] - np.eye(N)[:, :1])[0]; e = np.linalg.eigvalsh(Q.T @ T @ Q)
        if N <= 5: assert e.min() > 0
        z = rng.normal(size=N); z -= z.mean(); lhs = z @ ((i[:, None] + i[None]) ** (1 / p)) @ z; c = integrate.quad(lambda u: -np.expm1(-u) * u ** (-1 - 1 / p), 0, 1)[0] + integrate.quad(lambda u: -np.expm1(-u) * u ** (-1 - 1 / p), 1, np.inf)[0]
        f = lambda t: (z @ np.exp(-t * i)) ** 2 * t ** (-1 - 1 / p); rhs = -(integrate.quad(f, 0, 1, limit=200)[0] + integrate.quad(f, 1, np.inf, limit=200)[0]) / c; low = min(low, -math.log10(abs(lhs / rhs - 1) + 1e-16))
    print(f'(two free variables) N {N}: numerical rank for p = 2: {np.linalg.matrix_rank(1 - ((i[:, None] + i[None]) / (2 * N)) ** .5, tol=1e-15 * N)}, for p = 1: {np.linalg.matrix_rank(1 - (i[:, None] + i[None]) / (2 * N), tol=1e-12)}')
print(f'(two free variables) the integral formula agrees with the double sum to at least {low:.1f} digits')
