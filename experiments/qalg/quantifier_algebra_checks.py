"""Numerical checks of the quantifier-algebra statements considered for the paper (round I, 2026-11-18).

C1 Kolmogorov-Nagumo decomposability: the LTN generalized means are quasi-arithmetic means with generator x^p; they
   are not associative as binary operations, but the mean over a disjoint union follows exactly from the per-part
   statistics (sum of x^p, count).
C2 Restricted quantification vs full-domain guarded implication: for a crisp guard g in {0, 1} and any fuzzy
   implication with I(0, b) = 1 and I(1, b) = b,
      forall_2 over all of (g -> P)  =  1 - sqrt(|S|/N) * (1 - forall_2 over S of P),
      forall_1 over all of (g -> P)  =  1 - (|S|/N)   * (1 - forall_1 over S of P).
C3 Integer exponents by tensor powers: sum_x G(x)^j over a Cartesian domain equals the j-copy contraction
   tr(P^{(x)j} sigma_K^{(j)}) with per-site j-th moments rho_k^{(j)} = mean (u u^T)^{(x)j}; checked for j = 1, 2, 3.
C4 Max (p -> infinity) is not a sum-product: a dynamic program that keeps the elementwise maximum of the bond
   matrices does not give max over walks of G on a small graph.
"""
import itertools
import math

import numpy as np

rng = np.random.default_rng(20261118)
ok = []


def report(name, cond, detail):
    ok.append(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}: {detail}")


# ---------------------------------------------------------------- C1
def agg(x, p):
    return np.mean(np.asarray(x) ** p) ** (1 / p)


x = rng.random(37)
y = rng.random(11)
for p in (1, 2, 3):
    whole = agg(np.concatenate([x, y]), p)
    merged = ((np.sum(x ** p) + np.sum(y ** p)) / (len(x) + len(y))) ** (1 / p)
    report(f"C1 decomposable p={p}", abs(whole - merged) < 1e-14, f"|whole - merged from (sum, count)| = {abs(whole - merged):.1e}")
a, b, c = 0.1, 0.5, 0.9
binary = lambda s, t: agg([s, t], 2)
report("C1 binary p=2 mean not associative", abs(binary(binary(a, b), c) - binary(a, binary(b, c))) > 1e-3,
       f"M(M(a,b),c) = {binary(binary(a, b), c):.4f}, M(a,M(b,c)) = {binary(a, binary(b, c)):.4f}")

# ---------------------------------------------------------------- C2
impl = {"Reichenbach": lambda a, b: 1 - a + a * b, "Lukasiewicz": lambda a, b: np.minimum(1, 1 - a + b),
        "Goedel": lambda a, b: np.where(a <= b, 1.0, b), "Kleene-Dienes": lambda a, b: np.maximum(1 - a, b),
        "Goguen": lambda a, b: np.where(a <= b, 1.0, b / np.maximum(a, 1e-300))}
N = 5000
g = (rng.random(N) < 0.0015).astype(float)
g[:3] = 1.0
P = rng.random(N)
nS = int(g.sum())
A1_2 = 1 - math.sqrt(np.mean((1 - P[g == 1]) ** 2))
A1_1 = np.mean(P[g == 1])
for name, I in impl.items():
    v = I(g, P)
    full2 = 1 - math.sqrt(np.mean((1 - v) ** 2))
    full1 = np.mean(v)
    e2 = abs(full2 - (1 - math.sqrt(nS / N) * (1 - A1_2)))
    e1 = abs(full1 - (1 - nS / N * (1 - A1_1)))
    report(f"C2 {name}", max(e1, e2) < 1e-12, f"p=2 error {e2:.1e}, p=1 error {e1:.1e} (|S|/N = {nS / N:.4f})")
print(f"     AML share |S|/N_w = 40376/27440166: sqrt = {math.sqrt(40376 / 27440166):.4f}, so the full-domain guarded "
      f"forall_2 moves by at most {math.sqrt(40376 / 27440166):.4f} when A1 moves from 0 to 1")

# ---------------------------------------------------------------- C3
def random_form_s(K, d, chi, q, m):
    """Isometric site maps T_k (rows or columns orthonormal), returns per-tuple G and the maps."""
    Ts, chis = [], [1] + [chi] * K
    for k in range(K):
        A = rng.normal(size=(chis[k + 1] * q, chis[k] * d))
        Q, _ = np.linalg.qr(A if A.shape[0] >= A.shape[1] else A.T)
        Ts.append(Q if A.shape[0] >= A.shape[1] else Q.T)
    Pm = np.diag([1.0] * m + [0.0] * (chis[-1] - m))
    return Ts, chis, Pm


def site(T, sigma, U_outer, chi_prev, chi_next, q, d):
    """sigma_k = tr_q(T (sigma (x) U) T^T)."""
    M = T @ np.kron(sigma, U_outer) @ T.T
    M = M.reshape(chi_next, q, chi_next, q)
    return np.einsum("aibi->ab", M)


K, d, chi, q, m, n = 2, 2, 2, 2, 1, 5
Ts, chis, Pm = random_form_s(K, d, chi, q, m)
U = [rng.normal(size=(n, d)) for _ in range(K)]
U = [u / np.linalg.norm(u, axis=1, keepdims=True) for u in U]


def G_tuple(us):
    s = np.ones((1, 1))
    for k in range(K):
        s = site(Ts[k], s, np.outer(us[k], us[k]), chis[k], chis[k + 1], q, d)
    return np.trace(Pm @ s)


Gs = np.array([G_tuple([U[0][i], U[1][j]]) for i in range(n) for j in range(n)])
report("C3 truth values in [0,1]", Gs.min() >= -1e-12 and Gs.max() <= 1 + 1e-12, f"range [{Gs.min():.3f}, {Gs.max():.3f}]")
def site_matrix(k, u):
    """Matrix of the linear map vec(sigma) -> vec(Phi_k(sigma; u)) (row-major vec)."""
    cp, cn = chis[k], chis[k + 1]
    M = np.zeros((cn * cn, cp * cp))
    for a in range(cp * cp):
        E = np.zeros(cp * cp)
        E[a] = 1.0
        M[:, a] = site(Ts[k], E.reshape(cp, cp), np.outer(u, u), cp, cn, q, d).reshape(-1)
    return M


def kron_pow(A, j):
    out = A
    for _ in range(j - 1):
        out = np.kron(out, A)
    return out


for j in (1, 2, 3):
    # averaged j-copy superoperator per site: mean over entities of (Phi_k(.; u))^{(x)j}; it depends on u only
    # through (u u^T)^{(x)j}, i.e. on the j-th moment of the site's embeddings
    v = kron_pow(np.ones(1), j)
    for k in range(K):
        Mj = np.mean([kron_pow(site_matrix(k, u), j) for u in U[k]], axis=0)
        v = Mj @ v
    readout = kron_pow(Pm.reshape(-1), j)
    exact = float(readout @ v) * n ** K
    brute = float(np.sum(Gs ** j))
    report(f"C3 j={j}-copy contraction", abs(exact - brute) < 1e-10 * max(1, brute), f"contraction {exact:.12f} vs brute {brute:.12f}")

# ---------------------------------------------------------------- C4
# small layered DAG: 3 layers of 3 edges, every edge of layer k precedes every edge of layer k+1
K = 3
Ts, chis, Pm = random_form_s(K, d, chi, q, m)
layers = [rng.normal(size=(3, d)) for _ in range(K)]
layers = [u / np.linalg.norm(u, axis=1, keepdims=True) for u in layers]


def G_walk(w):
    s = np.ones((1, 1))
    for k in range(K):
        s = site(Ts[k], s, np.outer(layers[k][w[k]], layers[k][w[k]]), chis[k], chis[k + 1], q, d)
    return np.trace(Pm @ s)


true_max = max(G_walk(w) for w in itertools.product(range(3), repeat=K))
S = [site(Ts[0], np.ones((1, 1)), np.outer(u, u), 1, chis[1], q, d) for u in layers[0]]
for k in range(1, K):
    best = np.max(np.stack(S), axis=0)                      # elementwise max of the predecessor bond matrices
    S = [site(Ts[k], best, np.outer(u, u), chis[k], chis[k + 1], q, d) for u in layers[k]]
dp_max = max(np.trace(Pm @ s) for s in S)
report("C4 max-product DP differs from the true max", abs(dp_max - true_max) > 1e-6,
       f"true max over walks {true_max:.6f}, elementwise-max DP {dp_max:.6f}")
print(f"{sum(ok)}/{len(ok)} checks as expected")
