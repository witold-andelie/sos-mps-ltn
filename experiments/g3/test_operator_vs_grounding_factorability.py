"""Operator Schmidt rank 1 across a cut is sufficient, not necessary, for the grounding to factorize across that cut.

Positive test: E = A (x) B with 0 <= A, B <= I gives G(u, v) = (u^T A u)(v^T B v) for all unit u, v.
Counterexample: a valid Form S operator (K = 2, d = 2, isometric site maps) with operator Schmidt rank 2 across the
cut (cut entropy ln 2) whose grounding is the constant 1/2 on all unit pairs, so the grounding factorizes trivially.
Reason: G only sees the restriction of E to symmetric product vectors u (x) v (x) u (x) v, so different operators,
including entangled ones, can induce the same truth function."""
import numpy as np

rng = np.random.default_rng(20261118)
ok = True


def unit(n):
    x = rng.normal(size=n)
    return x / np.linalg.norm(x)


def cut_singular_values(E, d):
    """Operator Schmidt values of a d^2 x d^2 operator across the cut between sites 1 and 2."""
    return np.linalg.svd(E.reshape(d, d, d, d).transpose(0, 2, 1, 3).reshape(d * d, d * d), compute_uv=False)


# 1. positive test: Schmidt rank 1 => product truth function
d = 3
for trial in range(5):
    def psd_contraction():
        M = rng.normal(size=(d, d)); S = M @ M.T
        return S / np.linalg.eigvalsh(S).max()
    A, B = psd_contraction(), psd_contraction()
    E = np.kron(A, B)
    s = cut_singular_values(E, d)
    err = 0.0
    for _ in range(200):
        u, v = unit(d), unit(d); x = np.kron(u, v)
        err = max(err, abs(x @ E @ x - (u @ A @ u) * (v @ B @ v)))
    rank = int((s > 1e-12 * s[0]).sum())
    print(f"positive trial {trial}: Schmidt rank {rank}, max |G - product| = {err:.1e}")
    ok &= rank == 1 and err < 1e-12

# 2. counterexample: Schmidt rank 2, constant grounding
T1 = np.eye(2)
T2 = np.array([[1, 0, 0, 1], [0, 1, -1, 0]], dtype=float) / np.sqrt(2)
E = T2.T @ T2  # K = 2, d = 2, q = 1, chi_1 = chi_2 = 2, m = 2: V_2 = T2 (T1 (x) I_2) = T2, E = V_2^T P_m V_2
s = cut_singular_values(E, 2)
p = s ** 2 / (s ** 2).sum(); p = p[p > 1e-15]
H = float(-(p * np.log(p)).sum())
g = []
for _ in range(1000):
    u, v = unit(2), unit(2); x = np.kron(u, v); g.append(x @ E @ x)
print("counterexample: isometries", np.allclose(T1 @ T1.T, np.eye(2)), np.allclose(T2 @ T2.T, np.eye(2)))
print("counterexample: eigenvalues of E", np.round(np.linalg.eigvalsh(E), 12))
print("counterexample: cut singular values", np.round(s, 12), f"entropy {H:.6f} (ln 2 = {np.log(2):.6f})")
print(f"counterexample: G on 1000 random unit pairs in [{min(g):.12f}, {max(g):.12f}]")
ok &= int((s > 1e-12).sum()) == 2 and abs(H - np.log(2)) < 1e-12 and max(g) - min(g) < 1e-12
print("ALL PASS" if ok else "FAIL")
