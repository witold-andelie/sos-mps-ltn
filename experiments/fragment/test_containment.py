"""Form S contains the two simpler predicate classes: every FormN predicate (non-negative matrix product with stochastic site tensors on
squared coordinates) and every Form P predicate (normalized squared matrix-product amplitude) is a Form S predicate.

FormN with site tensors B_k[a, i, b] >= 0, sum_b B_k[a, i, b] = 1, and readout r in [0, 1]^chi:
    site map T_k : (a, i) -> sum_b sqrt(B_k[a, i, b]) |b> (x) |kappa = (a, i)>,  Kraus dimension q = chi_{k-1} d, orthonormal columns;
    last site: b in {accept, reject} with B_K'[a, i, accept] = sum_b B_K[a, i, b] r_b, so chi_K = 2 and m = 1.
Form P with amplitude vector psi: q = 1, chi_K = 1, m = 1 and the site maps of the canonical form (orthonormal rows) of psi / ||psi||.
A larger constant Z = c ||psi||^2 with c > 1 only scales the last site map. A smaller one can give values in [0, 1] that no Form S predicate has:
(u_1^T u_2)^2 on the unit circle, ||psi||^2 = 2; matching it on the basis pairs forces the operator diag(1, 0, 0, 1), which gives 1/2 instead of 1 at u_1 = u_2 = (1, 1)/sqrt(2).
The test compares the truth values on random unit inputs and checks T_k^T T_k <= I.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
rng = np.random.default_rng(20261226)


def unit(n, d):
    u = rng.normal(size=(n, d))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def form_s(T, chis, q, d, m, U):
    """Truth values from the site maps T_k of shape (chi_k q_k, chi_{k-1} d); U is a list of K arrays (n, d)."""
    s = np.ones((U[0].shape[0], 1, 1))
    for k, Tk in enumerate(T):
        A = Tk.reshape(chis[k + 1], q[k], chis[k], d)
        M = np.einsum("bkai,ni->nbka", A, U[k])
        s = np.einsum("nbka,nac,ndkc->nbd", M, s, M)
    return np.trace(s[:, :m, :m], axis1=1, axis2=2)


def form_n(B, r, U):
    v = np.ones((U[0].shape[0], 1))
    for Bk, u in zip(B, U):
        v = np.einsum("na,ni,aib->nb", v, u ** 2, Bk)
    return v @ r


def main():
    worst_n = worst_p = worst_iso = worst_z = 0.0
    for _ in range(200):
        K, d, chi = int(rng.integers(1, 5)), int(rng.integers(2, 6)), int(rng.integers(1, 5))
        U = [unit(50, d) for _ in range(K)]
        # FormN -> Form S
        dims = [1] + [chi] * K
        B = [rng.dirichlet(np.full(dims[k + 1], 0.5), size=(dims[k], d)) for k in range(K)]
        r = rng.random(chi)
        acc = np.einsum("aib,b->ai", B[-1], r)
        Bs = B[:-1] + [np.stack([acc, 1 - acc], axis=-1)]
        chis, qs, T = [1] + [chi] * (K - 1) + [2], [], []
        for k, Bk in enumerate(Bs):
            a, i, b = Bk.shape
            Tk = np.zeros((b, a * i, a, i))
            for x in range(a):
                for y in range(i):
                    Tk[:, x * i + y, x, y] = np.sqrt(np.clip(Bk[x, y], 0, None))
            T.append(Tk.reshape(b * a * i, a * i))
            qs.append(a * i)
            worst_iso = max(worst_iso, np.abs(T[-1].T @ T[-1] - np.eye(a * i)).max())
        worst_n = max(worst_n, np.abs(form_s(T, chis, qs, d, 1, U) - form_n(B, r, U)).max())
        # Form P -> Form S: canonical form of a random amplitude chain
        dims = [1] + [chi] * (K - 1) + [1]
        A = [rng.normal(size=(dims[k], d, dims[k + 1])) for k in range(K)]
        amp = np.ones((50, 1))
        for Ak, u in zip(A, U):
            amp = np.einsum("na,ni,aib->nb", amp, u, Ak)
        psi = np.ones((1, 1))
        for Ak in A:
            psi = np.einsum("xa,aib->xib", psi, Ak).reshape(-1, Ak.shape[2])
        G = amp[:, 0] ** 2 / float((psi ** 2).sum())
        # state after site k is a row vector; keep T_k with orthonormal rows: (carry (x) I) A_k as a map (chi_{k-1} d) -> chi_k
        T, chis, carry = [], [1], np.ones((1, 1))
        for Ak in A:
            X = np.einsum("ca,aib->cib", carry, Ak).reshape(chis[-1] * d, -1).T      # chi_k x (chi' d)
            Q, R = np.linalg.qr(X.T)                                                 # X = R^T Q^T, Q^T has orthonormal rows
            T.append(Q.T)
            chis.append(Q.shape[1])
            carry = R                                                                # chi'_k x chi_k: the old state is R^T (new state)
        scale = carry[0, 0]                                                          # +- norm of psi
        worst_p = max(worst_p, np.abs(form_s(T, chis, [1] * K, d, 1, U) - G).max(), abs(scale ** 2 / float((psi ** 2).sum()) - 1))
        for Tk in T:
            worst_iso = max(worst_iso, np.abs(Tk @ Tk.T - np.eye(Tk.shape[0])).max())
        c = 1 + 3 * rng.random()
        worst_z = max(worst_z, np.abs(form_s(T[:-1] + [T[-1] / np.sqrt(c)], chis, [1] * K, d, 1, U) - G / c).max(), np.linalg.norm(T[-1] / np.sqrt(c), 2) - 1)
    u = unit(20000, 2), unit(20000, 2)                                              # the counterexample for a constant below ||psi||^2
    f = (u[0] * u[1]).sum(1) ** 2
    plus = np.full(2, 0.5 ** 0.5)
    forced = np.kron(plus, plus) @ np.diag([1.0, 0, 0, 1]) @ np.kron(plus, plus)
    assert f.min() >= 0 and f.max() <= 1 + 1e-12 and abs(forced - 0.5) < 1e-12 and abs((plus @ plus) ** 2 - 1) < 1e-12
    lines = [f"200 random predicates per class, K = 1..4, d = 2..5, chi = 1..4, 50 random unit inputs each",
             f"FormN as Form S (q = chi_(k-1) d, chi_K = 2, m = 1): largest difference of truth values {worst_n:.1e}",
             f"Form P as Form S (q = chi_K = m = 1): largest difference of truth values {worst_p:.1e}",
             f"the same with a constant Z = c ||psi||^2, 1 < c < 4: {worst_z:.1e}; (u1^T u2)^2 has values in [0, 1], and the only candidate operator gives {forced:.2f} instead of 1",
             f"largest deviation of the site maps from orthonormal columns (FormN) or rows (Form P): {worst_iso:.1e}",
             f"ALL PASSED: {max(worst_n, worst_p, worst_iso, worst_z) < 1e-12}"]
    print("\n".join(lines))
    (HERE / "test_containment.out").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    sys.exit(0 if max(worst_n, worst_p, worst_iso, worst_z) < 1e-12 else 1)


if __name__ == "__main__":
    main()
