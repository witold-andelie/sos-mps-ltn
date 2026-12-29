"""Coordinator's independent check of the G2 claims C1 and C2.

The per-tuple truth value is computed here from the definition in BRIEF.md with explicit
Kronecker products and plain loops, sharing no code with form_s.py except the QR map and the
two contraction routines under test.

run: py -3.13 -X utf8 verify_g2.py
"""
import itertools

import numpy as np

import form_s


def truth(Ts, chi, q, us, m):
    sigma = np.ones((1, 1))
    for T, u in zip(Ts, us):
        X = np.kron(sigma, np.outer(u, u))
        Y = (T @ X @ T.T).reshape(chi, q, chi, q)
        sigma = np.einsum("akbk->ab", Y)
    return float(np.trace(sigma[:m, :m]))


def unit(rng, n, d):
    x = rng.standard_normal((n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main():
    rng = np.random.default_rng(20261113)
    worst_c1 = worst_c2 = 0.0
    low, high = 1.0, 0.0
    for d, K, chi, q, m, N in [(4, 3, 3, 2, 2, 6), (4, 4, 2, 1, 1, 5), (8, 3, 4, 2, 4, 6), (4, 2, 4, 2, 1, 9)]:
        thetas = [rng.standard_normal((chi * q, (1 if k == 0 else chi) * d)) for k in range(K)]
        Ts = [form_s.theta_to_T(t) for t in thetas]
        chis = [chi] * K

        # C1: mean over the Cartesian product of K separate domains.
        doms = [unit(rng, N, d) for _ in range(K)]
        values = [truth(Ts, chi, q, [doms[k][i] for k, i in enumerate(idx)], m)
                  for idx in itertools.product(range(N), repeat=K)]
        low, high = min(low, min(values)), max(high, max(values))
        brute = float(np.mean(values))
        contracted = float(np.sum(form_s.contract_c1(Ts, chis, q, doms, m)))
        worst_c1 = max(worst_c1, abs(brute - contracted))
        print(f"C1 d={d} K={K} chi={chi} q={q} m={m} N={N}: brute={brute:.15f} contract={contracted:.15f}")

        # C2: sum over all walks of a random directed graph.
        n = 12
        U = unit(rng, n, d)
        edges = np.array([(a, b) for a in range(n) for b in range(n) if a != b and rng.random() < 0.25])
        out = {a: [int(b) for s, b in edges if s == a] for a in range(n)}
        walks = [[a] for a in range(n)]
        for _ in range(K - 1):
            walks = [w + [b] for w in walks for b in out[w[-1]]]
        brute = sum(truth(Ts, chi, q, [U[i] for i in w], m) for w in walks)
        contracted = float(form_s.contract_c2(Ts, chis, q, U, edges, m))
        worst_c2 = max(worst_c2, abs(brute - contracted))
        print(f"C2 n={n} edges={len(edges)} walks={len(walks)}: brute={brute:.12f} contract={contracted:.12f}")

    print(f"truth values seen: min={low:.6f} max={high:.6f}")
    print(f"max abs difference: C1 {worst_c1:.3e}, C2 {worst_c2:.3e}")


main()
