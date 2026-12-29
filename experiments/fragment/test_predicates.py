"""Checks of the statements on the predicate classes and on the estimators of sums over walks, by full enumeration on small random cases.

  P1  Form S: G = u^T E u with 0 <= E <= I (Kronecker product of the arguments u), hence values in [0, 1]
  P2  Form P: the mean over a Cartesian product is psi^T (rho_1 x ... x rho_K) psi and at most prod_k lambda_max(rho_k); the product of the
      leading eigenvectors attains the bound; a truth value 1 - eps of forall_p forces lambda_max(rho_k) >= 1 - eps
  P3  same-class tuples: at most 1/C for orthogonal class subspaces, attained for one embedding per class; for overlapping classes the exact
      maximum is lambda_max of the mean of the K-fold Kronecker powers and obeys the bound with the overlap term
  P4  the two Form S constructions of the same-class indicator (q = 1, any K; q = C, K = 2, for C^2 > d and C^2 <= d)
  P5  walk counts and marginals from the forward and the backward recursion
  P6  ST, KN, CT: the tree of all random choices is enumerated, so expectation and variance of one draw are exact; the same for the marginals
Negative controls: the ceiling 1/C must fail for overlapping classes and for Form S, and KN without its weights must be biased.
Run: py -3.13 -X utf8 test_predicates.py
"""
from __future__ import annotations

import itertools
import json
import pathlib
from functools import reduce

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
rng = np.random.default_rng(20261227)
TOL = 1e-10


def unit(n, d):
    u = rng.normal(size=(n, d))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def kron(vs):
    return reduce(np.kron, vs)


def lam(a):
    return float(np.linalg.eigvalsh(a)[-1])


def site_map(rows, cols):
    q = np.linalg.qr(rng.normal(size=(max(rows, cols), min(rows, cols))))[0]
    return q if rows >= cols else q.T


def form_s(T, dims, q, m, us):
    """T[k]: (chi_k q) x (chi_(k-1) d), rows ordered (bond, Kraus), columns (bond, coordinate)."""
    s = np.ones((1, 1))
    for k, u in enumerate(us):
        K = T[k].reshape(dims[k + 1], q, dims[k], len(u)) @ u
        s = sum(K[:, a] @ s @ K[:, a].T for a in range(q))
    return float(np.trace(s[:m, :m]))


def test_form_s():
    worst = 0.0
    for _ in range(120):
        K, d, q = int(rng.integers(1, 4)), int(rng.integers(2, 4)), int(rng.integers(1, 4))
        dims = [1] + [int(x) for x in rng.integers(1, 4, size=K)]
        m = int(rng.integers(1, dims[-1] + 1))
        T = [site_map(dims[k + 1] * q, dims[k] * d) for k in range(K)]
        V = np.ones((1, 1, 1))                                        # bond, past Kraus indices, past inputs
        for k in range(K):
            t = T[k].reshape(dims[k + 1], q, dims[k], d)
            V = np.einsum("bqai,axy->bqxyi", t, V).reshape(dims[k + 1], -1, V.shape[2] * d)
        W = V[:m].reshape(-1, d ** K)
        E = W.T @ W
        ev = np.linalg.eigvalsh(E)
        worst = max(worst, -ev[0], ev[-1] - 1)
        for us in (unit(K, d) for _ in range(5)):
            u, g = kron(us), form_s(T, dims, q, m, us)
            worst = max(worst, abs(g - u @ E @ u), -g, g - 1)
    return worst


def random_psi(dims, d):
    """Vector of length d^K in MPS form with the bond dimensions `dims` (dims[0] = dims[-1] = 1), normalized."""
    v = np.ones((1, 1))
    for k in range(len(dims) - 1):
        A = rng.normal(size=(dims[k], d, dims[k + 1]))
        v = np.einsum("xa,aib->xib", v, A).reshape(-1, dims[k + 1])
    v = v[:, 0]
    return v / np.linalg.norm(v)


def test_form_p():
    worst, attained = 0.0, 0.0
    for _ in range(120):
        K, d = int(rng.integers(1, 4)), int(rng.integers(2, 4))
        Us = [unit(int(rng.integers(1, 6)), d) + 0.0 for _ in range(K)]
        if rng.random() < 0.5:                                         # nearly collapsed embeddings
            Us = [(lambda w: w / np.linalg.norm(w, axis=1, keepdims=True))(u * 0.1 + unit(1, d) * np.sign(rng.normal(size=(len(u), 1)))) for u in Us]
        rho = [u.T @ u / len(u) for u in Us]
        bound = np.prod([lam(r) for r in rho])
        psi = random_psi([1] + [int(x) for x in rng.integers(1, 4, size=K - 1)] + [1], d)
        lead = kron([np.linalg.eigh(r)[1][:, -1] for r in rho])
        for v in (psi, lead):
            g = np.array([(v @ kron(t)) ** 2 for t in itertools.product(*Us)])
            worst = max(worst, abs(g.mean() - v @ kron(rho) @ v), g.mean() - bound)
            for p in (1.0, 1.7, 2.0, 6.0):
                sat = 1 - ((1 - np.minimum(g, 1)) ** p).mean() ** (1 / p)
                worst = max(worst, sat - min(lam(r) for r in rho))
        attained = max(attained, abs(g.mean() - bound))
    return worst, attained


def root(a):
    w, v = np.linalg.eigh(a)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def test_classes():
    worst, attained, over = 0.0, 0.0, 0
    for _ in range(120):
        K, C = int(rng.integers(2, 4)), int(rng.integers(2, 4))
        r = int(rng.integers(1, 3)) if K == 2 else 1
        d = C * r + int(rng.integers(0, 2))
        Q, n = np.linalg.qr(rng.normal(size=(d, d)))[0], int(rng.integers(1, 4))
        cl = [unit(n, r) @ Q[:, a * r:(a + 1) * r].T for a in range(C)]
        rk = [kron([u.T @ u / n] * K) for u in cl]
        top = lam(sum(rk) / C)
        psi = random_psi([1] + [3] * (K - 1) + [1], d)
        mean = np.mean([[(psi @ kron(t)) ** 2 for t in itertools.product(u, repeat=K)] for u in cl])
        worst = max(worst, top - 1 / C, mean - top)
        one = [np.repeat(u[:1], n, 0) for u in cl]
        attained = max(attained, abs(lam(sum(kron([u.T @ u / n] * K) for u in one) / C) - 1 / C))
        mix = [unit(n, d) for _ in range(C)]                           # overlapping classes
        rh = [u.T @ u / n for u in mix]
        exact = lam(sum(kron([x] * K) for x in rh) / C)
        ov = max(np.linalg.norm(root(rh[a]) @ root(rh[b]), 2) for a in range(C) for b in range(C) if a != b)
        worst = max(worst, exact - (max(lam(x) for x in rh) ** K / C + (C - 1) / C * ov ** K))
        w, v = np.linalg.eigh(sum(kron([x] * K) for x in rh) / C)
        best = np.mean([[(v[:, -1] @ kron(t)) ** 2 for t in itertools.product(u, repeat=K)] for u in mix])
        worst = max(worst, abs(best - exact))
        over += exact > 1 / C + 1e-6
    return worst, attained, over


def test_escape():
    worst, n = 0.0, 0
    for C, d, K in [(2, 2, 2), (2, 3, 3), (3, 3, 2), (3, 4, 4), (4, 5, 3), (2, 5, 2), (2, 4, 2), (3, 9, 2), (3, 11, 2), (3, 8, 2), (4, 6, 2)]:
        P = np.linalg.qr(rng.normal(size=(d, d)))[0][:C]                 # prototypes as rows
        eye = np.eye(C)
        builds = [([P] + [np.stack([np.kron(eye[a], P[a]) for a in range(C)])] * (K - 1), [1] + [C] * K, 1, C)]
        if K == 2:
            T1 = np.zeros((C * C, d))                                     # rows (bond, Kraus)
            if C * C > d:
                img = np.zeros((C * C, C))
                img[[a * C for a in range(C)], range(C)] = 1              # e_a x e_0
                rest = np.linalg.qr(np.concatenate([img, rng.normal(size=(C * C, d - C))], 1))[0][:, C:]
                comp = np.linalg.qr(np.concatenate([P.T, rng.normal(size=(d, d - C))], 1))[0][:, C:]
                T1 = img @ P + rest @ comp.T
            else:
                comp = np.linalg.qr(np.concatenate([P.T, rng.normal(size=(d, C * C - C))], 1))[0][:, C:].T
                T1[[a * C for a in range(C)]] = P
                T1[[i for i in range(C * C) if i % C]] = comp
            builds.append(([T1, np.stack([np.kron(eye[a], P[a]) for a in range(C)])], [1, C, 1], C, 1))
        for T, dims, q, m in builds:
            for t in T:
                g = t @ t.T if t.shape[0] <= t.shape[1] else t.T @ t
                worst = max(worst, np.abs(g - np.eye(len(g))).max())
            for a in itertools.product(range(C), repeat=K):
                worst = max(worst, abs(form_s(T, dims, q, m, P[list(a)]) - (len(set(a)) == 1)))
            n += 1
    return worst, n


def test_walks():
    worst, biased, cases = dict(counts=0.0, mean=0.0, var=0.0, marginal=0.0), 0, 0
    while cases < 60:
        nv, ne, K, D = int(rng.integers(3, 6)), int(rng.integers(5, 10)), int(rng.integers(2, 5)), float(rng.choice([3.0, 6.0, np.inf]))
        src, dst, t = rng.integers(nv, size=ne), rng.integers(nv, size=ne), rng.integers(12, size=ne)
        A = np.array([[dst[a] == src[b] and 0 < t[b] - t[a] <= D for b in range(ne)] for a in range(ne)])
        walks = [w for w in itertools.product(range(ne), repeat=K) if all(A[w[i], w[i + 1]] for i in range(K - 1))]
        if not walks:
            continue
        cases += 1
        G = {w: float(rng.random()) for w in walks}
        Z, N = sum(G.values()), len(walks)
        fwd, bwd = [np.ones(ne)], [np.ones(ne)]
        for _ in range(K - 1):
            fwd.append(A.T @ fwd[-1])
            bwd.insert(0, A @ bwd[0])
        c = [f * b for f, b in zip(fwd, bwd)]
        for k in range(K):
            worst["counts"] = max(worst["counts"], abs(c[k].sum() - N), np.abs(c[k] - np.bincount([w[k] for w in walks], minlength=ne)).max())
        out, inn = [np.nonzero(A[e])[0] for e in range(ne)], [np.nonzero(A[:, e])[0] for e in range(ne)]

        def forward(w, pr, om, kind):                                     # all continuations of w to length K: (walk, probability, weight)
            if len(w) == K:
                yield w, pr, om
                return
            nxt = out[w[-1]]
            if len(nxt) == 0:
                yield None, pr, 0.0
                return
            for e in nxt:
                q = bwd[len(w)][e] / bwd[len(w) - 1][w[-1]] if kind == "ST" else 1 / len(nxt)
                if q > 0:
                    yield from forward(w + (int(e),), pr * q, om if kind == "ST" else om * len(nxt), kind)

        draws = {"ST": [d for e in range(ne) if c[0][e] > 0 for d in forward((e,), c[0][e] / N, float(N), "ST")],
                 "KN": [d for e in range(ne) for d in forward((e,), 1 / ne, float(ne), "KN")],
                 "CT": [(w if w in G else None, ne ** -K, float(ne ** K) if w in G else 0.0) for w in itertools.product(range(ne), repeat=K)]}
        weight = {"ST": lambda w: N, "KN": lambda w: ne * np.prod([len(out[e]) for e in w[:-1]]), "CT": lambda w: ne ** K}
        for kind, ds in draws.items():
            assert abs(sum(pr for _, pr, _ in ds) - 1) < 1e-12
            one = [om * G[w] if w is not None else 0.0 for w, _, om in ds]
            mean = sum(pr * y for (_, pr, _), y in zip(ds, one))
            var = sum(pr * y * y for (_, pr, _), y in zip(ds, one)) - mean ** 2
            worst["mean"] = max(worst["mean"], abs(mean - Z) / Z)
            worst["var"] = max(worst["var"], abs(var - (sum(weight[kind](w) * g * g for w, g in G.items()) - Z * Z)) / Z ** 2)
        raw = sum(pr * (G[w] if w is not None else 0.0) for w, pr, _ in draws["KN"]) * N
        biased += abs(raw - Z) > 1e-6 * Z

        for k in range(K):                                                # marginals: start at position k, extend in both directions
            for e in range(ne):
                M = sum(g for w, g in G.items() if w[k] == e)
                for kind in ("ST", "KN"):
                    part = [((e,), 1.0, float(c[k][e]) if kind == "ST" else 1.0)] if kind == "KN" or c[k][e] > 0 else []
                    for j in range(k, K - 1):
                        part = [(w + (int(x),), pr * (bwd[j + 1][x] / bwd[j][w[-1]] if kind == "ST" else 1 / len(out[w[-1]])), om if kind == "ST" else om * len(out[w[-1]]))
                                for w, pr, om in part for x in out[w[-1]] if kind == "KN" or bwd[j + 1][x] > 0]
                    for j in range(k, 0, -1):
                        part = [((int(x),) + w, pr * (fwd[j - 1][x] / fwd[j][w[0]] if kind == "ST" else 1 / len(inn[w[0]])), om if kind == "ST" else om * len(inn[w[0]]))
                                for w, pr, om in part for x in inn[w[0]] if kind == "KN" or fwd[j - 1][x] > 0]
                    worst["marginal"] = max(worst["marginal"], abs(sum(pr * om * G[w] for w, pr, om in part) - M))
    return worst, biased, cases


def main():
    p1 = test_form_s()
    print(f"P1 Form S: 120 random predicates, largest violation of 0 <= E <= I, G = u^T E u, 0 <= G <= 1: {max(p1, 0):.1e}")
    p2, a2 = test_form_p()
    print(f"P2 Form P: 120 random cases, largest violation of the mean formula, the bound and the collapse statement {max(p2, 0):.1e}; bound attained to {a2:.1e}")
    p3, a3, over = test_classes()
    print(f"P3 same-class tuples: 120 random cases, largest violation {max(p3, 0):.1e}; 1/C attained to {a3:.1e}; overlapping classes exceed 1/C in {over} of 120 cases")
    p4, n4 = test_escape()
    print(f"P4 Form S constructions of the same-class indicator: {n4} constructions, all prototype tuples, largest error {p4:.1e}")
    w, biased, n = test_walks()
    print(f"P5 walk counts and marginal counts: {n} random temporal graphs, largest error {w['counts']:.1e}")
    print(f"P6 ST, KN, CT with all random choices enumerated: relative error of the mean {w['mean']:.1e}, of the variance {w['var']:.1e}, of the marginals {w['marginal']:.1e}; KN without weights biased in {biased} of {n} graphs")
    ok = max(p1, p2, a2, p3, a3, p4, *w.values()) < TOL and over > 0 and biased > 0
    print("ALL PASSED" if ok else "FAILED")
    out = dict(P1=p1, P2=p2, P2_attained=a2, P3=p3, P3_attained=a3, P3_overlap_exceeds=int(over), P4=p4, walks=w, KN_unweighted_biased=int(biased), graphs=n, passed=bool(ok))
    (HERE / "results_test_predicates.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
