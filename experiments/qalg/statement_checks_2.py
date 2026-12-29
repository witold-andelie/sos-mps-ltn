"""Further tests of statements of the paper by enumeration. Numbers in brackets such as (42) are equations of the Logic Tensor Networks paper (Badreddine et al., 2022).

T1 unary atoms (chi = 1): p + 1 numbers per edge are necessary and sufficient; "all states are powers of one number" is false
T2 with the stable connectives the running clause has no small matrix-product form for p = 3/2, with the plain ones it has
T3 maxima in place of all sums, 0 for the empty set; back-tracking if the maximum is positive
T4 guards: k-th dimension times the number of live states after k elements (random automata), and the 11 for digit addition
T5 cluster rows (42)-(44), states 21 and 63 are possible for (55) and (59), so 189 is the bound of Theorem 1 and not a minimum
T6 Form S atom read in the reverse order: r_k = chi_(K-k)^2
"""
import itertools
from functools import reduce

import numpy as np

rng = np.random.default_rng(20261226)
EPS = 1e-4
pi0 = lambda a: (1 - EPS) * a + EPS          # noqa: E731
pi1 = lambda a: (1 - EPS) * a                # noqa: E731
rank = lambda m, tol=1e-9: int((np.linalg.svd(m, compute_uv=False) > tol * np.linalg.norm(m, 2)).sum())      # noqa: E731
ok = True


def say(name, good, text):
    global ok
    ok &= bool(good)
    print(("ok    " if good else "FAILED") + f" {name}: {text}")


# ---------------------------------------------------------------------------------------------------------------------- T1
def t1():
    from math import comb
    for p in (1, 2, 3, 4):
        b = np.sort(rng.random(12)) * 0.9 + 0.05
        c = np.sort(rng.random(12)) * 0.9 + 0.05
        r = rank((1 - np.outer(b, c)) ** p, 1e-13)
        say("T1", r == p + 1, f"chi = 1, p = {p}: rank of (1 - G)^p over two positions is {r}, p + 1 = {p + 1}, chi^(2p) = 1")
    worst, notpower = 0.0, 0.0
    for _ in range(100):
        ne, K, p = int(rng.integers(4, 9)), int(rng.integers(2, 5)), int(rng.integers(1, 5))
        A = np.triu(rng.random((ne, ne)) < 0.6, 1).astype(float)                              # A[a, b]: b can follow a
        beta = rng.random((K, ne))
        s = np.stack([beta[0] ** j for j in range(p + 1)])                                    # p + 1 numbers per edge
        for k in range(1, K):
            s = np.stack([beta[k] ** j * (A.T @ s[j]) for j in range(p + 1)])
            if p >= 2:
                notpower = max(notpower, float(np.abs(s[2] * s[0] - s[1] ** 2).max()))
        got = sum((-1) ** j * comb(p, j) * s[j].sum() for j in range(p + 1))
        ref = sum((1 - np.prod([beta[k][w[k]] for k in range(K)])) ** p for w in itertools.product(range(ne), repeat=K)
                  if all(A[w[i], w[i + 1]] for i in range(K - 1)))
        worst = max(worst, abs(got - ref))
    say("T1", worst < 1e-9 and notpower > 1e-3, f"p + 1 numbers per edge give the sum (error {worst:.1e}); s_2 s_0 - s_1^2 reaches {notpower:.2f}, so the states are not powers of one number")


# ---------------------------------------------------------------------------------------------------------------------- T2
def t2():
    out = []
    for N in (6, 12, 24):
        a, c = np.linspace(0.001, 0.02, N) ** 1.0, np.linspace(0.0015, 0.03, N)
        plain = np.outer(a, c)                                                                # violation with Susp(e2) = 0
        ante = pi0(np.outer(pi0(a), pi0(c)))                                                  # the implication moves the value of the conjunction once more
        stable = ante * (1 - pi1(0.0))
        out.append((N, rank(plain ** 1.5, 1e-12), rank(stable ** 1.5, 1e-12), rank(stable ** 2, 1e-12)))
    say("T2", all(o[1] == 1 for o in out) and out[-1][2] > 3, "(N, plain p = 3/2, stable p = 3/2, stable p = 2) = " + str(out))
    a, b = rng.random(20), rng.random(20)
    one = pi0(a)[:, None] * (1 - pi1(b))[None, :]                                             # one atom in the antecedent
    ref = 1 - (1 - pi0(a)[:, None] + pi0(a)[:, None] * pi1(b)[None, :])
    neg = pi0(a)[:, None] * pi0(b)[None, :]                                                   # negated conjunction
    say("T2", np.abs(one - ref).max() < 1e-14 and rank(one ** 1.5) == 1 and rank(neg ** 1.5) == 1, "one atom in the antecedent, and a negated conjunction, factorise with the stable connectives too")


# ---------------------------------------------------------------------------------------------------------------------- T3
def t3():
    bad = empty = unreachable = zero = 0
    for _ in range(4000):
        K = int(rng.integers(1, 5))
        N = [int(rng.integers(1, 5)) for _ in range(K)]
        R = [rng.random((N[k], N[k + 1])) < 0.35 for k in range(K - 1)]
        f = [np.where(rng.random(n) < 0.25, 0.0, rng.random(n)) for n in N]
        tuples = [x for x in itertools.product(*map(range, N)) if all(R[k][x[k], x[k + 1]] for k in range(K - 1))]
        val = {x: float(np.prod([f[k][x[k]] for k in range(K)])) for x in tuples}
        ref = max(val.values(), default=0.0)
        s, arg = [f[0]], []
        for k in range(1, K):
            m = np.where(R[k - 1], s[-1][:, None], -1.0)
            arg.append(m.argmax(0))
            best = np.maximum(m.max(0), 0.0)                                                  # maximum over the predecessors, 0 for the empty set
            unreachable += int((~R[k - 1].any(0)).sum())
            s.append(f[k] * best)
        got = float(s[-1].max())
        empty += not tuples
        zero += bool(tuples) and ref == 0
        good = abs(got - ref) < 1e-15
        if got > 0:
            x = [int(s[-1].argmax())]
            for k in range(K - 1, 0, -1):
                x.insert(0, int(arg[k - 1][x[0]]))
            good &= tuple(x) in val and abs(val[tuple(x)] - ref) < 1e-15
        bad += not good
    say("T3", bad == 0 and min(empty, unreachable, zero) > 0,
        f"4000 random cases, {bad} wrong; {empty} with empty I, {zero} with largest violation 0, {unreachable} elements without predecessor")
    y = rng.random(50)
    lim = [abs((y ** p).mean() ** (1 / p) - y.max()) for p in (10, 100, 1000)]
    say("T3", lim[0] > lim[1] > lim[2] and lim[2] < 0.01, f"distance of the violation from the largest one for p = 10, 100, 1000: {lim[0]:.3f}, {lim[1]:.3f}, {lim[2]:.4f}")


# ---------------------------------------------------------------------------------------------------------------------- T4
def live_states(step, start, accept, letters):
    """step[k](state, letter) -> state; returns the live states after 0..K letters: reachable, and acceptance still possible."""
    reach = [{start}]
    for k, L in enumerate(letters):
        reach.append({step(k, q, a) for q in reach[-1] for a in L})
    live = [None] * len(reach)
    live[-1] = {q for q in reach[-1] if accept(q)}
    for k in range(len(letters) - 1, -1, -1):
        live[k] = {q for q in reach[k] if any(step(k, q, a) in live[k + 1] for a in letters[k])}
    return reach, live


def t4():
    worst, saved = 0.0, 0
    for _ in range(300):
        K, Q = int(rng.integers(1, 5)), int(rng.integers(2, 6))
        N = [int(rng.integers(1, 5)) for _ in range(K)]
        delta = [rng.integers(Q, size=(Q, n)) for n in N]
        acc = set(np.nonzero(rng.random(Q) < 0.4)[0].tolist())
        reach, live = live_states(lambda k, q, a: int(delta[k][q, a]), 0, acc.__contains__, [range(n) for n in N])
        order = [sorted(s) or [0] for s in live]
        r = [int(rng.integers(1, 4)) for _ in range(K)]
        H = [[rng.normal(size=(r[k], r[k - 1] if k else 1)) for _ in range(N[k])] for k in range(K)]
        h = rng.normal(size=r[-1])
        W = [[np.array([[float(live[k + 1] >= {q2} and live[k] >= {q1} and delta[k][q1, a] == q2) for q1 in order[k]] for q2 in order[k + 1]]) for a in range(N[k])] for k in range(K)]
        start = np.array([[1.0] if q == 0 else [0.0] for q in order[0]]) if live[0] else np.zeros((1, 1))
        end = np.array([1.0 if q in acc and live[-1] else 0.0 for q in order[-1]])
        for x in itertools.product(*map(range, N)):
            v, g, q = np.kron(start, np.ones((1, 1))), np.ones((1, 1)), 0
            for k in range(K):
                v = np.kron(W[k][x[k]], H[k][x[k]]) @ v
                g = H[k][x[k]] @ g
                q = int(delta[k][q, x[k]])
            ref = float(h @ g[:, 0]) if q in acc else 0.0
            worst = max(worst, abs(float(np.kron(end, h) @ v[:, 0]) - ref))
        assert all(len(o) <= len(rr) for o, rr in zip(order, reach))
        saved += sum(len(rr) - len(o) for o, rr in zip(order, reach))
    say("T4", worst < 1e-10 and saved > 0, f"300 random automata: function times indicator with (number of live states) x r_k dimensions, largest error {worst:.1e}; {saved} dead states left out")

    # digit addition: the state is carry + digit after the first digit of a column, the new carry after the second; "dead" if the column sum is wrong
    res = []
    for L in (1, 2, 3, 4):
        most = most_complete = 0
        for n in ({1: range(19), 2: range(199)}.get(L) or rng.integers(0, 2 * 10 ** L - 1, 60).tolist()):
            dig, lead = [(n // 10 ** j) % 10 for j in range(L)], n // 10 ** L

            def step(k, q, a):
                if q == "dead":
                    return q
                if k % 2 == 0:
                    return q + a
                return (q + a) // 10 if (q + a) % 10 == dig[k // 2] else "dead"

            reach, live = live_states(step, 0, lambda q: q == lead, [range(10)] * (2 * L))
            most, most_complete = max(most, max(map(len, live))), max(most_complete, max(map(len, reach)))
        res.append((L, most, most_complete))
    say("T4", all(r[1] <= 11 for r in res) and res[2][1] == 11, "digit addition, (digits, live states, all states with the rejecting one) = " + str(res))
    for L, n in ((1, 9), (2, 108), (3, 1110)):
        t = np.indices((10,) * (2 * L)).reshape(2 * L, -1)
        ind = (sum((t[2 * j] + t[2 * j + 1]) * 10 ** j for j in range(L)) == n).astype(float)
        cuts = [rank(ind.reshape(10 ** k, -1)) for k in range(1, 2 * L)]
        print(f"       smallest possible dimensions for {L} digit(s), n = {n}: {cuts}")


# ---------------------------------------------------------------------------------------------------------------------- T5
def form_s_table(Us, chi, q, m):
    """All values of a random Form S predicate on the product of the domains, and the bond states after site 1 as vectors."""
    d, dims, T = Us[0].shape[1], [1] + chi, []
    for k in range(len(chi)):
        a, b = dims[k + 1] * q, dims[k] * d
        Q = np.linalg.qr(rng.normal(size=(max(a, b), min(a, b))))[0]
        T.append((Q if a >= b else Q.T).reshape(dims[k + 1], q, dims[k], d))
    maps = []
    for k, U in enumerate(Us):
        Kk = np.einsum("aqbi,ni->nqab", T[k], U)
        maps.append(np.einsum("nqab,nqcd->nacbd", Kk, Kk).reshape(len(U), dims[k + 1] ** 2, dims[k] ** 2))
    read = np.diag([1.0] * m + [0.0] * (chi[-1] - m)).reshape(-1)
    return maps, read


def unit(n, d):
    u = rng.normal(size=(n, d))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def t5():
    X = rng.normal(size=(60, 4)) * 2
    X = np.exp(X) / np.exp(X).sum(1, keepdims=True)                                           # 60 points, 4 clusters
    say("T5", all(rank(X ** p) == 4 for p in (1, 2.5, 6)), "(42), (43) as a function on pairs: smallest dimension 4 = number of clusters, for p = 1, 2.5, 6")
    for name, M in (("(42)", X), ("(43)", X.T)):
        for pE, pA in ((1, 4), (6, 4), (2.5, 1.5)):
            listed = 1 - (np.array([(1 - (np.array([v ** pE for v in row]).mean()) ** (1 / pE)) ** pA for row in M]).mean()) ** (1 / pA)
            if name == "(42)":                                                                # one number per point and cluster
                inner = sum(X[:, c] ** pE for c in range(4)) / 4
            else:
                inner = np.array([(X[:, c] ** pE).sum() / 60 for c in range(4)])
            got = 1 - (((1 - inner ** (1 / pE)) ** pA).mean()) ** (1 / pA)
            say("T5", abs(got - listed) < 1e-14, f"{name} with the clusters enumerated, exponents {pE}, {pA}: difference {abs(got - listed):.1e}")
    f = X[:, 0]
    imp = lambda a, b: 1 - pi0(a) + pi0(a) * pi1(b)                                           # noqa: E731
    a, b = np.meshgrid(np.linspace(0.01, 0.99, 40), np.linspace(0.01, 0.99, 40), indexing="ij")
    eq = pi0(imp(a, b)) * pi0(imp(b, a))
    say("T5", rank((1 - eq) ** 4, 1e-13) == 9, f"(44), p = 4: smallest dimension {rank((1 - eq) ** 4, 1e-13)} = 2p + 1 for one cluster (values of {len(f)} points not needed)")

    N, d = 90, 6
    maps, read = form_s_table([unit(N, d), unit(N, d)], [2, 2], 2, 1)
    v1 = maps[0][:, :, 0]                                                                     # (N, 4)
    w2 = np.einsum("a,nab->nb", read, maps[1])                                                # (N, 4)
    F = v1 @ w2.T
    S, C = rng.random(N), rng.random(N)
    # (55): violation = pi0(pi0(F) pi0(S1)) (1 - pi1(S2)); expand the square in powers of F, the coefficients depend on x1 only
    viol = pi0(pi0(F) * pi0(S)[:, None]) * (1 - pi1(S))[None, :]
    al, be = (1 - EPS) ** 2 * pi0(S), (1 - EPS) * EPS * pi0(S) + EPS                          # pi0(pi0(F) pi0(S1)) = al F + be
    left = np.concatenate([be[:, None] ** 2, (2 * al * be)[:, None] * v1, (al ** 2)[:, None] * np.einsum("na,nb->nab", v1, v1).reshape(N, 16)], 1)
    right = np.concatenate([np.ones((N, 1)), w2, np.einsum("na,nb->nab", w2, w2).reshape(N, 16)], 1) * (1 - pi1(S))[:, None] ** 2
    e55 = np.abs(left @ right.T - viol ** 2).max()
    # (59): violation = pi0(O) (1 - pi1(F)), O = 1 - c1 c2 with c = 1 - pi1(C)
    c = 1 - pi1(C)
    O = 1 - np.outer(c, c)
    viol = pi0(O) * (1 - pi1(F))
    unary1, unary2 = np.stack([np.ones(N), c, c ** 2], 1), np.stack([np.ones(N), -2 * (1 - EPS) * c, (1 - EPS) ** 2 * c ** 2], 1)
    F1 = np.concatenate([np.ones((N, 1)), v1, np.einsum("na,nb->nab", v1, v1).reshape(N, 16)], 1)
    F2 = np.concatenate([np.ones((N, 1)), -2 * (1 - EPS) * w2, (1 - EPS) ** 2 * np.einsum("na,nb->nab", w2, w2).reshape(N, 16)], 1)
    L59 = np.einsum("na,nb->nab", unary1, F1).reshape(N, -1)
    R59 = np.einsum("na,nb->nab", unary2, F2).reshape(N, -1)
    e59 = np.abs(L59 @ R59.T - viol ** 2).max()
    say("T5", max(e55, e59) < 1e-13 and left.shape[1] == 21 and L59.shape[1] == 63,
        f"stable connectives, p = 2: (55) with state {left.shape[1]} (error {e55:.1e}), (59) with state {L59.shape[1]} (error {e59:.1e}); the bound of Theorem 1 is 21 * 3 * 3 = {21 * 9}")


# ---------------------------------------------------------------------------------------------------------------------- T6
def t6():
    chi = [2, 3, 4]
    Us = [unit(5, 3) for _ in chi]
    maps, read = form_s_table(Us, chi, 2, 2)
    # value for arguments (y1, y2, y3); now y1 = x3, y2 = x2, y3 = x1, read in the order x1, x2, x3
    H1 = [(read @ maps[2][n])[:, None] for n in range(5)]                                     # after x1: chi_2^2
    H2 = [maps[1][n].T for n in range(5)]                                                     # after x2: chi_1^2
    H3 = [maps[0][n].T for n in range(5)]                                                     # after x3: chi_0^2 = 1
    dims = [H1[0].shape[0], H2[0].shape[0], H3[0].shape[0]]
    err = max(abs(float((H3[x3] @ H2[x2] @ H1[x1])[0, 0]) - float((read @ maps[2][x1] @ maps[1][x2] @ maps[0][x3])[0])) for x1 in range(5) for x2 in range(5) for x3 in range(5))
    say("T6", err < 1e-14 and dims == [9, 4, 1], f"chi = {chi}: dimensions read backwards {dims} = chi_(K-k)^2, error {err:.1e}")


for t in (t1, t2, t3, t4, t5, t6):
    t()
print("ALL PASSED" if ok else "SOMETHING FAILED")
