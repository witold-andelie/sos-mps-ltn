"""Brute-force tests of the exactly quantifiable fragment.

T1  quantifier-free formulas of (stable) product Real Logic over matrix-product atoms: forall_p and exists_p for p = 1, 2, 3 on
    Cartesian products, graph walks and temporal walks; values and gradients; dimension bound of the compiled state.
T2  the same, relativized to a guard recognised by a small deterministic automaton (no subtraction of sums).
T3  clauses over unary atoms: one scalar recursion for any real p >= 1, and a max-product recursion for p = infinity.
T4  nested quantifiers: blocks with one free variable, computed for all of its values by one forward-backward pass, used as
    unary atoms of an outer formula or under an outer quantifier with an arbitrary exponent.
T5  nested relativized quantifiers of one kind and one integer exponent: the tuple quantifier with walk weights
    1 / (|E| prod_j deg+(e_j)); an empty inner domain counts as true.
T6  gradient of the generalized-mean quantifier: l1 norm at most 1, entries at most n^(-1/p), l2 norm n^(-1/2) for p = 2; the
    gradient of a formula with n atom occurrences is at most the sum of the largest atom gradients.
T7  boundary: rank of the truth matrix of a conjunction of two unary atoms under the product, Goedel and Lukasiewicz t-norms.
T8  an atom that occurs twice counts twice: (C and C) -> B with C of dimension 2 has rank 5 at p = 2, more than 2^2, and the construction
    with two occurrences reproduces it; nested quantifiers of one kind for real p on clauses over unary atoms (scalar recursion with weights).
The reference values enumerate all groundings and evaluate every atom from its definition, without the matrix-product code.
"""
from __future__ import annotations

import itertools
import json
import math
import pathlib
import sys

import numpy as np
import torch

from formulas import Atom, Bin, Not, compile_power, multiaffine_coefficients, power_polynomial, quantifier, random_formula
from mpform import MP, cartesian_sum, chain_marginals, chain_sum

torch.set_default_dtype(torch.float64)
SEED = 20261226
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
HERE = pathlib.Path(__file__).parent
log, results = [], {}


def say(s):
    print(s, flush=True)
    log.append(s)


# ------------------------------------------------------------------------------------------------ atoms, two evaluations
def isometry(theta):
    r, c = theta.shape
    Q, Rm = torch.linalg.qr(theta if r >= c else theta.T)
    Q = Q * torch.sign(torch.diagonal(Rm))
    return Q if r >= c else Q.T


class FormS:
    def __init__(self, K, d, chi, q, m, Ns, U=None):
        self.K, self.d, self.chi, self.q, self.m = K, d, chi, q, m
        chis = [1] + [chi] * K
        self.theta = [torch.randn(chis[k + 1] * q, chis[k] * d, requires_grad=True) for k in range(K)]
        self.raw = U if U is not None else [torch.randn(N, d, requires_grad=True) for N in Ns]
        self.chis = chis

    def params(self):
        return self.theta + self.raw

    def tensors(self):
        T4 = [isometry(t).reshape(self.chis[k + 1], self.q, self.chis[k], self.d) for k, t in enumerate(self.theta)]
        U = [r / r.norm(dim=1, keepdim=True) for r in self.raw]
        return T4, U

    def mp(self, Ns):
        T4, U = self.tensors()
        return MP.form_s(T4, U, self.m)

    def brute(self, X):
        """Definition: bond-state recursion for every tuple."""
        T4, U = self.tensors()
        s = torch.ones(X.shape[0], 1, 1)
        for k in range(self.K):
            Kr = torch.einsum("bqai,ti->tqba", T4[k], U[k][X[:, k]])
            s = torch.einsum("tqba,tac,tqdc->tbd", Kr, s, Kr)
        return torch.diagonal(s, dim1=1, dim2=2)[:, : self.m].sum(dim=1)


class NonNeg:
    """Matrix-product atom without squaring (as FormN): column-stochastic site maps, squared unit embeddings."""
    def __init__(self, K, d, chi, Ns):
        chis = [1] + [chi] * K
        self.K = K
        self.w = [torch.randn(chis[k + 1], chis[k], d, requires_grad=True) for k in range(K)]
        self.raw = [torch.randn(N, d, requires_grad=True) for N in Ns]
        self.chi = chi

    def params(self):
        return self.w + self.raw

    def tensors(self):
        return [torch.softmax(w, dim=0) for w in self.w], [r / r.norm(dim=1, keepdim=True) for r in self.raw]

    def readout(self):
        l = torch.zeros(self.chi)
        l[0] = 1.0
        return l

    def mp(self, Ns):
        W, U = self.tensors()
        f = MP.nonneg(W, U)
        return MP(f.M, self.readout())

    def brute(self, X):
        W, U = self.tensors()
        v = torch.ones(X.shape[0], 1)
        for k in range(self.K):
            v = torch.einsum("bai,ti,ta->tb", W[k], U[k][X[:, k]] ** 2, v)
        return v[:, 0]


class Unary:
    """Arbitrary unary predicate at one position: one free logit per element (stands for any neural network)."""
    def __init__(self, k, N):
        self.k = k
        self.logit = torch.randn(N, requires_grad=True)

    def params(self):
        return [self.logit]

    def mp(self, Ns):
        return MP.unary(torch.sigmoid(self.logit), self.k, Ns)

    def brute(self, X):
        return torch.sigmoid(self.logit)[X[:, self.k]]


# ------------------------------------------------------------------------------------------------ domains
def make_domain(kind, K):
    if kind == "cartesian":
        Ns = [int(rng.integers(3, 6)) for _ in range(K)]
        X = torch.tensor(list(itertools.product(*[range(N) for N in Ns])))
        return Ns, None, X
    while True:
        if kind == "graph":
            V = int(rng.integers(5, 8))
            R = torch.tensor((rng.random((V, V)) < 0.4).astype(float))
        else:
            E, V = int(rng.integers(12, 25)), 4
            src, dst, t = rng.integers(0, V, E), rng.integers(0, V, E), rng.integers(0, 12, E)
            D = [3, 6, math.inf][rng.integers(3)]
            R = torch.tensor(((dst[:, None] == src[None, :]) & (t[None, :] > t[:, None]) & (t[None, :] - t[:, None] <= D)).astype(float))
        N = R.shape[0]
        walks = [(i,) for i in range(N)]
        for _ in range(K - 1):
            walks = [w + (j,) for w in walks for j in range(N) if R[w[-1], j] > 0]
        if 3 <= len(walks) <= 3000:
            return [N] * K, R, torch.tensor(walks)


def total(f, R):
    return cartesian_sum(f) if R is None else chain_sum(f, R)


def grads(y, params):
    g = torch.autograd.grad(y, params, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if gi is None else gi).reshape(-1) for gi, p in zip(g, params)])


def rel(a, b, floor=1e-9):
    return float((a - b).abs().max() / max(floor, float(b.abs().max())))


def random_atoms(K, Ns, n, p, max_dim=260):
    """n atom occurrences; at least one is not unary; the largest monomial must stay small."""
    while True:
        atoms = []
        for _ in range(n):
            u = rng.random()
            if u < 0.35:
                atoms.append(FormS(K, 3, 2, int(rng.integers(1, 3)), int(rng.integers(1, 3)), Ns))
            elif u < 0.5:
                atoms.append(NonNeg(K, 3, 2, Ns))
            else:
                atoms.append(Unary(int(rng.integers(K)), 0))
        dims = [4 if isinstance(a, FormS) else 2 if isinstance(a, NonNeg) else 1 for a in atoms]
        if max(dims) > 1 and np.prod([float(x) ** p for x in dims]) <= max_dim:
            for a in atoms:
                if isinstance(a, Unary):
                    a.logit = torch.randn(Ns[a.k], requires_grad=True)
            return atoms, dims


# ------------------------------------------------------------------------------------------------ T1, T2
def automata():
    """(name, step(marks)(k, x, s), start, accepting states, number of states, predicate on the vector of marks)."""
    return [
        ("at least one marked", lambda mk: (lambda k, x, s: min(1, s + mk[x])), 0, {1}, 2, lambda c, last: c >= 1),
        ("exactly one marked", lambda mk: (lambda k, x, s: min(2, s + mk[x])), 0, {1}, 3, lambda c, last: c == 1),
        ("at least two marked", lambda mk: (lambda k, x, s: min(2, s + mk[x])), 0, {2}, 3, lambda c, last: c >= 2),
        ("last position marked", lambda mk: (lambda k, x, s: mk[x]), 0, {1}, 2, lambda c, last: last == 1),
    ]


def test_formulas(guarded):
    worst_v, worst_g, n_cases, dims_ok, per = 0.0, 0.0, 0, True, {}
    n_rep = 6 if not guarded else 4
    for kind in ("cartesian", "graph", "temporal"):
        for p in (1, 2, 3):
            for universal in (True, False):
                for rep in range(n_rep):
                    K = int(rng.integers(2, 4))
                    Ns, R, X = make_domain(kind, K)
                    n = int(rng.integers(1, 5))
                    eps = float([0.0, 0.05][rng.integers(2)])
                    atoms, D = random_atoms(K, Ns, n, p)
                    phi = random_formula(rng, n)
                    mps = [a.mp(Ns) for a in atoms]
                    coef = multiaffine_coefficients(phi, n, eps)
                    blocks = compile_power(power_polynomial(coef, n, p, universal), mps, Ns)
                    dim = sum(b.dims[-1] for _, b in blocks)
                    dims_ok &= dim <= np.prod([sum(x ** j for j in range(p + 1)) for x in D])
                    vals = [a.brute(X) for a in atoms]
                    t = phi.ev(vals, eps)
                    name = "none"
                    if guarded:
                        same_domain = R is not None
                        if not same_domain:
                            Nmax = max(Ns)
                        marks = (rng.random(max(Ns)) < 0.3).astype(int)
                        marks[int(rng.integers(max(Ns)))] = 1
                        name, step, start, acc, ns, pred = automata()[int(rng.integers(4))]
                        A = MP.automaton(step(marks), start, acc, Ns, ns)
                        mk = torch.tensor(marks)[X]
                        inside = torch.tensor([bool(pred(int(c), int(l))) for c, l in zip(mk.sum(dim=1), mk[:, -1])])
                        if int(inside.sum()) == 0:
                            continue
                        t = t[inside]
                        blocks = [(c, A * b) for c, b in blocks]
                        count = total(A, R)
                        assert abs(float(count) - int(inside.sum())) < 1e-9
                    else:
                        count = total(MP.constant(1.0, Ns), R)
                        assert abs(float(count) - X.shape[0]) < 1e-9
                    s = sum(c * total(b, R) for c, b in blocks)
                    agg = (s / count) ** (1.0 / p)
                    exact = 1 - agg if universal else agg
                    brute = quantifier(t, p, universal)
                    ev = abs(float(exact - brute))
                    params = [q for a in atoms for q in a.params()]
                    eg = rel(grads(exact, params), grads(brute, params))
                    worst_v, worst_g, n_cases = max(worst_v, ev), max(worst_g, eg), n_cases + 1
                    per.setdefault(f"{kind} p={p}", []).append((ev, eg))
    return worst_v, worst_g, n_cases, dims_ok, {k: [max(a for a, _ in v), max(b for _, b in v), len(v)] for k, v in per.items()}


# ------------------------------------------------------------------------------------------------ T3
def test_clauses():
    worst, worst_g, n = 0.0, 0.0, 0
    worst_inf = 0.0
    for kind in ("cartesian", "graph", "temporal"):
        for p in (1, 1.7, 2, 3.4, 6):
            for rep in range(5):
                K = int(rng.integers(2, 5)) if kind != "graph" else 3
                Ns, R, X = make_domain(kind, K)
                logits = [torch.randn(N, requires_grad=True) for N in Ns]
                sign = rng.integers(0, 2, K)
                # clause  L_1 or ... or L_K, L_k = P_k(x_k) or its negation: 1 - t = prod_k (1 - L_k)
                f = [torch.sigmoid(l) if s else 1 - torch.sigmoid(l) for l, s in zip(logits, sign)]
                viol = torch.stack([f[k][X[:, k]] for k in range(K)]).prod(dim=0)
                brute = quantifier(1 - viol, p)
                one = MP.constant(1.0, Ns)
                s = total(one.reweight([fk ** p for fk in f]), R)
                exact = 1 - (s / X.shape[0]) ** (1.0 / p)
                worst = max(worst, abs(float(exact - brute)))
                worst_g = max(worst_g, rel(grads(exact, logits), grads(brute, logits)))
                # p = infinity: max-product recursion
                v = f[0]
                for k in range(1, K):
                    best = v.max().expand(Ns[k]) if R is None else torch.where(R.T > 0, v.expand(Ns[k], -1), torch.zeros(1)).max(dim=1).values
                    v = f[k] * best
                worst_inf = max(worst_inf, abs(float((1 - v.max()) - quantifier(1 - viol, math.inf))))
                n += 1
    return worst, worst_g, worst_inf, n


# ------------------------------------------------------------------------------------------------ T4, T5
def block_values(phi, atoms, mps, Ns, R, p, universal, k, X, eps=0.0):
    """psi(e) = Q_p over the chains with x_k = e of phi, for every e, by forward-backward; the empty block is 1 (forall) or 0."""
    n = len(atoms)
    blocks = compile_power(power_polynomial(multiaffine_coefficients(phi, n, eps), n, p, universal), mps, Ns)
    s = sum(c * chain_marginals(b, R)[k] for c, b in blocks)
    cnt = chain_marginals(MP.constant(1.0, Ns), R)[k]
    live = cnt > 0
    agg = torch.zeros_like(s)
    agg = torch.where(live, (torch.clamp(s, min=0) / torch.clamp(cnt, min=1)) ** (1.0 / p), agg)
    psi = 1 - agg if universal else agg
    # reference
    t = phi.ev([a.brute(X) for a in atoms], eps)
    ref = []
    for e in range(Ns[k]):
        sel = X[:, k] == e
        ref.append(quantifier(t[sel], p, universal) if bool(sel.any()) else torch.tensor(1.0 if universal else 0.0))
    return psi, torch.stack(ref)


def test_nested():
    w1 = w2 = w3 = wg = 0.0
    n = 0
    for kind in ("graph", "temporal"):
        for rep in range(20):
            K = int(rng.integers(2, 4))
            Ns, R, X = make_domain(kind, K)
            p, universal, k = int(rng.integers(1, 3)), bool(rng.integers(2)), int(rng.integers(K))
            m = int(rng.integers(1, 4))
            atoms, D = random_atoms(K, Ns, m, p)
            phi = random_formula(rng, m)
            psi, ref = block_values(phi, atoms, [a.mp(Ns) for a in atoms], Ns, R, p, universal, k, X)
            w1 = max(w1, float((psi - ref).abs().max()))
            # outer quantifier over the free variable with a non-integer exponent
            outer, outer_ref = quantifier(psi, 1.7), quantifier(ref, 1.7)
            w2 = max(w2, abs(float(outer - outer_ref)))
            # psi used as a unary atom of an outer formula over chains: (psi(x_1) and u(x_2)) -> S(x)
            S, u = FormS(K, 3, 2, 2, 1, Ns), Unary(1, Ns[1])
            phi2 = Bin("imp", Bin("and", Atom(0), Atom(1)), Atom(2))
            p2 = int(rng.integers(1, 3))
            blocks = compile_power(power_polynomial(multiaffine_coefficients(phi2, 3), 3, p2), [MP.unary(psi, 0, Ns), u.mp(Ns), S.mp(Ns)], Ns)
            exact = 1 - (sum(c * chain_sum(b, R) for c, b in blocks) / X.shape[0]) ** (1.0 / p2)
            brute = quantifier(phi2.ev([ref[X[:, 0]], u.brute(X), S.brute(X)]), p2)
            w3 = max(w3, abs(float(exact - brute)))
            params = [q for a in atoms for q in a.params()] + S.params() + u.params()
            ge, gb = grads(exact, params), grads(brute, params)
            if torch.isfinite(gb).all() and torch.isfinite(ge).all():
                wg = max(wg, rel(ge, gb))
            n += 1
    return w1, w2, w3, wg, n


def test_same_kind_nesting():
    worst, diff_from_tuple, n = 0.0, 0.0, 0
    for kind in ("graph", "temporal"):
        for rep in range(20):
            K = int(rng.integers(2, 4))
            Ns, R, X = make_domain(kind, K)
            p = int(rng.integers(1, 4))
            m = int(rng.integers(1, 3))
            atoms, D = random_atoms(K, Ns, m, p)
            phi = random_formula(rng, m)
            blocks = compile_power(power_polynomial(multiaffine_coefficients(phi, m), m, p), [a.mp(Ns) for a in atoms], Ns)
            deg = R.sum(dim=1)
            inv = torch.where(deg > 0, 1.0 / torch.clamp(deg, min=1), torch.zeros(1))
            w = [inv] * (K - 1) + [torch.ones(Ns[-1])]
            exact = 1 - (sum(c * chain_sum(b.reweight(w), R) for c, b in blocks) / Ns[0]) ** (1.0 / p)
            # reference: evaluate the quantifiers from the inside out
            t = {tuple(x.tolist()): v for x, v in zip(X, phi.ev([a.brute(X) for a in atoms]))}

            def inner(prefix):
                if len(prefix) == K:
                    return t[prefix]
                succ = range(Ns[0]) if not prefix else [j for j in range(Ns[0]) if R[prefix[-1], j] > 0]
                vals = [inner(prefix + (j,)) for j in succ]
                return quantifier(torch.stack(vals), p) if vals else torch.tensor(1.0)

            brute = inner(())
            worst = max(worst, abs(float(exact - brute)))
            diff_from_tuple = max(diff_from_tuple, abs(float(brute - quantifier(torch.stack(list(t.values())), p))))
            n += 1
    return worst, diff_from_tuple, n


# ------------------------------------------------------------------------------------------------ T6, T7
def test_gradient_bounds():
    ok, l1max, l1min_ratio = True, 0.0, 1e9
    for _ in range(2000):
        n = int(rng.integers(2, 60))
        p = float(rng.choice([1, 1.5, 2, 3, 7]))
        a = torch.tensor(rng.random(n) ** rng.choice([0.05, 1, 20]), requires_grad=True)
        g, = torch.autograd.grad(quantifier(a, p), a)
        l1 = float(g.sum())
        ok &= bool((g >= 0).all()) and l1 <= 1 + 1e-12 and float(g.max()) <= n ** (-1 / p) + 1e-12
        if p == 2:
            ok &= abs(float(g.norm()) - n ** -0.5) < 1e-12
        l1max = max(l1max, l1)
    # formula-level bound: || grad_theta Q || <= sum over occurrences of the largest || grad_theta G_i(x) ||
    worst_ratio = 0.0
    for _ in range(30):
        K, p = 2, int(rng.integers(1, 4))
        Ns, R, X = make_domain("cartesian", K)
        m = int(rng.integers(1, 4))
        atoms, _ = random_atoms(K, Ns, m, 1)
        phi = random_formula(rng, m)
        val = quantifier(phi.ev([a.brute(X) for a in atoms]), p)
        for a in atoms:
            lhs = float(grads(val, a.params()).norm())
            v = a.brute(X)
            rhs = max(float(grads(v[i], a.params()).norm()) for i in range(X.shape[0]))
            worst_ratio = max(worst_ratio, lhs / rhs)
    return ok, l1max, worst_ratio


def ranks():
    out = {}
    for N in (8, 32, 128):
        a = np.arange(1, N + 1) / N
        A, B = np.meshgrid(a, a, indexing="ij")
        out[N] = {"product": int(np.linalg.matrix_rank(A * B)), "Goedel min": int(np.linalg.matrix_rank(np.minimum(A, B))),
                  "Lukasiewicz": int(np.linalg.matrix_rank(np.maximum(0, A + B - 1))),
                  "Reichenbach 1-a+ab": int(np.linalg.matrix_rank(1 - A + A * B)),
                  "(1-t)^2, t=1-a+ab": int(np.linalg.matrix_rank((A * (1 - B)) ** 2)),
                  "mean of two atoms, power 1.5": int(np.linalg.matrix_rank(((A + B) / 2) ** 1.5, tol=1e-13))}
    return out


# ------------------------------------------------------------------------------------------------ T8
def test_occurrences_and_real_p():
    N = 6
    C = 0.5 * torch.tensor(rng.random((N, 2))) @ torch.tensor(rng.random((2, N)))
    b = torch.tensor(rng.random(N))
    viol = (C * C * (1 - b)) ** 2
    rank = int(torch.linalg.matrix_rank(viol, rtol=1e-12))
    worst, n = 0.0, 0
    for kind in ("graph", "temporal"):
        for q in (1.0, 1.3, 1.7, 2.6, 6.0):
            for _ in range(6):
                K = int(rng.integers(2, 5)) if kind == "temporal" else 3
                Ns, R, X = make_domain(kind, K)
                f = [torch.tensor(rng.random(Ns[0])) for _ in range(K)]
                deg = R.sum(dim=1)
                inv = torch.where(deg > 0, 1.0 / torch.clamp(deg, min=1), torch.zeros(1))
                v = f[0] ** q * inv
                for k in range(1, K):
                    v = f[k] ** q * (R.T @ v) * (inv if k < K - 1 else 1.0)
                exact = 1 - (v.sum() / Ns[0]) ** (1 / q)

                def inner(prefix):
                    if len(prefix) == K:
                        return 1 - torch.stack([f[k][j] for k, j in enumerate(prefix)]).prod()
                    succ = range(Ns[0]) if not prefix else [j for j in range(Ns[0]) if R[prefix[-1], j] > 0]
                    vals = [inner(prefix + (j,)) for j in succ]
                    return quantifier(torch.stack(vals), q) if vals else torch.tensor(1.0)

                worst = max(worst, abs(float(exact - inner(()))))
                n += 1
    return rank, worst, n


if __name__ == "__main__":
    v, g, n, dims_ok, per = test_formulas(False)
    say(f"T1 formulas: {n} cases, worst |value error| {v:.1e}, worst relative gradient error {g:.1e}, dimension bound holds: {dims_ok}")
    for k, (a, b, c) in per.items():
        say(f"     {k:18s} n={c:3d}  value {a:.1e}  gradient {b:.1e}")
    results["T1"] = dict(cases=n, value=v, grad=g, dims_ok=bool(dims_ok), per=per)
    v, g, n, dims_ok, per = test_formulas(True)
    say(f"T2 automaton guards: {n} cases, worst |value error| {v:.1e}, worst relative gradient error {g:.1e}")
    results["T2"] = dict(cases=n, value=v, grad=g, per=per)
    v, g, vi, n = test_clauses()
    say(f"T3 clauses over unary atoms: {n} cases (p in 1, 1.7, 2, 3.4, 6), worst value {v:.1e}, gradient {g:.1e}; p = inf (max-product) {vi:.1e}")
    results["T3"] = dict(cases=n, value=v, grad=g, inf=vi)
    a, b, c, d, n = test_nested()
    say(f"T4 one-free-variable blocks: {n} cases, block values {a:.1e}, outer exponent 1.7 {b:.1e}, reused as an atom {c:.1e}, gradient {d:.1e}")
    results["T4"] = dict(cases=n, block=a, outer=b, atom=c, grad=d)
    v, diff, n = test_same_kind_nesting()
    say(f"T5 nested quantifiers of one kind: {n} cases, worst value {v:.1e}; largest difference nested - tuple {diff:.3f}")
    results["T5"] = dict(cases=n, value=v, tuple_diff=diff)
    ok, l1, ratio = test_gradient_bounds()
    say(f"T6 gradient bounds: all hold {ok}; largest l1 norm {l1:.4f}; largest ratio ||grad Q|| / max ||grad G|| {ratio:.3f} (bound 1 per occurrence)")
    results["T6"] = dict(ok=bool(ok), l1=l1, ratio=ratio)
    rk = ranks()
    for N, r in rk.items():
        say(f"T7 rank of the {N} x {N} truth matrix of two unary atoms: {r}")
    results["T7"] = rk
    rank, w8, n = test_occurrences_and_real_p()
    say(f"T8 (C and C) -> B, C of dimension 2, p = 2: rank {rank} (one occurrence would give at most 4); nested quantifiers with real p: {n} cases, worst value {w8:.1e}")
    results["T8"] = dict(rank=rank, cases=n, value=w8)
    tol_v, tol_g = 1e-9, 1e-6
    passed = (results["T1"]["value"] < tol_v and results["T1"]["grad"] < tol_g and results["T1"]["dims_ok"] and results["T2"]["value"] < tol_v
              and results["T2"]["grad"] < tol_g and results["T3"]["value"] < tol_v and results["T3"]["inf"] < tol_v and results["T4"]["atom"] < tol_v
              and results["T4"]["block"] < 1e-7 and results["T5"]["value"] < tol_v and results["T6"]["ok"] and results["T6"]["ratio"] <= 1 + 1e-9
              and results["T8"]["rank"] == 5 and results["T8"]["value"] < tol_v)
    say(f"ALL PASSED: {bool(passed)}")
    (HERE / "results_test_fragment.json").write_text(json.dumps(results, indent=1), encoding="utf-8", newline="\n")
    (HERE / "test_fragment.out").write_text("\n".join(log) + "\n", encoding="utf-8", newline="\n")
    sys.exit(0 if passed else 1)
