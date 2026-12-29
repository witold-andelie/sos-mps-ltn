"""Quantifier-free formulas of product Real Logic over matrix-product atoms, and their exact compilation.

Connectives (Badreddine et al. 2022, Eqs. 7-10; stable versions Eqs. 13-18):
    not a = 1 - a,   a and b = a b,   a or b = a + b - a b,   a -> b = 1 - a + a b        (Reichenbach implication)
    stable: pi0(a) = (1 - eps) a + eps,  pi1(a) = (1 - eps) a, applied to the arguments as in the LTN paper.
Every connective is affine in each argument, so the truth value of a formula with n atom occurrences a_1, ..., a_n is a
polynomial of degree at most one in each a_i; its p-th power has degree at most p in each a_i.
"""
from __future__ import annotations

import itertools
import math

import torch

from mpform import MP


class Atom:
    def __init__(self, idx):
        self.idx = idx                       # index of the atom OCCURRENCE

    def ev(self, a, eps=0.0):
        return a[self.idx]

    def __repr__(self):
        return f"a{self.idx}"


class Not:
    def __init__(self, f):
        self.f = f

    def ev(self, a, eps=0.0):
        return 1 - self.f.ev(a, eps)

    def __repr__(self):
        return f"~{self.f}"


class Bin:
    def __init__(self, op, f, g):
        self.op, self.f, self.g = op, f, g

    def ev(self, a, eps=0.0):
        x, y = self.f.ev(a, eps), self.g.ev(a, eps)
        p0 = lambda z: (1 - eps) * z + eps
        p1 = lambda z: (1 - eps) * z
        if self.op == "and":
            x, y = p0(x), p0(y)
            return x * y
        if self.op == "or":
            x, y = p1(x), p1(y)
            return x + y - x * y
        if self.op == "imp":
            x, y = p0(x), p1(y)
            return 1 - x + x * y
        raise ValueError(self.op)

    def __repr__(self):
        return f"({self.f} {self.op} {self.g})"


def multiaffine_coefficients(phi, n, eps=0.0):
    """Coefficients c_S (S a 0/1 tuple of length n) with t_phi(a) = sum_S c_S prod_{i in S} a_i, by Moebius inversion of
    the values of t_phi at the vertices of the cube."""
    vert = {s: float(phi.ev([torch.tensor(float(b), dtype=torch.float64) for b in s], eps))
            for s in itertools.product((0, 1), repeat=n)}
    coef = {}
    for S in itertools.product((0, 1), repeat=n):
        c = 0.0
        for R in itertools.product(*[(0, 1) if b else (0,) for b in S]):
            c += (-1) ** (sum(S) - sum(R)) * vert[R]
        if abs(c) > 1e-14:
            coef[S] = c
    return coef


def poly_mul(p, q):
    out = {}
    for a, ca in p.items():
        for b, cb in q.items():
            k = tuple(i + j for i, j in zip(a, b))
            out[k] = out.get(k, 0.0) + ca * cb
    return out


def power_polynomial(coef, n, p, universal=True):
    """Polynomial of (1 - t)^p (universal) or t^p (existential) in the atom occurrences."""
    base = {k: (-c if universal else c) for k, c in coef.items()}
    if universal:
        z = (0,) * n
        base[z] = base.get(z, 0.0) + 1.0
    out = {(0,) * n: 1.0}
    for _ in range(p):
        out = poly_mul(out, base)
    return {k: c for k, c in out.items() if abs(c) > 1e-13}


def compile_power(coef_p, atoms, Ns):
    """List of (coefficient, matrix-product form) blocks whose weighted direct sum is the polynomial; the dimension of the
    whole state is the sum of the block dimensions."""
    blocks = []
    for expo, c in coef_p.items():
        f = MP.constant(1.0, Ns, atoms[0].l.dtype)
        for i, j in enumerate(expo):
            if j:
                f = f * atoms[i].power(j)
        blocks.append((c, f))
    return blocks


def random_formula(rng, n):
    """Random formula in which each of the n atom occurrences appears once."""
    def build(leaves):
        if len(leaves) == 1:
            f = Atom(leaves[0])
        else:
            c = rng.integers(1, len(leaves))
            f = Bin(["and", "or", "imp"][rng.integers(3)], build(leaves[:c]), build(leaves[c:]))
        return Not(f) if rng.random() < 0.25 else f
    perm = list(rng.permutation(n))
    return build(perm)


def quantifier(values, p, universal=True):
    """LTN generalized-mean quantifier on an explicit list of truth values (p may be any real >= 1 or math.inf)."""
    v = 1 - values if universal else values
    if p == math.inf:
        agg = v.max()
    else:
        agg = (v ** p).mean() ** (1.0 / p)
    return 1 - agg if universal else agg
