"""Coverage of the example theories of the Logic Tensor Networks paper (Badreddine et al. 2022, Section 4) by the exact construction.

For every sentence of that section with at least two quantified variables (their Eqs. 39, 40, 42 to 45, 53 to 55 and the query 59) the value
from the construction is compared with full enumeration, on random groundings of the sizes of the paper: unary atoms are arbitrary vectors of
truth values, and the binary atom F(x, y) is a Form S predicate (an MLP on the pair has no matrix-product form). Exponents are those of the
paper unless the last column says otherwise. The remaining sentences (Eqs. 25 to 38, 41, 46 to 52, 56 to 58) quantify over one variable.

Multi-digit addition (Eq. 40), generalised to two numbers with m digits each: exists_p over the 10^(2m) digit tuples whose numbers add up to n.
The guard is an automaton that reads the digits column by column from the units: after the first digit of a column the state is
carry + digit (11 values), after the second one the new carry (2 values), and tuples whose column sum does not end in the digit of n are dropped.
The conjunction of 2m unary atoms is a product, so one scalar per state is enough for every real p >= 1.
Negative controls: the same comparison after one deliberate error (wrong sum n + 1, S(x) and S(y) exchanged, F(y,x) read as F(x,y), relation
"close" replaced by "distant", exponent 1 for 2) must differ by more than 1e-6.
Run: py -3.13 -X utf8 ltn_examples.py
"""
from __future__ import annotations

import itertools
import json
import pathlib
import time

import torch

from formulas import Atom, Bin, Not, compile_power, multiaffine_coefficients, power_polynomial, quantifier
from mpform import MP, cartesian_sum, chain_marginals, chain_sum

torch.set_default_dtype(torch.float64)
HERE = pathlib.Path(__file__).resolve().parent
gen = torch.Generator().manual_seed(11)
EPS = 1e-4                                          # stable product configuration
pi0 = lambda a: (1 - EPS) * a + EPS                 # noqa: E731
pi1 = lambda a: (1 - EPS) * a                       # noqa: E731


def unit_rows(n, d):
    u = torch.randn(n, d, generator=gen)
    return u / u.norm(dim=1, keepdim=True)


def random_form_s(K, d, chi, q, m, U):
    dims, T4 = [1] + [chi] * K, []
    for k in range(K):
        a, b = dims[k + 1] * q, dims[k] * d
        Q = torch.linalg.qr(torch.randn(max(a, b), min(a, b), generator=gen)).Q
        T4.append((Q if a >= b else Q.T).reshape(dims[k + 1], q, dims[k], d))
    return MP.form_s(T4, U, m)


def compiled_sum(phi, n, atoms, Ns, p, universal, total):
    """Sum of (1 - t)^p or t^p through the polynomial of Theorem 1; returns the sum and the state dimension."""
    poly = power_polynomial(multiaffine_coefficients(phi, n, EPS), n, p, universal)
    blocks = compile_power(poly, atoms, Ns)
    return sum(c * total(f) for c, f in blocks), sum(max(f.dims) for _, f in blocks)


# ---------------------------------------------------------------------------------------------------- digit addition
def digits_of(n, m):
    return [(n // 10 ** j) % 10 for j in range(m)], n // 10 ** m      # units first, leading carry


def addition_exists(probs, n, p):
    """exists_p over the digit tuples with number1 + number2 = n of the stable conjunction of digit atoms.
    probs: (2m, 10), rows ordered column by column from the units: x_units, y_units, x_tens, y_tens, ...
    The conjunction of the 2m atoms is read as one n-ary product of the pi0(a_i); nesting stable binary conjunctions would add terms in EPS
    and needs an integer p (Theorem 1)."""
    m = probs.shape[0] // 2
    dig, lead = digits_of(n, m)
    f = pi0(probs) ** p
    carry, count = torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0])
    for j in range(m):
        mid, cmid = torch.zeros(11), torch.zeros(11)
        for c in range(2):
            mid = mid.index_add(0, torch.arange(10) + c, carry[c] * f[2 * j])
            cmid = cmid.index_add(0, torch.arange(10) + c, count[c].expand(10))
        s = torch.arange(11)
        new, cnew = [], []
        for c in range(2):
            d = dig[j] + 10 * c - s
            ok = (d >= 0) & (d <= 9)
            new.append((mid[ok] * f[2 * j + 1][d[ok]]).sum())
            cnew.append(cmid[ok].sum())
        carry, count = torch.stack(new), torch.stack(cnew)
    return (carry[lead] / count[lead]) ** (1 / p), int(count[lead])


def addition_brute(probs, n, p):
    m = probs.shape[0] // 2
    vals = []
    for t in itertools.product(range(10), repeat=2 * m):
        if sum((t[2 * j] + t[2 * j + 1]) * 10 ** j for j in range(m)) == n:
            vals.append(torch.stack([pi0(probs[i, d]) for i, d in enumerate(t)]).prod())
    return quantifier(torch.stack(vals), p, universal=False), len(vals)


def main():
    rows, worst = [], 0.0

    def report(eq, sentence, p, nvar, size, dim, got, ref):
        nonlocal worst
        err = float(torch.as_tensor(got - ref).abs().max())
        worst = max(worst, err)
        rows.append(dict(eq=eq, sentence=sentence, p=p, variables=nvar, groundings=size, dimension=dim, error=err))
        print(f"({eq}) {sentence:52s} p={p!s:10s} variables {nvar}  groundings {size:>9,}  state {dim:>5}  |difference| {err:.1e}")

    # (39), (40): digit addition, exists_p with p from 1 to 6
    for eq, m in (("39", 1), ("40", 2)):
        for p in (1.0, 2.5, 6.0):
            errs, size = [], 0
            for n in torch.randint(0, 2 * 10 ** m - 1, (4,), generator=gen).tolist():
                pr = torch.softmax(2 * torch.randn(2 * m, 10, generator=gen), dim=1)
                a, cnt = addition_exists(pr, n, p)
                b, size_b = addition_brute(pr, n, p)
                assert cnt == size_b
                errs.append(a - b)
                size = max(size, size_b)
            report(eq, f"exists d1..d{2 * m}: sum = n. conjunction of digit atoms", p, 2 * m, size, 11, torch.stack(errs), torch.zeros(len(errs)))

    # (42), (43): clustering, one variable inside the other; C(x, c) for a fixed c is a unary atom
    X = torch.softmax(2 * torch.randn(40, 4, generator=gen), dim=1)
    for eq, A in (("42", X), ("43", X.T)):
        for pE in (1, 6):
            inner = (A ** pE).mean(1) ** (1 / pE)
            ref = quantifier(torch.stack([quantifier(r, pE, False) for r in A]), 4)
            report(eq, "forall_4 of exists over the other variable", f"4 / {pE}", 2, A.numel(), 1, quantifier(inner, 4), ref)

    # (44), (45): clustering with a crisp guard on pairs; relation R = close or distant pairs, one chain sum per cluster
    pts = 2 * torch.rand(40, 2, generator=gen) - 1
    dist = torch.cdist(pts, pts)
    # (45): the violation of a negated conjunction is a product of unary functions, one number per element for every real p (Proposition 1 (i))
    for eq, R, name, p in (("44", (dist < 0.2).double(), "C(x,c) <-> C(y,c)", 4), ("45", (dist > 1.0).double(), "not (C(x,c) and C(y,c))", 4),
                           ("45", (dist > 1.0).double(), "not (C(x,c) and C(y,c))", 2.5)):
        a, b = Atom(0), Atom(1)
        phi = Bin("and", Bin("imp", Atom(0), Atom(1)), Bin("imp", Atom(2), Atom(3))) if eq == "44" else Not(Bin("and", a, b))
        tot, dim, vals = 0.0, 0, []
        for c in range(4):
            f = X[:, c]
            if eq == "44":                                      # four occurrences of two unary atoms: C(x), C(y), C(y), C(x); powers are merged
                poly = power_polynomial(multiaffine_coefficients(phi, 4, EPS), 4, p)
                merged = {}
                for (i, j, k, l), co in poly.items():
                    merged[(i + l, j + k)] = merged.get((i + l, j + k), 0.0) + co
                tot = tot + sum(co * (f ** i @ (R @ f ** j)) for (i, j), co in merged.items())
                dim = max(dim, len({i for i, _ in merged}))
            else:
                tot, dim = tot + pi0(f) ** p @ (R @ pi0(f) ** p), 1
            fx, fy = f[:, None].expand(40, 40), f[None, :].expand(40, 40)
            t = phi.ev([fx, fy, fy, fx] if eq == "44" else [fx, fy], EPS)
            vals.append(t[R > 0])
        size = 4 * int(R.sum())
        report(eq, f"forall (c, x, y : distance). {name}", p, 3, size, dim, 1 - (tot / size).clamp_min(0) ** (1 / p), quantifier(torch.cat(vals), p))

    # smokers: 14 people, embeddings in R^5, F a Form S predicate with chi = 2, q = 2, m = 1
    N, d = 14, 5
    U = unit_rows(N, d)
    F = random_form_s(2, d, 2, 2, 1, [U, U])
    S, C = torch.rand(N, generator=gen), torch.rand(N, generator=gen)
    Ns = [N, N]
    Fm = torch.einsum("a,nab,mbc->mn", F.l, F.M[1], F.M[0])                                     # table F(x_m, x_n), used by the reference only
    Frev = MP([torch.einsum("a,nab->nb", F.l, F.M[1]).unsqueeze(2), F.M[0].transpose(1, 2)], torch.ones(1))      # F(y, x), read in the order x, y
    un = lambda f, k: MP.unary(f, k, Ns)                                                        # noqa: E731
    ref_rev = torch.stack([torch.stack([Frev.value((i, j)) for j in range(N)]) for i in range(N)])
    assert (ref_rev - Fm.T).abs().max() < 1e-13
    sx, sy, cx, cy = S[:, None].expand(N, N), S[None, :].expand(N, N), C[:, None].expand(N, N), C[None, :].expand(N, N)
    cases = [("53", "forall x, y. F(x,y) -> F(y,x)", Bin("imp", Atom(0), Atom(1)), [F, Frev], [Fm, Fm.T], 2),
             ("55", "forall x, y. (F(x,y) and S(x)) -> S(y)", Bin("imp", Bin("and", Atom(0), Atom(1)), Atom(2)), [F, un(S, 0), un(S, 1)], [Fm, sx, sy], 2),
             ("59", "forall x, y. (C(x) or C(y)) -> F(x,y)", Bin("imp", Bin("or", Atom(0), Atom(1)), Atom(2)), [un(C, 0), un(C, 1), F], [cx, cy, Fm], 2)]
    for eq, name, phi, atoms, table, p in cases:
        tot, dim = compiled_sum(phi, len(atoms), atoms, Ns, p, True, cartesian_sum)
        report(eq, name, p, 2, N * N, dim, 1 - (tot / N ** 2).clamp_min(0) ** (1 / p), quantifier(phi.ev(table, EPS).reshape(-1), p))
    # (55) with the plain connectives is a clause with one non-unary atom in the antecedent: dimension 4^2 (Proposition 1 (iii))
    f55 = F.power(2) * un(S ** 2, 0) * un((1 - S) ** 2, 1)
    report("55", "the same with the plain connectives", 2, 2, N * N, max(f55.dims), 1 - (cartesian_sum(f55) / N ** 2) ** 0.5,
           quantifier(cases[1][2].ev(cases[1][4], 0.0).reshape(-1), 2))
    ones = torch.ones(N, N)
    for pE in (1, 2):
        inner = (chain_marginals(F.power(pE), ones)[0] / N) ** (1 / pE)
        assert abs(chain_sum(F.power(pE), ones) - (Fm ** pE).sum()) < 1e-10
        report("54", "forall_2 x. exists y. F(x,y)", f"2 / {pE}", 2, N * N, max(F.power(pE).dims), quantifier(inner, 2), quantifier((Fm ** pE).mean(1) ** (1 / pE), 2))

    # growth of the domain in multi-digit addition
    growth = []
    for m in (1, 2, 4, 8, 16):
        pr = torch.softmax(2 * torch.randn(2 * m, 10, generator=gen), dim=1).requires_grad_(True)
        n = int("1" + "2" * (m - 1)) + 5 * 10 ** (m - 1) if m > 1 else 9
        best = 1e9
        for _ in range(5):
            t0 = time.perf_counter()
            v, cnt = addition_exists(pr, n, 2.0)
            torch.autograd.grad(v, pr)
            best = min(best, time.perf_counter() - t0)
        growth.append(dict(digits=m, tuples=f"1e{2 * m}", guarded=cnt, seconds_value_and_gradient=best))
        print(f"addition of two {m}-digit numbers: 10^{2 * m} digit tuples, {cnt:.3e} satisfy the guard, value and gradient in {1000 * best:.2f} ms (CPU)")
    # negative controls
    pr = torch.softmax(2 * torch.randn(4, 10, generator=gen), dim=1)
    wrong = {"sum n + 1": float(addition_exists(pr, 78, 2.0)[0] - addition_brute(pr, 77, 2.0)[0])}
    phi55, right = cases[1][2], quantifier(cases[1][2].ev(cases[1][4], EPS).reshape(-1), 2)
    wrong["S(x), S(y) exchanged"] = float(1 - (compiled_sum(phi55, 3, [F, un(S, 1), un(S, 0)], Ns, 2, True, cartesian_sum)[0] / N ** 2) ** 0.5 - right)
    wrong["F(y,x) read as F(x,y)"] = float(1 - (compiled_sum(cases[0][2], 2, [F, F], Ns, 2, True, cartesian_sum)[0] / N ** 2) ** 0.5
                                           - quantifier(cases[0][2].ev(cases[0][4], EPS).reshape(-1), 2))
    wrong["exponent 1 for 2"] = float(1 - compiled_sum(phi55, 3, cases[1][3], Ns, 1, True, cartesian_sum)[0] / N ** 2 - right)
    near, far = (dist < 0.2).double(), (dist > 1.0).double()
    f0, h0 = X[:, 0], 1 - X[:, 0]
    wrong["relation close for distant"] = float((f0 ** 2 @ (near @ h0 ** 2)) / near.sum() - (f0 ** 2 @ (far @ h0 ** 2)) / far.sum())
    print("negative controls (must differ):", {k: f"{v:+.1e}" for k, v in wrong.items()})
    ok = worst < 1e-10 and all(abs(v) > 1e-6 for v in wrong.values())
    print("largest difference", f"{worst:.1e}", "ALL PASSED" if ok else "FAILED")
    (HERE / "results_ltn_examples.json").write_text(json.dumps(dict(rows=rows, growth=growth, negative_controls=wrong, worst=worst, passed=ok), indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
