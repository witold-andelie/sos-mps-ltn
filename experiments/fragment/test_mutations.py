"""Negative controls for test_fragment.py: each mutation breaks one ingredient of the construction and must be detected.

M1  drop one monomial of the compiled polynomial            M2  use t^p instead of (1 - t)^p for the universal quantifier
M3  transpose the precedence relation in the forward pass   M4  accept the wrong states of the guard automaton
M5  nested quantifiers (T5): empty inner domain as false    M6  use p copies of p = 2 for an exponent p = 3
"""
import json
import pathlib

import numpy as np
import torch

import test_fragment as T
from formulas import compile_power, multiaffine_coefficients, power_polynomial, quantifier, random_formula
from mpform import MP, chain_sum

HERE = pathlib.Path(__file__).parent


def one_case(p=2, n=3):
    Ns, R, X = T.make_domain("temporal", 3)
    atoms, _ = T.random_atoms(3, Ns, n, p)
    phi = random_formula(T.rng, n)
    return Ns, R, X, atoms, phi, multiaffine_coefficients(phi, n)


def value(coef_p, atoms, Ns, R, count, p):
    s = sum(c * chain_sum(b, R) for c, b in compile_power(coef_p, [a.mp(Ns) for a in atoms], Ns))
    return 1 - torch.clamp(s / count, min=0) ** (1 / p)


def nested_reference(t, X, R, p):
    """forall_p x_1 forall_p x_2 forall_p x_3 from the inside out, by enumeration; an empty inner domain is true"""
    val = {tuple(x.tolist()): v for x, v in zip(X, t)}

    def inner(prefix):
        if len(prefix) == X.shape[1]:
            return val[prefix]
        vals = [inner(prefix + (j,)) for j in range(R.shape[0]) if not prefix or R[prefix[-1], j] > 0]
        return quantifier(torch.stack(vals), p) if vals else torch.tensor(1.0)

    return float(inner(()))


errs = {k: [] for k in ("M1", "M2", "M3", "M4", "M5", "M6")}
missed = []
with torch.no_grad():
    for _ in range(30):
        Ns, R, X, atoms, phi, coef = one_case()
        t = phi.ev([a.brute(X) for a in atoms])
        ref, count = quantifier(t, 2), X.shape[0]
        good = power_polynomial(coef, 3, 2, True)
        assert abs(float(value(good, atoms, Ns, R, count, 2) - ref)) < 1e-9
        big = max(good, key=lambda k: abs(good[k]) * (sum(k) > 0))
        errs["M1"].append(abs(float(value({k: c for k, c in good.items() if k != big}, atoms, Ns, R, count, 2) - ref)))
        errs["M2"].append(abs(float(value(power_polynomial(coef, 3, 2, False), atoms, Ns, R, count, 2) - ref)))
        errs["M3"].append(abs(float(value(good, atoms, Ns, R.T, count, 2) - ref)))
        errs["M6"].append(abs(float(value(good, atoms, Ns, R, count, 2) - quantifier(t, 3))))
        if errs["M6"][-1] <= 1e-6:
            missed.append(f"M6 not detected: {count} walks, largest truth value of a grounding {float(t.max()):.1e}, so p = 2 and p = 3 give {float(quantifier(t, 2)):.7f} and {float(quantifier(t, 3)):.7f}")
        # M4: complement of the accepting set
        marks = (T.rng.random(Ns[0]) < 0.3).astype(int)
        marks[0] = 1
        A = MP.automaton(lambda k, x, s: min(1, s + marks[x]), 0, {0}, Ns, 2)
        inside = torch.tensor(marks)[X].sum(dim=1) >= 1
        if 0 < int(inside.sum()) < count:
            s = sum(c * chain_sum(A * b, R) for c, b in compile_power(good, [a.mp(Ns) for a in atoms], Ns))
            errs["M4"].append(abs(float(1 - (s / chain_sum(A, R)) ** 0.5 - quantifier(t[inside], 2))))
        # M5: nested quantifiers; an element without successor contributes a full violation instead of none
        deg = R.sum(dim=1)
        dead, inv = (deg == 0).to(R.dtype), torch.where(deg > 0, 1.0 / torch.clamp(deg, min=1), torch.zeros(1))
        s = float(sum(c * chain_sum(b.reweight([inv, inv, torch.ones(Ns[2])]), R) for c, b in compile_power(good, [a.mp(Ns) for a in atoms], Ns)))
        wrong, nested = s + float(dead.sum() + (inv * (R @ dead)).sum()), nested_reference(t, X, R, 2)
        assert abs(1 - max(s / Ns[0], 0.0) ** 0.5 - nested) < 1e-9
        errs["M5"].append(abs(1 - (wrong / Ns[0]) ** 0.5 - nested))

out = {k: dict(cases=len(v), detected=int(np.sum(np.array(v) > 1e-6)), median_error=float(np.median(v))) for k, v in errs.items()}
lines = [f"{k}: {v['detected']}/{v['cases']} cases differ from the reference by more than 1e-6 (median {v['median_error']:.2e})" for k, v in out.items()] + missed
print("\n".join(lines))
(HERE / "test_mutations.out").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
(HERE / "results_test_mutations.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
