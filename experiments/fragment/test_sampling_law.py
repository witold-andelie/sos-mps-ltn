"""Exact check of Proposition 7 and Corollary 2 of fragment_math.md (what sampling does to a quantifier).

Small domains and batch sizes, so that every expectation is a finite sum over all |I|^B batches of independent uniform draws: no
Monte Carlo error. v takes values in [0, 1] with random zeros, p is any real number >= 1, m = E[v]^(1/p), m_B = (batch mean)^(1/p).
  L1  Var(r_B) / r^2 = (kappa - 1) / B
  L2  lower bound   E[m_B] >= m (1 + (kappa - 1) / B)^(-(1 - 1/p))
  L3  upper bound   E[m_B] <= m min(1, B s)^(1 - 1/p),   s = share of the support of v
  L4  carrier bound E[m_B] <= m [ (1 - delta)^(1/p) min(1, B h)^(1 - 1/p) + delta^(1/p) ] for every subset H of share h that carries
      all but a fraction delta of the violation
  L5  masked mean with a guard S (the axiom is left out of a step without a guarded draw):
      m E[1{n > 0} (1 + (kappa_S - 1) / n)^(-(1 - 1/p))] <= E[m~_B] <= m (1 - (1 - s)^B)
  L6  two-valued v (violated on a share s, satisfied elsewhere): the bounds L2 and L3 differ by a factor of at most 2^(1 - 1/p)
  L7  the gradient of E[m_B] in the parameters of v equals the mean of the gradients of m_B
Negative controls: the same comparisons with a wrong exponent (1 instead of 1 - 1/p in L2, 1 instead of 1 - 1/p in L3) must fail.
Run: py -3.13 -X utf8 test_sampling_law.py
"""
from __future__ import annotations

import itertools
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
rng = np.random.default_rng(20261226)
TOL = 1e-12


def batches(n, B):
    return np.array(list(itertools.product(range(n), repeat=B)))


def kappa(v):
    return float((v ** 2).mean() / v.mean() ** 2)


def case():
    n, B = int(rng.integers(2, 8)), int(rng.integers(1, 6))
    v = rng.random(n) ** rng.integers(1, 6)
    v[rng.random(n) < rng.random() * 0.8] = 0.0
    if v.max() == 0:
        v[rng.integers(n)] = rng.random() + 1e-3
    return n, B, v, float(rng.choice([1.0, 1.3, 2.0, 3.0, 6.0]))


def main():
    worst = {k: 0.0 for k in ("L1", "L2", "L3", "L4", "L5low", "L5up")}
    tight = {"L2": np.inf, "L3": np.inf, "L5low": np.inf, "L5up": np.inf}
    wrong = {"L2": 0, "L3": 0}
    n_cases = 600
    for _ in range(n_cases):
        n, B, v, p = case()
        idx = batches(n, B)
        rB = v[idx].mean(1)
        r, m, k, a = v.mean(), v.mean() ** (1 / p), kappa(v), 1 - 1 / p
        E = (rB ** (1 / p)).mean()
        worst["L1"] = max(worst["L1"], abs(rB.var() / r ** 2 - (k - 1) / B))
        low, s = m * (1 + (k - 1) / B) ** -a, (v > 0).mean()
        up = m * min(1.0, B * s) ** a
        worst["L2"], worst["L3"] = max(worst["L2"], low - E), max(worst["L3"], E - up)
        tight["L2"], tight["L3"] = min(tight["L2"], E / low), min(tight["L3"], up / E)
        wrong["L2"] += E < m * (1 + (k - 1) / B) ** -(a / 2) - TOL
        wrong["L3"] += E > m * min(1.0, B * s) ** 1.0 + TOL
        order = np.argsort(-v)
        for h in range(1, n + 1):
            keep = np.zeros(n, bool)
            keep[order[:h]] = True
            for H in (keep, rng.random(n) < h / n):
                delta = float(v[~H].sum() / v.sum())
                bound = m * ((1 - delta) ** (1 / p) * min(1.0, B * H.mean()) ** a + delta ** (1 / p))
                worst["L4"] = max(worst["L4"], E - bound)
        S = rng.random(n) < rng.random()
        if not (S.any() and v[S].max() > 0):
            S = v > 0
        mS, kS, hit = v[S].mean() ** (1 / p), kappa(v[S]), S[idx]
        cnt = hit.sum(1)
        val = np.where(cnt > 0, ((v[idx] * hit).sum(1) / np.maximum(cnt, 1)) ** (1 / p), 0.0).mean()
        lowS = mS * np.where(cnt > 0, (1 + (kS - 1) / np.maximum(cnt, 1)) ** -a, 0.0).mean()
        upS = mS * (1 - (1 - S.mean()) ** B)
        worst["L5low"], worst["L5up"] = max(worst["L5low"], lowS - val), max(worst["L5up"], val - upS)
        tight["L5low"], tight["L5up"] = min(tight["L5low"], val / lowS), min(tight["L5up"], upS / val)

    gap = 0.0
    for s, B, p in itertools.product(np.logspace(-4, 0, 41), np.unique(np.logspace(0, 6, 61).astype(int)), (1.0, 1.5, 2.0, 6.0)):
        a = 1 - 1 / p
        gap = max(gap, min(1.0, B * s) ** a / (1 + (1 / s - 1) / B) ** -a / 2 ** a)

    gerr = 0.0
    for _ in range(40):
        n, B, p = int(rng.integers(2, 6)), int(rng.integers(1, 5)), float(rng.choice([1.0, 2.0, 6.0]))
        th = rng.normal(size=n) * 2
        idx = batches(n, B)

        def sampled(t):
            v = (1 / (1 + np.exp(-t))) ** p
            return v[idx].mean(1) ** (1 / p)

        sig = 1 / (1 + np.exp(-th))
        rB = (sig ** p)[idx].mean(1)
        mean_grad = np.array([(rB ** (1 / p - 1) * (sig[j] ** (p - 1) * sig[j] * (1 - sig[j])) * (idx == j).mean(1)).mean() for j in range(n)])
        h = 1e-6
        fd = np.array([(sampled(th + h * np.eye(n)[j]).mean() - sampled(th - h * np.eye(n)[j]).mean()) / (2 * h) for j in range(n)])
        gerr = max(gerr, float(np.abs(fd - mean_grad).max()))

    ok = all(x <= TOL for k, x in worst.items() if k != "L1") and worst["L1"] < 1e-10 and gap <= 1 + 1e-12 and gerr < 1e-8
    ok_neg = wrong["L2"] > 0 and wrong["L3"] > 0
    worst, tight = ({k: float(x) for k, x in d.items()} for d in (worst, tight))
    print(f"{n_cases} random cases, all {'|I|^B'} batches enumerated (|I| 2 to 7, B 1 to 5, p in 1, 1.3, 2, 3, 6)")
    print(f"L1 variance law: largest error {worst['L1']:.1e}")
    for k, name in (("L2", "lower bound"), ("L3", "support bound"), ("L4", "carrier bound"), ("L5low", "masked lower bound"), ("L5up", "masked upper bound")):
        print(f"{k} {name}: largest violation {max(worst[k], 0):.1e}" + (f", smallest slack factor {tight[k]:.6f}" if k in tight else ""))
    print(f"L6 two-valued case: ratio of the two bounds divided by 2^(1 - 1/p), maximum {gap:.6f} (must be <= 1)")
    print(f"L7 gradient of E[m_B] against the mean gradient: largest difference {gerr:.1e} (finite differences)")
    print(f"negative controls: wrong exponent violated in {wrong['L2']} (L2) and {wrong['L3']} (L3) of {n_cases} cases")
    print("ALL PASSED" if ok and ok_neg else "FAILED")
    out = dict(cases=n_cases, worst=worst, tight=tight, two_valued_gap=float(gap), gradient_error=gerr, negative_controls={k: int(x) for k, x in wrong.items()}, passed=bool(ok and ok_neg))
    (HERE / "results_test_sampling_law.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
