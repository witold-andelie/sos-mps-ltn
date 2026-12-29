"""Numerical tests that complement test_fragment.py.

N1  Form S without the large subtraction (Proposition 6): 1 - G and (1 - G)^2 against the definition, and the relative error of the
    summed violation in float32 for an almost satisfied sentence, compared with the expansion |I| - 2 sum G + sum G^2.
N2  sums over a rare guarded set in float32: the two-state automaton (Corollary 1) against the difference of two sums over all walks.
N3  Proposition 7: variance law and attenuation bound of the sampled violation for a crisp guard (Monte Carlo).
N4  Proposition 1 (ii): the max-product recursion with back-tracking returns a grounding with the largest violation, also when some
    elements have no predecessor.
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import torch

import test_fragment as T
from mpform import MP, chain_sum

HERE = pathlib.Path(__file__).parent
rng, log, res = T.rng, [], {}


def say(s):
    print(s, flush=True)
    log.append(s)


def loss_free(T4, U, m, squared):
    """Matrix-product form of 1 - G, state (sigma, l), or of (1 - G)^2, state (sigma (x) sigma, l sigma, l^2)."""
    M = []
    for Tk, Uk in zip(T4, U):
        Kr = torch.einsum("bqai,ni->nqba", Tk, Uk)
        n, q, b, a = Kr.shape
        Phi = torch.einsum("nqba,nqdc->nbdac", Kr, Kr).reshape(n, b * b, a * a)
        lam = (torch.eye(a, dtype=Uk.dtype) - torch.einsum("nqba,nqbc->nac", Kr, Kr)).reshape(n, 1, a * a)
        one = torch.ones(n, 1, 1, dtype=Uk.dtype)
        z = lambda r, c: torch.zeros(n, r, c, dtype=Uk.dtype)
        if not squared:
            A = torch.cat([torch.cat([Phi, z(b * b, 1)], 2), torch.cat([lam, one], 2)], 1)
            start = torch.tensor([1.0, 0.0], dtype=Uk.dtype)
        else:
            kron = lambda P, Q: torch.einsum("nij,nkl->nikjl", P, Q).reshape(n, P.shape[1] * Q.shape[1], P.shape[2] * Q.shape[2])
            A = torch.cat([torch.cat([kron(Phi, Phi), z(b ** 4, a * a), z(b ** 4, 1)], 2),
                           torch.cat([kron(lam, Phi), Phi, z(b * b, 1)], 2),
                           torch.cat([kron(lam, lam), 2 * lam, one], 2)], 1)
            start = torch.tensor([1.0, 0.0, 0.0], dtype=Uk.dtype)
        M.append(A)
    M[0] = M[0] @ start.reshape(-1, 1)
    chi = T4[-1].shape[0]
    Q = torch.eye(chi, dtype=U[0].dtype)
    Q[range(m), range(m)] = 0.0
    q = Q.reshape(-1)
    one = torch.ones(1, dtype=U[0].dtype)
    l = torch.cat([q, one]) if not squared else torch.cat([torch.kron(q, q), 2 * q, one])
    return MP(M, l)


def cast(f, dt):
    return MP([m.to(dt) for m in f.M], f.l.to(dt))


def test_n1():
    worst = 0.0
    for _ in range(30):
        K = int(rng.integers(1, 4))
        Ns, R, X = T.make_domain("temporal" if K > 1 else "cartesian", K)
        S = T.FormS(K, 3, 3, 2, int(rng.integers(1, 3)), Ns)
        with torch.no_grad():
            T4, U = S.tensors()
            G = S.brute(X)
            for sq in (False, True):
                f = loss_free(T4, U, S.m, sq)
                ref = (1 - G) ** (2 if sq else 1)
                worst = max(worst, max(abs(float(f.value(x) - r)) for x, r in zip(X[:200].tolist(), ref)))
    # almost satisfied sentence: isometries close to maps whose output stays in the first m = 2 coordinates
    rows = []
    for delta in (1e-1, 1e-2, 1e-3):
        K, d, chi, q, m = 3, 3, 3, 1, 2
        Ns, R, X = T.make_domain("temporal", K)
        S = T.FormS(K, d, chi, q, m, Ns)
        with torch.no_grad():
            U = [torch.nn.functional.normalize(torch.tensor([1.0, 0.0, 0.0]) + delta * torch.randn(n, d), dim=1) for n in Ns]
            T4 = []
            for k in range(K):
                a = 1 if k == 0 else chi
                Tm = torch.zeros(chi, a * d)
                for b in range(min(chi, a)):
                    Tm[b, b * d] = 1.0                                       # bond b is kept when the input is the first basis vector
                T4.append(Tm.reshape(chi, q, a, d))
            sig = torch.ones(X.shape[0], 1, 1)
            for k in range(K):
                Kr = torch.einsum("bqai,ti->tqba", T4[k], U[k][X[:, k]])
                sig = torch.einsum("tqba,tac,tqdc->tbd", Kr, sig, Kr)
            G = torch.diagonal(sig, dim1=1, dim2=2)[:, :m].sum(1)
            true = float(((1 - G) ** 2).sum())
            f32 = torch.float32
            direct = float(chain_sum(cast(loss_free(T4, U, m, True), f32), R.to(f32)))
            g = cast(MP.form_s(T4, U, m), f32)
            n1 = chain_sum(cast(MP.constant(1.0, Ns), f32), R.to(f32))
            expand = float(n1 - 2 * chain_sum(g, R.to(f32)) + chain_sum(g * g, R.to(f32)))
        rows.append(dict(delta=delta, mean_violation_sq=true / X.shape[0], rel_err_new=abs(direct / true - 1), rel_err_expansion=abs(expand / true - 1)))
    return worst, rows


def big_domain(E, V, window):
    """Random temporal graph; dense 0/1 precedence matrix (reference size only)."""
    src, dst, t = rng.integers(0, V, E), rng.integers(0, V, E), rng.integers(0, 10 * window, E)
    return torch.tensor(((dst[:, None] == src[None, :]) & (t[None, :] > t[:, None]) & (t[None, :] - t[:, None] <= window)).astype(float))


def test_n2():
    rows = []
    for share in (1e-1, 1e-2, 1e-3):
        E, K = 1500, 3
        R = big_domain(E, 12, 40)
        S = T.FormS(K, 3, 3, 2, 1, [E] * K, U=[torch.randn(E, 3)] * K)
        marks = np.zeros(E, dtype=int)
        marks[rng.choice(E, max(1, int(round(share * E / K))), replace=False)] = 1
        with torch.no_grad():
            f = S.mp([E] * K)
            one = MP.constant(1.0, [E] * K)
            viol = one + f.scale(-2.0) + f * f                                # (1 - G)^2
            A = MP.automaton(lambda k, x, s: min(1, s + marks[x]), 0, {1}, [E] * K, 2)
            true = float(chain_sum(A * viol, R))
            n_all, n_S = float(chain_sum(one, R)), float(chain_sum(A, R))
            f32 = torch.float32
            unmarked = one.reweight([torch.tensor(1.0 - marks)] * K)
            auto = float(chain_sum(cast(A * viol, f32), R.to(f32)))
            diff = float(chain_sum(cast(viol, f32), R.to(f32)) - chain_sum(cast(viol * unmarked, f32), R.to(f32)))
        rows.append(dict(walks=n_all, guarded=n_S, share=n_S / n_all, rel_err_automaton=abs(auto / true - 1), rel_err_difference=abs(diff / true - 1)))
    return rows


def test_n3():
    rows, ok = [], True
    n, reps = 200_000, 4000
    for s in (1e-2, 1e-3):
        v = np.zeros(n)
        k = int(s * n)
        v[:k] = rng.random(k) ** 2
        for p in (1, 2, 6):
            w = v ** (p / 2)                                                  # v^(p/2) = (violation)^p with violation = sqrt(v) in [0, 1]
            r, kap = w.mean(), (w ** 2).mean() / w.mean() ** 2
            for B in (64, 1024, 16384):
                rb = w[rng.integers(0, n, (reps, B))].mean(axis=1)
                rel_sd, pred = rb.std() / r, math.sqrt((kap - 1) / B)
                att, bound = (rb ** (1 / p)).mean() / r ** (1 / p), min(1.0, B * s) ** (1 - 1 / p)
                se = (rb ** (1 / p)).std() / r ** (1 / p) / math.sqrt(reps)
                ok &= att <= bound + 4 * se
                rows.append(dict(s=s, p=p, B=B, kappa=kap, rel_sd=rel_sd, predicted=pred, attenuation=att, bound=bound))
    return ok, rows


def test_n4():
    bad = 0
    for _ in range(200):
        K = int(rng.integers(2, 5))
        Ns, R, X = T.make_domain("temporal", K)
        f = [torch.tensor(np.where(rng.random(Ns[0]) < 0.3, 0.0, rng.random(Ns[0]))) for _ in range(K)]
        v, back = f[0].clone(), []
        for k in range(1, K):
            cand = torch.where(R.T > 0, v.expand(Ns[0], -1), torch.tensor(-math.inf))
            best, arg = cand.max(dim=1)
            back.append(arg)
            v = torch.where(torch.isinf(best), best, f[k] * best)
        e = int(v.argmax())
        walk = [e]
        for arg in reversed(back):
            walk.append(int(arg[walk[-1]]))
        walk.reverse()
        viol = torch.stack([f[k][X[:, k]] for k in range(K)]).prod(0)
        valid = all(R[a, b] > 0 for a, b in zip(walk, walk[1:]))
        val = float(torch.stack([f[k][walk[k]] for k in range(K)]).prod())
        bad += not (valid and abs(val - float(viol.max())) < 1e-12)
    return bad


if __name__ == "__main__":
    w, rows = test_n1()
    say(f"N1 1 - G and (1 - G)^2 as matrix-product forms: worst |error| {w:.1e} (float64)")
    for r in rows:
        say(f"     mean (1-G)^2 = {r['mean_violation_sq']:.1e}: float32 relative error {r['rel_err_new']:.1e} (new form), {r['rel_err_expansion']:.1e} (expansion)")
    res["N1"] = dict(worst=w, rows=rows)
    rows = test_n2()
    for r in rows:
        say(f"N2 {r['walks']:.0f} walks, guarded share {r['share']:.1e}: float32 relative error {r['rel_err_automaton']:.1e} (automaton), {r['rel_err_difference']:.1e} (difference)")
    res["N2"] = rows
    ok, rows = test_n3()
    say(f"N3 attenuation bound holds in all {len(rows)} cases: {ok}; largest |measured / predicted relative sd - 1| for B/kappa > 1: "
        f"{max(abs(r['rel_sd'] / r['predicted'] - 1) for r in rows if r['B'] > r['kappa']):.2f}")
    for r in rows:
        if r["s"] == 1e-3:
            say(f"     s={r['s']:.0e} p={r['p']} B={r['B']:6d} B/kappa={r['B'] / r['kappa']:.3f}: E[m_B]/m = {r['attenuation']:.3f} (bound {r['bound']:.3f})")
    res["N3"] = dict(ok=bool(ok), rows=rows)
    bad = test_n4()
    say(f"N4 max-product with back-tracking: {200 - bad} of 200 cases return a grounding with the largest violation")
    res["N4"] = dict(bad=bad)
    passed = w < 1e-10 and ok and bad == 0
    say(f"ALL PASSED: {bool(passed)}")
    (HERE / "results_test_numerics.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    (HERE / "test_numerics.out").write_text("\n".join(log) + "\n", encoding="utf-8", newline="\n")
