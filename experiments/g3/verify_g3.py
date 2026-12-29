"""Coordinator's independent check of the G3 machinery.

Builds the dense operator E and its cut spectra with separate numpy code (explicit Kraus legs,
plain reshape and SVD) and compares with g3_common on random models. Then checks the two facts
the experiment rests on: a hand-built product operator has zero entropy at the product cut and
factorises the truth value; a sum of two products does not.

run (PYTHONPATH must point at work/pyfix so torch loads): py -3.13 -X utf8 verify_g3.py
"""
import numpy as np
import torch

import g3_common as gc

torch.set_default_dtype(torch.float64)


def dense_E(Ts, chis, d, q, m):
    """E on R^(d^K) from site maps T_k of shape (chi_k*q, chi_{k-1}*d), rows (bond, Kraus)."""
    K = len(Ts)
    V = np.ones((1, 1, 1))                                   # (bond, kraus_all, phys_all)
    chi_in = 1
    for T, chi in zip(Ts, chis):
        T4 = T.reshape(chi, q, chi_in, d)
        V = np.einsum("bkai,axp->bxkpi", T4, V)
        V = V.reshape(chi, -1, V.shape[3] * d)
        chi_in = chi
    V = V[:m].reshape(-1, d ** K)
    return V.T @ V


def cut_entropy(E, K, d, cut):
    T = E.reshape([d] * (2 * K))
    rows = list(range(cut)) + list(range(K, K + cut))
    cols = list(range(cut, K)) + list(range(K + cut, 2 * K))
    M = T.transpose(rows + cols).reshape(d ** (2 * cut), d ** (2 * (K - cut)))
    s2 = np.linalg.svd(M, compute_uv=False) ** 2
    p = s2 / s2.sum()
    p = p[p > 1e-300]
    return float(-(p * np.log(p)).sum()), float(p.max())


def truth(Ts, chi, q, us, m):
    sigma = np.ones((1, 1))
    for T, u in zip(Ts, us):
        Y = (T @ np.kron(sigma, np.outer(u, u)) @ T.T).reshape(chi, q, chi, q)
        sigma = np.einsum("akbk->ab", Y)
    return float(np.trace(sigma[:m, :m]))


def unit(rng, d):
    v = rng.standard_normal(d)
    return v / np.linalg.norm(v)


def main():
    rng = np.random.default_rng(3)
    K, d, chi, q, m = 4, 4, 4, 2, 2

    # 1. My dense E and spectra against g3_common on random models.
    worst_E = worst_S = worst_G = 0.0
    for seed in range(3):
        torch.manual_seed(seed)
        model = gc.make_form_s(K, d, chi, q, m)
        with torch.no_grad():
            Ts = [T.numpy().copy() for T in model.get_T_list()]
            E_theirs = gc.build_E_from_model(model).numpy()
        E_mine = dense_E(Ts, [chi] * K, d, q, m)
        worst_E = max(worst_E, float(np.abs(E_mine - E_theirs).max()))
        for cut in (1, 2, 3):
            mine, _ = cut_entropy(E_mine, K, d, cut)
            theirs = gc.spectrum_at_cut(torch.from_numpy(E_theirs), K, d, cut)
            key = next(k for k in ("S", "entropy", "S_vn") if k in theirs)
            worst_S = max(worst_S, abs(mine - float(theirs[key])))
        for _ in range(50):
            us = [unit(rng, d) for _ in range(K)]
            w = us[0]
            for u in us[1:]:
                w = np.kron(w, u)
            worst_G = max(worst_G, abs(float(w @ E_mine @ w) - truth(Ts, chi, q, us, m)))
    print(f"1. dense E mine vs g3_common: max abs diff {worst_E:.3e}")
    print(f"   cut entropies mine vs g3_common: max abs diff {worst_S:.3e}")
    print(f"   w^T E w vs Kronecker propagation: max abs diff {worst_G:.3e}")

    # 2. Product and non-product operators built by hand from 2-site models.
    def two_site():
        Ts = [rng.standard_normal((chi * q, (1 if k == 0 else chi) * d)) for k in range(2)]
        Ts = [np.linalg.qr(t.T)[0].T if t.shape[0] <= t.shape[1] else np.linalg.qr(t)[0] for t in Ts]
        return dense_E(Ts, [chi, chi], d, q, m)

    EA, EB, EC, ED = two_site(), two_site(), two_site(), two_site()
    product = np.kron(EA, EB)
    coupled = 0.5 * (np.kron(EA, EB) + np.kron(EC, ED))
    for name, E in (("product E_A x E_B", product), ("sum of two products", coupled)):
        line = "  ".join(f"cut{c}: S={cut_entropy(E, 4, d, c)[0]:.6f} p1={cut_entropy(E, 4, d, c)[1]:.6f}"
                         for c in (1, 2, 3))
        print(f"2. {name}: {line}")
    worst = 0.0
    for _ in range(200):
        us = [unit(rng, d) for _ in range(4)]
        wa, wb = np.kron(us[0], us[1]), np.kron(us[2], us[3])
        w = np.kron(wa, wb)
        worst = max(worst, abs(float(w @ product @ w) - float(wa @ EA @ wa) * float(wb @ EB @ wb)))
    print(f"   product operator: |G - G_A * G_B| max {worst:.3e}")


main()
