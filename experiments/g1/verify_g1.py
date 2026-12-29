"""Coordinator's independent check of the G1 "same group" result, with no training.

For Task A the best rank-C operator and the best symmetric pure state can be written down by
hand from the class prototypes. Their truth values on all 60^3 tuples give the levels a trained
model should land near: about `o` for the operator form and about `o / C` for the pure state,
where `o` is the mean squared overlap of a positive tuple with its class direction.

run: py -3.13 -X utf8 verify_g1.py
"""
import numpy as np


def main():
    rng = np.random.default_rng(7)
    d, n = 8, 60
    for C in (3, 6):
        protos, _ = np.linalg.qr(rng.standard_normal((d, C)))
        protos = protos.T                                   # C orthonormal prototypes
        cls = np.repeat(np.arange(C), n // C)
        u = protos[cls] + rng.standard_normal((n, d)) * (0.3 / np.sqrt(d))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        a = u @ protos.T                                    # (n, C) overlaps with each prototype
        amp = np.einsum("xc,yc,zc->xyzc", a, a, a)          # amplitude on p_c x p_c x p_c
        g_operator = (amp ** 2).sum(-1)                     # E = sum_c projector(p_c^{x3})
        g_pure = amp.sum(-1) ** 2 / C                       # W = C^{-1/2} sum_c p_c^{x3}
        same = (cls[:, None, None] == cls[None, :, None]) & (cls[:, None, None] == cls[None, None, :])
        print(f"C={C}: positives {same.mean():.4f} of tuples, cap 1/C = {1 / C:.4f}")
        print(f"  operator form : G+ = {g_operator[same].mean():.4f}  G- = {g_operator[~same].mean():.4f}"
              f"  max = {g_operator.max():.4f}")
        print(f"  pure state    : G+ = {g_pure[same].mean():.4f}  G- = {g_pure[~same].mean():.4f}"
              f"  max = {g_pure.max():.4f}")


main()
