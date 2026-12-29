"""Finite-difference check of thin-QR VJP (Q only). Logs to test_qr.log."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np


class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, data):
        for f in self.files:
            f.write(data)

    def flush(self):
        for f in self.files:
            f.flush()


def copyltu(M):
    return np.tril(M) + np.tril(M, -1).T


def qr_vjp_A(Q, R, dQ, dR=None):
    if dR is None:
        dR = np.zeros_like(R)
    else:
        dR = np.triu(dR)
    R_inv = np.linalg.inv(R)
    M = R @ dR.T - dQ.T @ Q
    Phi = copyltu(M)
    return (dQ + Q @ Phi) @ R_inv.T


def qr_vjp_B(Q, R, dQ, dR=None):
    if dR is None:
        dR = np.zeros_like(R)
    else:
        dR = np.triu(dR)
    R_inv = np.linalg.inv(R)
    M = R @ dR.T - dQ.T @ Q
    Phi = np.tril(M, -1) - np.tril(M, -1).T + 0.5 * np.diag(np.diag(M))
    return (dQ + Q @ Phi) @ R_inv.T


def qr_vjp_C(Q, R, dQ, dR=None):
    """dR=0 specialized: (dQ - Q copyltu(Q.T dQ)) R^{-T}"""
    R_inv = np.linalg.inv(R)
    return (dQ - Q @ copyltu(Q.T @ dQ)) @ R_inv.T


def fd_check(vjp_fn, m, n, seed, eps=1e-6):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((m, n))
    Q, R = np.linalg.qr(A, mode="reduced")
    # scalar loss = sum(W * Q)
    W = rng.standard_normal(Q.shape)
    dA = vjp_fn(Q, R, W)
    # FD
    dA_fd = np.zeros_like(A)
    for i in range(m):
        for j in range(n):
            Ap = A.copy()
            Am = A.copy()
            Ap[i, j] += eps
            Am[i, j] -= eps
            Qp, _ = np.linalg.qr(Ap, mode="reduced")
            Qm, _ = np.linalg.qr(Am, mode="reduced")
            lp = np.sum(W * Qp)
            lm = np.sum(W * Qm)
            dA_fd[i, j] = (lp - lm) / (2 * eps)
    err = np.max(np.abs(dA - dA_fd))
    rel = err / max(np.max(np.abs(dA_fd)), 1e-30)
    return err, rel, float(np.sum(dA * dA_fd) / (np.linalg.norm(dA) * np.linalg.norm(dA_fd) + 1e-30))


def main():
    log = open("test_qr.log", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)
    for name, fn in [("A", qr_vjp_A), ("B", qr_vjp_B), ("C", qr_vjp_C)]:
        print(f"=== formula {name} ===")
        for m, n, seed in [(5, 3, 0), (4, 4, 1), (8, 1, 2), (6, 5, 3)]:
            err, rel, cos = fd_check(fn, m, n, seed)
            print(f"  m={m} n={n} seed={seed} max_abs={err:.6e} max_rel={rel:.6e} cos={cos:.12f}")
    log.flush()
    log.close()


if __name__ == "__main__":
    main()
