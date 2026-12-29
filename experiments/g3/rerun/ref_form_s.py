"""Form-S predicate: evaluation, Cartesian/walk/product contractions (NumPy).

Torch 2.12.0+cu126 fails to load c10.dll on this machine (WinError 1114),
so all linear algebra is NumPy/SciPy. Reverse-mode QR uses the VJP
dA = (dQ + Q copyltu(R dR^T - dQ^T Q)) R^{-T}, checked against finite
differences in test_qr.py.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import numpy as np

try:
    import torch

    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
except Exception:
    torch = None

DTYPE = np.float64


def seed_all(seed: int) -> None:
    np.random.seed(seed)


def theta_to_T(theta: np.ndarray) -> np.ndarray:
    """Map unconstrained Theta to operator-norm-1 T via reduced QR."""
    rows, cols = theta.shape
    if rows <= cols:
        Q, _ = np.linalg.qr(theta.T, mode="reduced")
        return Q.T
    Q, _ = np.linalg.qr(theta, mode="reduced")
    return Q


def _copyltu(M: np.ndarray) -> np.ndarray:
    return np.tril(M) + np.tril(M, -1).T


def qr_vjp_from_Q(Q: np.ndarray, R: np.ndarray, dQ: np.ndarray) -> np.ndarray:
    """Thin QR A = Q R (m >= n). dA given dQ, with dR = 0."""
    R_inv_T = np.linalg.inv(R).T
    M = -dQ.T @ Q
    return (dQ + Q @ _copyltu(M)) @ R_inv_T


def T_vjp_to_theta(theta: np.ndarray, dT: np.ndarray) -> np.ndarray:
    rows, cols = theta.shape
    if rows <= cols:
        Q, R = np.linalg.qr(theta.T, mode="reduced")
        dA = qr_vjp_from_Q(Q, R, dT.T)
        return dA.T
    Q, R = np.linalg.qr(theta, mode="reduced")
    return qr_vjp_from_Q(Q, R, dT)


def random_thetas(K: int, d: int, chi: int, q: int) -> list[np.ndarray]:
    thetas: list[np.ndarray] = []
    chi_prev = 1
    for _ in range(K):
        rows = chi * q
        cols = chi_prev * d
        thetas.append(np.random.randn(rows, cols).astype(DTYPE))
        chi_prev = chi
    return thetas


def random_unit(n: int, d: int) -> np.ndarray:
    U = np.random.randn(n, d).astype(DTYPE)
    nrm = np.linalg.norm(U, axis=-1, keepdims=True)
    nrm = np.maximum(nrm, 1e-30)
    return U / nrm


def mean_outer(U: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    n = U.shape[0]
    if weights is None:
        return (U.T @ U) / n
    return (U.T @ (weights[:, None] * U)) / n


def apply_site_R(
    T: np.ndarray, chi_out: int, q: int, sigma: np.ndarray, R: np.ndarray
) -> np.ndarray:
    X = np.kron(sigma, R)
    Y = T @ X @ T.T
    Y_r = Y.reshape(chi_out, q, chi_out, q)
    return np.einsum("aqbq->ab", Y_r)


def apply_site_u(
    T: np.ndarray,
    chi_out: int,
    q: int,
    sigma: np.ndarray,
    u: np.ndarray,
) -> np.ndarray:
    """Batched rank-1 physical step. sigma (B, chi_in, chi_in), u (B, d)."""
    B, chi_in, _ = sigma.shape
    d = u.shape[-1]
    T_r = T.reshape(chi_out, q, chi_in, d)
    W = np.einsum("cqid,bd->bcqi", T_r, u)
    Wf = W.reshape(B, chi_out * q, chi_in)
    Y = np.matmul(np.matmul(Wf, sigma), np.swapaxes(Wf, 1, 2))
    Y_r = Y.reshape(B, chi_out, q, chi_out, q)
    return np.einsum("baqcq->bac", Y_r)


def first_m_diag(sigma: np.ndarray, m: int) -> np.ndarray:
    return np.einsum("...ii->...", sigma[..., :m, :m])


def evaluate_G_batch(
    Ts: Sequence[np.ndarray],
    chis: Sequence[int],
    q: int,
    us: Sequence[np.ndarray],
    m: int,
) -> np.ndarray:
    B = us[0].shape[0]
    sigma = np.ones((B, 1, 1), dtype=DTYPE)
    for T, chi_out, u in zip(Ts, chis, us):
        sigma = apply_site_u(T, chi_out, q, sigma, u)
    return first_m_diag(sigma, m)


def contract_c1(
    Ts: Sequence[np.ndarray],
    chis: Sequence[int],
    q: int,
    embeddings: Sequence[np.ndarray],
    m: int,
    weights: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> np.ndarray:
    sigma = np.ones((1, 1), dtype=DTYPE)
    for k, T in enumerate(Ts):
        w = None
        if weights is not None and k < len(weights):
            w = weights[k]
        rho = mean_outer(embeddings[k], w)
        sigma = apply_site_R(T, chis[k], q, sigma, rho)
    return first_m_diag(sigma, m)


def mixed_radix_batch(start: int, end: int, sizes: Sequence[int]) -> np.ndarray:
    idx = np.arange(start, end, dtype=np.int64)
    coords = []
    x = idx
    for n in reversed(list(sizes)):
        coords.append(x % n)
        x = x // n
    coords.reverse()
    return np.stack(coords, axis=1)


def brute_cartesian_mean(
    Ts: Sequence[np.ndarray],
    chis: Sequence[int],
    q: int,
    embeddings: Sequence[np.ndarray],
    m: int,
    batch_size: int = 8192,
    weights_x1: Optional[np.ndarray] = None,
    return_g2: bool = False,
) -> np.ndarray:
    sizes = [int(U.shape[0]) for U in embeddings]
    total = 1
    for n in sizes:
        total *= n
    acc = 0.0
    K = len(Ts)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        coords = mixed_radix_batch(start, end, sizes)
        us = [embeddings[k][coords[:, k]] for k in range(K)]
        G = evaluate_G_batch(Ts, chis, q, us, m)
        if weights_x1 is not None:
            G = G * weights_x1[coords[:, 0]]
        if return_g2:
            G = G * G
        acc += float(G.sum())
    return np.asarray(acc / total, dtype=DTYPE)


def brute_product_mean(
    TsA: Sequence[np.ndarray],
    chisA: Sequence[int],
    qA: int,
    mA: int,
    TsB: Sequence[np.ndarray],
    chisB: Sequence[int],
    qB: int,
    mB: int,
    embeddings: Sequence[np.ndarray],
    batch_size: int = 4096,
) -> np.ndarray:
    sizes = [int(U.shape[0]) for U in embeddings]
    total = 1
    for n in sizes:
        total *= n
    acc = 0.0
    K = len(TsA)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        coords = mixed_radix_batch(start, end, sizes)
        us = [embeddings[k][coords[:, k]] for k in range(K)]
        GA = evaluate_G_batch(TsA, chisA, qA, us, mA)
        GB = evaluate_G_batch(TsB, chisB, qB, us, mB)
        acc += float((GA * GB).sum())
    return np.asarray(acc / total, dtype=DTYPE)


def contract_c4b(
    TsA: Sequence[np.ndarray],
    chisA: Sequence[int],
    qA: int,
    mA: int,
    TsB: Sequence[np.ndarray],
    chisB: Sequence[int],
    qB: int,
    mB: int,
    embeddings: Sequence[np.ndarray],
) -> np.ndarray:
    sigma = np.ones((1, 1, 1, 1), dtype=DTYPE)
    chiA_in, chiB_in = 1, 1
    K = len(TsA)
    for k in range(K):
        U = embeddings[k]
        n, d = U.shape
        chiA_out = chisA[k]
        chiB_out = chisB[k]
        TA = TsA[k].reshape(chiA_out, qA, chiA_in, d)
        TB = TsB[k].reshape(chiB_out, qB, chiB_in, d)
        WA = np.einsum("oqid,nd->noqi", TA, U)
        WB = np.einsum("oqid,nd->noqi", TB, U)
        KA = np.einsum("noqi,npqj->nopij", WA, WA)
        KB = np.einsum("noqi,npqj->nopij", WB, WB)
        tmp = np.einsum("nopij,ikjl->nopkl", KA, sigma)
        sigma = np.einsum("nopkl,nqrkl->oqpr", tmp, KB) / n
        chiA_in, chiB_in = chiA_out, chiB_out
    idx_a = np.arange(mA)
    idx_b = np.arange(mB)
    return sigma[idx_a[:, None], idx_b[None, :], idx_a[:, None], idx_b[None, :]].sum()


def aggregator_p2_from_moments(mean_g: np.ndarray, mean_g2: np.ndarray) -> np.ndarray:
    return 1.0 - np.sqrt(np.maximum(1.0 - 2.0 * mean_g + mean_g2, 0.0))


def random_digraph(n: int, avg_out: int = 3) -> np.ndarray:
    avg_out = min(avg_out, max(n - 1, 0))
    src_list = []
    dst_list = []
    for i in range(n):
        perm = np.random.permutation(n - 1)
        targets = perm[:avg_out]
        targets = np.where(targets >= i, targets + 1, targets)
        src_list.append(np.full(avg_out, i, dtype=np.int64))
        dst_list.append(targets.astype(np.int64))
    if not src_list:
        return np.zeros((0, 2), dtype=np.int64)
    return np.stack([np.concatenate(src_list), np.concatenate(dst_list)], axis=1)


def build_csr(n: int, edges: np.ndarray):
    src = edges[:, 0]
    dst = edges[:, 1]
    order = np.argsort(src, kind="stable")
    src_s = src[order]
    dst_s = dst[order]
    counts = np.bincount(src_s, minlength=n)
    offsets = np.zeros(n + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)
    return offsets, dst_s, counts


def enumerate_walks(n: int, edges: np.ndarray, K: int) -> np.ndarray:
    if K < 1:
        return np.zeros((0, 0), dtype=np.int64)
    offsets, dst_s, counts = build_csr(n, edges)
    walks = np.arange(n, dtype=np.int64)[:, None]
    for _ in range(K - 1):
        last = walks[:, -1]
        deg = counts[last]
        total_new = int(deg.sum())
        if total_new == 0:
            return np.empty((0, walks.shape[1] + 1), dtype=np.int64)
        parent = np.repeat(np.arange(walks.shape[0]), deg)
        starts = np.cumsum(deg) - deg
        local = np.arange(total_new) - np.repeat(starts, deg)
        nxt = dst_s[offsets[last][parent] + local]
        walks = np.concatenate([walks[parent], nxt[:, None]], axis=1)
    return walks


def count_walks(n: int, edges: np.ndarray, K: int) -> float:
    if K < 1:
        return 0.0
    src, dst = edges[:, 0], edges[:, 1]
    c = np.ones(n, dtype=DTYPE)
    for _ in range(K - 1):
        nxt = np.zeros(n, dtype=DTYPE)
        np.add.at(nxt, dst, c[src])
        c = nxt
    return float(c.sum())


def count_closed_walks(n: int, edges: np.ndarray, K: int) -> float:
    if K < 1:
        return 0.0
    src, dst = edges[:, 0], edges[:, 1]
    c = np.eye(n, dtype=DTYPE)
    for _ in range(K - 1):
        nxt = np.zeros((n, n), dtype=DTYPE)
        np.add.at(nxt, (slice(None), dst), c[:, src])
        c = nxt
    return float(c[dst, src].sum())


def contract_c2(
    Ts: Sequence[np.ndarray],
    chis: Sequence[int],
    q: int,
    U: np.ndarray,
    edges: np.ndarray,
    m: int,
) -> np.ndarray:
    n = U.shape[0]
    Sigma = apply_site_u(Ts[0], chis[0], q, np.ones((n, 1, 1), dtype=DTYPE), U)
    src, dst = edges[:, 0], edges[:, 1]
    for k in range(1, len(Ts)):
        chi = Sigma.shape[-1]
        sum_in = np.zeros((n, chi, chi), dtype=DTYPE)
        np.add.at(sum_in, dst, Sigma[src])
        Sigma = apply_site_u(Ts[k], chis[k], q, sum_in, U)
    return first_m_diag(Sigma, m).sum()


def contract_c2b(
    Ts: Sequence[np.ndarray],
    chis: Sequence[int],
    q: int,
    U: np.ndarray,
    edges: np.ndarray,
    m: int,
) -> np.ndarray:
    n = U.shape[0]
    K = len(Ts)
    src, dst = edges[:, 0], edges[:, 1]
    sig1 = apply_site_u(Ts[0], chis[0], q, np.ones((n, 1, 1), dtype=DTYPE), U)
    chi = chis[0]
    Sigma = np.zeros((n, n, chi, chi), dtype=DTYPE)
    ar = np.arange(n)
    Sigma[ar, ar] = sig1
    for k in range(1, K):
        chi_in = Sigma.shape[-1]
        sum_in = np.zeros((n, n, chi_in, chi_in), dtype=DTYPE)
        for e in range(edges.shape[0]):
            sum_in[:, dst[e]] += Sigma[:, src[e]]
        u = np.broadcast_to(U[None, :, :], (n, n, U.shape[1])).reshape(n * n, U.shape[1])
        out = apply_site_u(Ts[k], chis[k], q, sum_in.reshape(n * n, chi_in, chi_in), u)
        Sigma = out.reshape(n, n, chis[k], chis[k])
    contrib = first_m_diag(Sigma, m)
    return contrib[dst, src].sum()


def brute_walk_sum(
    Ts: Sequence[np.ndarray],
    chis: Sequence[int],
    q: int,
    U: np.ndarray,
    walks: np.ndarray,
    m: int,
    batch_size: int = 8192,
) -> np.ndarray:
    if walks.size == 0:
        return np.asarray(0.0, dtype=DTYPE)
    acc = 0.0
    K = walks.shape[1]
    n_w = walks.shape[0]
    for start in range(0, n_w, batch_size):
        sl = walks[start : start + batch_size]
        us = [U[sl[:, k]] for k in range(K)]
        G = evaluate_G_batch(Ts, chis, q, us, m)
        acc += float(G.sum())
    return np.asarray(acc, dtype=DTYPE)


def closed_walks_from(walks: np.ndarray, n: int, edges: np.ndarray) -> np.ndarray:
    if walks.size == 0:
        return walks
    src, dst = edges[:, 0], edges[:, 1]
    A = np.zeros((n, n), dtype=bool)
    A[src, dst] = True
    mask = A[walks[:, -1], walks[:, 0]]
    return walks[mask]


def make_rare_instance(K: int, d: int, n: int, n_special: int = 3):
    thetas = []
    embeddings = []
    As = []
    for _ in range(K):
        a = np.random.randn(d).astype(DTYPE)
        a = a / np.linalg.norm(a)
        As.append(a)
        thetas.append(a.reshape(1, d).copy())
        U = np.empty((n, d), dtype=DTYPE)
        noise = np.random.randn(n_special, d).astype(DTYPE)
        spec = a[None, :] + 0.05 * noise
        U[:n_special] = spec / np.maximum(np.linalg.norm(spec, axis=-1, keepdims=True), 1e-30)
        r = np.random.randn(n - n_special, d).astype(DTYPE)
        proj = (r * a).sum(-1, keepdims=True)
        rest = r - 0.9 * proj * a
        U[n_special:] = rest / np.maximum(np.linalg.norm(rest, axis=-1, keepdims=True), 1e-30)
        embeddings.append(U)
    chis = [1] * K
    return thetas, embeddings, chis, 1, 1, As


def rel_diff(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1e-30)
    return abs(a - b) / denom


def cartesian_size(sizes: Sequence[int]) -> int:
    t = 1
    for n in sizes:
        t *= n
    return t


def flatten_grads(grads: Sequence[np.ndarray]) -> np.ndarray:
    return np.concatenate([g.reshape(-1) for g in grads])


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-30 or nb < 1e-30:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def contract_c1_value_and_grad(
    thetas: Sequence[np.ndarray],
    chis: Sequence[int],
    q: int,
    embeddings: Sequence[np.ndarray],
    m: int,
):
    """Exact mean G and reverse-mode grads wrt each Theta_k."""
    K = len(thetas)
    Ts = [theta_to_T(th) for th in thetas]
    rhos = [mean_outer(embeddings[k]) for k in range(K)]
    sigmas = []
    sigma = np.ones((1, 1), dtype=DTYPE)
    for k, T in enumerate(Ts):
        sigmas.append(sigma)
        sigma = apply_site_R(T, chis[k], q, sigma, rhos[k])
    G = first_m_diag(sigma, m)

    dsigma = np.zeros_like(sigma)
    mm = min(m, dsigma.shape[0])
    for i in range(mm):
        dsigma[i, i] += 1.0

    dthetas = [None] * K
    for k in reversed(range(K)):
        T = Ts[k]
        chi_out = chis[k]
        sigma_in = sigmas[k]
        rho = rhos[k]
        X = np.kron(sigma_in, rho)
        dY = np.zeros((chi_out * q, chi_out * q), dtype=DTYPE)
        dY_r = dY.reshape(chi_out, q, chi_out, q)
        for qi in range(q):
            dY_r[:, qi, :, qi] += dsigma
        dT = dY @ T @ X.T + dY.T @ T @ X
        dX = T.T @ dY @ T
        dthetas[k] = T_vjp_to_theta(thetas[k], dT)
        chi_in = sigma_in.shape[0]
        d = rho.shape[0]
        dX_r = dX.reshape(chi_in, d, chi_in, d)
        dsigma = np.einsum("aidj,ij->ad", dX_r, rho)
    return np.asarray(G, dtype=DTYPE), dthetas


def evaluate_G_batch_value_and_grad(
    thetas: Sequence[np.ndarray],
    chis: Sequence[int],
    q: int,
    us: Sequence[np.ndarray],
    m: int,
):
    """Batch-mean G and reverse-mode grads wrt each Theta_k. us[k] is (B, d)."""
    K = len(thetas)
    Ts = [theta_to_T(th) for th in thetas]
    B = us[0].shape[0]
    sigmas = []
    Wfs = []
    chi_ins = []
    sigma = np.ones((B, 1, 1), dtype=DTYPE)
    chi_in = 1
    for k, T in enumerate(Ts):
        sigmas.append(sigma)
        chi_ins.append(chi_in)
        chi_out = chis[k]
        d = us[k].shape[1]
        T_r = T.reshape(chi_out, q, chi_in, d)
        W = np.einsum("cqid,bd->bcqi", T_r, us[k])
        Wf = W.reshape(B, chi_out * q, chi_in)
        Wfs.append(Wf)
        Y = np.matmul(np.matmul(Wf, sigma), np.swapaxes(Wf, 1, 2))
        Y_r = Y.reshape(B, chi_out, q, chi_out, q)
        sigma = np.einsum("baqcq->bac", Y_r)
        chi_in = chi_out
    G = first_m_diag(sigma, m)

    dsigma = np.zeros_like(sigma)
    mm = min(m, dsigma.shape[-1])
    invB = 1.0 / B
    for i in range(mm):
        dsigma[:, i, i] += invB

    dthetas = [None] * K
    for k in reversed(range(K)):
        T = Ts[k]
        chi_out = chis[k]
        Wf = Wfs[k]
        sigma_in = sigmas[k]
        chi_in = chi_ins[k]
        d = us[k].shape[1]
        dY = np.zeros((B, chi_out * q, chi_out * q), dtype=DTYPE)
        dY_r = dY.reshape(B, chi_out, q, chi_out, q)
        for qi in range(q):
            dY_r[:, :, qi, :, qi] += dsigma
        WfT = np.swapaxes(Wf, 1, 2)
        dYT = np.swapaxes(dY, 1, 2)
        dsigma_in = np.matmul(np.matmul(WfT, dY), Wf)
        dWf = np.matmul(dY, np.matmul(Wf, np.swapaxes(sigma_in, 1, 2))) + np.matmul(
            dYT, np.matmul(Wf, sigma_in)
        )
        dW = dWf.reshape(B, chi_out, q, chi_in)
        dT_r = np.einsum("bcqi,bd->cqid", dW, us[k])
        dT = dT_r.reshape(chi_out * q, chi_in * d)
        dthetas[k] = T_vjp_to_theta(thetas[k], dT)
        dsigma = dsigma_in
    return G, dthetas
