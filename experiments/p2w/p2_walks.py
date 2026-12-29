import math
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from aml_walks import (
    TemporalWalkIndex,
    _build_T4_list,
    count_walks,
    forward_backward,
    neighbor_sum,
)


def _phi2_1_chunk(T0: torch.Tensor, Uc: torch.Tensor) -> torch.Tensor:
    """
    Two-copy channel at step k = 1:
    Omega_1(e) = sigma_1(u_e) ⊗ sigma_1(u_e) in R^{chi_1^2 x chi_1^2},
    with 4D index order [b1, b2, b1', b2'].
    """
    B = Uc.shape[0]
    chi_1 = T0.shape[0]
    M0 = torch.einsum("ni,bqi->nbq", Uc, T0)
    sigma_1 = torch.bmm(M0, M0.transpose(1, 2))  # (B, chi_1, chi_1)
    omega_1 = torch.einsum("eac,ebd->eabcd", sigma_1, sigma_1).reshape(
        B, chi_1 * chi_1, chi_1 * chi_1
    )
    return omega_1


def _phi2_k_chunk(
    Tk: torch.Tensor, Omega_c: torch.Tensor, Uc: torch.Tensor
) -> torch.Tensor:
    """
    Two-copy channel at step k >= 2 applied as two successive one-copy channels
    in O(chi^5 q) per edge without forming K ⊗ K explicitly.

    Tk: (chi_next, q, chi_prev, d)
    Omega_c: (B, chi_prev^2, chi_prev^2) with 4D index order [a1, a2, a1', a2']
    Uc: (B, d)
    Returns:
        Omega_next: (B, chi_next^2, chi_next^2) with 4D index order [b1, b2, b1', b2']
    """
    B = Uc.shape[0]
    c1, q, c0, _ = Tk.shape
    Mk = torch.einsum("ni,bqai->nbqa", Uc, Tk)
    Mk_flat = Mk.reshape(B, c1 * q, c0)
    Mk_r = Mk.reshape(B, c1, q * c0)

    # Copy 1 acts on (a1, a1') -> (b1, b1') with (a2, a2') as a batch of c0^2
    Omega_1 = (
        Omega_c.view(B, c0, c0, c0, c0)
        .permute(0, 1, 3, 2, 4)
        .reshape(B, c0, c0 * c0 * c0)
    )
    Y1 = torch.bmm(Mk_flat, Omega_1)  # (B, c1 * q, c0^3): [n, b1, kappa, a1', a2, a2']
    del Omega_1
    Y1_t = (
        Y1.view(B, c1, q * c0, c0 * c0)
        .transpose(1, 2)
        .reshape(B, q * c0, c1 * c0 * c0)
    )
    del Y1
    W = torch.bmm(Mk_r, Y1_t)  # (B, c1, c1 * c0^2): [n, b1', b1, a2, a2']
    del Y1_t

    # Copy 2 acts on (a2, a2') -> (b2, b2') with (b1', b1) as a batch of c1^2
    W_2 = (
        W.view(B, c1 * c1, c0 * c0)
        .transpose(1, 2)
        .reshape(B, c0, c0 * c1 * c1)
    )
    del W
    Y2 = torch.bmm(Mk_flat, W_2)  # (B, c1 * q, c0 * c1^2): [n, b2, kappa', a2', b1', b1]
    del W_2, Mk_flat
    Y2_t = (
        Y2.view(B, c1, q * c0, c1 * c1)
        .transpose(1, 2)
        .reshape(B, q * c0, c1 * c1 * c1)
    )
    del Y2
    Out = torch.bmm(Mk_r, Y2_t)  # (B, c1, c1^3): [n, b2', b2, b1', b1]
    del Y2_t, Mk_r

    return (
        Out.view(B, c1, c1, c1, c1)
        .permute(0, 4, 2, 3, 1)
        .reshape(B, c1 * c1, c1 * c1)
    )


def _readout_p2_tensor(Omega_K: torch.Tensor, chi_K: int, m: int) -> torch.Tensor:
    """Compute sum_e tr((P_m ⊗ P_m) Omega_K(e)) for Omega_K of shape (B, chi_K^2, chi_K^2)."""
    B = Omega_K.shape[0]
    diag = torch.diagonal(Omega_K, dim1=-2, dim2=-1).view(B, chi_K, chi_K)
    return diag[:, :m, :m].sum()


def _apply_phi2_1(
    T0: torch.Tensor, U: torch.Tensor, chunk_size: int, use_ckpt: bool
) -> torch.Tensor:
    E = U.shape[0]
    if E <= chunk_size:
        return _phi2_1_chunk(T0, U)
    if not use_ckpt:
        chi_1 = T0.shape[0]
        c1_sq = chi_1 * chi_1
        out = torch.empty((E, c1_sq, c1_sq), dtype=U.dtype, device=U.device)
        for s in range(0, E, chunk_size):
            e = min(s + chunk_size, E)
            out[s:e] = _phi2_1_chunk(T0, U[s:e])
        return out
    parts = []
    for s in range(0, E, chunk_size):
        Uc = U[s : s + chunk_size]
        parts.append(checkpoint(_phi2_1_chunk, T0, Uc, use_reentrant=False))
    return torch.cat(parts, dim=0)


def _apply_phi2_k(
    Tk: torch.Tensor,
    S: torch.Tensor,
    U: torch.Tensor,
    chunk_size: int,
    use_ckpt: bool,
) -> torch.Tensor:
    E = U.shape[0]
    if E <= chunk_size and not use_ckpt:
        return _phi2_k_chunk(Tk, S, U)
    if not use_ckpt:
        c1 = Tk.shape[0]
        c1_sq = c1 * c1
        out = torch.empty((E, c1_sq, c1_sq), dtype=U.dtype, device=U.device)
        for s in range(0, E, chunk_size):
            e = min(s + chunk_size, E)
            out[s:e] = _phi2_k_chunk(Tk, S[s:e], U[s:e])
        return out
    parts = []
    for s in range(0, E, chunk_size):
        Sc = S[s : s + chunk_size]
        Uc = U[s : s + chunk_size]
        parts.append(checkpoint(_phi2_k_chunk, Tk, Sc, Uc, use_reentrant=False))
    return torch.cat(parts, dim=0)


def _apply_phi2_k_inplace(
    Tk: torch.Tensor, S: torch.Tensor, U: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Apply Phi_k^{(2)} overwriting S in-place (requires chi_next == chi_prev and no grad)."""
    E = U.shape[0]
    for s in range(0, E, chunk_size):
        e = min(s + chunk_size, E)
        S[s:e] = _phi2_k_chunk(Tk, S[s:e], U[s:e])
    return S


def _phi2_k_readout_chunk(
    Tk: torch.Tensor, Sc: torch.Tensor, Uc: torch.Tensor, m: int
) -> torch.Tensor:
    Omega_c = _phi2_k_chunk(Tk, Sc, Uc)
    chi_K = Tk.shape[0]
    return _readout_p2_tensor(Omega_c, chi_K, m)


def _apply_phi2_last_readout(
    Tk: torch.Tensor,
    S: torch.Tensor,
    U: torch.Tensor,
    m: int,
    chunk_size: int,
    use_ckpt: bool,
) -> torch.Tensor:
    """Compute Omega_K(e) in chunks of chunk_size and sum tr((P_m ⊗ P_m) Omega_K(e))."""
    E = U.shape[0]
    chi_K = Tk.shape[0]
    if E <= chunk_size and not use_ckpt:
        Omega_K = _phi2_k_chunk(Tk, S, U)
        return _readout_p2_tensor(Omega_K, chi_K, m)
    total = torch.zeros((), dtype=U.dtype, device=U.device)
    for s in range(0, E, chunk_size):
        e = min(s + chunk_size, E)
        Sc = S[s:e]
        Uc = U[s:e]
        if use_ckpt:
            part = checkpoint(
                _phi2_k_readout_chunk, Tk, Sc, Uc, m, use_reentrant=False
            )
        else:
            part = _phi2_k_readout_chunk(Tk, Sc, Uc, m)
        total = total + part
    return total


def forward_p2(
    model,
    U: torch.Tensor,
    index: TemporalWalkIndex,
    chunk_size: int = 250_000,
):
    """
    Exact two-copy forward recursion over all temporal K-walks on the graph.

    Returns:
        Z2: scalar tensor, sum_{w in W_K} G_S(w)^2
        N_w: int, exact number of temporal K-walks
    """
    K = model.K
    E = U.shape[0]
    m = model.m
    dtype = U.dtype
    device = U.device

    if E == 0:
        return torch.zeros((), dtype=dtype, device=device), 0

    with torch.no_grad():
        counts = count_walks(index, K)
        N_w = int(round(counts[0].sum().item()))
        del counts

    T4_list = _build_T4_list(model)

    grad_needed = torch.is_grad_enabled() and (
        U.requires_grad or any(p.requires_grad for p in model.parameters())
    )
    use_ckpt = grad_needed and (E > 50_000)

    T0 = T4_list[0].squeeze(2)  # (chi_1, q, d)
    Omega = _apply_phi2_1(T0, U, chunk_size, use_ckpt)

    if K == 1:
        chi_1 = T0.shape[0]
        Z2 = _readout_p2_tensor(Omega, chi_1, m)
        return Z2, N_w

    for k in range(1, K - 1):
        S_k = neighbor_sum(Omega, index, direction="pred", slice_cols=8)
        del Omega
        Tk = T4_list[k]
        if not grad_needed and Tk.shape[0] == Tk.shape[2]:
            Omega = _apply_phi2_k_inplace(Tk, S_k, U, chunk_size)
        else:
            Omega = _apply_phi2_k(Tk, S_k, U, chunk_size, use_ckpt)
            del S_k

    # Final step k = K
    S_K = neighbor_sum(Omega, index, direction="pred", slice_cols=8)
    del Omega
    Z2 = _apply_phi2_last_readout(T4_list[K - 1], S_K, U, m, chunk_size, use_ckpt)
    del S_K

    return Z2, N_w


def forall2(
    model,
    U: torch.Tensor,
    index: TemporalWalkIndex,
    chunk_size: int = 250_000,
    return_details: bool = False,
):
    """
    Exact p = 2 universal quantifier on temporal K-walks:
        forall_2 = 1 - sqrt(1 - 2 Z / N_w + Z2 / N_w)
    with Z from forward_backward and (Z2, N_w) from forward_p2.
    Returns NaN scalar tensor if N_w == 0 (or (f2, Z, Z2, N_w) if return_details=True).
    """
    if U.shape[0] == 0:
        z0 = torch.zeros((), dtype=U.dtype, device=U.device)
        nan = torch.tensor(float("nan"), dtype=U.dtype, device=U.device)
        return (nan, z0, z0, 0) if return_details else nan

    with torch.no_grad():
        counts = count_walks(index, model.K)
        N_w_check = int(round(counts[0].sum().item()))
        del counts

    if N_w_check == 0:
        z0 = torch.zeros((), dtype=U.dtype, device=U.device)
        nan = torch.tensor(float("nan"), dtype=U.dtype, device=U.device)
        return (nan, z0, z0, 0) if return_details else nan

    Z, _ = forward_backward(model, U, index, chunk_size=chunk_size)
    Z2, N_w = forward_p2(model, U, index, chunk_size=chunk_size)
    radicand = (1.0 - 2.0 * (Z / N_w) + (Z2 / N_w)).clamp_min(0.0)
    f2 = 1.0 - torch.sqrt(radicand)
    if return_details:
        return f2, Z, Z2, N_w
    return f2


# ---------------------------------------------------------------------------
# Static directed graph walks (vertices with embeddings, walks of K vertices)
# ---------------------------------------------------------------------------


def _parse_graph_arcs(
    V: int, arcs_or_adj, dst=None, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize static graph specification to 1D int64 tensors (src, dst) on device."""
    if device is None:
        device = torch.device("cpu")
    if dst is not None:
        src_t = torch.as_tensor(arcs_or_adj, dtype=torch.int64, device=device)
        dst_t = torch.as_tensor(dst, dtype=torch.int64, device=device)
        return src_t, dst_t
    if isinstance(arcs_or_adj, (tuple, list)) and len(arcs_or_adj) == 2:
        src_t = torch.as_tensor(arcs_or_adj[0], dtype=torch.int64, device=device)
        dst_t = torch.as_tensor(arcs_or_adj[1], dtype=torch.int64, device=device)
        return src_t, dst_t
    arr = torch.as_tensor(arcs_or_adj, device=device)
    if arr.ndim == 2 and arr.shape[0] == V and arr.shape[1] == V:
        idx = torch.nonzero(arr, as_tuple=False)
        return idx[:, 0].to(torch.int64), idx[:, 1].to(torch.int64)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr[:, 0].to(torch.int64), arr[:, 1].to(torch.int64)
    raise ValueError("Unsupported static graph specification for arcs_or_adj.")


def neighbor_sum_graph(
    X: torch.Tensor, V: int, src: torch.Tensor, dst: torch.Tensor
) -> torch.Tensor:
    """Sum X[u] over in-neighbors u in N_in(v) (arcs u -> v) for each vertex v."""
    if V == 0 or src.numel() == 0:
        return torch.zeros_like(X)
    out = torch.zeros_like(X)
    out.index_add_(0, dst, X[src])
    return out


def count_walks_graph(V: int, src: torch.Tensor, dst: torch.Tensor, K: int) -> int:
    """Exact number of K-vertex walks along directed arcs (u -> v)."""
    if V == 0:
        return 0
    c = torch.ones(V, dtype=torch.float64, device=src.device)
    for _ in range(1, K):
        if src.numel() == 0:
            return 0
        c_next = torch.zeros(V, dtype=torch.float64, device=src.device)
        c_next.index_add_(0, dst, c[src])
        c = c_next
    return int(round(c.sum().item()))


def forward_p1_graph(
    model,
    U: torch.Tensor,
    arcs_or_adj,
    dst=None,
    chunk_size: int = 250_000,
):
    """
    One-copy forward recursion for K-vertex walks on a static directed graph.
    Returns (Z, N_w).
    """
    from aml_walks import _phi_1_chunk, _phi_k_chunk

    K = model.K
    V = U.shape[0]
    m = model.m
    dtype = U.dtype
    device = U.device

    if V == 0:
        return torch.zeros((), dtype=dtype, device=device), 0

    src_t, dst_t = _parse_graph_arcs(V, arcs_or_adj, dst=dst, device=device)
    N_w = count_walks_graph(V, src_t, dst_t, K)

    T4_list = _build_T4_list(model)
    T0 = T4_list[0].squeeze(2)
    sigma = _phi_1_chunk(T0, U)

    for k in range(1, K):
        S_k = neighbor_sum_graph(sigma, V, src_t, dst_t)
        sigma = _phi_k_chunk(T4_list[k], S_k, U)

    Z = torch.diagonal(sigma, dim1=-2, dim2=-1)[:, :m].sum()
    return Z, N_w


def forward_p2_graph(
    model,
    U: torch.Tensor,
    arcs_or_adj,
    dst=None,
    chunk_size: int = 250_000,
):
    """
    Two-copy forward recursion for K-vertex walks on a static directed graph.
    Returns (Z2, N_w).
    """
    K = model.K
    V = U.shape[0]
    m = model.m
    dtype = U.dtype
    device = U.device

    if V == 0:
        return torch.zeros((), dtype=dtype, device=device), 0

    src_t, dst_t = _parse_graph_arcs(V, arcs_or_adj, dst=dst, device=device)
    N_w = count_walks_graph(V, src_t, dst_t, K)

    T4_list = _build_T4_list(model)
    T0 = T4_list[0].squeeze(2)
    Omega = _apply_phi2_1(T0, U, chunk_size, False)

    for k in range(1, K):
        S_k = neighbor_sum_graph(Omega, V, src_t, dst_t)
        Omega = _apply_phi2_k(T4_list[k], S_k, U, chunk_size, False)

    chi_K = T4_list[K - 1].shape[0]
    Z2 = _readout_p2_tensor(Omega, chi_K, m)
    return Z2, N_w


def forall2_graph(
    model,
    U: torch.Tensor,
    arcs_or_adj,
    dst=None,
    chunk_size: int = 250_000,
) -> torch.Tensor:
    """Exact p = 2 universal quantifier for K-vertex walks on a static directed graph."""
    Z2, N_w = forward_p2_graph(model, U, arcs_or_adj, dst=dst, chunk_size=chunk_size)
    if N_w == 0:
        return torch.tensor(float("nan"), dtype=U.dtype, device=U.device)
    Z, _ = forward_p1_graph(model, U, arcs_or_adj, dst=dst, chunk_size=chunk_size)
    radicand = (1.0 - 2.0 * (Z / N_w) + (Z2 / N_w)).clamp_min(0.0)
    return 1.0 - torch.sqrt(radicand)


# ---------------------------------------------------------------------------
# Brute-force enumerators for temporal and static-graph K-walks
# ---------------------------------------------------------------------------


def enumerate_temporal_walks(src, dst, t, D, K: int) -> np.ndarray:
    """
    Directly enumerate all temporal K-walks w = (e_1, ..., e_K) satisfying:
        dst[e_k] == src[e_{k+1}] and 0 < t[e_{k+1}] - t[e_k] <= D.
    Returns int64 array of shape (N_w, K).
    """
    src_np = np.asarray(src, dtype=np.int64)
    dst_np = np.asarray(dst, dtype=np.int64)
    t_np = np.asarray(t, dtype=np.int64)
    E = len(src_np)
    if E == 0:
        return np.zeros((0, K), dtype=np.int64)

    inf_w = D is None or math.isinf(D)
    d_int = None if inf_w else int(math.floor(float(D)))

    walks = [[e] for e in range(E)]
    for _ in range(1, K):
        next_walks = []
        for w in walks:
            e_prev = w[-1]
            u_next = dst_np[e_prev]
            t_prev = t_np[e_prev]
            for e_next in range(E):
                if src_np[e_next] != u_next:
                    continue
                dt = t_np[e_next] - t_prev
                if dt <= 0:
                    continue
                if not inf_w and dt > d_int:
                    continue
                next_walks.append(w + [e_next])
        walks = next_walks
        if not walks:
            return np.zeros((0, K), dtype=np.int64)

    return np.asarray(walks, dtype=np.int64)


def brute_force_temporal(model, U: torch.Tensor, src, dst, t, D):
    """
    Brute-force evaluation of Z, Z2, N_w, forall_2 over all temporal K-walks
    directly from FormS truth values.
    """
    K = model.K
    walks_np = enumerate_temporal_walks(src, dst, t, D, K)
    N_w = int(walks_np.shape[0])
    dtype = U.dtype
    device = U.device
    if N_w == 0:
        zero = torch.zeros((), dtype=dtype, device=device)
        nan = torch.tensor(float("nan"), dtype=dtype, device=device)
        return zero, zero, 0, nan

    walks_t = torch.from_numpy(walks_np).to(device=device, dtype=torch.int64)
    u_list = [U[walks_t[:, k]] for k in range(K)]
    g_vals = model(u_list)
    Z = g_vals.sum()
    Z2 = (g_vals * g_vals).sum()
    radicand = (1.0 - 2.0 * (Z / N_w) + (Z2 / N_w)).clamp_min(0.0)
    f2 = 1.0 - torch.sqrt(radicand)
    return Z, Z2, N_w, f2


def enumerate_graph_walks(V: int, src, dst, K: int) -> np.ndarray:
    """
    Directly enumerate all K-vertex walks w = (v_1, ..., v_K) along directed arcs (src -> dst).
    Returns int64 array of shape (N_w, K).
    """
    src_np = np.asarray(src, dtype=np.int64)
    dst_np = np.asarray(dst, dtype=np.int64)
    if V == 0:
        return np.zeros((0, K), dtype=np.int64)

    adj_list = [[] for _ in range(V)]
    for u, v in zip(src_np.tolist(), dst_np.tolist()):
        adj_list[u].append(v)

    walks = [[v] for v in range(V)]
    for _ in range(1, K):
        next_walks = []
        for w in walks:
            u = w[-1]
            for v in adj_list[u]:
                next_walks.append(w + [v])
        walks = next_walks
        if not walks:
            return np.zeros((0, K), dtype=np.int64)

    return np.asarray(walks, dtype=np.int64)


def brute_force_graph(model, U: torch.Tensor, arcs_or_adj, dst=None):
    """
    Brute-force evaluation of Z, Z2, N_w, forall_2 over all K-vertex walks
    on a static directed graph directly from FormS truth values.
    """
    K = model.K
    V = U.shape[0]
    dtype = U.dtype
    device = U.device
    src_t, dst_t = _parse_graph_arcs(V, arcs_or_adj, dst=dst, device=device)
    walks_np = enumerate_graph_walks(
        V, src_t.detach().cpu().numpy(), dst_t.detach().cpu().numpy(), K
    )
    N_w = int(walks_np.shape[0])
    if N_w == 0:
        zero = torch.zeros((), dtype=dtype, device=device)
        nan = torch.tensor(float("nan"), dtype=dtype, device=device)
        return zero, zero, 0, nan

    walks_t = torch.from_numpy(walks_np).to(device=device, dtype=torch.int64)
    u_list = [U[walks_t[:, k]] for k in range(K)]
    g_vals = model(u_list)
    Z = g_vals.sum()
    Z2 = (g_vals * g_vals).sum()
    radicand = (1.0 - 2.0 * (Z / N_w) + (Z2 / N_w)).clamp_min(0.0)
    f2 = 1.0 - torch.sqrt(radicand)
    return Z, Z2, N_w, f2
