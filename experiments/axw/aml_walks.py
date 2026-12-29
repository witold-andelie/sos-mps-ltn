import math
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint


class TemporalWalkIndex:
    """CSR-like sorted neighbor range index for temporal K-walks with window D."""

    def __init__(self, src, dst, t, D, device=None):
        if isinstance(src, torch.Tensor):
            src_np = src.detach().cpu().numpy().astype(np.int64)
        else:
            src_np = np.asarray(src, dtype=np.int64)
        if isinstance(dst, torch.Tensor):
            dst_np = dst.detach().cpu().numpy().astype(np.int64)
        else:
            dst_np = np.asarray(dst, dtype=np.int64)
        if isinstance(t, torch.Tensor):
            t_np = t.detach().cpu().numpy().astype(np.int64)
        else:
            t_np = np.asarray(t, dtype=np.int64)

        self.E = int(len(src_np))
        self.D = math.inf if (D is None or math.isinf(D)) else float(D)
        if device is None:
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        if self.E == 0:
            empty = torch.empty(0, dtype=torch.int64, device=self.device)
            self.ord_dst = empty
            self.pred_lo = empty
            self.pred_hi = empty
            self.ord_src = empty
            self.succ_lo = empty
            self.succ_hi = empty
            return

        t_min = int(t_np.min())
        t_max = int(t_np.max())
        t_shift = -t_min
        base = (t_max - t_min) + 100

        # Predecessors: edges e' with dst[e'] == src[e] and lo_t <= t[e'] < t[e]
        ord_dst = np.lexsort((t_np, dst_np))
        keys_dst = dst_np[ord_dst] * base + (t_np[ord_dst] + t_shift)

        if math.isinf(self.D):
            lo_t = np.full(self.E, t_min, dtype=np.int64)
        else:
            d_int = int(math.floor(self.D))
            lo_t = np.maximum(t_np - d_int, t_min)

        q_pred_lo = src_np * base + (lo_t + t_shift)
        q_pred_hi = src_np * base + (t_np + t_shift)
        pred_lo = np.searchsorted(keys_dst, q_pred_lo, side="left")
        pred_hi = np.searchsorted(keys_dst, q_pred_hi, side="left")
        pred_hi = np.maximum(pred_hi, pred_lo)
        del keys_dst, lo_t, q_pred_lo, q_pred_hi

        # Successors: edges e'' with src[e''] == dst[e] and t[e] < t[e''] <= hi_t
        ord_src = np.lexsort((t_np, src_np))
        keys_src = src_np[ord_src] * base + (t_np[ord_src] + t_shift)

        if math.isinf(self.D):
            hi_t = np.full(self.E, t_max, dtype=np.int64)
        else:
            d_int = int(math.floor(self.D))
            hi_t = np.minimum(t_np + d_int, t_max)

        q_succ_lo = dst_np * base + (t_np + t_shift)
        q_succ_hi = dst_np * base + (hi_t + t_shift)
        succ_lo = np.searchsorted(keys_src, q_succ_lo, side="right")
        succ_hi = np.searchsorted(keys_src, q_succ_hi, side="right")
        succ_hi = np.maximum(succ_hi, succ_lo)
        del keys_src, hi_t, q_succ_lo, q_succ_hi

        self.ord_dst = torch.from_numpy(ord_dst.astype(np.int64)).to(self.device)
        self.pred_lo = torch.from_numpy(pred_lo.astype(np.int64)).to(self.device)
        self.pred_hi = torch.from_numpy(pred_hi.astype(np.int64)).to(self.device)
        self.ord_src = torch.from_numpy(ord_src.astype(np.int64)).to(self.device)
        self.succ_lo = torch.from_numpy(succ_lo.astype(np.int64)).to(self.device)
        self.succ_hi = torch.from_numpy(succ_hi.astype(np.int64)).to(self.device)

    def to(self, device):
        device = torch.device(device)
        if device == self.device:
            return self
        clone = object.__new__(TemporalWalkIndex)
        clone.E = self.E
        clone.D = self.D
        clone.device = device
        clone.ord_dst = self.ord_dst.to(device)
        clone.pred_lo = self.pred_lo.to(device)
        clone.pred_hi = self.pred_hi.to(device)
        clone.ord_src = self.ord_src.to(device)
        clone.succ_lo = self.succ_lo.to(device)
        clone.succ_hi = self.succ_hi.to(device)
        return clone

    def pred_degrees(self) -> torch.Tensor:
        return self.pred_hi - self.pred_lo

    def succ_degrees(self) -> torch.Tensor:
        return self.succ_hi - self.succ_lo


def _neighbor_sum_raw(
    X: torch.Tensor,
    order: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    slice_cols: int = 8,
) -> torch.Tensor:
    """Compute sum_{j in [lo[e], hi[e])} X[order[j]] using float64 prefix sums."""
    E = X.shape[0]
    if E == 0:
        return torch.zeros_like(X)
    orig_shape = X.shape[1:]
    out_dtype = X.dtype
    X_flat = X.reshape(E, -1)
    C = X_flat.shape[1]
    out = torch.empty((E, C), dtype=out_dtype, device=X.device)

    # AXW change (coordinator, 2026-11-16): same float64 prefix sums, computed in a transposed layout
    # (columns x edges) so that the scan runs along the contiguous dimension. The original scan along
    # dim 0 over 2 to 8 columns at a time ran almost sequentially on the GPU and dominated the step
    # time (96 % at 400,000 edges); this layout is 25 to 38 times faster for the same values. The block
    # width keeps the extra float64 memory (about 32 * width * E bytes) near 1 GB. `slice_cols` is kept
    # for the call signature and no longer used.
    step = max(1, min(C, 16, int(1e9 // (32 * E))))
    for c0 in range(0, C, step):
        c1 = min(c0 + step, C)
        subT = X_flat[:, c0:c1][order].to(torch.float64).T.contiguous()  # (w, E)
        csT = torch.zeros((c1 - c0, E + 1), dtype=torch.float64, device=X.device)
        torch.cumsum(subT, dim=1, out=csT[:, 1:])
        del subT
        diff = csT[:, hi] - csT[:, lo]  # (w, E)
        out[:, c0:c1] = diff.T.to(out_dtype)
        del csT, diff

    return out.reshape(E, *orig_shape)


class _NeighborSumFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        X: torch.Tensor,
        fwd_order: torch.Tensor,
        fwd_lo: torch.Tensor,
        fwd_hi: torch.Tensor,
        bwd_order: torch.Tensor,
        bwd_lo: torch.Tensor,
        bwd_hi: torch.Tensor,
        slice_cols: int,
    ) -> torch.Tensor:
        ctx.bwd_order = bwd_order
        ctx.bwd_lo = bwd_lo
        ctx.bwd_hi = bwd_hi
        ctx.slice_cols = slice_cols
        return _neighbor_sum_raw(X, fwd_order, fwd_lo, fwd_hi, slice_cols=slice_cols)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_X = _neighbor_sum_raw(
            grad_out,
            ctx.bwd_order,
            ctx.bwd_lo,
            ctx.bwd_hi,
            slice_cols=ctx.slice_cols,
        )
        return grad_X, None, None, None, None, None, None, None


def neighbor_sum(
    X: torch.Tensor,
    index: TemporalWalkIndex,
    direction: str = "pred",
    slice_cols: int = 8,
) -> torch.Tensor:
    """Sum X over temporal predecessors ('pred') or successors ('succ') of each edge."""
    if direction == "pred":
        fwd = (index.ord_dst, index.pred_lo, index.pred_hi)
        bwd = (index.ord_src, index.succ_lo, index.succ_hi)
    elif direction == "succ":
        fwd = (index.ord_src, index.succ_lo, index.succ_hi)
        bwd = (index.ord_dst, index.pred_lo, index.pred_hi)
    else:
        raise ValueError(f"Unknown direction: {direction}")

    if torch.is_grad_enabled() and X.requires_grad:
        return _NeighborSumFn.apply(
            X, fwd[0], fwd[1], fwd[2], bwd[0], bwd[1], bwd[2], slice_cols
        )
    return _neighbor_sum_raw(X, fwd[0], fwd[1], fwd[2], slice_cols=slice_cols)


def _phi_1_chunk(T0: torch.Tensor, Uc: torch.Tensor) -> torch.Tensor:
    # T0: (chi_1, q, d), Uc: (B, d) -> (B, chi_1, chi_1)
    M0 = torch.einsum("ni,bqi->nbq", Uc, T0)
    return torch.bmm(M0, M0.transpose(1, 2))


def _phi_k_chunk(Tk: torch.Tensor, Sc: torch.Tensor, Uc: torch.Tensor) -> torch.Tensor:
    # Tk: (chi_next, q, chi_prev, d), Sc: (B, chi_prev, chi_prev), Uc: (B, d)
    B = Uc.shape[0]
    chi_next, q, chi_prev, _ = Tk.shape
    Mk = torch.einsum("ni,bqai->nbqa", Uc, Tk).reshape(B, chi_next * q, chi_prev)
    Sk = torch.bmm(Mk, Sc)
    Sk_r = Sk.view(B, chi_next, q * chi_prev)
    Mk_r = Mk.view(B, chi_next, q * chi_prev)
    return torch.bmm(Sk_r, Mk_r.transpose(1, 2))


def _phi_adj_k_chunk(Tk: torch.Tensor, Bc: torch.Tensor, Uc: torch.Tensor) -> torch.Tensor:
    # Tk: (chi_next, q, chi_prev, d), Bc: (B, chi_next, chi_next), Uc: (B, d)
    B = Uc.shape[0]
    chi_next, q, chi_prev, _ = Tk.shape
    Mk = torch.einsum("ni,bqai->nbqa", Uc, Tk)
    Mk_br = Mk.reshape(B, chi_next, q * chi_prev)
    BM = torch.bmm(Bc, Mk_br).reshape(B, chi_next * q, chi_prev)
    Mk_flat = Mk.reshape(B, chi_next * q, chi_prev)
    return torch.bmm(Mk_flat.transpose(1, 2), BM)


def _phi_adj_last_pm_chunk(Tm: torch.Tensor, Uc: torch.Tensor) -> torch.Tensor:
    # Tm: (m, q, chi_prev, d), Uc: (B, d) -> (B, chi_prev, chi_prev)
    B = Uc.shape[0]
    m, q, chi_prev, _ = Tm.shape
    Mk = torch.einsum("ni,bqai->nbqa", Uc, Tm).reshape(B, m * q, chi_prev)
    return torch.bmm(Mk.transpose(1, 2), Mk)


def _apply_phi_1(
    T0: torch.Tensor, U: torch.Tensor, chunk_size: int, use_ckpt: bool
) -> torch.Tensor:
    E = U.shape[0]
    if E <= chunk_size:
        return _phi_1_chunk(T0, U)
    if not use_ckpt:
        chi_1 = T0.shape[0]
        out = torch.empty((E, chi_1, chi_1), dtype=U.dtype, device=U.device)
        for s in range(0, E, chunk_size):
            e = min(s + chunk_size, E)
            out[s:e] = _phi_1_chunk(T0, U[s:e])
        return out
    parts = []
    for s in range(0, E, chunk_size):
        Uc = U[s : s + chunk_size]
        parts.append(checkpoint(_phi_1_chunk, T0, Uc, use_reentrant=False))
    return torch.cat(parts, dim=0)


def _apply_phi_k(
    Tk: torch.Tensor, S: torch.Tensor, U: torch.Tensor, chunk_size: int, use_ckpt: bool
) -> torch.Tensor:
    E = U.shape[0]
    if E <= chunk_size and not use_ckpt:
        return _phi_k_chunk(Tk, S, U)
    parts = []
    for s in range(0, E, chunk_size):
        Sc = S[s : s + chunk_size]
        Uc = U[s : s + chunk_size]
        if use_ckpt:
            parts.append(checkpoint(_phi_k_chunk, Tk, Sc, Uc, use_reentrant=False))
        else:
            parts.append(_phi_k_chunk(Tk, Sc, Uc))
    return torch.cat(parts, dim=0)


def _apply_phi_k_inplace(Tk: torch.Tensor, S: torch.Tensor, U: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """Apply Phi_k overwriting S in-place (requires chi_next == chi_prev and no grad)."""
    E = U.shape[0]
    for s in range(0, E, chunk_size):
        e = min(s + chunk_size, E)
        S[s:e] = _phi_k_chunk(Tk, S[s:e], U[s:e])
    return S


def _apply_phi_adj_k(
    Tk: torch.Tensor, Bmat: torch.Tensor, U: torch.Tensor, chunk_size: int, use_ckpt: bool
) -> torch.Tensor:
    E = U.shape[0]
    if E <= chunk_size and not use_ckpt:
        return _phi_adj_k_chunk(Tk, Bmat, U)
    parts = []
    for s in range(0, E, chunk_size):
        Bc = Bmat[s : s + chunk_size]
        Uc = U[s : s + chunk_size]
        if use_ckpt:
            parts.append(checkpoint(_phi_adj_k_chunk, Tk, Bc, Uc, use_reentrant=False))
        else:
            parts.append(_phi_adj_k_chunk(Tk, Bc, Uc))
    return torch.cat(parts, dim=0)


def _apply_phi_adj_k_inplace(
    Tk: torch.Tensor, Bmat: torch.Tensor, U: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Apply PhiAdj_k overwriting Bmat in-place (requires chi_next == chi_prev and no grad)."""
    E = U.shape[0]
    for s in range(0, E, chunk_size):
        e = min(s + chunk_size, E)
        Bmat[s:e] = _phi_adj_k_chunk(Tk, Bmat[s:e], U[s:e])
    return Bmat


def _apply_phi_adj_last_pm(
    Tm: torch.Tensor, U: torch.Tensor, chunk_size: int, use_ckpt: bool
) -> torch.Tensor:
    E = U.shape[0]
    if E <= chunk_size and not use_ckpt:
        return _phi_adj_last_pm_chunk(Tm, U)
    if not use_ckpt:
        chi_prev = Tm.shape[2]
        out = torch.empty((E, chi_prev, chi_prev), dtype=U.dtype, device=U.device)
        for s in range(0, E, chunk_size):
            e = min(s + chunk_size, E)
            out[s:e] = _phi_adj_last_pm_chunk(Tm, U[s:e])
        return out
    parts = []
    for s in range(0, E, chunk_size):
        Uc = U[s : s + chunk_size]
        parts.append(checkpoint(_phi_adj_last_pm_chunk, Tm, Uc, use_reentrant=False))
    return torch.cat(parts, dim=0)


def _trace_prod(A: torch.Tensor, B: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """Compute trace(A[e] @ B[e]) for all e."""
    E = A.shape[0]
    if E <= chunk_size:
        return (A * B.transpose(-2, -1)).sum(dim=(-2, -1))
    parts = []
    for s in range(0, E, chunk_size):
        e = min(s + chunk_size, E)
        parts.append((A[s:e] * B[s:e].transpose(-2, -1)).sum(dim=(-2, -1)))
    return torch.cat(parts, dim=0)


def _trace_prod_cpu_beta(
    A_dev: torch.Tensor, B_cpu: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Compute trace(A_dev[e] @ B_cpu[e]) streaming chunks of B_cpu to A_dev.device."""
    E = A_dev.shape[0]
    out = torch.empty(E, dtype=A_dev.dtype, device=A_dev.device)
    for s in range(0, E, chunk_size):
        e = min(s + chunk_size, E)
        Bc = B_cpu[s:e].to(A_dev.device)
        out[s:e] = (A_dev[s:e] * Bc.transpose(-2, -1)).sum(dim=(-2, -1))
        del Bc
    return out


def _build_T4_list(model):
    T_list = model.get_T_list()
    T4_list = []
    for k in range(model.K):
        chi_prev = model.chi_list[k]
        chi_next = model.chi_list[k + 1]
        T4_list.append(T_list[k].view(chi_next, model.q, chi_prev, model.d))
    return T4_list


def forward_backward(
    model,
    U: torch.Tensor,
    index: TemporalWalkIndex,
    edge_weights: torch.Tensor | None = None,
    chunk_size: int = 250_000,
):
    """
    Exact forward-backward over all temporal K-walks on the graph.

    Returns:
        Z: scalar tensor (sum of G over all temporal K-walks)
        marginals: tensor of shape (K, E), where marginals[k-1, e] is m_k(e)
    """
    K = model.K
    E = U.shape[0]
    m = model.m
    dtype = U.dtype
    device = U.device

    if E == 0:
        Z = torch.zeros((), dtype=dtype, device=device)
        marginals = torch.zeros((K, 0), dtype=dtype, device=device)
        return Z, marginals

    T4_list = _build_T4_list(model)

    if K == 1:
        T0 = T4_list[0].squeeze(2)  # (chi_1, q, d)
        sigma_1 = _apply_phi_1(T0, U, chunk_size, False)
        if edge_weights is not None:
            sigma_1 = sigma_1 * edge_weights[0].view(E, 1, 1)
        m1 = torch.diagonal(sigma_1, dim1=-2, dim2=-1)[:, :m].sum(dim=-1)
        return m1.sum(), m1.unsqueeze(0)

    grad_needed = torch.is_grad_enabled() and (
        U.requires_grad
        or any(p.requires_grad for p in model.parameters())
        or (edge_weights is not None and edge_weights.requires_grad)
    )

    if grad_needed:
        return _forward_backward_grad(
            T4_list, U, index, m, edge_weights, chunk_size
        )
    return _forward_backward_nograd(
        T4_list, U, index, m, edge_weights, chunk_size
    )


def _forward_backward_grad(T4_list, U, index, m, edge_weights, chunk_size):
    K = len(T4_list)
    E = U.shape[0]
    use_ckpt = E > 50_000

    # Forward pass
    sigmas = []
    T0 = T4_list[0].squeeze(2)
    s1 = _apply_phi_1(T0, U, chunk_size, use_ckpt)
    if edge_weights is not None:
        s1 = s1 * edge_weights[0].view(E, 1, 1)
    sigmas.append(s1)

    for k in range(1, K):
        S_k = neighbor_sum(sigmas[-1], index, direction="pred", slice_cols=8)
        sk = _apply_phi_k(T4_list[k], S_k, U, chunk_size, use_ckpt)
        if edge_weights is not None:
            sk = sk * edge_weights[k].view(E, 1, 1)
        sigmas.append(sk)

    m_last = torch.diagonal(sigmas[-1], dim1=-2, dim2=-1)[:, :m].sum(dim=-1)
    Z = m_last.sum()

    # Backward pass (differentiable)
    marginals_list = [None] * K
    marginals_list[K - 1] = m_last

    Tm = T4_list[K - 1][:m]
    phi_adj = _apply_phi_adj_last_pm(Tm, U, chunk_size, use_ckpt)
    if edge_weights is not None:
        phi_adj = phi_adj * edge_weights[K - 1].view(E, 1, 1)
    beta = neighbor_sum(phi_adj, index, direction="succ", slice_cols=8)
    marginals_list[K - 2] = _trace_prod(sigmas[K - 2], beta, chunk_size)

    for k in range(K - 2, 0, -1):
        phi_adj = _apply_phi_adj_k(T4_list[k], beta, U, chunk_size, use_ckpt)
        if edge_weights is not None:
            phi_adj = phi_adj * edge_weights[k].view(E, 1, 1)
        beta = neighbor_sum(phi_adj, index, direction="succ", slice_cols=8)
        marginals_list[k - 1] = _trace_prod(sigmas[k - 1], beta, chunk_size)

    marginals = torch.stack(marginals_list, dim=0)
    return Z, marginals


def _forward_only_k(T4_list, U, index, target_k, edge_weights, chunk_size):
    """Compute sigma_{target_k} (1-indexed, 1 <= target_k <= K) in no-grad low-memory mode."""
    E = U.shape[0]
    T0 = T4_list[0].squeeze(2)
    sigma = _apply_phi_1(T0, U, chunk_size, False)
    if edge_weights is not None:
        sigma = sigma * edge_weights[0].view(E, 1, 1)

    for k in range(1, target_k):
        S_k = neighbor_sum(sigma, index, direction="pred", slice_cols=8)
        del sigma
        sigma = _apply_phi_k_inplace(T4_list[k], S_k, U, chunk_size)
        if edge_weights is not None:
            sigma = sigma * edge_weights[k].view(E, 1, 1)
    return sigma


def _forward_backward_nograd(T4_list, U, index, m, edge_weights, chunk_size):
    K = len(T4_list)
    E = U.shape[0]
    chi_1 = T4_list[0].shape[0]
    bytes_per_state = E * chi_1 * chi_1 * U.element_size()

    # Keep all sigmas on device if total <= 0.8 GB; otherwise stream/recompute to stay < 5 GB VRAM and < 3 GB RAM.
    low_mem = (K - 1) * bytes_per_state > 800_000_000

    marginals = torch.empty((K, E), dtype=U.dtype, device=U.device)

    if not low_mem:
        sigmas = []
        T0 = T4_list[0].squeeze(2)
        s1 = _apply_phi_1(T0, U, chunk_size, False)
        if edge_weights is not None:
            s1 = s1 * edge_weights[0].view(E, 1, 1)
        sigmas.append(s1)

        for k in range(1, K):
            S_k = neighbor_sum(sigmas[-1], index, direction="pred", slice_cols=8)
            sigma_k = _apply_phi_k_inplace(T4_list[k], S_k, U, chunk_size)
            if edge_weights is not None:
                sigma_k = sigma_k * edge_weights[k].view(E, 1, 1)
            if k < K - 1:
                sigmas.append(sigma_k)
            else:
                m_last = torch.diagonal(sigma_k, dim1=-2, dim2=-1)[:, :m].sum(dim=-1)
                marginals[K - 1] = m_last
                del sigma_k

        Z = marginals[K - 1].sum()

        Tm = T4_list[K - 1][:m]
        phi_adj = _apply_phi_adj_last_pm(Tm, U, chunk_size, False)
        if edge_weights is not None:
            phi_adj = phi_adj * edge_weights[K - 1].view(E, 1, 1)
        beta = neighbor_sum(phi_adj, index, direction="succ", slice_cols=8)
        del phi_adj
        marginals[K - 2] = _trace_prod(sigmas[K - 2], beta, chunk_size)

        for k in range(K - 2, 0, -1):
            phi_adj = _apply_phi_adj_k_inplace(T4_list[k], beta, U, chunk_size)
            if edge_weights is not None:
                phi_adj = phi_adj * edge_weights[k].view(E, 1, 1)
            beta_prev = neighbor_sum(phi_adj, index, direction="succ", slice_cols=8)
            del beta, phi_adj
            beta = beta_prev
            marginals[k - 1] = _trace_prod(sigmas[k - 1], beta, chunk_size)

        del sigmas, beta
        return Z, marginals

    # Low-memory mode: at most 2 state tensors on GPU and at most 1 on CPU.
    sigma_K = _forward_only_k(T4_list, U, index, K, edge_weights, chunk_size)
    marginals[K - 1] = torch.diagonal(sigma_K, dim1=-2, dim2=-1)[:, :m].sum(dim=-1)
    del sigma_K
    Z = marginals[K - 1].sum()

    Tm = T4_list[K - 1][:m]
    phi_adj = _apply_phi_adj_last_pm(Tm, U, chunk_size, False)
    if edge_weights is not None:
        phi_adj = phi_adj * edge_weights[K - 1].view(E, 1, 1)
    beta = neighbor_sum(phi_adj, index, direction="succ", slice_cols=8)
    del phi_adj

    for k in range(K - 1, 0, -1):
        # Offload beta_k to CPU while recomputing sigma_k on GPU
        beta_cpu = beta.to("cpu")
        del beta
        sigma_k = _forward_only_k(T4_list, U, index, k, edge_weights, chunk_size)
        marginals[k - 1] = _trace_prod_cpu_beta(sigma_k, beta_cpu, chunk_size)
        del sigma_k

        if k > 1:
            beta = beta_cpu.to(U.device)
            del beta_cpu
            phi_adj = _apply_phi_adj_k_inplace(T4_list[k - 1], beta, U, chunk_size)
            if edge_weights is not None:
                phi_adj = phi_adj * edge_weights[k - 1].view(E, 1, 1)
            beta_prev = neighbor_sum(phi_adj, index, direction="succ", slice_cols=8)
            del beta, phi_adj
            beta = beta_prev
        else:
            del beta_cpu

    return Z, marginals


def count_walks(
    index: TemporalWalkIndex,
    K: int,
    mask: torch.Tensor | np.ndarray | None = None,
) -> torch.Tensor:
    """
    Exact float64 counts of temporal K-walks with edge e at position k,
    restricted to walks whose edges all satisfy `mask`.

    Returns:
        counts: float64 tensor of shape (K, E) on index.device
    """
    E = index.E
    device = index.device
    if E == 0:
        return torch.zeros((K, 0), dtype=torch.float64, device=device)

    if mask is None:
        w = torch.ones(E, dtype=torch.float64, device=device)
    else:
        if not isinstance(mask, torch.Tensor):
            w = torch.as_tensor(mask, dtype=torch.float64, device=device)
        else:
            w = mask.to(device=device, dtype=torch.float64)

    if K == 1:
        return w.unsqueeze(0)

    fwd = [w]
    for _ in range(1, K):
        s = _neighbor_sum_raw(
            fwd[-1], index.ord_dst, index.pred_lo, index.pred_hi, slice_cols=1
        )
        fwd.append(w * s)

    counts = torch.empty((K, E), dtype=torch.float64, device=device)
    counts[K - 1] = fwd[K - 1]

    b = torch.ones(E, dtype=torch.float64, device=device)
    for k in range(K - 2, -1, -1):
        b = _neighbor_sum_raw(
            w * b, index.ord_src, index.succ_lo, index.succ_hi, slice_cols=1
        )
        counts[k] = fwd[k] * b

    return counts
