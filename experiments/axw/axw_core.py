import math
from dataclasses import dataclass
import numpy as np
import torch

from aml_walks import TemporalWalkIndex, _neighbor_sum_raw, count_walks, forward_backward
from p2_walks import forward_p2
from g4a2_common import WalkSampler

EPS = 1e-9
K_DEFAULT = 3
D_DEFAULT = 1440.0


@dataclass
class EdgePrefix:
    """Container for a graph prefix (first E edges) and its precomputed walk index/counts."""

    E: int
    X: torch.Tensor | None
    index: TemporalWalkIndex
    counts: torch.Tensor
    N_w: int
    label: torch.Tensor | None = None
    S_walks: torch.Tensor | None = None
    K: int = K_DEFAULT
    U: torch.Tensor | None = None


def build_prefix(
    src,
    dst,
    t,
    X_edge: torch.Tensor | np.ndarray | None = None,
    D: float = D_DEFAULT,
    K: int = K_DEFAULT,
    label=None,
    device: str | torch.device = "cpu",
    keep_X_on_cpu: bool = False,
    enumerate_s: bool = False,
) -> EdgePrefix:
    """Build TemporalWalkIndex, exact walk counts, and optionally S_walks for an edge prefix."""
    dev = torch.device(device)
    index = TemporalWalkIndex(src, dst, t, D, device=dev)
    counts = count_walks(index, K)
    N_w = int(round(counts[0].sum().item())) if index.E > 0 else 0

    X_t = None
    if X_edge is not None:
        X_t = torch.as_tensor(X_edge, dtype=torch.float32)
        if not keep_X_on_cpu and X_t.device != dev:
            X_t = X_t.to(dev)

    label_t = None
    if label is not None:
        label_t = torch.as_tensor(label, device=dev) > 0

    S_walks = None
    if enumerate_s and label_t is not None:
        S_walks = enumerate_S(index, label_t, K=K)

    return EdgePrefix(
        E=index.E,
        X=X_t,
        index=index,
        counts=counts,
        N_w=N_w,
        label=label_t,
        S_walks=S_walks,
        K=K,
    )


def enumerate_S(index: TemporalWalkIndex, label, K: int = K_DEFAULT) -> torch.Tensor:
    """
    Enumerate all temporal K-walks containing at least one edge with label > 0.
    Returns deduplicated int64 tensor of shape (|S|, K) on index.device.
    """
    device = index.device
    E = index.E
    if E == 0:
        return torch.empty((0, K), dtype=torch.int64, device=device)

    pos_mask = torch.as_tensor(label, device=device) > 0
    pos_edges = torch.nonzero(pos_mask, as_tuple=False).squeeze(1)
    if pos_edges.numel() == 0:
        return torch.empty((0, K), dtype=torch.int64, device=device)

    fwd = [torch.ones(E, dtype=torch.float64, device=device)]
    for _ in range(1, K):
        s = _neighbor_sum_raw(
            fwd[-1], index.ord_dst, index.pred_lo, index.pred_hi, slice_cols=1
        )
        fwd.append(s)

    bwd = [None] * K
    bwd[K - 1] = torch.ones(E, dtype=torch.float64, device=device)
    for k in range(K - 2, -1, -1):
        bwd[k] = _neighbor_sum_raw(
            bwd[k + 1], index.ord_src, index.succ_lo, index.succ_hi, slice_cols=1
        )

    all_parts = []
    for k in range(K):
        valid = (fwd[k][pos_edges] > 0) & (bwd[k][pos_edges] > 0)
        seeds = pos_edges[valid]
        if seeds.numel() == 0:
            continue

        walks = seeds.unsqueeze(1)  # (N_cur, 1)

        for pos in range(k - 1, -1, -1):
            cur = walks[:, 0]
            lo = index.pred_lo[cur]
            hi = index.pred_hi[cur]
            deg = hi - lo
            total = int(deg.sum().item())
            if total == 0:
                walks = walks[:0]
                break
            row_idx = torch.repeat_interleave(
                torch.arange(walks.shape[0], dtype=torch.int64, device=device), deg
            )
            starts = torch.cumsum(deg, dim=0) - deg
            offset = torch.arange(total, dtype=torch.int64, device=device) - torch.repeat_interleave(
                starts, deg
            )
            nbr = index.ord_dst[torch.repeat_interleave(lo, deg) + offset]
            if pos > 0:
                keep = fwd[pos][nbr] > 0
                row_idx = row_idx[keep]
                nbr = nbr[keep]
            if nbr.numel() == 0:
                walks = walks[:0]
                break
            walks = torch.cat([nbr.unsqueeze(1), walks[row_idx]], dim=1)

        if walks.shape[0] == 0:
            continue

        for pos in range(k + 1, K):
            cur = walks[:, -1]
            lo = index.succ_lo[cur]
            hi = index.succ_hi[cur]
            deg = hi - lo
            total = int(deg.sum().item())
            if total == 0:
                walks = walks[:0]
                break
            row_idx = torch.repeat_interleave(
                torch.arange(walks.shape[0], dtype=torch.int64, device=device), deg
            )
            starts = torch.cumsum(deg, dim=0) - deg
            offset = torch.arange(total, dtype=torch.int64, device=device) - torch.repeat_interleave(
                starts, deg
            )
            nbr = index.ord_src[torch.repeat_interleave(lo, deg) + offset]
            if pos < K - 1:
                keep = bwd[pos][nbr] > 0
                row_idx = row_idx[keep]
                nbr = nbr[keep]
            if nbr.numel() == 0:
                walks = walks[:0]
                break
            walks = torch.cat([walks[row_idx], nbr.unsqueeze(1)], dim=1)

        if walks.shape[0] > 0:
            all_parts.append(walks)

    del fwd, bwd
    if not all_parts:
        return torch.empty((0, K), dtype=torch.int64, device=device)

    all_walks = torch.cat(all_parts, dim=0)
    return torch.unique(all_walks, dim=0)


def eval_walks_on_U(
    form_s,
    U: torch.Tensor,
    walks: torch.Tensor,
    chunk_size: int = 250_000,
) -> torch.Tensor:
    """
    Evaluate FormS predicate `form_s` on explicit walks (N, K) given edge embeddings `U` (E, d).
    Restricts to unique edges touched by `walks` when that saves work/memory.
    """
    N = walks.shape[0]
    K = form_s.K
    if N == 0:
        return torch.empty(0, dtype=U.dtype, device=U.device)

    if N <= chunk_size:
        if walks.numel() * 2 < U.shape[0]:
            uniq, inv = torch.unique(walks, return_inverse=True)
            U_sub = U[uniq]
            return form_s.forward_indexed([U_sub] * K, [inv[:, k] for k in range(K)])
        return form_s.forward_indexed([U] * K, [walks[:, k] for k in range(K)])

    parts = []
    for s in range(0, N, chunk_size):
        w_c = walks[s : s + chunk_size]
        uniq, inv = torch.unique(w_c, return_inverse=True)
        U_sub = U[uniq]
        parts.append(
            form_s.forward_indexed([U_sub] * K, [inv[:, k] for k in range(K)])
        )
    return torch.cat(parts, dim=0)


def exact_axioms(
    form_s,
    U: torch.Tensor,
    index: TemporalWalkIndex,
    S_walks: torch.Tensor,
    N_w: int | None = None,
    chunk_size: int = 100_000,
    eps: float = EPS,
) -> dict:
    """
    Exact differentiable evaluation of r1, r2, A1, A2, Sat (axw_math.md).
    """
    Z2, N_w_actual = forward_p2(form_s, U, index, chunk_size=chunk_size)
    if N_w is None:
        N_w = N_w_actual

    n_S = int(S_walks.shape[0])
    n_M = int(N_w) - n_S
    dtype = U.dtype
    device = U.device

    g_S = eval_walks_on_U(form_s, U, S_walks, chunk_size=chunk_size)
    s1 = g_S.sum()
    s2 = (g_S * g_S).sum()

    if n_S > 0:
        r1 = ((1.0 - g_S) ** 2).mean().clamp_min(0.0)
        A1 = 1.0 - torch.sqrt(r1 + eps)
    else:
        r1 = torch.tensor(float("nan"), dtype=dtype, device=device)
        A1 = torch.tensor(float("nan"), dtype=dtype, device=device)

    if n_M > 0:
        r2_f64 = ((Z2.to(torch.float64) - s2.to(torch.float64)) / float(n_M)).clamp_min(0.0)
        r2 = r2_f64.to(dtype)
        A2 = 1.0 - torch.sqrt(r2 + eps)
    else:
        r2 = torch.tensor(float("nan"), dtype=dtype, device=device)
        A2 = torch.tensor(float("nan"), dtype=dtype, device=device)

    if n_S > 0 and n_M > 0:
        Sat = 0.5 * (A1 + A2)
    elif n_S > 0:
        Sat = A1
    elif n_M > 0:
        Sat = A2
    else:
        Sat = torch.tensor(float("nan"), dtype=dtype, device=device)

    return {
        "r1": r1,
        "r2": r2,
        "A1": A1,
        "A2": A2,
        "Sat": Sat,
        "Z2": Z2,
        "s1": s1,
        "s2": s2,
        "N_w": N_w,
        "n_S": n_S,
        "n_M": n_M,
    }


class UniformWalkSampler:
    """Exact uniform sampler over all temporal K-walks W of an edge prefix."""

    def __init__(self, index: TemporalWalkIndex, K: int = K_DEFAULT):
        self.index = index
        self.K = K
        self.E = index.E
        self.device = index.device
        self.walk_sampler = WalkSampler(index, K=K)

        if self.E == 0:
            self.P_start = torch.zeros(1, dtype=torch.float64, device=self.device)
            self.N_w = 0
            self.N_w_f = torch.tensor(0.0, dtype=torch.float64, device=self.device)
            self.N_w_prev = torch.tensor(0.0, dtype=torch.float64, device=self.device)
            return

        c1 = self.walk_sampler.counts[0]
        P_start = torch.empty(self.E + 1, dtype=torch.float64, device=self.device)
        P_start[0] = 0.0
        torch.cumsum(c1, dim=0, out=P_start[1:])
        self.P_start = P_start
        self.N_w_f = P_start[-1]
        self.N_w = int(round(self.N_w_f.item()))
        self.N_w_prev = torch.nextafter(
            self.N_w_f, torch.tensor(0.0, dtype=torch.float64, device=self.device)
        )

    def sample(self, B: int, generator: torch.Generator) -> torch.Tensor:
        """Draw B walks uniformly at random from W. Returns int64 tensor of shape (B, K)."""
        if self.N_w == 0 or B == 0:
            return torch.empty((0, self.K), dtype=torch.int64, device=self.device)
        u = torch.rand(B, dtype=torch.float64, device=self.device, generator=generator)
        val = torch.minimum(u * self.N_w_f, self.N_w_prev)
        e0 = torch.searchsorted(self.P_start, val, side="right") - 1
        e0 = torch.clamp(e0, 0, self.E - 1)
        return self.walk_sampler.sample_walks(e0, k=0, S=1, generator=generator).squeeze(1)


class StratifiedWalkSampler:
    """
    Stratified sampler: B // 2 walks uniformly from S, B - B // 2 uniformly from M = W \\ S
    (uniform from W, rejecting walks in S).
    """

    def __init__(
        self,
        uniform_sampler: UniformWalkSampler,
        S_walks: torch.Tensor,
        label,
    ):
        self.uniform_sampler = uniform_sampler
        self.device = uniform_sampler.device
        self.K = uniform_sampler.K
        self.N_w = uniform_sampler.N_w
        self.S_walks = S_walks.to(self.device)
        self.n_S = int(self.S_walks.shape[0])
        self.n_M = self.N_w - self.n_S
        self.label_bool = torch.as_tensor(label, device=self.device) > 0

    def sample(self, B: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (walks_S, walks_M) with walks_S ~ Uniform(S) and walks_M ~ Uniform(M)."""
        n_S_draw = B // 2
        n_M_draw = B - n_S_draw

        if self.n_S > 0 and n_S_draw > 0:
            idx = torch.randint(0, self.n_S, (n_S_draw,), device=self.device, generator=generator)
            walks_S = self.S_walks[idx]
        else:
            walks_S = torch.empty((0, self.K), dtype=torch.int64, device=self.device)

        if self.n_M > 0 and n_M_draw > 0:
            p_M = max(float(self.n_M) / float(max(self.N_w, 1)), 1e-4)
            collected = []
            have = 0
            while have < n_M_draw:
                need = n_M_draw - have
                batch_n = max(int(math.ceil((need / p_M) * 1.15)) + 16, 64)
                cand = self.uniform_sampler.sample(batch_n, generator)
                in_S = self.label_bool[cand].any(dim=1)
                acc = cand[~in_S]
                if acc.shape[0] > 0:
                    take = min(acc.shape[0], need)
                    collected.append(acc[:take])
                    have += take
            walks_M = torch.cat(collected, dim=0)
        else:
            walks_M = torch.empty((0, self.K), dtype=torch.int64, device=self.device)

        return walks_S, walks_M


def plugin_axioms_from_values(
    g_S: torch.Tensor,
    g_M: torch.Tensor,
    eps: float = EPS,
) -> dict:
    """
    Compute plug-in estimators r1_hat, r2_hat, A1_hat, A2_hat, Sat_hat from walk truth tensors.
    An axiom with zero drawn walks is dropped from Sat_hat (mean of axiom truths present).
    """
    present = []
    if g_S.numel() > 0:
        r1_hat = ((1.0 - g_S) ** 2).mean().clamp_min(0.0)
        A1_hat = 1.0 - torch.sqrt(r1_hat + eps)
        present.append(A1_hat)
    else:
        r1_hat = None
        A1_hat = None

    if g_M.numel() > 0:
        r2_hat = (g_M ** 2).mean().clamp_min(0.0)
        A2_hat = 1.0 - torch.sqrt(r2_hat + eps)
        present.append(A2_hat)
    else:
        r2_hat = None
        A2_hat = None

    absent = (A1_hat is None) or (A2_hat is None)
    if len(present) == 2:
        Sat_hat = 0.5 * (present[0] + present[1])
    elif len(present) == 1:
        Sat_hat = present[0]
    else:
        Sat_hat = torch.tensor(float("nan"), dtype=g_S.dtype, device=g_S.device)

    return {
        "r1": r1_hat,
        "r2": r2_hat,
        "A1": A1_hat,
        "A2": A2_hat,
        "Sat": Sat_hat,
        "absent": absent,
    }


def sampled_axioms_from_encoder(
    model,
    X_graph: torch.Tensor,
    walks_S: torch.Tensor,
    walks_M: torch.Tensor,
    eps: float = EPS,
) -> dict:
    """
    Evaluate plug-in estimators encoding only the unique edges touched by walks_S and walks_M.
    `model` must expose `.encoder` (or `.encode_slice`) and `.W` (FormS).
    """
    K = model.W.K
    n_S = walks_S.shape[0]
    n_M = walks_M.shape[0]
    if n_S == 0 and n_M == 0:
        dev = X_graph.device if hasattr(X_graph, "device") else torch.device("cpu")
        return plugin_axioms_from_values(
            torch.empty(0, dtype=torch.float32, device=dev),
            torch.empty(0, dtype=torch.float32, device=dev),
            eps=eps,
        )

    parts = [w for w in (walks_S, walks_M) if w.shape[0] > 0]
    all_walks = torch.cat(parts, dim=0)
    uniq_edges, inv = torch.unique(all_walks, return_inverse=True)

    dev = uniq_edges.device
    if X_graph.device != dev:
        X_sub = X_graph[uniq_edges.cpu()].to(dev)
    else:
        X_sub = X_graph[uniq_edges]

    U_sub = model.encode_slice(X_sub)
    g_all = model.W.forward_indexed([U_sub] * K, [inv[:, k] for k in range(K)])
    g_S = g_all[:n_S]
    g_M = g_all[n_S:]
    return plugin_axioms_from_values(g_S, g_M, eps=eps)


@torch.no_grad()
def encode_all_stream(model, X: torch.Tensor, device: torch.device, chunk_size: int = 500_000) -> torch.Tensor:
    """Encode all rows of X (even if X is on CPU and device is CUDA) into (E, 8) on `device`."""
    E = X.shape[0]
    if E == 0:
        return torch.empty((0, 8), dtype=X.dtype, device=device)
    if X.device == device:
        return model.encode_all(X, chunk_size=chunk_size)
    out = torch.empty((E, 8), dtype=X.dtype, device=device)
    for s in range(0, E, chunk_size):
        e = min(s + chunk_size, E)
        out[s:e] = model.encode_slice(X[s:e].to(device))
    return out


@torch.no_grad()
def edge_scores(model, prefix, chunk_size: int = 250_000) -> torch.Tensor:
    """
    Per-edge exact p = 1 walk marginals of P on an edge prefix (`forward_backward`):
        score(e) = mean over k of M_k(e) / c_k(e) over positions with c_k(e) > 0 (0 if none).
    """
    if isinstance(prefix, dict):
        index = prefix["index"]
        X = prefix.get("X", None)
        U = prefix.get("U", None)
        counts = prefix.get("counts", None)
    else:
        index = prefix.index
        X = prefix.X
        U = prefix.U
        counts = prefix.counts

    if hasattr(model, "W") and hasattr(model, "encode_slice"):
        form_s = model.W
        encoder_model = model
    else:
        form_s = model
        encoder_model = None

    K = form_s.K
    E = index.E
    dev = index.device

    if E == 0:
        return torch.zeros(0, dtype=torch.float64, device=dev)

    if U is None:
        if encoder_model is not None:
            encoder_model.eval()
            U = encode_all_stream(encoder_model, X, dev)
        else:
            U = X.to(dev)

    _, marginals = forward_backward(form_s, U, index, chunk_size=chunk_size)
    if counts is None:
        counts = count_walks(index, K)

    pos_mask = counts > 0
    ratios = torch.zeros((K, E), dtype=torch.float64, device=dev)
    ratios[pos_mask] = marginals[pos_mask].to(torch.float64) / counts[pos_mask].to(torch.float64)
    n_pos = pos_mask.sum(dim=0)
    scores = torch.zeros(E, dtype=torch.float64, device=dev)
    has_pos = n_pos > 0
    scores[has_pos] = ratios[:, has_pos].sum(dim=0) / n_pos[has_pos].to(torch.float64)
    return scores
