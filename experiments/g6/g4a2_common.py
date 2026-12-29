import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import numpy as np

from aml_walks import TemporalWalkIndex, _neighbor_sum_raw, forward_backward
from ref_g1_models import FormS, normalize_rows
from aml_baselines import build_edge_features


K_DEFAULT = 3
D_DEFAULT = 1440.0


def set_all_seeds(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_aml_npz(cap: int | None = None):
    """Load prep/aml.npz with allow_pickle=False and optionally truncate to `cap` edges."""
    with np.load("prep/aml.npz", allow_pickle=False) as data:
        src = data["src"]
        dst = data["dst"]
        t = data["t"]
        amt_paid = data["amt_paid"]
        amt_recv = data["amt_recv"]
        cur_pay = data["cur_pay"]
        cur_recv = data["cur_recv"]
        fmt = data["fmt"]
        same_bank = data["same_bank"]
        label = data["label"]
        pat_type = data["pat_type"]
        cur_names = list(data["cur_names"])
        fmt_names = list(data["fmt_names"])
        pat_type_names = list(data["pat_type_names"])

    if cap is not None and cap < len(src):
        src = src[:cap].copy()
        dst = dst[:cap].copy()
        t = t[:cap].copy()
        amt_paid = amt_paid[:cap].copy()
        amt_recv = amt_recv[:cap].copy()
        cur_pay = cur_pay[:cap].copy()
        cur_recv = cur_recv[:cap].copy()
        fmt = fmt[:cap].copy()
        same_bank = same_bank[:cap].copy()
        label = label[:cap].copy()
        pat_type = pat_type[:cap].copy()

    E = len(src)
    n_train = int(0.6 * E)
    n_val = int(0.8 * E)

    X_edge = build_edge_features(
        src, dst, t, amt_paid, amt_recv, cur_pay, cur_recv, fmt, same_bank,
        len(cur_names), len(fmt_names), n_train,
    )
    del amt_paid, amt_recv, cur_pay, cur_recv, fmt, same_bank

    return {
        "E": E,
        "n_train": n_train,
        "n_val": n_val,
        "src": src,
        "dst": dst,
        "t": t,
        "label": label,
        "pat_type": pat_type,
        "cur_names": cur_names,
        "fmt_names": fmt_names,
        "pat_type_names": pat_type_names,
        "X_edge": X_edge,
    }


class WalkSampler:
    """
    Exact uniform sampler over temporal K-walks constrained to pass through edge e at position k.
    Supports both CPU (float64 tests) and CUDA (training/inference).
    """

    def __init__(self, index: TemporalWalkIndex, K: int = 3):
        self.index = index
        self.K = K
        self.E = index.E
        self.device = index.device

        if self.E == 0:
            self.counts = torch.zeros((K, 0), dtype=torch.float64, device=self.device)
            self.P_pred = []
            self.P_succ = []
            return

        fwd = [torch.ones(self.E, dtype=torch.float64, device=self.device)]
        for _ in range(1, K):
            s = _neighbor_sum_raw(
                fwd[-1], index.ord_dst, index.pred_lo, index.pred_hi, slice_cols=1
            )
            fwd.append(s)

        bwd = [None] * K
        bwd[K - 1] = torch.ones(self.E, dtype=torch.float64, device=self.device)
        for k in range(K - 2, -1, -1):
            bwd[k] = _neighbor_sum_raw(
                bwd[k + 1], index.ord_src, index.succ_lo, index.succ_hi, slice_cols=1
            )

        counts = torch.empty((K, self.E), dtype=torch.float64, device=self.device)
        for k in range(K):
            counts[k] = fwd[k] * bwd[k]
        self.counts = counts

        # Prefix sums over sorted neighbor orders for non-trivial weighted steps:
        # P_pred[pos] is needed when stepping backward to pos >= 1 (weights fwd[pos]).
        # P_succ[pos] is needed when stepping forward to pos <= K - 2 (weights bwd[pos]).
        self.P_pred = [None] * K
        for pos in range(1, K - 1):
            P = torch.empty(self.E + 1, dtype=torch.float64, device=self.device)
            P[0] = 0.0
            torch.cumsum(fwd[pos][index.ord_dst], dim=0, out=P[1:])
            self.P_pred[pos] = P

        self.P_succ = [None] * K
        for pos in range(1, K - 1):
            P = torch.empty(self.E + 1, dtype=torch.float64, device=self.device)
            P[0] = 0.0
            torch.cumsum(bwd[pos][index.ord_src], dim=0, out=P[1:])
            self.P_succ[pos] = P

        del fwd, bwd

    def _sample_pred_step(
        self, cur: torch.Tensor, pos: int, generator: torch.Generator
    ) -> torch.Tensor:
        lo = self.index.pred_lo[cur]
        hi = self.index.pred_hi[cur]
        u = torch.rand(cur.shape[0], dtype=torch.float64, device=self.device, generator=generator)
        if pos == 0:
            deg = (hi - lo).to(torch.float64)
            offset = torch.floor(u * deg).to(torch.int64)
            offset = torch.minimum(offset, (hi - lo) - 1).clamp_min(0)
            return self.index.ord_dst[lo + offset]
        P = self.P_pred[pos]
        lo_p = P[lo]
        hi_p = P[hi]
        val = torch.minimum(lo_p + u * (hi_p - lo_p), torch.nextafter(hi_p, lo_p))
        j = torch.searchsorted(P, val, side="right") - 1
        j = torch.clamp(j, lo, hi - 1)
        return self.index.ord_dst[j]

    def _sample_succ_step(
        self, cur: torch.Tensor, pos: int, generator: torch.Generator
    ) -> torch.Tensor:
        lo = self.index.succ_lo[cur]
        hi = self.index.succ_hi[cur]
        u = torch.rand(cur.shape[0], dtype=torch.float64, device=self.device, generator=generator)
        if pos == self.K - 1:
            deg = (hi - lo).to(torch.float64)
            offset = torch.floor(u * deg).to(torch.int64)
            offset = torch.minimum(offset, (hi - lo) - 1).clamp_min(0)
            return self.index.ord_src[lo + offset]
        P = self.P_succ[pos]
        lo_p = P[lo]
        hi_p = P[hi]
        val = torch.minimum(lo_p + u * (hi_p - lo_p), torch.nextafter(hi_p, lo_p))
        j = torch.searchsorted(P, val, side="right") - 1
        j = torch.clamp(j, lo, hi - 1)
        return self.index.ord_src[j]

    def sample_walks(
        self, edge_ids: torch.Tensor, k: int, S: int, generator: torch.Generator
    ) -> torch.Tensor:
        """
        Sample S walks uniformly for each edge in `edge_ids` at 0-indexed position `k`.
        Caller must ensure counts[k, edge_ids] > 0.
        Returns int64 tensor of shape (len(edge_ids), S, K).
        """
        B = edge_ids.shape[0]
        if B == 0:
            return torch.empty((0, S, self.K), dtype=torch.int64, device=self.device)
        walks = torch.empty((B, S, self.K), dtype=torch.int64, device=self.device)
        walks[:, :, k] = edge_ids.unsqueeze(1).expand(B, S)

        for pos in range(k - 1, -1, -1):
            cur = walks[:, :, pos + 1].reshape(-1)
            chosen = self._sample_pred_step(cur, pos, generator)
            walks[:, :, pos] = chosen.view(B, S)

        for pos in range(k + 1, self.K):
            cur = walks[:, :, pos - 1].reshape(-1)
            chosen = self._sample_succ_step(cur, pos, generator)
            walks[:, :, pos] = chosen.view(B, S)

        return walks


class WalkClassifier(nn.Module):
    """
    Shared model architecture across exact, sampled, and norule modes.
    Encoder: MLP (feat_dim -> 32 ReLU -> 8) + L2 normalize.
    Walk predicate: FormS(K=3, d=8, chi_list=[1,4,4,4], q=2, m=2).
    Head: single linear layer on [x_e, a_1..a_3, b_1..b_3, n_1..n_3] (or [x_e, n_1..n_3] for norule).
    """

    def __init__(self, feat_dim: int, mode: str = "exact", K: int = 3):
        super().__init__()
        assert mode in ("exact", "sampled", "norule")
        self.feat_dim = feat_dim
        self.mode = mode
        self.K = K

        if mode != "norule":
            self.encoder = nn.Sequential(
                nn.Linear(feat_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 8),
            )
            self.W = FormS(K=K, d=8, chi_list=[1, 4, 4, 4], q=2, m=2)
            head_in = feat_dim + 3 * K
        else:
            self.encoder = None
            self.W = None
            head_in = feat_dim + K

        self.head = nn.Linear(head_in, 1)

    def encode_slice(self, x: torch.Tensor) -> torch.Tensor:
        return normalize_rows(self.encoder(x))

    def encode_all(self, X: torch.Tensor, chunk_size: int = 500_000) -> torch.Tensor:
        E = X.shape[0]
        if E <= chunk_size or not torch.is_grad_enabled():
            if E <= chunk_size:
                return self.encode_slice(X)
            out = torch.empty((E, 8), dtype=X.dtype, device=X.device)
            for s in range(0, E, chunk_size):
                e = min(s + chunk_size, E)
                out[s:e] = self.encode_slice(X[s:e])
            return out
        parts = []
        for s in range(0, E, chunk_size):
            e = min(s + chunk_size, E)
            parts.append(checkpoint(self.encode_slice, X[s:e], use_reentrant=False))
        return torch.cat(parts, dim=0)

    def ab_from_marginals(
        self, marginals_slice: torch.Tensor, c_slice: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        marginals_slice: (K, B) float32
        c_slice: (K, B) float32/float64
        Returns a: (B, K), b: (B, K) in float32.
        """
        M = marginals_slice.clamp_min(0.0)
        a = torch.log(1e-6 + M).T  # (B, K)
        c_t = c_slice.to(dtype=M.dtype).T  # (B, K)
        b = torch.zeros_like(a)
        mask = c_t > 0
        b[mask] = M.T[mask] / c_t[mask]
        return a, b

    def head_logits(
        self,
        x_slice: torch.Tensor,
        n_slice: torch.Tensor,
        a_slice: torch.Tensor | None = None,
        b_slice: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.mode == "norule":
            feat = torch.cat([x_slice, n_slice], dim=-1)
        else:
            feat = torch.cat([x_slice, a_slice, b_slice, n_slice], dim=-1)
        return self.head(feat).squeeze(-1)


def compute_sampled_ab_for_chunk(
    model: WalkClassifier,
    X_graph: torch.Tensor,
    target_ids: torch.Tensor,
    c_target: torch.Tensor,
    sampler: WalkSampler,
    S: int,
    walk_gen: torch.Generator,
    U_precomputed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute sampled a, b for `target_ids` (shape (B,)) on `X_graph`.
    If `U_precomputed` is None, only encodes the unique edges touched by the sampled walks
    (preserving gradients into `model.encoder`).
    """
    K = model.K
    B = target_ids.shape[0]
    device = X_graph.device
    dtype = X_graph.dtype

    walks_list = []
    act_masks = []
    for k in range(K):
        mask_k = c_target[k] > 0
        act_masks.append(mask_k)
        act_ids = target_ids[mask_k]
        walks_k = sampler.sample_walks(act_ids, k, S, walk_gen)  # (B_act, S, K)
        walks_list.append(walks_k)

    non_empty = [w.reshape(-1) for w in walks_list if w.numel() > 0]
    if not non_empty:
        a = torch.full((B, K), math.log(1e-6), dtype=dtype, device=device)
        b = torch.zeros((B, K), dtype=dtype, device=device)
        return a, b

    all_edges = torch.cat(non_empty)
    uniq_edges, inv = torch.unique(all_edges, return_inverse=True)
    if U_precomputed is not None:
        U_src = U_precomputed[uniq_edges]
    else:
        U_src = model.encode_slice(X_graph[uniq_edges])
    loc_walks = []
    offset = 0
    for w in walks_list:
        n_el = w.numel()
        if n_el == 0:
            loc_walks.append(w)
        else:
            loc_walks.append(inv[offset : offset + n_el].view_as(w))
            offset += n_el

    b_cols = []
    M_cols = []
    for k in range(K):
        b_col = torch.zeros(B, dtype=dtype, device=device)
        M_col = torch.zeros(B, dtype=dtype, device=device)
        w_k = loc_walks[k]
        if w_k.shape[0] > 0:
            w_flat = w_k.reshape(-1, K)
            g_vals = model.W.forward_indexed(
                [U_src] * K, [w_flat[:, j] for j in range(K)]
            )
            b_act = g_vals.view(w_k.shape[0], S).mean(dim=1).clamp_min(0.0)
            mask_k = act_masks[k]
            b_col[mask_k] = b_act
            M_col[mask_k] = b_act * c_target[k, mask_k].to(dtype=dtype)
        b_cols.append(b_col)
        M_cols.append(M_col)

    b = torch.stack(b_cols, dim=1)
    M = torch.stack(M_cols, dim=1)
    a = torch.log(1e-6 + M)
    return a, b


@torch.no_grad()
def predict_split_exact(
    model: WalkClassifier,
    X_graph: torch.Tensor,
    index: TemporalWalkIndex,
    c_split: torch.Tensor,
    n_split: torch.Tensor,
    split_start: int,
    split_end: int,
    batch_chunk: int = 250_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate model with exact forward_backward on `X_graph` for edges [split_start:split_end].
    Returns (probs, a_np, b_np).
    """
    model.eval()
    if model.mode == "norule":
        probs = np.empty(split_end - split_start, dtype=np.float32)
        for s in range(split_start, split_end, batch_chunk):
            e = min(s + batch_chunk, split_end)
            ls, le = s - split_start, e - split_start
            logits = model.head_logits(X_graph[s:e], n_split[ls:le])
            probs[ls:le] = torch.sigmoid(logits).cpu().numpy()
        return probs, None, None

    U = model.encode_all(X_graph)
    _, marginals = forward_backward(model.W, U, index)
    del U
    m_split = marginals[:, split_start:split_end]
    del marginals
    a, b = model.ab_from_marginals(m_split, c_split)
    del m_split

    B = split_end - split_start
    probs = np.empty(B, dtype=np.float32)
    for ls in range(0, B, batch_chunk):
        le = min(ls + batch_chunk, B)
        gs, ge = split_start + ls, split_start + le
        logits = model.head_logits(X_graph[gs:ge], n_split[ls:le], a[ls:le], b[ls:le])
        probs[ls:le] = torch.sigmoid(logits).cpu().numpy()

    a_np = a.cpu().numpy()
    b_np = b.cpu().numpy()
    del a, b
    return probs, a_np, b_np


@torch.no_grad()
def predict_split_sampled(
    model: WalkClassifier,
    X_graph: torch.Tensor,
    sampler: WalkSampler,
    c_split: torch.Tensor,
    n_split: torch.Tensor,
    split_start: int,
    split_end: int,
    S: int,
    walk_gen: torch.Generator,
    chunk_edges: int = 50_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate model with sampled walk estimator on `X_graph` for edges [split_start:split_end].
    Returns (probs, a_np, b_np).
    """
    model.eval()
    U_all = model.encode_all(X_graph)
    B = split_end - split_start
    K = model.K
    probs = np.empty(B, dtype=np.float32)
    a_np = np.empty((B, K), dtype=np.float32)
    b_np = np.empty((B, K), dtype=np.float32)
    device = X_graph.device

    for ls in range(0, B, chunk_edges):
        le = min(ls + chunk_edges, B)
        gs, ge = split_start + ls, split_start + le
        target_ids = torch.arange(gs, ge, dtype=torch.int64, device=device)
        a_c, b_c = compute_sampled_ab_for_chunk(
            model,
            X_graph,
            target_ids,
            c_split[:, ls:le],
            sampler,
            S,
            walk_gen,
            U_precomputed=U_all,
        )
        logits = model.head_logits(X_graph[gs:ge], n_split[ls:le], a_c, b_c)
        probs[ls:le] = torch.sigmoid(logits).cpu().numpy()
        a_np[ls:le] = a_c.cpu().numpy()
        b_np[ls:le] = b_c.cpu().numpy()

    del U_all
    return probs, a_np, b_np
