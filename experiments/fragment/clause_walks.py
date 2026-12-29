"""Exact quantification of clauses over unary predicates on all temporal K-walks of a large graph.

For a clause  (A_1(x_1) and ... ) -> (... or B_k(x_k) or ...)  in product Real Logic, 1 - t(e_1, ..., e_K) = prod_k f_k(e_k), where
f_k is the truth value of the negated literal at position k (1 when the position has no literal). For any real p >= 1
    sum over all walks of (1 - t)^p = sum over walks of prod_k f_k(e_k)^p,
one scalar per edge and position: v_1 = f_1^p, v_k(e) = f_k(e)^p * sum over predecessors e' of v_{k-1}(e').
The predecessor sums are the float64 prefix-sum differences of experiments/axw/aml_walks.py, so one evaluation costs K - 1 prefix
sums over the edges, whatever the number of walks.
"""
from __future__ import annotations

import pathlib
import sys

import torch

AXW = pathlib.Path(__file__).resolve().parents[1] / "axw"
if str(AXW) not in sys.path:
    sys.path.insert(0, str(AXW))

from aml_walks import TemporalWalkIndex, neighbor_sum  # noqa: E402


def walk_product_sum(f, index: TemporalWalkIndex):
    """Sum over all temporal walks (e_1, ..., e_K) of f[0](e_1) ... f[K-1](e_K); f is a list of K vectors of length E."""
    v = f[0]
    for fk in f[1:]:
        v = fk * neighbor_sum(v, index, "pred")
    return v.double().sum()


def count(index: TemporalWalkIndex, K: int):
    one = torch.ones(index.E, dtype=torch.float64, device=index.device)
    return walk_product_sum([one] * K, index)


def clause_factors(truth, antecedent, consequent, K):
    """Violation factors: truth values at antecedent positions, 1 - truth at consequent positions, 1 elsewhere."""
    one = torch.ones_like(truth)
    return [truth if k in antecedent else (1 - truth) if k in consequent else one for k in range(K)]


def enumerate_walks(index: TemporalWalkIndex, K: int, chunk: int = 2_000_000):
    """Yield blocks (n, K) of edge indices that together list every temporal K-walk once (reference computations only)."""
    E, dev = index.E, index.device
    for s in range(0, E, chunk):
        walks = torch.arange(s, min(s + chunk, E), device=dev).unsqueeze(1)
        for _ in range(K - 1):
            cur = walks[:, -1]
            lo, deg = index.succ_lo[cur], index.succ_hi[cur] - index.succ_lo[cur]
            total = int(deg.sum())
            if total == 0:
                walks = walks[:0]
                break
            row = torch.repeat_interleave(torch.arange(walks.shape[0], device=dev), deg)
            off = torch.arange(total, device=dev) - torch.repeat_interleave(torch.cumsum(deg, 0) - deg, deg)
            walks = torch.cat([walks[row], index.ord_src[lo[row] + off].unsqueeze(1)], dim=1)
        if walks.shape[0] and walks.shape[1] == K:
            yield walks
