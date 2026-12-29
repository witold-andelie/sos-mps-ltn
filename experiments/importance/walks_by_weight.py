"""Temporal walks drawn with probability proportional to a product of one nonnegative weight per position.

The recursion that sums such a product over all walks also gives the probabilities of the draws: with v_1 = g_1 and v_k(e) = g_k(e) * (sum of v_{k-1} over the
predecessors of e), the last edge is drawn in proportion to v_K and, going backward, every predecessor in proportion to v_{k-1}. A walk w then has the
probability g_1(w_1) ... g_K(w_K) / Z, where Z is the sum over all walks. One refresh costs one forward pass without gradient; a draw costs K binary searches.
"""
import torch


class WalksByWeight:
    def __init__(self, index, K):
        self.index, self.K, self.Z = index, K, None

    def _prefix(self, v):
        c = torch.zeros(v.numel() + 1, dtype=torch.float64, device=v.device)
        torch.cumsum(v, 0, out=c[1:])
        return c                                                # sorted up to rounding errors of the parallel scan, which only move a draw between edges of negligible weight

    @torch.no_grad()
    def refresh(self, g):
        """g: list of K weight vectors, one entry per edge, nonnegative."""
        ix, self.g, self.C = self.index, [x.double() for x in g], []
        v = self.g[0]
        for k in range(1, self.K):
            c = self._prefix(v[ix.ord_dst])
            self.C.append(c)
            v = self.g[k] * (c[ix.pred_hi] - c[ix.pred_lo]).clamp_min(0)
        self.last = self._prefix(v)
        self.Z = float(self.last[-1])
        return self.Z

    @torch.no_grad()
    def sample(self, n, gen):
        ix, dev = self.index, self.last.device
        r = lambda: torch.rand(n, dtype=torch.float64, device=dev, generator=gen)  # noqa: E731
        e = (torch.searchsorted(self.last, r() * self.last[-1], right=True) - 1).clamp_(0, ix.E - 1)
        walk = [e]
        for k in range(self.K - 2, -1, -1):
            c, lo, hi = self.C[k], ix.pred_lo[e], ix.pred_hi[e]
            a, b = c[lo], c[hi]
            j = torch.searchsorted(c, a + r() * (b - a), right=True) - 1
            e = ix.ord_dst[torch.maximum(torch.minimum(j, hi - 1), lo)]
            walk.append(e)
        return torch.stack(walk[::-1], 1)

    @torch.no_grad()
    def probability(self, w):
        q = self.g[0][w[:, 0]]
        for k in range(1, self.K):
            q = q * self.g[k][w[:, k]]
        return q / self.last[-1]
