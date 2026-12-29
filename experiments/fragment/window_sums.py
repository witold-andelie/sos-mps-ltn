"""Window sums of the walk recursion without a subtraction.

The recursion over temporal walks needs, for every edge e, the sum of v over the predecessors of e. With the edges sorted, these are the entries lo[e] to
hi[e] - 1 of one vector, and the programs of this repository take the difference of two prefix sums. The difference has an absolute error of the order of
the rounding error of the largest prefix sum. If all summands are nonnegative, as for violations and their gradients, the sum can be formed from additions
only: with j the highest bit in which lo and hi - 1 differ, the window is the end of one block of length 2^j and the beginning of the next one, and both
parts are partial sums within blocks. That takes about log2(number of edges) times the additions and has a small relative error for every window.

walk_sum(f, index) returns the same sum over all walks as clause_walks.walk_product_sum, with gradients.
"""
from __future__ import annotations

import torch


class Windows:
    """The windows [lo, hi) of one direction, sorted by level once; `order` sorts the edges."""

    def __init__(self, order, lo, hi):
        self.order, self.lo, self.n = order, lo, lo.numel()
        last, length = hi - 1, hi - lo
        self.single = torch.nonzero(length == 1).squeeze(1)
        two = length > 1
        level = torch.full_like(lo, -1)
        level[two] = torch.frexp((lo[two] ^ last[two]).double())[1].long() - 1
        self.levels = []
        for j in torch.unique(level[two]).tolist():
            at = torch.nonzero(level == j).squeeze(1)
            size = 2 ** j
            a, b = lo[at], last[at]
            assert bool((torch.div(a, 2 * size, rounding_mode="floor") == torch.div(b, 2 * size, rounding_mode="floor")).all())
            self.levels.append((size, at, a, b - size))

    def sum(self, x):
        v = x[self.order]
        out = torch.zeros_like(v)
        out[self.single] = v[self.lo[self.single]]
        for size, at, a, b in self.levels:
            blocks = torch.nn.functional.pad(v, (0, -v.numel() % (2 * size))).view(-1, 2, size)
            ends = blocks[:, 0].flip(1).cumsum(1).flip(1)            # from an entry of the left block to its end
            starts = blocks[:, 1].cumsum(1)                          # from the beginning of the right block to an entry
            block, within = torch.div(a, 2 * size, rounding_mode="floor"), a % (2 * size)
            out[at] = ends[block, within] + starts[block, b % (2 * size)]
        return out


class _Sum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, there, back):
        ctx.back = back
        return there.sum(x)

    @staticmethod
    def backward(ctx, g):
        return ctx.back.sum(g), None, None                           # the edges whose window contains e are the successors of e


def windows(index):
    """Windows of the predecessors and of the successors; computed once per index."""
    if not hasattr(index, "_windows"):
        index._windows = (Windows(index.ord_dst, index.pred_lo, index.pred_hi), Windows(index.ord_src, index.succ_lo, index.succ_hi))
    return index._windows


def walk_sum(f, index):
    pred, succ = windows(index)
    v = f[0].double()
    for fk in f[1:]:
        v = fk * _Sum.apply(v, pred, succ)
    return v.sum()
