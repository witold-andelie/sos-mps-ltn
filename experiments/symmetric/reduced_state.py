"""Mean of (1 - G)^p of a Form S atom over all temporal walks with the reduced state: value, gradient, time, memory.

z = (upper triangle of the bond state sigma, accumulated loss l) is mapped linearly at every site, and 1 - G is linear in it, so (1 - G)^p needs only the
unique entries of the p-fold tensor power of z: C(r + p, p) numbers with r = chi (chi + 1) / 2, instead of 1 + chi^2 + ... + chi^(2p).
    first site   z_1 = (sigma_1, 1 - tr sigma_1)
    inner site   z_k = A_k z_{k-1}; A_k is applied to one index of the tensor after the other
    last site    1 - G = l_{K-1} + tr((1 - E_K) sigma_{K-1}), E_K the adjoint image of the readout projection
Both constructions use the same treatment of chunks: nothing inside a chunk is stored, the backward pass computes it again.

  python reduced_state.py test       small graphs against enumeration, CPU, float64
  python reduced_state.py            measurements on the GPU (../importance/DESIGN.md, part D)
"""
from __future__ import annotations

import itertools, json, math, pathlib, statistics, sys, time
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "experiments" / "fragment"), str(ROOT / "experiments" / "axw")]

import torch

from aml_walks import TemporalWalkIndex, _build_T4_list, _phi_1_chunk, _phi_adj_last_pm_chunk, _phi_k_chunk, neighbor_sum
from p2_walks import _phi2_1_chunk, _phi2_k_chunk


class _Chunked(torch.autograd.Function):
    """f(T, S[chunk], U[chunk]) for all chunks; S may be None."""

    @staticmethod
    def forward(ctx, f, size, T, S, U):
        ctx.f, ctx.size = f, size
        ctx.save_for_backward(T, S, U)
        out = None
        for a in range(0, U.shape[0], size):
            y = f(T, None if S is None else S[a:a + size], U[a:a + size])
            if out is None:
                out = torch.empty((U.shape[0], *y.shape[1:]), dtype=y.dtype, device=y.device)
            out[a:a + size] = y
        return out

    @staticmethod
    def backward(ctx, g):
        T, S, U = ctx.saved_tensors
        gT, gU, gS = torch.zeros_like(T), torch.empty_like(U), None if S is None else torch.empty_like(S)
        for a in range(0, U.shape[0], ctx.size):
            part = [T.detach().requires_grad_(), U[a:a + ctx.size].detach().requires_grad_()]
            if S is not None:
                part.append(S[a:a + ctx.size].detach().requires_grad_())
            with torch.enable_grad():
                y = ctx.f(part[0], part[2] if S is not None else None, part[1])
            got = torch.autograd.grad(y, part, g[a:a + ctx.size])
            gT += got[0]
            gU[a:a + ctx.size] = got[1]
            if S is not None:
                gS[a:a + ctx.size] = got[2]
        return None, None, gT, gS, gU


def chunked(f, size, T, S, U):
    return _Chunked.apply(f, size, T, S, U)


class Packing:
    """Unique entries of a symmetric tensor with p indices of size n."""
    def __init__(self, n, p, device):
        tuples = list(itertools.combinations_with_replacement(range(n), p))
        where = {t: i for i, t in enumerate(tuples)}
        self.n, self.p, self.size = n, p, len(tuples)
        self.index = torch.tensor(tuples, device=device).T                                                              # p x size
        self.full = torch.tensor([where[tuple(sorted(t))] for t in itertools.product(range(n), repeat=p)], device=device)
        self.unique = torch.tensor([sum(i * n ** (p - 1 - j) for j, i in enumerate(t)) for t in tuples], device=device)
        self.times = torch.tensor([math.factorial(p) / math.prod(math.factorial(c) for c in Counter(t).values()) for t in tuples], dtype=torch.float64, device=device)

    def power(self, z):
        """Unique entries of the p-fold tensor power of the rows of z."""
        y = z[:, self.index[0]]
        for i in self.index[1:]:
            y = y * z[:, i]
        return y

    def apply(self, A, s):
        """A applied to every index of the symmetric tensors with unique entries s."""
        t = s[:, self.full]
        for _ in range(self.p):
            t = torch.bmm(A, t.reshape(t.shape[0], self.n, -1)).transpose(1, 2)
        return t.reshape(t.shape[0], -1)[:, self.unique]


def reduced(W, U, index, p, size):
    """Sum over all walks of (1 - G)^p."""
    T, K, m = _build_T4_list(W), W.K, W.m
    assert K >= 2 and len(set(W.chi_list[1:])) == 1
    chi = W.chi_list[1]
    i, j = torch.triu_indices(chi, chi, device=U.device)
    diagonal = (i == j).to(U.dtype)
    pack = Packing(len(i) + 1, p, U.device)
    times = pack.times.to(U.dtype)

    def first(T0, _, u):
        s = _phi_1_chunk(T0, u)
        return pack.power(torch.cat([s[:, i, j], 1 - s.diagonal(dim1=1, dim2=2).sum(1, keepdim=True)], 1))

    def inner(Tk, s, u):
        M = torch.einsum("ni,bqai->nbqa", u, Tk)
        P = torch.einsum("nbqa,ndqc->nbdac", M, M)
        block = P[:, i, j]                                                                                              # n, new pair, a, c
        block = block[:, :, i, j] + block[:, :, j, i] * (1 - diagonal)
        loss = diagonal - (block * diagonal[None, :, None]).sum(1)
        A = torch.cat([torch.cat([block, loss[:, None]], 1), torch.nn.functional.pad(block.new_ones(len(u), 1, 1), (0, 0, len(i), 0))], 2)
        return pack.apply(A, s)

    def last(Tk, s, u):
        E = _phi_adj_last_pm_chunk(Tk, u)
        g = torch.cat([(diagonal - E[:, i, j]) * (2 - diagonal), E.new_ones(len(u), 1)], 1)
        return (pack.power(g) * times * s).sum(1)

    s = chunked(first, size, T[0].squeeze(2), None, U)
    for k in range(1, K):
        s = neighbor_sum(s, index, "pred")
        s = chunked(inner, size, T[k], s, U) if k < K - 1 else chunked(last, size, T[k][:m], s, U)
    return s.double().sum(), pack.size


def direct(W, U, index, p, size, N):
    """The same sum by the construction of the paper, with the full tensor powers: N - 2 sum G + sum G^2 for p = 2, N - sum G for p = 1."""
    T, K, m = _build_T4_list(W), W.K, W.m
    def copies(first, inner, last):
        s = chunked(first, size, T[0].squeeze(2), None, U)
        for k in range(1, K):
            s = neighbor_sum(s, index, "pred")
            s = chunked(inner, size, T[k], s, U) if k < K - 1 else chunked(last, size, T[k][:m] if p_now == 1 else T[k], s, U)
        return s.double().sum()
    p_now = 1
    one = copies(lambda t, _, u: _phi_1_chunk(t, u), _phi_k_chunk, lambda t, s, u: (s * _phi_adj_last_pm_chunk(t, u)).sum((1, 2)))
    if p == 1:
        return N - one
    p_now = 2
    def last2(t, s, u):
        d = torch.diagonal(_phi2_k_chunk(t, s, u), dim1=-2, dim2=-1).view(len(u), t.shape[0], t.shape[0])
        return d[:, :m, :m].sum((1, 2))
    return N - 2 * one + copies(lambda t, _, u: _phi2_1_chunk(t, u), _phi2_k_chunk, last2)


# --------------------------------------------------------------------------------------------------------------------------------------- tests
def test():
    import numpy as np
    from ref_g1_models import FormS
    torch.set_default_dtype(torch.float64)
    rng, rows = np.random.default_rng(5), []
    for case in range(48):
        K, chi, p, V, D = int(rng.integers(2, 6)), int(rng.choice([2, 3, 4])), 1 + case % 4, 5, int(rng.integers(8, 40))
        if p == 4 and chi == 4:
            chi = 3
        torch.manual_seed(case)
        W = FormS(K=K, d=8, chi_list=[1] + [chi] * K, q=2, m=int(rng.integers(1, chi)))
        while True:
            E = int(rng.integers(12, 26))
            src, dst, t = rng.integers(0, V, E), rng.integers(0, V, E), rng.integers(0, 60, E)
            walks = [(e,) for e in range(E)]
            for _ in range(K - 1):
                walks = [w + (f,) for w in walks for f in range(E) if dst[w[-1]] == src[f] and 0 < t[f] - t[w[-1]] <= D]
            if walks:
                break
        index, w = TemporalWalkIndex(src, dst, t, D), torch.as_tensor(np.array(walks))
        X = torch.randn(E, 8, requires_grad=True)
        leaves = [X, *W.parameters()]
        def grad(value):
            g = torch.autograd.grad(value, leaves)
            return torch.cat([x.reshape(-1) for x in g])
        unit = lambda: X / X.norm(dim=1, keepdim=True)  # noqa: E731
        G = W.forward_indexed([unit()] * K, [w[:, k] for k in range(K)])
        ref = (((1 - G) ** p).mean()) ** (1 / p); gref = grad(ref)
        out = {}
        s, size = reduced(W, unit(), index, p, 7)
        assert size == math.comb(chi * (chi + 1) // 2 + p, p)
        v = (s / len(walks)) ** (1 / p); out["reduced"] = (v, grad(v))
        if p <= 2:
            v = (direct(W, unit(), index, p, 7, float(len(walks))) / len(walks)) ** (1 / p); out["direct"] = (v, grad(v))
        for name, (v, g) in out.items():
            rows.append((name, K, chi, p, len(walks), abs(float(v.detach() - ref.detach())), float((g - gref).norm() / gref.norm())))
    for name in ("reduced", "direct"):
        r = [x for x in rows if x[0] == name]
        print(f"{name}: {len(r)} cases, K {min(x[1] for x in r)} to {max(x[1] for x in r)}, p up to {max(x[3] for x in r)}, walks {min(x[4] for x in r)} to {max(x[4] for x in r)}; "
              f"largest error of the value {max(x[5] for x in r):.1e}, relative error of the gradient {max(x[6] for x in r):.1e}")
    print("OK" if max(max(x[5], x[6]) for x in rows) < 1e-9 else "FAILED")


# -------------------------------------------------------------------------------------------------------------------------------- measurements
def main():
    from aml_sentences import CHUNK, D, K, dev, count, load_aml_npz, enumerate_walks                                     # changes the directory
    from g4a2_common import WalkClassifier
    data, out = load_aml_npz(), dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, chunk=CHUNK, rows=[])
    for E, jobs in ((data["n_train"], [("direct", 1), ("reduced", 1), ("reduced", 2)]),
                    (1_000_000, [("direct", 1), ("reduced", 1), ("direct", 2), ("reduced", 2), ("reduced", 3)])):
        index = TemporalWalkIndex(data["src"][:E], data["dst"][:E], data["t"][:E], D, device=dev)
        X = torch.from_numpy(data["X_edge"][:E]).to(dev, torch.float32)
        torch.manual_seed(0)
        C = WalkClassifier(feat_dim=X.shape[1], mode="exact", K=K).to(dev)
        used = [q for n, q in C.named_parameters() if not n.startswith("head")]
        N = float(count(index, K))
        ref = {}                                                                                                        # enumeration in float64, with gradient
        C.double()
        for p in {p for _, p in jobs}:
            total, grads, n = 0.0, [torch.zeros_like(q) for q in used], 0
            for w in enumerate_walks(index, K, chunk=100_000):
                for block in w.split(500_000):
                    edges, at = torch.unique(block, return_inverse=True)
                    G = C.W.forward_indexed([C.encode_slice(X[edges].double())] * K, [at[:, k] for k in range(K)])
                    s = ((1 - G) ** p).sum()
                    for a, b in zip(grads, torch.autograd.grad(s, used)):
                        a += b
                    total += float(s.detach()); n += len(block)
            assert n == N
            ref[p] = ((total / N) ** (1 / p), torch.cat([g.reshape(-1) for g in grads]) * (total / N) ** (1 / p - 1) / p / N)
        C.float()
        for name, p in jobs:
            size = CHUNK if p < 3 else CHUNK // 4
            def violation():
                U = C.encode_all(X, chunk_size=500_000)
                s = reduced(C.W, U, index, p, size)[0] if name == "reduced" else direct(C.W, U, index, p, size, N)
                return (s / N) ** (1 / p)
            def run(grad):
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); ts = []
                for r in range(6):
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    if grad:
                        v = violation(); g = torch.autograd.grad(v, used)
                    else:
                        with torch.no_grad():
                            v, g = violation(), None
                    torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
                return float(v.detach()), g, statistics.median(ts[1:]), torch.cuda.max_memory_allocated() / 1e9
            v, _, t_value, m_value = run(False)
            v2, g, t_grad, m_grad = run(True)
            g = torch.cat([x.reshape(-1).double() for x in g])
            row = dict(edges=E, walks=N, construction=name, p=p, state=math.comb(10 + p, p) if name == "reduced" else 16 ** p, value=1 - v, reference=1 - ref[p][0], error=abs(v - ref[p][0]),
                       gradient_error=float((g - ref[p][1]).norm() / ref[p][1].norm()), value_s=t_value, value_grad_s=t_grad, value_gb=m_value, value_grad_gb=m_grad)
            out["rows"].append(row)
            print({k: (f"{x:.4g}" if isinstance(x, float) else x) for k, x in row.items()}, flush=True)
            (HERE / "reduced_state.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        del index, X, C


if __name__ == "__main__":
    test() if sys.argv[1:] == ["test"] else main()
