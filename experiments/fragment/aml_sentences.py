"""Compositional sentences on all temporal 3-walks of the AML training graph: exact values, cost of one exact evaluation, and
comparison with an enumeration of every walk.

L is an MLP on the edge features (unary predicate), W the ternary Form S predicate of the AML experiments with its own encoder.
    clause       forall_p (e1, e2, e3): L(e1) and L(e3) -> L(e2)              p = 2 and p = 6, scalar recursion
    atomic p     forall_p (e1, e2, e3): W(e1, e2, e3)                         one-copy (p = 1), one- and two-copy (p = 2)
    mixed p      forall_p (e1, e2, e3): L(e1) and L(e3) -> W(e1, e2, e3)      the same recursions with weights
    nested       forall_2 e1 with a continuation: L(e1) -> exists_1 (e2, e3): W(e1, e2, e3)      backward recursion
All parameters are at their random initial values: the cost does not depend on them. p = 2 with the two-copy state does not fit on
the 8 GB GPU for the whole graph, so these two rows use the first 1,000,000 edges.
Run:  python aml_sentences.py            (about 5 minutes on an RTX 4060 Laptop GPU)
"""
from __future__ import annotations

import json
import os
import pathlib
import statistics
import time

import torch

from clause_walks import AXW, TemporalWalkIndex, clause_factors, count, enumerate_walks, neighbor_sum, walk_product_sum

HERE = pathlib.Path(__file__).resolve().parent
os.chdir(AXW)
from aml_walks import _apply_phi_1, _apply_phi_adj_k, _apply_phi_adj_last_pm, _apply_phi_k, _build_T4_list, _trace_prod  # noqa: E402
from g4a2_common import WalkClassifier, load_aml_npz  # noqa: E402
from p2_walks import _apply_phi2_1, _apply_phi2_k, _apply_phi2_last_readout  # noqa: E402

K, D = 3, 1440.0
CHUNK = 100_000
dev = torch.device("cuda")


def one_copy(W, U, index, w=None):
    """Sum over walks of prod_k w_k(e_k) G(walk); the weight of a position multiplies the state before its (linear) site map."""
    T4 = _build_T4_list(W)
    ck = torch.is_grad_enabled()
    s = _apply_phi_1(T4[0].squeeze(2), U, CHUNK, ck)
    if w is not None:
        s = s * w[0].view(-1, 1, 1)
    for k in range(1, K):
        s = neighbor_sum(s, index, "pred")
        if w is not None:
            s = s * w[k].view(-1, 1, 1)
        if k < K - 1:
            s = _apply_phi_k(T4[k], s, U, CHUNK, ck)
    return _trace_prod(s, _apply_phi_adj_last_pm(T4[K - 1][: W.m], U, CHUNK, ck), CHUNK).double().sum()


def two_copy(W, U, index, w=None):
    """Sum over walks of prod_k w_k(e_k) G(walk)^2."""
    T4 = _build_T4_list(W)
    ck = torch.is_grad_enabled()
    s = _apply_phi2_1(T4[0].squeeze(2), U, CHUNK, ck)
    if w is not None:
        s = s * w[0].view(-1, 1, 1)
    for k in range(1, K):
        s = neighbor_sum(s, index, "pred")
        if w is not None:
            s = s * w[k].view(-1, 1, 1)
        if k < K - 1:
            s = _apply_phi2_k(T4[k], s, U, CHUNK, ck)
    return _apply_phi2_last_readout(T4[K - 1], s, U, W.m, CHUNK, ck).double()


def first_marginal(W, U, index):
    """For every edge e the sum of G over the walks that start with e (backward recursion)."""
    T4 = _build_T4_list(W)
    ck = torch.is_grad_enabled()
    b = neighbor_sum(_apply_phi_adj_last_pm(T4[K - 1][: W.m], U, CHUNK, ck), index, "succ")
    for k in range(K - 2, 0, -1):
        b = neighbor_sum(_apply_phi_adj_k(T4[k], b, U, CHUNK, ck), index, "succ")
    return _trace_prod(_apply_phi_1(T4[0].squeeze(2), U, CHUNK, ck), b, CHUNK)


class Nets(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.L = torch.nn.Sequential(torch.nn.Linear(d, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
        self.C = WalkClassifier(feat_dim=d, mode="exact", K=K)

    def unary(self, X):
        return torch.sigmoid(self.L(X).squeeze(1))

    def embed(self, X):
        return self.C.encode_all(X, chunk_size=500_000)


def sentences(nets, X, index, N, starts):
    """name -> function returning the truth value (a scalar tensor)."""
    ante = lambda a: [a, torch.ones_like(a), a]

    def clause(p):
        a = nets.unary(X)
        return 1 - (walk_product_sum([f ** p for f in clause_factors(a, {0, 2}, {1}, K)], index) / N) ** (1 / p)

    def atomic1():
        return one_copy(nets.C.W, nets.embed(X), index) / N

    def mixed1():
        a, U = nets.unary(X), nets.embed(X)
        return 1 - (walk_product_sum(ante(a), index) - one_copy(nets.C.W, U, index, ante(a))) / N

    def atomic2():
        U = nets.embed(X)
        return 1 - torch.sqrt((N - 2 * one_copy(nets.C.W, U, index) + two_copy(nets.C.W, U, index)) / N)

    def mixed2():
        a, U = nets.unary(X) ** 2, nets.embed(X)
        w = ante(a)
        return 1 - torch.sqrt((walk_product_sum(w, index) - 2 * one_copy(nets.C.W, U, index, w) + two_copy(nets.C.W, U, index, w)) / N)

    def nested():
        a, U = nets.unary(X), nets.embed(X)
        psi = first_marginal(nets.C.W, U, index)[starts] / c1[starts]
        return 1 - ((a[starts] * (1 - psi)) ** 2).double().mean().sqrt()

    c1 = succ_counts(index).float()
    return {"clause p=2": lambda: clause(2.0), "clause p=6": lambda: clause(6.0), "atomic p=1": atomic1, "mixed p=1": mixed1,
            "nested": nested, "atomic p=2": atomic2, "mixed p=2": mixed2}


def succ_counts(index):
    c = torch.ones(index.E, dtype=torch.float64, device=dev)
    for _ in range(K - 1):
        c = neighbor_sum(c, index, "succ")
    return c


@torch.no_grad()
def reference(nets, X, index, starts):
    """The same truth values by enumerating every walk; float64 throughout."""
    L64, C64 = nets.L.double(), nets.C.double()
    a = torch.cat([torch.sigmoid(L64(x.double()).squeeze(1)) for x in X.split(500_000)])
    U = torch.cat([C64.encode_slice(x.double()) for x in X.split(500_000)])
    s = {k: 0.0 for k in ("n", "c2", "c6", "g1", "m1", "g2", "m2")}
    per_start, cnt = torch.zeros_like(a), torch.zeros_like(a)
    for w in enumerate_walks(index, K, chunk=100_000):
        for block in w.split(1_000_000):
            e1, e2, e3 = block.unbind(1)
            uniq, inv = torch.unique(block, return_inverse=True)
            G = C64.W.forward_indexed([U[uniq]] * K, [inv[:, k] for k in range(K)])
            v = a[e1] * a[e3] * (1 - a[e2])
            an = a[e1] * a[e3]
            for k, x in (("c2", v ** 2), ("c6", v ** 6), ("g1", 1 - G), ("m1", an * (1 - G)), ("g2", (1 - G) ** 2), ("m2", (an * (1 - G)) ** 2)):
                s[k] += float(x.sum())
            s["n"] += block.shape[0]
            per_start.index_add_(0, e1, G)
            cnt.index_add_(0, e1, torch.ones_like(G))
    n = s["n"]
    psi = per_start[starts] / cnt[starts]
    out = {"clause p=2": 1 - (s["c2"] / n) ** 0.5, "clause p=6": 1 - (s["c6"] / n) ** (1 / 6), "atomic p=1": 1 - s["g1"] / n,
           "mixed p=1": 1 - s["m1"] / n, "atomic p=2": 1 - (s["g2"] / n) ** 0.5, "mixed p=2": 1 - (s["m2"] / n) ** 0.5,
           "nested": 1 - float(((a[starts] * (1 - psi)) ** 2).mean().sqrt())}
    nets.L.float(), nets.C.float()
    return out, n


def timed(f, reps, grad, nets):
    ts = []
    torch.cuda.reset_peak_memory_stats()
    for r in range(reps + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if grad:
            nets.zero_grad(set_to_none=True)
            f().backward()
        else:
            with torch.no_grad():
                f()
        torch.cuda.synchronize()
        if r:
            ts.append(time.perf_counter() - t0)
    return statistics.median(ts), torch.cuda.max_memory_allocated() / 1e9


def main():
    data = load_aml_npz()
    n_train = data["n_train"]
    out = {"gpu": torch.cuda.get_device_name(0), "K": K, "D_minutes": D, "graphs": {}}
    lines = []

    def say(s):
        print(s, flush=True)
        lines.append(s)

    for E, names in ((n_train, ["clause p=2", "clause p=6", "atomic p=1", "mixed p=1", "nested"]),
                     (1_000_000, ["clause p=2", "atomic p=1", "mixed p=1", "atomic p=2", "mixed p=2"])):
        index = TemporalWalkIndex(data["src"][:E], data["dst"][:E], data["t"][:E], D, device=dev)
        X = torch.from_numpy(data["X_edge"][:E]).to(dev, torch.float32)
        torch.manual_seed(0)
        nets = Nets(X.shape[1]).to(dev)
        N = float(count(index, K))
        starts = torch.nonzero(succ_counts(index) > 0).squeeze(1)
        f = sentences(nets, X, index, N, starts)
        ref, n_enum = reference(nets, X, index, starts)
        say(f"E = {E:,}  N_w = {N:,.0f} (enumerated {n_enum:,})  edges that start a walk {starts.numel():,}")
        rows = {}
        for name in names:
            with torch.no_grad():
                val = float(f[name]())
            reps = 3 if "p=2" in name and "clause" not in name else 7
            tv, mv = timed(f[name], reps, False, nets)
            tg, mg = timed(f[name], reps, True, nets)
            rows[name] = dict(value=val, reference=ref[name], abs_diff=abs(val - ref[name]), value_s=tv, value_grad_s=tg, peak_gb=mg)
            say(f"  {name:11s} value {val:.8f}  |diff to enumeration| {abs(val - ref[name]):.1e}  value {tv:.4f} s  value+gradient {tg:.4f} s  "
                f"peak {mg:.2f} GB")
            torch.cuda.empty_cache()
        out["graphs"][str(E)] = dict(N_w=N, n_enumerated=n_enum, n_starts=int(starts.numel()), sentences=rows)
        del index, X, nets, f
        torch.cuda.empty_cache()
    (HERE / "results_aml_sentences.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    (HERE / "aml_sentences.out").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
