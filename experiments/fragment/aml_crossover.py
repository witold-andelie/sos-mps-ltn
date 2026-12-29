"""Exact values by the recursion and by enumeration of every walk: time and memory of one value with gradient against the number of walks.

AML training graph (3,047,007 edges), temporal K-walks, windows from one hour to unbounded.
    clause    forall_2 (e1, ..., eK): L(e1) and L(eK) -> L(e2), L an MLP on the edge features     (K = 3 and K = 5)
    atomic    forall_1 (e1, e2, e3): W(e1, e2, e3), W the ternary Form S predicate with its encoder
Enumeration uses the same networks and a list of all walks that is built once and kept on the GPU as 32-bit indices (at most 3 GB); its
construction is not counted. The gradient is accumulated over blocks of walks, so the memory does not grow with the number of walks beyond
the list. Larger sets are enumerated anew at every evaluation ("on the fly"), once, and only up to 1e9 walks.
Run: py -3.13 -X utf8 aml_crossover.py            (about 10 minutes on an RTX 4060 Laptop GPU)
"""
from __future__ import annotations

import json
import math
import pathlib
import statistics
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
from aml_sentences import AXW, Nets, one_copy  # noqa: E402  (changes the working directory to experiments/axw)
from clause_walks import TemporalWalkIndex, clause_factors, count, enumerate_walks, walk_product_sum  # noqa: E402
from g4a2_common import load_aml_npz  # noqa: E402

dev = torch.device("cuda")
LIST_LIMIT = 3e9


def clock(f, reps):
    ts = []
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for r in range(reps + (reps > 1)):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        val = f()
        torch.cuda.synchronize()
        if r or reps == 1:
            ts.append(time.perf_counter() - t0)
    return val, statistics.median(ts), torch.cuda.max_memory_allocated() / 1e9


def main():
    data = load_aml_npz()
    n = data["n_train"]
    X = torch.from_numpy(data["X_edge"][:n]).to(dev, torch.float32)
    torch.manual_seed(0)
    nets = Nets(X.shape[1]).to(dev)
    out = dict(gpu=torch.cuda.get_device_name(0), edges=n, rows=[])
    lines = []

    def say(s):
        print(s, flush=True)
        lines.append(s)

    def enum_clause(blocks, K):
        nets.zero_grad(set_to_none=True)
        a = nets.unary(X)
        leaf = a.detach().requires_grad_(True)
        s = torch.zeros((), dtype=torch.float64, device=dev)
        N = 0
        for w in blocks():
            for b in w.split(5_000_000):
                part = ((leaf[b[:, 0].long()] * (1 - leaf[b[:, 1].long()]) * leaf[b[:, K - 1].long()]) ** 2).double().sum()
                part.backward()
                s += part.detach()
                N += b.shape[0]
        m = torch.sqrt(s / N)
        a.backward(-leaf.grad / (2 * m * N))
        return float(1 - m), N

    def rec_clause(index, K, N):
        nets.zero_grad(set_to_none=True)
        t = 1 - torch.sqrt(walk_product_sum([f ** 2 for f in clause_factors(nets.unary(X), {0, K - 1}, {1}, K)], index) / N)
        t.backward()
        return float(t.detach())

    def enum_atomic(blocks):
        nets.zero_grad(set_to_none=True)
        U = nets.embed(X)
        leaf = U.detach().requires_grad_(True)
        s, N = 0.0, 0
        for w in blocks():
            for b in w.split(1_000_000):
                b = b.long()
                part = nets.C.W.forward_indexed([leaf] * 3, [b[:, k] for k in range(3)]).double().sum()
                part.backward()
                s += float(part.detach())
                N += b.shape[0]
        for q in nets.C.W.parameters():
            q.grad /= N
        U.backward(leaf.grad / N)
        return s / N, N

    def rec_atomic(index, N):
        nets.zero_grad(set_to_none=True)
        t = one_copy(nets.C.W, nets.embed(X), index) / N
        t.backward()
        return float(t.detach())

    for K, windows in ((3, (60, 360, 1440, 4320, 10080, math.inf)), (5, (1440, 10080, math.inf))):
        for D in windows:
            index = TemporalWalkIndex(data["src"][:n], data["dst"][:n], data["t"][:n], D, device=dev)
            N = int(count(index, K))
            row = dict(K=K, D=str(D), walks=N)
            v, t, g = clock(lambda: rec_clause(index, K, N), 5)
            grad_rec = [q.grad.clone() for q in nets.L.parameters()]
            row["clause_recursion"] = dict(value=v, s=t, gb=g)
            stored = 4.0 * K * N <= LIST_LIMIT
            walks = torch.cat([w.to(torch.int32) for w in enumerate_walks(index, K)]) if stored else None
            blocks = (lambda: [walks]) if stored else (lambda: enumerate_walks(index, K, chunk=20_000))
            if stored or N <= 1e9:
                (ve, Ne), te, ge = clock(lambda: enum_clause(blocks, K), 5 if stored else 1)
                assert Ne == N, (Ne, N)
                dg = max(float((q.grad - r).abs().max() / r.abs().max()) for q, r in zip(nets.L.parameters(), grad_rec))
                row["clause_enumeration"] = dict(value=ve, s=te, gb=ge, stored=stored, rel_grad_diff=dg)
            if K == 3:
                v2, t2, g2 = clock(lambda: rec_atomic(index, N), 3)
                row["atomic_recursion"] = dict(value=v2, s=t2, gb=g2)
                if N <= 3e7:
                    (ve2, _), te2, ge2 = clock(lambda: enum_atomic(blocks), 1)
                    row["atomic_enumeration"] = dict(value=ve2, s=te2, gb=ge2)
            out["rows"].append(row)
            say(f"K={K} D={D!s:>6} walks {N:>15,} | " + " | ".join(
                f"{k} {r['s']:.4f} s {r['gb']:.2f} GB value {r['value']:.8f}" + (f" ({'list' if r['stored'] else 'on the fly'}, grad diff {r['rel_grad_diff']:.1e})" if "stored" in r else "")
                for k, r in row.items() if isinstance(r, dict)))
            (HERE / "results_aml_crossover.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
            del walks, index
            torch.cuda.empty_cache()
    (HERE / "aml_crossover.out").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
