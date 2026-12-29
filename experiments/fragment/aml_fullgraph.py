"""The exact quantifiers on the whole AML HI-Small graph (5,078,345 edges): time and memory of one value and of one value with gradient,
for temporal 3- and 5-walks inside a one-day window and without a window.

    clause    forall_2 (e1, ..., eK): L(e1) and L(eK) -> L(e2), L an MLP on the edge features (its evaluation is included)
    atomic    forall_1 (e1, ..., eK): W(e1, ..., eK), W a Form S predicate (chi = 4, q = 2, m = 2, d = 8) with its encoder
The walk counts are compared with those of the earlier scaling runs (experiments/g4a: counted with a different program).
Run: py -3.13 -X utf8 aml_fullgraph.py            (about 2 minutes on an RTX 4060 Laptop GPU)
"""
from __future__ import annotations

import json
import math
import pathlib
import statistics
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
from aml_sentences import CHUNK, _apply_phi_1, _apply_phi_adj_last_pm, _apply_phi_k, _build_T4_list, _trace_prod  # noqa: E402
from clause_walks import TemporalWalkIndex, clause_factors, count, neighbor_sum, walk_product_sum  # noqa: E402
from g4a2_common import WalkClassifier, load_aml_npz  # noqa: E402
from ref_g1_models import FormS  # noqa: E402

dev = torch.device("cuda")
KNOWN = {(3, "1440"): 48_137_379, (5, "1440"): 103_310_187, (3, "inf"): 1_015_012_274, (5, "inf"): 21_731_249_007}


def form_s_sum(W, U, index, K):
    T4 = _build_T4_list(W)
    ck = torch.is_grad_enabled()
    s = _apply_phi_1(T4[0].squeeze(2), U, CHUNK, ck)
    for k in range(1, K):
        s = neighbor_sum(s, index, "pred")
        if k < K - 1:
            s = _apply_phi_k(T4[k], s, U, CHUNK, ck)
    return _trace_prod(s, _apply_phi_adj_last_pm(T4[K - 1][: W.m], U, CHUNK, ck), CHUNK).double().sum()


def timed(f, params, reps=5, grads=(False, True)):
    out = {}
    for grad in grads:
        ts = []
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for r in range(reps + 1):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if grad:
                for q in params:
                    q.grad = None
                v = f()
                v.backward()
            else:
                with torch.no_grad():
                    v = f()
            torch.cuda.synchronize()
            if r:
                ts.append(time.perf_counter() - t0)
        out["value_grad" if grad else "value"] = dict(s=statistics.median(ts), gb=torch.cuda.max_memory_allocated() / 1e9)
    out["truth"] = float(v.detach())
    return out


def main():
    data = load_aml_npz()
    E = len(data["src"])
    X = torch.from_numpy(data["X_edge"]).to(dev, torch.float32)
    torch.manual_seed(0)
    L = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 1)).to(dev)
    rows, lines = [], []
    for D in (1440, math.inf):
        t0 = time.perf_counter()
        index = TemporalWalkIndex(data["src"], data["dst"], data["t"], D, device=dev)
        t_index = time.perf_counter() - t0
        for K in (3, 5):
            N = int(count(index, K))
            assert N == KNOWN[(K, str(D))], (N, K, D)
            C = WalkClassifier(feat_dim=X.shape[1], mode="exact", K=3)                  # its encoder is used for every K
            C.W = FormS(K=K, d=8, chi_list=[1] + [4] * K, q=2, m=2)
            C = C.to(dev)
            clause = lambda: 1 - torch.sqrt(walk_product_sum([f ** 2 for f in clause_factors(torch.sigmoid(L(X).squeeze(1)), {0, K - 1}, {1}, K)], index) / N)  # noqa: E731,B023
            atomic = lambda: form_s_sum(C.W, C.encode_all(X, chunk_size=500_000), index, K) / N  # noqa: E731,B023
            row = dict(K=K, D=str(D), edges=E, walks=N, index_s=t_index, clause=timed(clause, list(L.parameters())), atomic=timed(atomic, list(C.parameters())))
            rows.append(row)
            line = (f"K={K} D={D!s:>5} walks {N:>15,} index {t_index:.1f} s | clause value {row['clause']['value']['s']:.4f} s, with gradient "
                    f"{row['clause']['value_grad']['s']:.4f} s, {row['clause']['value_grad']['gb']:.2f} GB | atomic value {row['atomic']['value']['s']:.3f} s, "
                    f"with gradient {row['atomic']['value_grad']['s']:.3f} s, {row['atomic']['value_grad']['gb']:.2f} GB")
            print(line, flush=True)
            lines.append(line)
            del C
        del index
        torch.cuda.empty_cache()
    (HERE / "results_aml_fullgraph.json").write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), rows=rows), indent=1), encoding="utf-8", newline="\n")
    (HERE / "aml_fullgraph.out").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
