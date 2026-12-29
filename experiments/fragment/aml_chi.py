"""Cost of the exact quantifier of a Form S atom (p = 1) on the whole AML HI-Small graph against the bond dimension chi and the length K.

    forall_1 (e1, ..., eK): W(e1, ..., eK), W a Form S predicate (q = 2, m = 2, d = 8) with its encoder, window 1,440 minutes, float32.
Seconds are medians of 3 repetitions after one warm-up. "out of memory": more than the 8 GB of the GPU.
Run: py -3.13 -X utf8 aml_chi.py            (about 10 minutes on an RTX 4060 Laptop GPU)
"""
from __future__ import annotations

import json
import pathlib

import torch

HERE = pathlib.Path(__file__).resolve().parent
from aml_fullgraph import FormS, KNOWN, TemporalWalkIndex, WalkClassifier, count, form_s_sum, load_aml_npz, timed  # noqa: E402

dev = torch.device("cuda")


def main():
    torch.cuda.set_per_process_memory_fraction(0.93)          # no paging into system memory: a run either fits or fails
    data = load_aml_npz()
    X = torch.from_numpy(data["X_edge"]).to(dev, torch.float32)
    index = TemporalWalkIndex(data["src"], data["dst"], data["t"], 1440, device=dev)
    rows, lines = [], []
    for K in (3, 5):
        N = int(count(index, K))
        assert N == KNOWN[(K, "1440")]
        for chi in (2, 4, 8):
            torch.manual_seed(0)
            C = WalkClassifier(feat_dim=X.shape[1], mode="exact", K=3)
            C.W = FormS(K=K, d=8, chi_list=[1] + [chi] * K, q=2, m=2)
            C = C.to(dev)
            row = dict(K=K, chi=chi, edges=len(data["src"]), walks=N)
            for grad in (False, True):
                key = "value_grad" if grad else "value"
                try:
                    row[key] = timed(lambda: form_s_sum(C.W, C.encode_all(X, chunk_size=500_000), index, K) / N, list(C.parameters()), reps=3, grads=(grad,))[key]  # noqa: B023
                except torch.cuda.OutOfMemoryError:
                    row[key] = None
                torch.cuda.empty_cache()
            f = lambda r: "out of memory" if r is None else f"{r['s']:.3f} s, {r['gb']:.2f} GB"  # noqa: E731
            line = f"K={K} chi={chi} walks {N:>12,} | value {f(row['value'])} | value and gradient {f(row['value_grad'])}"
            print(line, flush=True)
            rows.append(row)
            lines.append(line)
            del C
    (HERE / "results_aml_chi.json").write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), rows=rows), indent=1), encoding="utf-8", newline="\n")
    (HERE / "aml_chi.out").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
