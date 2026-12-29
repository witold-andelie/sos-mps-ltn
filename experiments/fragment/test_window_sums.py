"""How accurate are the exact values of the clause studies? Differences of prefix sums against sums without a subtraction (window_sums.py).

W1  random windows and random temporal graphs on the CPU: both methods against direct summation, values over up to 40 orders of magnitude
W2  exact training of the clauses with two and with four premises (seed 0, 5,000 steps, p = 6): relative difference of E[Y], E[Y^2], and the gradient at
    several steps, both methods in float64
W3  networks at the end of training with B = 1,024 (small_batch.py), where almost all truth values are near zero
W4  time of an exact step with either method

Run: py -3.13 -X utf8 test_window_sums.py --cpu     (W1, seconds)
     py -3.13 -X utf8 test_window_sums.py           (W2 to W4, about 12 minutes on an RTX 4060 Laptop GPU)
     py -3.13 -X utf8 test_window_sums.py --time    (W4 again, for a GPU that no other program uses)
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

from clause_walks import TemporalWalkIndex, walk_product_sum
from window_sums import walk_sum, windows

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "results_window_sums.json"


def cpu():
    rng, worst = np.random.default_rng(0), {}
    for case in range(200):
        E, V, K = int(rng.integers(2, 300)), int(rng.integers(2, 12)), int(rng.integers(2, 6))
        src, dst = rng.integers(0, V, E), rng.integers(0, V, E)
        t = np.sort(rng.integers(0, 400, E)).astype(np.float64)
        index = TemporalWalkIndex(src, dst, t, float(rng.integers(5, 200)), device=torch.device("cpu"))
        span = (0, 5, 40)[case % 3]                                             # orders of magnitude over which the factors are spread
        f = [torch.as_tensor(10.0 ** (-span * rng.random(E)), dtype=torch.float64).requires_grad_() for _ in range(K)]
        # direct summation with Python integers of the exact binary fractions is not needed: math.fsum is exactly rounded
        import math
        lo, hi, order = index.pred_lo.tolist(), index.pred_hi.tolist(), index.ord_dst.tolist()
        v = f[0].tolist()
        for fk in f[1:]:
            w = [math.fsum(v[order[i]] for i in range(lo[e], hi[e])) for e in range(E)]
            v = [float(a) * b for a, b in zip(fk.tolist(), w)]
        ref = math.fsum(v)
        if ref == 0:
            continue
        a, b = walk_sum(f, index), walk_product_sum(f, index)
        ga = torch.autograd.grad(a, f)
        gb = torch.autograd.grad(b, f)
        pred, _ = windows(index)
        x = f[0].detach()
        direct = np.array([math.fsum(x[order[i]].item() for i in range(lo[e], hi[e])) for e in range(E)])
        mine, diff = pred.sum(x).numpy(), (lambda c: (c[index.pred_hi] - c[index.pred_lo]).numpy())(torch.cat([torch.zeros(1, dtype=torch.float64), x[index.ord_dst].cumsum(0)]))
        ok = direct > 0
        rel = lambda y: float(np.max(np.abs(y[ok] - direct[ok]) / direct[ok])) if ok.any() else 0.0  # noqa: E731
        gdiff = max(float(((p - q).abs() / q.abs().clamp_min(1e-300))[q > 0].max()) if bool((q > 0).any()) else 0.0 for p, q in zip(gb, ga))
        row = worst.setdefault(span, dict(cases=0, sum_new=0.0, sum_prefix=0.0, window_new=0.0, window_prefix=0.0, gradient_prefix_against_new=0.0))
        row["cases"] += 1
        for k, y in (("sum_new", abs(float(a) - ref) / ref), ("sum_prefix", abs(float(b) - ref) / ref), ("window_new", rel(mine)), ("window_prefix", rel(diff)), ("gradient_prefix_against_new", gdiff)):
            row[k] = max(row[k], y)
    for span, row in worst.items():
        print(f"W1 factors over {span:2d} orders of magnitude, {row['cases']} graphs, largest relative error: " + ", ".join(f"{k} {v:.1e}" for k, v in row.items() if k != "cases"), flush=True)
    assert all(r["sum_new"] < 1e-13 and r["window_new"] < 1e-13 for r in worst.values())
    return {str(k): v for k, v in worst.items()}


def compare(prob, factors, p):
    """Both methods for E[Y], E[Y^2] and the gradient of E[Y]^(1/p) with respect to the parameters."""
    G, act = prob.G, sys.modules["shift_noise"].act
    out = {}
    for q, name in ((p, "EY"), (2 * p, "EY2")):
        with torch.no_grad():
            a = act.truth(prob.net, G["X"])
            new, old = float(walk_sum(factors(a, q), G["index"])) / G["N"], float(walk_product_sum(factors(a, q), G["index"])) / G["N"]
        out[name], out[name + "_prefix"] = new, old
        out[name + "_relative_error"] = abs(old - new) / new if new > 0 else float("nan")
    g = []
    for method in (walk_sum, walk_product_sum):
        a = act.truth(prob.net, G["X"])
        loss = (method(factors(a, p), G["index"]) / G["N"] + sys.modules["shift_noise"].EPS) ** (1 / p)
        g.append(torch.cat([x.reshape(-1) for x in torch.autograd.grad(loss, prob.params())]).double())
    out["gradient_relative_error"] = float((g[1] - g[0]).norm() / g[0].norm())
    out["violation"] = float((out["EY"] + sys.modules["shift_noise"].EPS) ** (1 / p))
    return out


def gpu(only_time=False):
    import long_clause as lc
    import shift_noise as sn
    act, dev, p, rows, times = sn.act, sn.dev, 6.0, [], {}
    marks = {1, 100, 1000, 2000, 5000}
    for setting in ("two premises", "four premises"):
        if setting == "two premises":
            os.chdir(act.AXW)
            G = act.load()
            prob, factors = sn.Clause(G, 0), act.rule_factors
        else:
            G = lc.load()
            prob, factors = lc.LongClause(G, 0), lc.factors
        windows(G["index"])
        for name, method in (("prefix sums", walk_product_sum), ("without a subtraction", walk_sum)):          # W4, before the training
            ms = []
            for i in range(25):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                a = act.truth(prob.net, G["X"])
                ((method(factors(a, p), G["index"]) / G["N"] + sn.EPS) ** (1 / p)).backward()
                prob.opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                ms.append(1000 * (time.perf_counter() - t0))
            times[f"{setting}, {name}"] = float(np.median(ms[5:]))
            print(f"W4 {setting}, {name}: {times[f'{setting}, {name}']:.1f} ms for the violation and its gradient", flush=True)
        for step in range(1, 1 if only_time else 5001):
            prob.opt.zero_grad(set_to_none=True)
            prob.loss("exact", None, p, None, None, {}).backward()
            prob.opt.step()
            if step in marks:
                r = dict(setting=setting, kind="exact training", step=step, **compare(prob, factors, p))
                rows.append(r)
                print("W2", {k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        if setting == "four premises" and not only_time:
            for f in sorted((HERE.parents[1] / "work" / "longclause").glob("*.pt")):
                prob.net.load_state_dict(torch.load(f, map_location=dev))
                r = dict(setting=setting, kind=f.stem, step=None, **compare(prob, factors, p))
                rows.append(r)
                print("W3", {k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        del prob, G
        torch.cuda.empty_cache()
    return rows, times


if __name__ == "__main__":
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    if "--cpu" in sys.argv:
        res["random_graphs"] = cpu()
    elif "--time" in sys.argv:
        res["step_ms"] = gpu(only_time=True)[1]
    else:
        res["rows"], res["step_ms"] = gpu()
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
