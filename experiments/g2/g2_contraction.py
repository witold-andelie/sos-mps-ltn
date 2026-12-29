"""Task G2: exact quantifier contraction vs brute force vs sampling.

Entry point. Helpers live in form_s.py. Stdout is teed to g2_contraction.log.
Numbers are also written to results.json.
"""

from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import numpy as np

import form_s as fs

try:
    import torch

    torch.set_num_threads(2)
except Exception:
    torch = None

BRUTE_LIMIT = 2_000_000
DTYPE = np.float64


class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, data):
        for f in self.files:
            f.write(data)

    def flush(self):
        for f in self.files:
            f.flush()


def py(x):
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def summarize(name, rows):
    n = len(rows)
    max_abs = max(r["abs"] for r in rows)
    max_rel = max(r["rel"] for r in rows)
    print(
        f"{name} SUMMARY  n_instances={n}  max_abs={max_abs:.6e}  max_rel={max_rel:.6e}"
    )
    return {"n": n, "max_abs": max_abs, "max_rel": max_rel, "instances": rows}


def run_c1_instance(cfg):
    fs.seed_all(cfg["seed"])
    K, d, chi, q, m, N = cfg["K"], cfg["d"], cfg["chi"], cfg["q"], cfg["m"], cfg["N"]
    thetas = fs.random_thetas(K, d, chi, q)
    Ts = [fs.theta_to_T(th) for th in thetas]
    chis = [chi] * K
    embeddings = [fs.random_unit(N, d) for _ in range(K)]
    c = float(fs.contract_c1(Ts, chis, q, embeddings, m))
    b = float(fs.brute_cartesian_mean(Ts, chis, q, embeddings, m))
    ad = abs(c - b)
    rd = fs.rel_diff(c, b)
    print(
        f"  C1 seed={cfg['seed']} N={N} K={K} d={d} chi={chi} q={q} m={m} "
        f"n_tuples={N**K} contract={c:.12e} brute={b:.12e} abs={ad:.6e} rel={rd:.6e}"
    )
    return {"abs": ad, "rel": rd, "contract": c, "brute": b, **cfg}


def run_c4a_instance(cfg):
    fs.seed_all(cfg["seed"])
    K, d, chi, q, m, N = cfg["K"], cfg["d"], cfg["chi"], cfg["q"], cfg["m"], cfg["N"]
    thetas = fs.random_thetas(K, d, chi, q)
    Ts = [fs.theta_to_T(th) for th in thetas]
    chis = [chi] * K
    embeddings = [fs.random_unit(N, d) for _ in range(K)]
    b1 = np.random.rand(N).astype(DTYPE)
    c = float(
        fs.contract_c1(Ts, chis, q, embeddings, m, weights=[b1] + [None] * (K - 1))
    )
    b = float(fs.brute_cartesian_mean(Ts, chis, q, embeddings, m, weights_x1=b1))
    ad = abs(c - b)
    rd = fs.rel_diff(c, b)
    print(
        f"  C4a seed={cfg['seed']} N={N} K={K} d={d} chi={chi} q={q} m={m} "
        f"contract={c:.12e} brute={b:.12e} abs={ad:.6e} rel={rd:.6e}"
    )
    return {"abs": ad, "rel": rd, "contract": c, "brute": b, **cfg}


def run_c4b_instance(cfg):
    fs.seed_all(cfg["seed"])
    K, d, chi, q, m, N = cfg["K"], cfg["d"], cfg["chi"], cfg["q"], cfg["m"], cfg["N"]
    same = cfg["same"]
    thetasA = fs.random_thetas(K, d, chi, q)
    TsA = [fs.theta_to_T(th) for th in thetasA]
    chis = [chi] * K
    embeddings = [fs.random_unit(N, d) for _ in range(K)]
    if same:
        TsB, chisB, qB, mB = TsA, chis, q, m
    else:
        thetasB = fs.random_thetas(K, d, chi, q)
        TsB = [fs.theta_to_T(th) for th in thetasB]
        chisB, qB, mB = chis, q, m
    c = float(fs.contract_c4b(TsA, chis, q, m, TsB, chisB, qB, mB, embeddings))
    b = float(fs.brute_product_mean(TsA, chis, q, m, TsB, chisB, qB, mB, embeddings))
    ad = abs(c - b)
    rd = fs.rel_diff(c, b)
    print(
        f"  C4b seed={cfg['seed']} same={same} N={N} K={K} d={d} chi={chi} q={q} m={m} "
        f"contract={c:.12e} brute={b:.12e} abs={ad:.6e} rel={rd:.6e}"
    )
    out = {"abs": ad, "rel": rd, "contract": c, "brute": b, **cfg}
    if same:
        mean_g = float(fs.contract_c1(TsA, chis, q, embeddings, m))
        agg_c = float(fs.aggregator_p2_from_moments(mean_g, c))
        sizes = [N] * K
        total = N**K
        acc = 0.0
        for start in range(0, total, 4096):
            end = min(start + 4096, total)
            coords = fs.mixed_radix_batch(start, end, sizes)
            us = [embeddings[k][coords[:, k]] for k in range(K)]
            G = fs.evaluate_G_batch(TsA, chis, q, us, m)
            acc += float(((1.0 - G) ** 2).sum())
        agg_b = 1.0 - (acc / total) ** 0.5
        ad2 = abs(agg_c - agg_b)
        rd2 = fs.rel_diff(agg_c, agg_b)
        print(
            f"    agg p=2 contract={agg_c:.12e} brute={agg_b:.12e} "
            f"abs={ad2:.6e} rel={rd2:.6e}"
        )
        out["agg_abs"] = ad2
        out["agg_rel"] = rd2
        out["agg_contract"] = agg_c
        out["agg_brute"] = agg_b
    return out


def run_c2_instance(cfg, closed=False):
    fs.seed_all(cfg["seed"])
    K, d, chi, q, m, N = cfg["K"], cfg["d"], cfg["chi"], cfg["q"], cfg["m"], cfg["N"]
    thetas = fs.random_thetas(K, d, chi, q)
    Ts = [fs.theta_to_T(th) for th in thetas]
    chis = [chi] * K
    U = fs.random_unit(N, d)
    edges = fs.random_digraph(N, 3)
    walks = fs.enumerate_walks(N, edges, K)
    if closed:
        used = fs.closed_walks_from(walks, N, edges)
        n_count = fs.count_closed_walks(N, edges, K)
        S_c = float(fs.contract_c2b(Ts, chis, q, U, edges, m))
        tag = "C2b"
    else:
        used = walks
        n_count = fs.count_walks(N, edges, K)
        S_c = float(fs.contract_c2(Ts, chis, q, U, edges, m))
        tag = "C2"
    S_b = float(fs.brute_walk_sum(Ts, chis, q, U, used, m))
    ad = abs(S_c - S_b)
    rd = fs.rel_diff(S_c, S_b)
    n_w = int(used.shape[0])
    mean_c = S_c / n_count if n_count else 0.0
    mean_b = S_b / n_w if n_w else 0.0
    print(
        f"  {tag} seed={cfg['seed']} N={N} K={K} d={d} chi={chi} q={q} m={m} "
        f"n_walks={n_w} count_dp={n_count:.1f} "
        f"S_contract={S_c:.12e} S_brute={S_b:.12e} "
        f"mean_c={mean_c:.12e} mean_b={mean_b:.12e} abs={ad:.6e} rel={rd:.6e}"
    )
    return {
        "abs": ad,
        "rel": rd,
        "contract": S_c,
        "brute": S_b,
        "n_walks": n_w,
        "count_dp": n_count,
        **cfg,
    }


def part1():
    print("\n========== PART 1: correctness vs brute force ==========")
    out = {}

    print("\n--- C1 Cartesian mean ---")
    c1_cfgs = [
        dict(seed=101, N=16, K=2, d=4, chi=2, q=1, m=1),
        dict(seed=102, N=12, K=3, d=4, chi=2, q=2, m=2),
        dict(seed=103, N=8, K=4, d=8, chi=4, q=1, m=1),
        dict(seed=104, N=6, K=5, d=8, chi=4, q=2, m=4),
        dict(seed=105, N=20, K=3, d=8, chi=2, q=1, m=2),
        dict(seed=106, N=10, K=4, d=4, chi=4, q=2, m=1),
        dict(seed=107, N=7, K=5, d=4, chi=2, q=2, m=1),
        dict(seed=108, N=32, K=2, d=8, chi=4, q=1, m=4),
    ]
    rows = [run_c1_instance(c) for c in c1_cfgs]
    out["C1"] = summarize("C1", rows)

    print("\n--- C2 walks on a graph ---")
    c2_cfgs = [
        dict(seed=201, N=20, K=2, d=4, chi=2, q=1, m=1),
        dict(seed=202, N=20, K=3, d=4, chi=2, q=2, m=2),
        dict(seed=203, N=20, K=4, d=8, chi=4, q=1, m=1),
        dict(seed=204, N=20, K=5, d=8, chi=4, q=2, m=4),
        dict(seed=205, N=50, K=2, d=4, chi=4, q=2, m=1),
        dict(seed=206, N=50, K=3, d=8, chi=2, q=1, m=2),
        dict(seed=207, N=50, K=4, d=4, chi=2, q=2, m=2),
        dict(seed=208, N=50, K=5, d=8, chi=4, q=1, m=1),
    ]
    rows = [run_c2_instance(c, closed=False) for c in c2_cfgs]
    out["C2"] = summarize("C2", rows)

    print("\n--- C2b closed walks ---")
    c2b_cfgs = [
        dict(seed=301, N=8, K=2, d=4, chi=2, q=1, m=1),
        dict(seed=302, N=8, K=3, d=4, chi=2, q=2, m=2),
        dict(seed=303, N=8, K=4, d=8, chi=4, q=1, m=1),
        dict(seed=304, N=10, K=3, d=8, chi=4, q=2, m=4),
        dict(seed=305, N=10, K=4, d=4, chi=2, q=1, m=2),
        dict(seed=306, N=6, K=5, d=8, chi=4, q=2, m=1),
    ]
    rows = [run_c2_instance(c, closed=True) for c in c2b_cfgs]
    out["C2b"] = summarize("C2b", rows)

    print("\n--- C4a unary factor ---")
    c4a_cfgs = [
        dict(seed=401, N=16, K=2, d=4, chi=2, q=1, m=1),
        dict(seed=402, N=10, K=3, d=4, chi=2, q=2, m=2),
        dict(seed=403, N=8, K=4, d=8, chi=4, q=1, m=1),
        dict(seed=404, N=6, K=5, d=8, chi=4, q=2, m=4),
        dict(seed=405, N=12, K=3, d=8, chi=4, q=2, m=1),
        dict(seed=406, N=7, K=4, d=4, chi=2, q=1, m=2),
    ]
    rows = [run_c4a_instance(c) for c in c4a_cfgs]
    out["C4a"] = summarize("C4a", rows)

    print("\n--- C4b product of two predicates ---")
    c4b_cfgs = [
        dict(seed=501, N=8, K=2, d=4, chi=2, q=1, m=1, same=False),
        dict(seed=502, N=6, K=3, d=4, chi=2, q=2, m=2, same=False),
        dict(seed=503, N=5, K=4, d=8, chi=4, q=1, m=1, same=False),
        dict(seed=504, N=4, K=5, d=8, chi=4, q=2, m=4, same=False),
        dict(seed=505, N=8, K=3, d=4, chi=2, q=2, m=1, same=True),
        dict(seed=506, N=6, K=4, d=8, chi=4, q=2, m=2, same=True),
        dict(seed=507, N=10, K=2, d=8, chi=4, q=1, m=4, same=True),
        dict(seed=508, N=5, K=3, d=4, chi=2, q=1, m=2, same=False),
        dict(seed=509, N=7, K=3, d=8, chi=4, q=2, m=2, same=True),
        dict(seed=510, N=5, K=4, d=4, chi=2, q=1, m=1, same=True),
    ]
    rows = [run_c4b_instance(c) for c in c4b_cfgs]
    out["C4b"] = summarize("C4b", rows)
    agg_rows = [r for r in rows if "agg_abs" in r]
    agg_wrapped = [
        {"abs": r["agg_abs"], "rel": r["agg_rel"], "seed": r["seed"]} for r in agg_rows
    ]
    print("\n--- p=2 aggregator 1 - sqrt(mean((1-G)^2)) ---")
    for r in agg_rows:
        print(
            f"  agg seed={r['seed']} contract={r['agg_contract']:.12e} "
            f"brute={r['agg_brute']:.12e} abs={r['agg_abs']:.6e} rel={r['agg_rel']:.6e}"
        )
    out["aggregator_p2"] = summarize("aggregator_p2", agg_wrapped)
    return out


def time_call(fn, warmup=1):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    fn()
    t1 = time.perf_counter()
    return t1 - t0


def part2():
    print("\n========== PART 2: scaling (wall-clock seconds) ==========")
    out = {}

    print("\n--- C1 scaling  d=8 chi=4 q=2 m=2 ---")
    print(
        f"{'N':>6} {'K':>4} {'n_tuples':>14} {'t_contract_s':>14} {'t_brute_s':>14}"
    )
    c1_rows = []
    for N in [8, 16, 32, 64, 256]:
        for K in [2, 3, 4, 5, 6]:
            fs.seed_all(6000 + N + K)
            d, chi, q, m = 8, 4, 2, 2
            thetas = fs.random_thetas(K, d, chi, q)
            Ts = [fs.theta_to_T(th) for th in thetas]
            chis = [chi] * K
            embeddings = [fs.random_unit(N, d) for _ in range(K)]
            n_tuples = N**K
            t_c = time_call(lambda: fs.contract_c1(Ts, chis, q, embeddings, m))
            if n_tuples <= BRUTE_LIMIT:
                t_b = time_call(
                    lambda: fs.brute_cartesian_mean(Ts, chis, q, embeddings, m),
                    warmup=0,
                )
                t_b_s = f"{t_b:.6e}"
                t_b_v = t_b
            else:
                t_b_s = "n/a"
                t_b_v = None
            print(f"{N:6d} {K:4d} {n_tuples:14d} {t_c:14.6e} {t_b_s:>14}")
            c1_rows.append(
                {
                    "N": N,
                    "K": K,
                    "n_tuples": n_tuples,
                    "t_contract": t_c,
                    "t_brute": t_b_v,
                }
            )
    out["C1"] = c1_rows

    print("\n--- C2 scaling  avg_out=3 d=8 chi=4 q=2 m=2 ---")
    print(
        f"{'N':>6} {'K':>4} {'n_walks':>14} {'t_contract_s':>14} {'t_brute_s':>14}"
    )
    c2_rows = []
    for N in [50, 200, 1000, 5000]:
        for K in [3, 4, 5, 6]:
            fs.seed_all(7000 + N + K)
            d, chi, q, m = 8, 4, 2, 2
            thetas = fs.random_thetas(K, d, chi, q)
            Ts = [fs.theta_to_T(th) for th in thetas]
            chis = [chi] * K
            U = fs.random_unit(N, d)
            edges = fs.random_digraph(N, 3)
            n_w = fs.count_walks(N, edges, K)
            t_c = time_call(lambda: fs.contract_c2(Ts, chis, q, U, edges, m))
            if n_w <= BRUTE_LIMIT:
                def _brute():
                    walks = fs.enumerate_walks(N, edges, K)
                    return fs.brute_walk_sum(Ts, chis, q, U, walks, m)

                t_b = time_call(_brute, warmup=0)
                t_b_s = f"{t_b:.6e}"
                t_b_v = t_b
            else:
                t_b_s = "n/a"
                t_b_v = None
            print(f"{N:6d} {K:4d} {n_w:14.0f} {t_c:14.6e} {t_b_s:>14}")
            c2_rows.append(
                {
                    "N": N,
                    "K": K,
                    "n_walks": n_w,
                    "t_contract": t_c,
                    "t_brute": t_b_v,
                }
            )
    out["C2"] = c2_rows

    print("\n--- C4b scaling  K=4 N=32 q=2 m=2 ---")
    print(
        f"{'chi':>6} {'d':>4} {'n_tuples':>14} {'t_contract_s':>14} {'t_brute_s':>14}"
    )
    c4b_rows = []
    K, N, q, m = 4, 32, 2, 2
    n_tuples = N**K
    for chi in [2, 4, 8]:
        for d in [4, 8]:
            fs.seed_all(8000 + 10 * chi + d)
            thetasA = fs.random_thetas(K, d, chi, q)
            thetasB = fs.random_thetas(K, d, chi, q)
            TsA = [fs.theta_to_T(th) for th in thetasA]
            TsB = [fs.theta_to_T(th) for th in thetasB]
            chis = [chi] * K
            embeddings = [fs.random_unit(N, d) for _ in range(K)]
            t_c = time_call(
                lambda: fs.contract_c4b(
                    TsA, chis, q, m, TsB, chis, q, m, embeddings
                )
            )
            if n_tuples <= BRUTE_LIMIT:
                t_b = time_call(
                    lambda: fs.brute_product_mean(
                        TsA, chis, q, m, TsB, chis, q, m, embeddings
                    ),
                    warmup=0,
                )
                t_b_s = f"{t_b:.6e}"
                t_b_v = t_b
            else:
                t_b_s = "n/a"
                t_b_v = None
            print(f"{chi:6d} {d:4d} {n_tuples:14d} {t_c:14.6e} {t_b_s:>14}")
            c4b_rows.append(
                {
                    "chi": chi,
                    "d": d,
                    "N": N,
                    "K": K,
                    "n_tuples": n_tuples,
                    "t_contract": t_c,
                    "t_brute": t_b_v,
                }
            )
    out["C4b"] = c4b_rows
    return out


def sample_batches(Ts, chis, q, embeddings, m, B, n_batches, K, N):
    estimates = np.empty(n_batches, dtype=DTYPE)
    n_empty = 0
    for i in range(n_batches):
        idx = np.random.randint(0, N, size=(B, K))
        us = [embeddings[k][idx[:, k]] for k in range(K)]
        G = fs.evaluate_G_batch(Ts, chis, q, us, m)
        estimates[i] = G.mean()
        if not np.any(G > 0.5):
            n_empty += 1
    return estimates, n_empty / n_batches


def part3():
    print("\n========== PART 3: exact vs sampled quantifier ==========")
    print("K=4 d=8 N=64 per position (N^K = 16777216 tuples)")
    out = {}
    K, d, N = 4, 8, 64
    Bs = [64, 256, 1024, 4096]
    n_est = 1000
    n_grad = 200

    specs = []
    fs.seed_all(9001)
    thetas_r, emb_r, chis_r, q_r, m_r, _As = fs.make_rare_instance(K, d, N)
    Ts_r = [fs.theta_to_T(th) for th in thetas_r]
    specs.append(("rare", thetas_r, Ts_r, chis_r, q_r, m_r, emb_r))

    fs.seed_all(9002)
    thetas_d = fs.random_thetas(K, d, 4, 2)
    Ts_d = [fs.theta_to_T(th) for th in thetas_d]
    chis_d = [4] * K
    emb_d = [fs.random_unit(N, d) for _ in range(K)]
    specs.append(("dense", thetas_d, Ts_d, chis_d, 2, 2, emb_d))

    print(
        f"\n{'pred':<8} {'B':>6} {'exact_mean':>16} {'mean_est':>16} "
        f"{'rel_bias':>12} {'cv':>12} {'frac_no_G>0.5':>14}"
    )
    for name, thetas, Ts, chis, q, m, embeddings in specs:
        rec = {"batches": {}, "gradients": {}, "t_sampled_grad": {}}
        exact = float(fs.contract_c1(Ts, chis, q, embeddings, m))
        rec["exact_mean"] = exact
        print(f"\n[{name}] exact mean (contraction) = {exact:.12e}")

        fs.seed_all(9100 + (0 if name == "rare" else 1))
        for B in Bs:
            estimates, frac_empty = sample_batches(
                Ts, chis, q, embeddings, m, B, n_est, K, N
            )
            mean_est = float(estimates.mean())
            std_est = float(estimates.std(ddof=1))
            rel_bias = (mean_est - exact) / max(abs(exact), 1e-30)
            cv = std_est / max(abs(mean_est), 1e-30)
            print(
                f"{name:<8} {B:6d} {exact:16.8e} {mean_est:16.8e} "
                f"{rel_bias:12.6e} {cv:12.6e} {frac_empty:14.6f}"
            )
            rec["batches"][str(B)] = {
                "exact_mean": exact,
                "mean_est": mean_est,
                "std_est": std_est,
                "rel_bias": rel_bias,
                "cv": cv,
                "frac_no_Ggt05": frac_empty,
                "n_batches": n_est,
            }

        # exact gradient (once)
        G_ex, g_ex = fs.contract_c1_value_and_grad(thetas, chis, q, embeddings, m)
        g_ex_f = fs.flatten_grads(g_ex)
        rec["exact_mean_from_grad"] = float(G_ex)

        def _exact_grad():
            fs.contract_c1_value_and_grad(thetas, chis, q, embeddings, m)

        t_exact = time_call(_exact_grad, warmup=1)
        rec["t_exact_grad"] = t_exact
        print(f"  [{name}] exact grad wall time (one call) = {t_exact:.6e} s")

        print(
            f"  {'B':>6} {'mean_cos':>12} {'min_cos':>12} {'t_sampled_s':>14}"
        )
        fs.seed_all(9200 + (0 if name == "rare" else 1))
        for B in Bs:
            cosines = np.empty(n_grad, dtype=DTYPE)
            # time one sampled gradient
            idx0 = np.random.randint(0, N, size=(B, K))
            us0 = [embeddings[k][idx0[:, k]] for k in range(K)]

            def _samp():
                fs.evaluate_G_batch_value_and_grad(thetas, chis, q, us0, m)

            t_s = time_call(_samp, warmup=1)
            rec["t_sampled_grad"][str(B)] = t_s

            for i in range(n_grad):
                idx = np.random.randint(0, N, size=(B, K))
                us = [embeddings[k][idx[:, k]] for k in range(K)]
                _G, g_s = fs.evaluate_G_batch_value_and_grad(thetas, chis, q, us, m)
                cosines[i] = fs.cosine_sim(g_ex_f, fs.flatten_grads(g_s))
            mean_cos = float(cosines.mean())
            min_cos = float(cosines.min())
            print(f"  {B:6d} {mean_cos:12.6f} {min_cos:12.6f} {t_s:14.6e}")
            rec["gradients"][str(B)] = {
                "mean_cos": mean_cos,
                "min_cos": min_cos,
                "n_batches": n_grad,
                "t_sampled_grad": t_s,
            }
        rec["t_exact_grad_note"] = (
            "one reverse-mode contraction gradient through QR"
        )
        out[name] = rec
        print(
            f"  [{name}] exact vs sampled: t_exact={t_exact:.6e} s; "
            f"sampled per B in table above"
        )
    return out


def main():
    log = open("g2_contraction.log", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)
    t_wall0 = time.perf_counter()
    print("g2_contraction.py")
    print(f"numpy {np.__version__}  torch_available={torch is not None}")
    print("dtype=float64  torch.set_num_threads attempted (2)")
    print(
        "NOTE: torch 2.12.0+cu126 failed to load c10.dll (WinError 1114); "
        "all numerics use NumPy float64. QR reverse-mode VJP replaces "
        "torch autograd; it was checked against finite differences."
    )

    results = {}
    results["part1"] = part1()
    sys.stdout.flush()
    results["part2"] = part2()
    sys.stdout.flush()
    results["part3"] = part3()
    sys.stdout.flush()

    def convert(o):
        if isinstance(o, dict):
            return {str(k): convert(v) for k, v in o.items()}
        if isinstance(o, list):
            return [convert(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return py(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, float) and (o != o):  # nan
            return None
        return o

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(convert(results), f, indent=2)
    t_wall = time.perf_counter() - t_wall0
    print(f"\nWrote results.json  total_wall_s={t_wall:.3f}")
    print("done")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
