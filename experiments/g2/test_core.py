"""Small brute-force checks of form-S contractions. Logs to test_core.log."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np

import form_s as fs


class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, data):
        for f in self.files:
            f.write(data)

    def flush(self):
        for f in self.files:
            f.flush()


def main():
    log = open("test_core.log", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)

    print("=== C1 ===")
    for seed, N, K, d, chi, q, m in [
        (0, 6, 2, 4, 2, 1, 1),
        (1, 5, 3, 4, 2, 2, 2),
        (2, 4, 4, 8, 4, 2, 1),
        (3, 4, 3, 8, 4, 1, 4),
    ]:
        fs.seed_all(seed)
        thetas = fs.random_thetas(K, d, chi, q)
        Ts = [fs.theta_to_T(th) for th in thetas]
        chis = [chi] * K
        embeddings = [fs.random_unit(N, d) for _ in range(K)]
        c = float(fs.contract_c1(Ts, chis, q, embeddings, m))
        b = float(fs.brute_cartesian_mean(Ts, chis, q, embeddings, m))
        ad = abs(c - b)
        print(
            f"C1 seed={seed} N={N} K={K} d={d} chi={chi} q={q} m={m} "
            f"contract={c:.12e} brute={b:.12e} abs={ad:.6e} rel={fs.rel_diff(c, b):.6e}"
        )

    print("=== C4a ===")
    for seed, N, K, d, chi, q, m in [
        (10, 6, 2, 4, 2, 1, 1),
        (11, 5, 3, 8, 4, 2, 2),
    ]:
        fs.seed_all(seed)
        thetas = fs.random_thetas(K, d, chi, q)
        Ts = [fs.theta_to_T(th) for th in thetas]
        chis = [chi] * K
        embeddings = [fs.random_unit(N, d) for _ in range(K)]
        b1 = np.random.rand(N).astype(np.float64)
        c = float(fs.contract_c1(Ts, chis, q, embeddings, m, weights=[b1] + [None] * (K - 1)))
        br = float(fs.brute_cartesian_mean(Ts, chis, q, embeddings, m, weights_x1=b1))
        ad = abs(c - br)
        print(
            f"C4a seed={seed} contract={c:.12e} brute={br:.12e} "
            f"abs={ad:.6e} rel={fs.rel_diff(c, br):.6e}"
        )

    print("=== C4b ===")
    for seed, N, K, d, chi, q, m, same in [
        (20, 5, 2, 4, 2, 1, 1, False),
        (21, 4, 3, 4, 2, 2, 2, False),
        (22, 4, 3, 8, 4, 2, 1, True),
        (23, 3, 4, 4, 2, 1, 2, True),
    ]:
        fs.seed_all(seed)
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
        br = float(fs.brute_product_mean(TsA, chis, q, m, TsB, chisB, qB, mB, embeddings))
        ad = abs(c - br)
        print(
            f"C4b seed={seed} same={same} N={N} K={K} contract={c:.12e} "
            f"brute={br:.12e} abs={ad:.6e} rel={fs.rel_diff(c, br):.6e}"
        )
        if same:
            mean_g = float(fs.contract_c1(TsA, chis, q, embeddings, m))
            mean_g2 = c
            agg_c = float(fs.aggregator_p2_from_moments(mean_g, mean_g2))
            sizes = [N] * K
            total = N**K
            acc = 0.0
            for start in range(0, total, 2048):
                end = min(start + 2048, total)
                coords = fs.mixed_radix_batch(start, end, sizes)
                us = [embeddings[k][coords[:, k]] for k in range(K)]
                G = fs.evaluate_G_batch(TsA, chis, q, us, m)
                acc += float(((1.0 - G) ** 2).sum())
            agg_b = 1.0 - (acc / total) ** 0.5
            ad2 = abs(agg_c - agg_b)
            print(
                f"  agg p=2 contract={agg_c:.12e} brute={agg_b:.12e} "
                f"abs={ad2:.6e} rel={fs.rel_diff(agg_c, agg_b):.6e}"
            )

    print("=== C2 ===")
    for seed, N, K, d, chi, q, m in [
        (30, 12, 3, 4, 2, 1, 1),
        (31, 16, 4, 8, 4, 2, 2),
        (32, 20, 3, 4, 2, 2, 2),
    ]:
        fs.seed_all(seed)
        thetas = fs.random_thetas(K, d, chi, q)
        Ts = [fs.theta_to_T(th) for th in thetas]
        chis = [chi] * K
        U = fs.random_unit(N, d)
        edges = fs.random_digraph(N, 3)
        walks = fs.enumerate_walks(N, edges, K)
        n_w = walks.shape[0]
        n_c = fs.count_walks(N, edges, K)
        S_c = float(fs.contract_c2(Ts, chis, q, U, edges, m))
        S_b = float(fs.brute_walk_sum(Ts, chis, q, U, walks, m))
        ad = abs(S_c - S_b)
        print(
            f"C2 seed={seed} N={N} K={K} n_walks={n_w} count_dp={n_c:.1f} "
            f"S_contract={S_c:.12e} S_brute={S_b:.12e} "
            f"abs={ad:.6e} rel={fs.rel_diff(S_c, S_b):.6e}"
        )

    print("=== C2b ===")
    for seed, N, K, d, chi, q, m in [
        (40, 8, 3, 4, 2, 1, 1),
        (41, 8, 4, 4, 2, 2, 2),
        (42, 10, 3, 8, 4, 2, 1),
    ]:
        fs.seed_all(seed)
        thetas = fs.random_thetas(K, d, chi, q)
        Ts = [fs.theta_to_T(th) for th in thetas]
        chis = [chi] * K
        U = fs.random_unit(N, d)
        edges = fs.random_digraph(N, 3)
        walks = fs.enumerate_walks(N, edges, K)
        closed = fs.closed_walks_from(walks, N, edges)
        n_cl = closed.shape[0]
        n_c = fs.count_closed_walks(N, edges, K)
        S_c = float(fs.contract_c2b(Ts, chis, q, U, edges, m))
        S_b = float(fs.brute_walk_sum(Ts, chis, q, U, closed, m))
        ad = abs(S_c - S_b)
        print(
            f"C2b seed={seed} N={N} K={K} n_closed={n_cl} count_dp={n_c:.1f} "
            f"S_contract={S_c:.12e} S_brute={S_b:.12e} "
            f"abs={ad:.6e} rel={fs.rel_diff(S_c, S_b):.6e}"
        )

    print("=== G range sample ===")
    fs.seed_all(99)
    K, d, chi, q, m, N = 3, 8, 4, 2, 2, 5
    thetas = fs.random_thetas(K, d, chi, q)
    Ts = [fs.theta_to_T(th) for th in thetas]
    chis = [chi] * K
    embeddings = [fs.random_unit(N, d) for _ in range(K)]
    coords = fs.mixed_radix_batch(0, N**K, [N] * K)
    us = [embeddings[k][coords[:, k]] for k in range(K)]
    G = fs.evaluate_G_batch(Ts, chis, q, us, m)
    print(f"G min={float(G.min()):.6e} max={float(G.max()):.6e} mean={float(G.mean()):.6e}")

    print("=== exact grad vs FD ===")
    fs.seed_all(7)
    K, d, chi, q, m, N = 2, 4, 2, 1, 1, 5
    thetas = fs.random_thetas(K, d, chi, q)
    chis = [chi] * K
    embeddings = [fs.random_unit(N, d) for _ in range(K)]
    G, grads = fs.contract_c1_value_and_grad(thetas, chis, q, embeddings, m)
    gflat = fs.flatten_grads(grads)
    # one-sided FD on a few entries
    eps = 1e-7
    errs = []
    ncheck = 0
    for k, th in enumerate(thetas):
        for idx in np.ndindex(th.shape):
            if ncheck >= 8:
                break
            th2 = th.copy()
            th2[idx] += eps
            thetas2 = list(thetas)
            thetas2[k] = th2
            Ts2 = [fs.theta_to_T(t) for t in thetas2]
            Gp = float(fs.contract_c1(Ts2, chis, q, embeddings, m))
            fd = (Gp - float(G)) / eps
            ad = abs(fd - float(grads[k][idx]))
            errs.append(ad)
            ncheck += 1
        if ncheck >= 8:
            break
    print(f"exact G={float(G):.12e} FD max_abs vs reverse={max(errs):.6e} ncheck={ncheck}")

    print("=== sampled grad vs FD ===")
    fs.seed_all(8)
    thetas = fs.random_thetas(K, d, chi, q)
    idx = np.random.randint(0, N, size=(7, K))
    us = [embeddings[k][idx[:, k]] for k in range(K)]
    G, grads = fs.evaluate_G_batch_value_and_grad(thetas, chis, q, us, m)
    meanG = float(G.mean())
    errs = []
    ncheck = 0
    for k, th in enumerate(thetas):
        for ij in np.ndindex(th.shape):
            if ncheck >= 6:
                break
            th2 = th.copy()
            th2[ij] += eps
            thetas2 = list(thetas)
            thetas2[k] = th2
            Ts2 = [fs.theta_to_T(t) for t in thetas2]
            Gp = float(fs.evaluate_G_batch(Ts2, chis, q, us, m).mean())
            fd = (Gp - meanG) / eps
            errs.append(abs(fd - float(grads[k][ij])))
            ncheck += 1
        if ncheck >= 6:
            break
    print(f"sampled meanG={meanG:.12e} FD max_abs vs reverse={max(errs):.6e} ncheck={ncheck}")

    print("done")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
