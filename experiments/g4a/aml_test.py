import bisect
import math
import sys
import time
import numpy as np
import torch

from ref_g1_models import FormS, normalize_rows
from aml_walks import TemporalWalkIndex, count_walks, forward_backward


class TeeLogger:
    """Write stdout to both console and a log file."""

    def __init__(self, log_path: str):
        self.terminal = sys.stdout
        self.log = open(log_path, "w", encoding="utf-8")

    def write(self, message: str):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def enumerate_temporal_walks(src_np, dst_np, t_np, K: int, D: float) -> np.ndarray:
    """Enumerate all temporal K-walks by DFS using sorted adjacency lists."""
    E = len(src_np)
    if E == 0:
        return np.empty((0, K), dtype=np.int64)

    # Group edges by src, sorted by t
    num_nodes = int(max(src_np.max(), dst_np.max())) + 1
    adj_edges = [[] for _ in range(num_nodes)]
    adj_times = [[] for _ in range(num_nodes)]
    order = np.argsort(t_np, kind="mergesort")
    for e in order:
        s = int(src_np[e])
        adj_edges[s].append(int(e))
        adj_times[s].append(int(t_np[e]))

    walks = []
    path = [0] * K

    def dfs(depth: int, prev_e: int):
        if depth == K:
            walks.append(tuple(path))
            return
        u = int(dst_np[prev_e])
        t_prev = int(t_np[prev_e])
        times_u = adj_times[u]
        if not times_u:
            return
        edges_u = adj_edges[u]
        lo = bisect.bisect_right(times_u, t_prev)
        if math.isinf(D):
            hi = len(times_u)
        else:
            hi = bisect.bisect_right(times_u, t_prev + int(math.floor(D)))
        for idx in range(lo, hi):
            e_next = edges_u[idx]
            path[depth] = e_next
            dfs(depth + 1, e_next)

    for e0 in range(E):
        path[0] = e0
        dfs(1, e0)

    if not walks:
        return np.empty((0, K), dtype=np.int64)
    return np.array(walks, dtype=np.int64)


def brute_force_eval(
    model: FormS,
    U: torch.Tensor,
    walks_np: np.ndarray,
    K: int,
    E: int,
    batch_size: int = 50_000,
):
    """Evaluate G with FormS.forward on all enumerated walks and accumulate marginals/counts."""
    bf_marginals = np.zeros((K, E), dtype=np.float64)
    bf_counts = np.zeros((K, E), dtype=np.float64)
    N = len(walks_np)
    if N == 0:
        return 0.0, bf_marginals, bf_counts

    Z_bf = 0.0
    with torch.no_grad():
        for s in range(0, N, batch_size):
            batch = walks_np[s : s + batch_size]
            u_list = [U[torch.from_numpy(batch[:, k])] for k in range(K)]
            G = model.forward(u_list).cpu().numpy().astype(np.float64)
            Z_bf += float(G.sum())
            for k in range(K):
                np.add.at(bf_marginals[k], batch[:, k], G)
                np.add.at(bf_counts[k], batch[:, k], 1.0)
    return Z_bf, bf_marginals, bf_counts


def criterion_error(val: np.ndarray, ref: np.ndarray) -> float:
    """Absolute error where |ref| < 1, relative error otherwise."""
    diff = np.abs(val - ref)
    denom = np.where(np.abs(ref) < 1.0, 1.0, np.abs(ref))
    return float(np.max(diff / denom)) if diff.size > 0 else 0.0


def build_random_graph(seed: int, num_accounts: int = 30, num_edges: int = 250):
    rng = np.random.default_rng(seed)
    src = rng.integers(0, num_accounts, size=num_edges, dtype=np.int32)
    dst = rng.integers(0, num_accounts, size=num_edges, dtype=np.int32)
    # Ensure some self-transfers explicitly if random draw happened to have few
    src[:5] = dst[:5]
    t = rng.integers(0, 61, size=num_edges, dtype=np.int32)
    order = np.argsort(t, kind="mergesort")
    return src[order], dst[order], t[order]


def build_real_slice(
    src_all: np.ndarray,
    dst_all: np.ndarray,
    t_all: np.ndarray,
    pat_type_all: np.ndarray,
    slice_idx: int,
    max_pat_accts: int = 100,
    max_total_accts: int = 400,
    max_edges: int = 1500,
):
    rng = np.random.default_rng(1000 + slice_idx)
    pat_edges = np.where(pat_type_all >= 0)[0]
    pat_accts = np.unique(np.concatenate([src_all[pat_edges], dst_all[pat_edges]]))
    chosen_pat = rng.choice(pat_accts, size=min(max_pat_accts, len(pat_accts)), replace=False)
    acct_set = set(int(a) for a in chosen_pat)

    # Expand with neighbours from edges incident to chosen_pat (in random edge order or sorted order)
    # To avoid a single mega-hub blowing up DFS to millions of walks, sample incident edges and cap neighbours
    inc_mask = np.isin(src_all, chosen_pat) | np.isin(dst_all, chosen_pat)
    inc_idx = np.where(inc_mask)[0]
    rng.shuffle(inc_idx)
    for ei in inc_idx:
        if len(acct_set) >= max_total_accts:
            break
        acct_set.add(int(src_all[ei]))
        if len(acct_set) >= max_total_accts:
            break
        acct_set.add(int(dst_all[ei]))

    acct_arr = np.array(sorted(acct_set), dtype=np.int32)
    sub_mask = np.isin(src_all, acct_arr) & np.isin(dst_all, acct_arr)
    sub_idx = np.where(sub_mask)[0]
    if len(sub_idx) > max_edges:
        sub_idx = sub_idx[:max_edges]

    # Remap account ids to 0..M-1 for compact DFS
    _, remapped = np.unique(
        np.concatenate([src_all[sub_idx], dst_all[sub_idx]]), return_inverse=True
    )
    n_e = len(sub_idx)
    src_s = remapped[:n_e].astype(np.int32)
    dst_s = remapped[n_e:].astype(np.int32)
    t_s = t_all[sub_idx].astype(np.int32)
    return src_s, dst_s, t_s


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    logger = TeeLogger("aml_test.log")
    sys.stdout = logger
    try:
        print("Stage 1: Loading prep/aml.npz for real-data slices ...")
        with np.load("prep/aml.npz", allow_pickle=False) as data:
            src_all = data["src"]
            dst_all = data["dst"]
            t_all = data["t"]
            pat_type_all = data["pat_type"]

        graphs = []
        for s_idx in range(2):
            sg = build_random_graph(seed=100 + s_idx)
            graphs.append((f"rand_s{s_idx}", sg[0], sg[1], sg[2], 20.0))
        for sl in range(3):
            sg = build_real_slice(src_all, dst_all, t_all, pat_type_all, sl)
            graphs.append((f"real_slice{sl}", sg[0], sg[1], sg[2], 240.0))
        del src_all, dst_all, t_all, pat_type_all

        configs = [(4, 3, 2, 1), (6, 4, 2, 2)]
        K_list = [2, 3, 4]
        seeds = [11, 22]

        print("Stage 2: Running brute-force vs exact forward-backward & count_walks ...")
        header = (
            f"{'graph':11s} {'K':>1s} {'D':>4s} {'cfg':>11s} {'sd':>2s} | "
            f"{'walks':>9s} {'d_marg_abs':>11s} {'d_cnt_abs':>10s} {'d_Z_abs':>10s} "
            f"{'spread_rel':>10s} {'crit_err':>10s}"
        )
        print(header)
        print("-" * len(header))

        worst_crit = 0.0
        total_cases = 0
        autograd_checked = False

        for gname, src_g, dst_g, t_g, d_fin in graphs:
            E = len(src_g)
            self_cnt = int((src_g == dst_g).sum())
            print(f"# Graph {gname}: E={E}, accounts={int(max(src_g.max(), dst_g.max())) + 1}, self_transfers={self_cnt}")

            for D in (d_fin, math.inf):
                D_str = "inf" if math.isinf(D) else str(int(D))
                index = TemporalWalkIndex(src_g, dst_g, t_g, D, device="cpu")

                for K in K_list:
                    walks_np = enumerate_temporal_walks(src_g, dst_g, t_g, K, D)
                    n_walks = len(walks_np)

                    with torch.no_grad():
                        fb_counts = count_walks(index, K).numpy()

                    for d, chi, q, m in configs:
                        chi_list = [1] + [chi] * K
                        cfg_str = f"({d},{chi},{q},{m})"

                        for sd in seeds:
                            torch.manual_seed(sd)
                            model = FormS(K, d, chi_list, q, m).double()
                            U = normalize_rows(
                                torch.randn(E, d, dtype=torch.float64)
                            )

                            with torch.no_grad():
                                Z_fb_t, marg_fb_t = forward_backward(model, U, index)
                                Z_fb = float(Z_fb_t.item())
                                marg_fb = marg_fb_t.numpy()

                            Z_bf, marg_bf, bf_counts = brute_force_eval(
                                model, U, walks_np, K, E
                            )

                            d_marg = float(np.max(np.abs(marg_fb - marg_bf)))
                            d_cnt = float(np.max(np.abs(fb_counts - bf_counts)))
                            d_Z = abs(Z_fb - Z_bf)

                            col_sums = marg_fb.sum(axis=1)
                            spread_rel = float(
                                (col_sums.max() - col_sums.min()) / max(abs(Z_fb), 1e-30)
                            )

                            c_err = max(
                                criterion_error(marg_fb, marg_bf),
                                criterion_error(fb_counts, bf_counts),
                                criterion_error(np.array([Z_fb]), np.array([Z_bf])),
                            )
                            worst_crit = max(worst_crit, c_err)
                            total_cases += 1

                            print(
                                f"{gname:11s} {K:1d} {D_str:>4s} {cfg_str:>11s} {sd:2d} | "
                                f"{n_walks:9d} {d_marg:11.3e} {d_cnt:10.3e} {d_Z:10.3e} "
                                f"{spread_rel:10.3e} {c_err:10.3e}"
                            )

                            if (not autograd_checked) and K == 4 and n_walks > 0:
                                w = torch.ones(
                                    (K, E), dtype=torch.float64, requires_grad=True
                                )
                                Z_w, marg_w = forward_backward(
                                    model, U, index, edge_weights=w
                                )
                                Z_w.backward()
                                ag_diff = float(
                                    (w.grad - marg_w.detach()).abs().max().item()
                                )
                                print(
                                    f"Stage 3: Autograd dummy-weights check ({gname}, K={K}, D={D_str}, cfg={cfg_str}, sd={sd}): "
                                    f"max |dZ/dw - marginals| = {ag_diff:.3e}"
                                )
                                autograd_checked = True

        print("-" * len(header))
        print(
            f"Summary: total_cases={total_cases}, worst_criterion_error={worst_crit:.3e}, "
            f"passes_1e-9={worst_crit <= 1e-9}"
        )
        print(f"Done in {time.perf_counter() - t0:.2f}s.")
    finally:
        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    main()
