import itertools
import random
import sys
import numpy as np
import torch

from g1_models import FormP, FormS, FormN, normalize_rows


class TeeLogger:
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


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def check_1_form_s_operator():
    d, K, chi_list, q, m = 3, 3, [1, 3, 3, 3], 2, 2
    model = FormS(K=K, d=d, chi_list=chi_list, q=q, m=m)
    with torch.no_grad():
        T_list = model.get_T_list()
        T1 = T_list[0].view(chi_list[1], q, chi_list[0], d)  # (3, 2, 1, 3)
        T2 = T_list[1].view(chi_list[2], q, chi_list[1], d)  # (3, 2, 3, 3)
        T3 = T_list[2].view(chi_list[3], q, chi_list[2], d)  # (3, 2, 3, 3)

        cols = []
        for i1, i2, i3 in itertools.product(range(d), repeat=K):
            v1 = T1[:, :, 0, i1]  # (b1, k1)
            # T2[:, :, :, i2] has shape (b2, k2, b1); v1 has shape (b1, k1)
            v2 = torch.einsum("bma,an->bmn", T2[:, :, :, i2], v1)  # (b2, k2, k1)
            v2 = v2.permute(0, 2, 1)  # (b2, k1, k2)
            # T3[:, :, :, i3] has shape (b3, k3, b2); v2 has shape (b2, k1, k2)
            v3 = torch.einsum("cpa,amn->cmnp", T3[:, :, :, i3], v2)  # (b3, k1, k2, k3)
            cols.append(v3.reshape(-1))

        linear_map = torch.stack(cols, dim=1)  # (3 * 2^3, 27) = (24, 27)
        pi_diag = torch.zeros(chi_list[3] * (q ** K), dtype=torch.float64)
        pi_diag[: m * (q ** K)] = 1.0
        Pi = torch.diag(pi_diag)
        E = linear_map.T @ Pi @ linear_map  # (27, 27)

        sym_err = (E - E.T).abs().max().item()
        evals = torch.linalg.eigvalsh(0.5 * (E + E.T))
        min_eig = evals.min().item()
        max_eig = evals.max().item()

        n_samples = 1000
        u_list = [normalize_rows(torch.randn(n_samples, d)) for _ in range(K)]
        w = torch.einsum("bi,bj,bk->bijk", u_list[0], u_list[1], u_list[2]).reshape(n_samples, d ** K)
        g_E = torch.einsum("bi,ij,bj->b", w, E, w)
        g_lit = model.forward_literal(u_list)
        g_fast = model.forward(u_list)
        idx_all = [torch.arange(n_samples) for _ in range(K)]
        g_idx = model.forward_indexed(u_list, idx_all)

        max_diff_lit = (g_E - g_lit).abs().max().item()
        max_diff_fast = (g_E - g_fast).abs().max().item()
        max_diff_idx = (g_E - g_idx).abs().max().item()
        max_diff = max(max_diff_lit, max_diff_fast, max_diff_idx)

        ok = (
            sym_err <= 1e-12
            and min_eig >= -1e-9
            and max_eig <= 1.0 + 1e-9
            and max_diff <= 1e-10
        )
        status = "PASS" if ok else "FAIL"
        print(
            f"{status} Check1_FormS_Operator: min_eig={min_eig:.12e} max_eig={max_eig:.12e} "
            f"max_abs_diff_lit={max_diff_lit:.12e} max_abs_diff_fast={max_diff_fast:.12e} "
            f"max_abs_diff_idx={max_diff_idx:.12e} sym_err={sym_err:.12e}"
        )


def check_2_bounds():
    n_samples = 100000
    d, K, chi = 4, 3, 4
    with torch.no_grad():
        u_list = [normalize_rows(torch.randn(n_samples, d)) for _ in range(K)]
        models = [
            ("FormP", FormP(K=K, d=d, chi=chi)),
            ("FormS", FormS(K=K, d=d, chi_list=[1, chi, chi, chi], q=2, m=2)),
            ("FormN", FormN(K=K, d=d, chi=chi)),
        ]
        for name, model in models:
            g = model.forward(u_list)
            g_min = g.min().item()
            g_max = g.max().item()
            ok = (g_min >= -1e-12) and (g_max <= 1.0 + 1e-12) and (not torch.isnan(g).any().item())
            status = "PASS" if ok else "FAIL"
            print(f"{status} Check2_{name}_Range: min={g_min:.12e} max={g_max:.12e}")


def contract_rho_form_p(model: FormP, rho_list) -> torch.Tensor:
    F = torch.ones((1, 1), dtype=torch.float64)
    for k in range(model.K):
        Ak = model.A[k]  # (a, i, b)
        rhok = rho_list[k]  # (i, j)
        # F_next[b, b'] = sum_{a, a', i, j} F[a, a'] * Ak[a, i, b] * rhok[i, j] * Ak[a', j, b']
        FA = torch.einsum("ac,aib->cib", F, Ak)
        FArho = torch.einsum("cib,ij->cjb", FA, rhok)
        F = torch.einsum("cjb,cjd->bd", FArho, Ak)
    Z = model.compute_Z()
    return F[0, 0] / Z


def check_3_form_p_bound():
    N = 20
    chi = 4
    n_states = 20
    with torch.no_grad():
        for d in (4, 8):
            for K in (2, 3):
                U_list = [normalize_rows(torch.randn(N, d)) for _ in range(K)]
                rho_list = [(U.T @ U) / float(N) for U in U_list]
                top_evecs = []
                bound = 1.0
                for rho in rho_list:
                    evals, evecs = torch.linalg.eigh(0.5 * (rho + rho.T))
                    bound *= evals[-1].item()
                    top_evecs.append(evecs[:, -1])

                # Build all N^K index tuples
                grids = torch.meshgrid(
                    *[torch.arange(N) for _ in range(K)], indexing="ij"
                )
                idx_list = [g.reshape(-1) for g in grids]

                max_rand_mean = -1.0
                max_diff_a = 0.0
                all_under_bound = True

                for _ in range(n_states):
                    model = FormP(K=K, d=d, chi=chi)
                    bf_mean = model.forward_indexed(U_list, idx_list).mean().item()
                    contr_mean = contract_rho_form_p(model, rho_list).item()
                    diff_a = abs(bf_mean - contr_mean)
                    max_diff_a = max(max_diff_a, diff_a)
                    max_rand_mean = max(max_rand_mean, bf_mean)
                    if bf_mean > bound + 1e-12:
                        all_under_bound = False

                # Product state from top eigenvectors
                prod_model = FormP(K=K, d=d, chi=chi)
                for k in range(K):
                    prod_model.A[k].zero_()
                    prod_model.A[k][0, :, 0] = top_evecs[k]
                prod_bf_mean = prod_model.forward_indexed(U_list, idx_list).mean().item()
                prod_contr_mean = contract_rho_form_p(prod_model, rho_list).item()
                prod_diff_bound = abs(prod_bf_mean - bound)
                prod_diff_a = abs(prod_bf_mean - prod_contr_mean)
                max_diff_a = max(max_diff_a, prod_diff_a)

                ok = (
                    (max_diff_a <= 1e-10)
                    and all_under_bound
                    and (prod_diff_bound <= 1e-10)
                )
                status = "PASS" if ok else "FAIL"
                print(
                    f"{status} Check3_FormP_Bound(d={d},K={K}): bound={bound:.12e} "
                    f"max_rand_mean={max_rand_mean:.12e} prod_state_mean={prod_bf_mean:.12e} "
                    f"max_abs_diff_a={max_diff_a:.12e} prod_vs_bound_diff={prod_diff_bound:.12e}"
                )


def main():
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    set_all_seeds(42)

    logger = TeeLogger("g1_check.log")
    sys.stdout = logger
    try:
        check_1_form_s_operator()
        check_2_bounds()
        check_3_form_p_bound()
    finally:
        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    main()
