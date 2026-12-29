import itertools
import math
import torch
from ref_g1_models import FormP, FormS, normalize_rows
from g1b_common import TeeLogger, exact_sat_and_means


def brute_force_stats(model, U: torch.Tensor, b_vals: torch.Tensor):
    N = U.shape[0]
    K = model.K
    tuples = list(itertools.product(range(N), repeat=K))
    idx_tensor = torch.tensor(tuples, dtype=torch.long)
    idx_list = [idx_tensor[:, k] for k in range(K)]
    A_vals = model.forward_indexed([U] * K, idx_list)
    b1_vals = b_vals[idx_list[0]]
    mean_A = A_vals.mean()
    mean_AB = (A_vals * b1_vals).mean()
    sat = (1.0 - A_vals + A_vals * b1_vals).mean()
    return sat, mean_A, mean_AB


def run_checks_for_form(form: str, seed: int, logger: TeeLogger):
    torch.manual_seed(seed)
    N, K, d, f_dim = 7, 3, 4, 6
    chi = 4
    f = torch.randn(N, f_dim)
    W = torch.nn.Parameter(torch.randn(d, f_dim) / math.sqrt(f_dim))
    v = torch.randn(d) / math.sqrt(d)
    c = torch.randn(())

    if form == "P":
        model = FormP(K=K, d=d, chi=chi)
    else:
        model = FormS(K=K, d=d, chi_list=[1] + [chi] * K, q=2, m=2)

    with torch.no_grad():
        U_det = normalize_rows(f @ W.T)
        b_det = torch.sigmoid(U_det @ v + c)
        bf_sat, bf_mean_A, bf_mean_AB = brute_force_stats(model, U_det, b_det)
        c_sat, c_mean_A, c_mean_AB = exact_sat_and_means(model, U_det, b_det, form)

    diff_mean_A = (c_mean_A - bf_mean_A).abs().item()
    diff_mean_AB = (c_mean_AB - bf_mean_AB).abs().item()
    max_mean_diff = max(diff_mean_A, diff_mean_AB)
    tol_contract = 1e-12
    status1 = "PASS" if max_mean_diff < tol_contract else "FAIL"
    logger.log(
        f"{status1} | Form {form} check 1 (means vs brute force, N={N}, K={K}, d={d}): "
        f"max_abs_diff={max_mean_diff:.3e} "
        f"(mean_A diff={diff_mean_A:.3e}, mean_AB diff={diff_mean_AB:.3e})"
    )

    diff_sat = (c_sat - bf_sat).abs().item()
    status2 = "PASS" if diff_sat < tol_contract else "FAIL"
    logger.log(
        f"{status2} | Form {form} check 2 (sat contraction vs brute force): "
        f"abs_diff={diff_sat:.3e} (contract={c_sat.item():.12f}, brute={bf_sat.item():.12f})"
    )

    # Check 3: autograd d(sat)/dW vs central finite differences on 20 random entries
    if W.grad is not None:
        W.grad.zero_()
    U = normalize_rows(f @ W.T)
    b_vals = torch.sigmoid(U @ v + c)
    sat_auto, _, _ = exact_sat_and_means(model, U, b_vals, form)
    sat_auto.backward()
    grad_auto = W.grad.detach().clone()

    perm = torch.randperm(d * f_dim)[:20]
    eps = 1e-6
    max_grad_diff = 0.0
    with torch.no_grad():
        for flat_idx in perm.tolist():
            r, col = divmod(flat_idx, f_dim)
            orig = W.data[r, col].item()

            W.data[r, col] = orig + eps
            U_p = normalize_rows(f @ W.T)
            b_p = torch.sigmoid(U_p @ v + c)
            sat_p, _, _ = exact_sat_and_means(model, U_p, b_p, form)

            W.data[r, col] = orig - eps
            U_m = normalize_rows(f @ W.T)
            b_m = torch.sigmoid(U_m @ v + c)
            sat_m, _, _ = exact_sat_and_means(model, U_m, b_m, form)

            W.data[r, col] = orig
            fd = ((sat_p - sat_m) / (2.0 * eps)).item()
            ag = grad_auto[r, col].item()
            max_grad_diff = max(max_grad_diff, abs(fd - ag))

    tol_grad = 1e-8
    status3 = "PASS" if max_grad_diff < tol_grad else "FAIL"
    logger.log(
        f"{status3} | Form {form} check 3 (d(sat)/dW autograd vs central FD, 20 entries, eps={eps}): "
        f"max_abs_diff={max_grad_diff:.3e}"
    )
    return status1 == "PASS" and status2 == "PASS" and status3 == "PASS"


def main():
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    logger = TeeLogger("g1b_check.log")
    try:
        ok_s = run_checks_for_form("S", seed=101, logger=logger)
        ok_p = run_checks_for_form("P", seed=202, logger=logger)
        if not (ok_s and ok_p):
            raise SystemExit(1)
    finally:
        logger.close()


if __name__ == "__main__":
    main()
