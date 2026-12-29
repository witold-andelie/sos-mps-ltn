import math
import torch
import torch.nn as nn
from ref_g1_models import FormP, FormS, normalize_rows


def form_p_contract(model: FormP, R_list) -> torch.Tensor:
    """Compute <W| R_0 x ... x R_{K-1} |W> / Z for FormP."""
    E = torch.ones((1, 1), dtype=model.A[0].dtype, device=model.A[0].device)
    for k in range(model.K):
        Ak = model.A[k]
        EA = torch.einsum("ac,aib->cib", E, Ak)
        EAR = torch.einsum("cib,ij->cjb", EA, R_list[k])
        E = torch.einsum("cjb,cjd->bd", EAR, Ak)
    Z = model.compute_Z().clamp_min(1e-30)
    return E[0, 0] / Z


def form_s_contract(model: FormS, R_list) -> torch.Tensor:
    """Propagate density operator through FormS using R_list = [R_0, ..., R_{K-1}]."""
    T_list = model.get_T_list()
    dtype = T_list[0].dtype
    device = T_list[0].device
    sigma = torch.ones((1, 1), dtype=dtype, device=device)
    for k in range(model.K):
        chi_prev = model.chi_list[k]
        chi_next = model.chi_list[k + 1]
        X = torch.einsum("ac,ij->aicj", sigma, R_list[k]).reshape(
            chi_prev * model.d, chi_prev * model.d
        )
        Tk = T_list[k]
        Y = Tk @ X @ Tk.T
        Y_r = Y.view(chi_next, model.q, chi_next, model.q)
        sigma = torch.einsum("kqlq->kl", Y_r)
    return torch.diagonal(sigma)[: model.m].sum()


def exact_sat_and_means(model, U: torch.Tensor, b_vals: torch.Tensor, form: str):
    """Return (sat, mean_A, mean_AB) via exact tensor contraction."""
    N = U.shape[0]
    rho = (U.T @ U) / N
    rho_b = ((U * b_vals.unsqueeze(-1)).T @ U) / N
    K = model.K
    R_A = [rho] * K
    R_AB = [rho_b] + [rho] * (K - 1)
    contract_fn = form_p_contract if form == "P" else form_s_contract
    mean_A = contract_fn(model, R_A)
    mean_AB = contract_fn(model, R_AB)
    sat = 1.0 - mean_A + mean_AB
    return sat, mean_A, mean_AB


class TeeLogger:
    """Write stdout to both terminal and a log file."""

    def __init__(self, log_path: str):
        self.file = open(log_path, "w", encoding="utf-8")

    def log(self, msg: str = ""):
        print(msg, flush=True)
        self.file.write(msg + "\n")
        self.file.flush()

    def close(self):
        self.file.close()
