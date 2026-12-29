import json
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from ref_g1_models import FormP, FormS, normalize_rows
from g1b_common import TeeLogger, exact_sat_and_means


SEEDS = [0, 1, 2, 3, 4]
STEPS = 1500
LR = 0.01
N_ENT = 60
K_ARITY = 3
D_EMB = 8
F_DIM = 16
CHI = 4
Q_KRAUS = 2
M_READOUT = 2
SAMPLED_BATCH = 256


def generate_dataset(seed: int):
    g = torch.Generator().manual_seed(10000 + seed)
    M = torch.randn(F_DIM, 3, generator=g)
    Q, _ = torch.linalg.qr(M, mode="reduced")
    prototypes = Q.T  # (3, 16)
    classes = torch.arange(N_ENT) // 20
    eps = torch.randn(N_ENT, F_DIM, generator=g) * (0.5 / math.sqrt(F_DIM))
    features = prototypes[classes] + eps

    b_train_list = []
    b_eval_list = []
    for c in range(3):
        idx_c = torch.where(classes == c)[0]
        perm_c = idx_c[torch.randperm(20, generator=g)]
        b_train_list.append(perm_c[:2])
        b_eval_list.append(perm_c[2:])
    b_train_idx = torch.cat(b_train_list)
    b_eval_idx = torch.cat(b_eval_list)
    b_train_y = (classes[b_train_idx] == 0).to(torch.float64)
    b_eval_y = (classes[b_eval_idx] == 0).to(torch.float64)

    # 100 train + 2000 eval unique positive tuples (all in class 0: indices 0..19)
    pos_perm = torch.randperm(8000, generator=g)[:2100]
    pos_tuples = torch.stack(
        [pos_perm // 400, (pos_perm // 20) % 20, pos_perm % 20], dim=-1
    )

    # 100 train + 2000 eval unique negative tuples (not all in class 0)
    neg_seen = set()
    neg_list = []
    while len(neg_list) < 2100:
        cand = torch.randint(0, N_ENT, (4096, 3), generator=g)
        is_pos = (cand[:, 0] < 20) & (cand[:, 1] < 20) & (cand[:, 2] < 20)
        cand_neg = cand[~is_pos]
        for row in cand_neg.tolist():
            key = (row[0], row[1], row[2])
            if key not in neg_seen:
                neg_seen.add(key)
                neg_list.append(row)
                if len(neg_list) == 2100:
                    break
    neg_tuples = torch.tensor(neg_list, dtype=torch.long)

    a_train_tuples = torch.cat([pos_tuples[:100], neg_tuples[:100]], dim=0)
    a_train_idx = [a_train_tuples[:, k] for k in range(K_ARITY)]
    a_train_y = torch.cat([torch.ones(100), torch.zeros(100)], dim=0)

    a_eval_pos_idx = [pos_tuples[100:, k] for k in range(K_ARITY)]
    a_eval_neg_idx = [neg_tuples[100:, k] for k in range(K_ARITY)]

    return {
        "classes": classes,
        "features": features,
        "b_train_idx": b_train_idx,
        "b_train_y": b_train_y,
        "b_eval_idx": b_eval_idx,
        "b_eval_y": b_eval_y,
        "a_train_idx": a_train_idx,
        "a_train_y": a_train_y,
        "a_eval_pos_idx": a_eval_pos_idx,
        "a_eval_neg_idx": a_eval_neg_idx,
    }


def compute_auc(y_true: torch.Tensor, y_score: torch.Tensor) -> float:
    pos = y_score[y_true > 0.5]
    neg = y_score[y_true <= 0.5]
    gt = (pos[:, None] > neg[None, :]).to(torch.float64)
    eq = (pos[:, None] == neg[None, :]).to(torch.float64)
    return (gt + 0.5 * eq).mean().item()


def rho_stats(U: torch.Tensor):
    rho = (U.T @ U) / U.shape[0]
    eigvals = torch.linalg.eigvalsh(rho).clamp_min(0.0)
    eigvals = eigvals / eigvals.sum().clamp_min(1e-30)
    mask = eigvals > 1e-15
    erank = torch.exp(-(eigvals[mask] * torch.log(eigvals[mask])).sum()).item()
    max_eig = eigvals.max().item()
    return erank, max_eig


def cosine_stats(U: torch.Tensor, classes: torch.Tensor):
    cos_abs = (U @ U.T).abs()
    eye = torch.eye(U.shape[0], dtype=torch.bool)
    same_cls = (classes[:, None] == classes[None, :]) & (~eye)
    diff_cls = classes[:, None] != classes[None, :]
    return cos_abs[diff_cls].mean().item(), cos_abs[same_cls].mean().item()


def run_single(form: str, alpha: float, quantifier: str, seed: int):
    data = generate_dataset(seed)
    features = data["features"]
    classes = data["classes"]

    torch.manual_seed(20000 + seed)
    W = nn.Parameter(torch.randn(D_EMB, F_DIM) / math.sqrt(F_DIM))
    v = nn.Parameter(torch.randn(D_EMB) / math.sqrt(D_EMB))
    c = nn.Parameter(torch.zeros(()))

    if form == "P":
        model_A = FormP(K=K_ARITY, d=D_EMB, chi=CHI)
    else:
        model_A = FormS(
            K=K_ARITY, d=D_EMB, chi_list=[1] + [CHI] * K_ARITY, q=Q_KRAUS, m=M_READOUT
        )

    params = [W, v, c] + list(model_A.parameters())
    optimizer = torch.optim.Adam(params, lr=LR)
    g_samp = torch.Generator().manual_seed(30000 + seed)

    with torch.no_grad():
        U_init = normalize_rows(features @ W.T)
        erank_start, _ = rho_stats(U_init)

    erank_traj = {}
    if seed == 0:
        erank_traj["0"] = erank_start

    for step in range(1, STEPS + 1):
        optimizer.zero_grad()
        U = normalize_rows(features @ W.T)
        b_all = torch.sigmoid(U @ v + c)

        a_pred = model_A.forward_indexed([U, U, U], data["a_train_idx"])
        loss_A = F.binary_cross_entropy(
            a_pred.clamp(1e-12, 1.0 - 1e-12), data["a_train_y"]
        )

        b_pred = b_all[data["b_train_idx"]]
        loss_B = F.binary_cross_entropy(
            b_pred.clamp(1e-12, 1.0 - 1e-12), data["b_train_y"]
        )

        if alpha == 0.0:
            loss = loss_A + loss_B
        elif quantifier == "exact":
            sat, _, _ = exact_sat_and_means(model_A, U, b_all, form)
            loss = loss_A + loss_B + alpha * (1.0 - sat)
        else:
            samp = torch.randint(0, N_ENT, (SAMPLED_BATCH, K_ARITY), generator=g_samp)
            a_s = model_A.forward_indexed(
                [U, U, U], [samp[:, 0], samp[:, 1], samp[:, 2]]
            )
            b_s = b_all[samp[:, 0]]
            sat_s = (1.0 - a_s + a_s * b_s).mean()
            loss = loss_A + loss_B + alpha * (1.0 - sat_s)

        loss.backward()
        optimizer.step()

        if seed == 0 and step % 100 == 0:
            with torch.no_grad():
                U_step = normalize_rows(features @ W.T)
                er_step, _ = rho_stats(U_step)
                erank_traj[str(step)] = er_step

    with torch.no_grad():
        U_end = normalize_rows(features @ W.T)
        b_end = torch.sigmoid(U_end @ v + c)

        b_eval_pred = b_end[data["b_eval_idx"]]
        b_eval_y = data["b_eval_y"]
        b_acc = ((b_eval_pred >= 0.5).to(torch.float64) == b_eval_y).to(torch.float64).mean().item()
        b_auc = compute_auc(b_eval_y, b_eval_pred)

        a_pos_pred = model_A.forward_indexed([U_end, U_end, U_end], data["a_eval_pos_idx"])
        a_neg_pred = model_A.forward_indexed([U_end, U_end, U_end], data["a_eval_neg_idx"])
        a_pos_mean = a_pos_pred.mean().item()
        a_neg_mean = a_neg_pred.mean().item()
        a_acc = 0.5 * (
            (a_pos_pred >= 0.5).to(torch.float64).mean().item()
            + (a_neg_pred < 0.5).to(torch.float64).mean().item()
        )

        exact_sat, exact_mean_A, _ = exact_sat_and_means(model_A, U_end, b_end, form)
        erank_end, max_eig_end = rho_stats(U_end)
        cos_diff, cos_same = cosine_stats(U_end, classes)

    metrics = {
        "b_acc": b_acc,
        "b_auc": b_auc,
        "a_pos_mean": a_pos_mean,
        "a_neg_mean": a_neg_mean,
        "a_acc": a_acc,
        "exact_sat": exact_sat.item(),
        "exact_mean_A": exact_mean_A.item(),
        "erank_start": erank_start,
        "erank_end": erank_end,
        "max_eig_end": max_eig_end,
        "cos_diff": cos_diff,
        "cos_same": cos_same,
    }
    return metrics, erank_traj


def mean_std(vals):
    t = torch.tensor(vals, dtype=torch.float64)
    return t.mean().item(), t.std(unbiased=True).item()


def main():
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    logger = TeeLogger("g1b_collapse.log")
    t_total0 = time.perf_counter()

    conditions = []
    for form in ["P", "S"]:
        conditions.append((form, 0.0, "exact"))
        for alpha in [0.1, 1.0, 10.0]:
            for quant in ["exact", "sampled"]:
                conditions.append((form, alpha, quant))

    metric_keys = [
        "b_acc",
        "b_auc",
        "a_pos_mean",
        "a_neg_mean",
        "a_acc",
        "exact_sat",
        "exact_mean_A",
        "erank_start",
        "erank_end",
        "max_eig_end",
        "cos_diff",
        "cos_same",
    ]

    all_results = {
        "config": {
            "seeds": SEEDS,
            "steps": STEPS,
            "lr": LR,
            "N": N_ENT,
            "K": K_ARITY,
            "d": D_EMB,
            "f_dim": F_DIM,
            "chi": CHI,
            "q": Q_KRAUS,
            "m": M_READOUT,
            "sampled_batch": SAMPLED_BATCH,
            "std_type": "sample (unbiased, ddof=1)",
        },
        "conditions": [],
    }

    try:
        logger.log(
            f"Starting g1b_collapse: {len(conditions)} conditions x {len(SEEDS)} seeds x {STEPS} steps"
        )
        for idx, (form, alpha, quant) in enumerate(conditions, start=1):
            t0 = time.perf_counter()
            per_seed = []
            erank_traj_seed0 = None
            for seed in SEEDS:
                m, traj = run_single(form, alpha, quant, seed)
                per_seed.append({"seed": seed, "metrics": m})
                if seed == 0:
                    erank_traj_seed0 = traj

            summary = {}
            for k in metric_keys:
                mean_v, std_v = mean_std([s["metrics"][k] for s in per_seed])
                summary[k] = {"mean": mean_v, "std": std_v}

            elapsed = time.perf_counter() - t0
            cond_entry = {
                "form": form,
                "alpha": alpha,
                "quantifier": quant,
                "elapsed_sec": elapsed,
                "summary": summary,
                "per_seed": per_seed,
                "seed0_erank_every_100": erank_traj_seed0,
            }
            all_results["conditions"].append(cond_entry)

            logger.log(
                f"[{idx:02d}/{len(conditions)}] Form={form} alpha={alpha:g} quant={quant:<7s} | "
                f"B_acc={summary['b_acc']['mean']:.4f}+/-{summary['b_acc']['std']:.4f} "
                f"B_auc={summary['b_auc']['mean']:.4f}+/-{summary['b_auc']['std']:.4f} "
                f"A_acc={summary['a_acc']['mean']:.4f} "
                f"sat={summary['exact_sat']['mean']:.4f} "
                f"meanA={summary['exact_mean_A']['mean']:.4f} "
                f"erank={summary['erank_start']['mean']:.3f}->{summary['erank_end']['mean']:.3f}+/-{summary['erank_end']['std']:.3f} "
                f"lmax={summary['max_eig_end']['mean']:.3f} "
                f"({elapsed:.2f}s)"
            )

        with open("results.json", "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)

        logger.log("")
        logger.log("=== SUMMARY TABLE (mean +/- std over 5 seeds) ===")
        header = (
            f"{'Form':<4} {'alpha':<5} {'Quant':<7} | "
            f"{'B_acc':<13} {'B_auc':<13} | "
            f"{'A_pos':<13} {'A_neg':<13} {'A_acc':<13} | "
            f"{'exact_sat':<13} {'mean_A':<13} | "
            f"{'erank_0':<11} {'erank_end':<13} {'lam_max':<13} | "
            f"{'cos_diff':<13} {'cos_same':<13}"
        )
        logger.log(header)
        logger.log("-" * len(header))
        for c in all_results["conditions"]:
            s = c["summary"]

            def fmt(k, w=13):
                return f"{s[k]['mean']:.4f}+/-{s[k]['std']:.4f}".ljust(w)

            def fmt3(k, w=11):
                return f"{s[k]['mean']:.3f}+/-{s[k]['std']:.3f}".ljust(w)

            row = (
                f"{c['form']:<4} {c['alpha']:<5g} {c['quantifier']:<7} | "
                f"{fmt('b_acc')} {fmt('b_auc')} | "
                f"{fmt('a_pos_mean')} {fmt('a_neg_mean')} {fmt('a_acc')} | "
                f"{fmt('exact_sat')} {fmt('exact_mean_A')} | "
                f"{fmt3('erank_start')} {fmt('erank_end')} {fmt('max_eig_end')} | "
                f"{fmt('cos_diff')} {fmt('cos_same')}"
            )
            logger.log(row)

        total_elapsed = time.perf_counter() - t_total0
        logger.log("")
        logger.log(f"Finished all {len(conditions)} conditions in {total_elapsed:.2f}s. Wrote results.json.")
    finally:
        logger.close()


if __name__ == "__main__":
    main()
