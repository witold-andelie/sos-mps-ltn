import json
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from ref_g1_models import FormP, FormS, normalize_rows
from ref_g1b_common import (
    TeeLogger,
    exact_sat_and_means,
    form_p_contract,
    form_s_contract,
)


SEEDS = [0, 1, 2, 3, 4]
STEPS = 1500
LR = 0.01
N_ENT = 60
K_ARITY = 3
D_EMB = 8
F_DIM = 16
CHI = 4
Q_A = 2
M_A = 2
Q_D = 4
M_D = 4


def generate_dataset(seed: int, noise_s: float):
    """Generate synthetic entity features, B labels, and A tuples for a given seed and noise level."""
    g = torch.Generator().manual_seed(10000 + seed)
    M = torch.randn(F_DIM, 3, generator=g)
    Q, _ = torch.linalg.qr(M, mode="reduced")
    prototypes = Q.T  # (3, 16)
    classes = torch.arange(N_ENT) // 20
    eps = torch.randn(N_ENT, F_DIM, generator=g) * (noise_s / math.sqrt(F_DIM))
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


def build_predicate(form: str, K: int, d: int, chi: int, q: int, m: int):
    if form == "P":
        return FormP(K=K, d=d, chi=chi)
    return FormS(K=K, d=d, chi_list=[1] + [chi] * K, q=q, m=m)


def contract_binary(model_D, U: torch.Tensor, form: str) -> torch.Tensor:
    rho = (U.T @ U) / U.shape[0]
    if form == "P":
        return form_p_contract(model_D, [rho, rho])
    return form_s_contract(model_D, [rho, rho])


def mean_std(vals):
    t = torch.tensor(vals, dtype=torch.float64)
    return t.mean().item(), t.std(unbiased=True).item()


def run_part0(logger: TeeLogger):
    """Verify binary contraction vs brute force for Form P and Form S, plus spectral bound."""
    torch.manual_seed(0)
    N_check = 9
    d_check = 4
    U = normalize_rows(torch.randn(N_check, d_check))
    rho = (U.T @ U) / N_check

    i0 = torch.arange(N_check).repeat_interleave(N_check)
    i1 = torch.arange(N_check).repeat(N_check)

    model_P = build_predicate("P", K=2, d=d_check, chi=4, q=4, m=4)
    model_S = build_predicate("S", K=2, d=d_check, chi=4, q=4, m=4)

    with torch.no_grad():
        brute_P = model_P.forward_indexed([U, U], [i0, i1]).mean().item()
        contract_P = form_p_contract(model_P, [rho, rho]).item()
        lmax = torch.linalg.eigvalsh(rho).max().item()
        lmax2 = lmax * lmax

        brute_S = model_S.forward_indexed([U, U], [i0, i1]).mean().item()
        contract_S = form_s_contract(model_S, [rho, rho]).item()

    diff_P = abs(contract_P - brute_P)
    diff_S = abs(contract_S - brute_S)
    pass_P = (diff_P <= 1e-12) and (contract_P <= lmax2 + 1e-12)
    pass_S = diff_S <= 1e-12

    logger.log("=== PART 0: CONTRACTION AND BOUND CHECKS ===")
    logger.log(
        f"{'PASS' if pass_P else 'FAIL'} | Form P (N={N_check}, d={d_check}): "
        f"contract={contract_P:.12f} brute={brute_P:.12f} diff={diff_P:.3e} | "
        f"mean(D)={contract_P:.12f} <= lambda_max(rho)^2={lmax2:.12f} (margin={lmax2 - contract_P:.3e})"
    )
    logger.log(
        f"{'PASS' if pass_S else 'FAIL'} | Form S (N={N_check}, d={d_check}): "
        f"contract={contract_S:.12f} brute={brute_S:.12f} diff={diff_S:.3e}"
    )
    logger.log("")

    return {
        "form_P": {
            "pass": pass_P,
            "contract": contract_P,
            "brute": brute_P,
            "diff": diff_P,
            "lambda_max": lmax,
            "lambda_max_sq": lmax2,
        },
        "form_S": {
            "pass": pass_S,
            "contract": contract_S,
            "brute": brute_S,
            "diff": diff_S,
        },
    }


def run_part1_single(form: str, alpha: float, noise_s: float, seed: int, steps: int):
    data = generate_dataset(seed, noise_s)
    features = data["features"]

    torch.manual_seed(20000 + seed)
    W = nn.Parameter(torch.randn(D_EMB, F_DIM) / math.sqrt(F_DIM))
    v = nn.Parameter(torch.randn(D_EMB) / math.sqrt(D_EMB))
    c = nn.Parameter(torch.zeros(()))
    model_A = build_predicate(form, K=K_ARITY, d=D_EMB, chi=CHI, q=Q_A, m=M_A)

    params = [W, v, c] + list(model_A.parameters())
    optimizer = torch.optim.Adam(params, lr=LR)

    for _ in range(1, steps + 1):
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
        else:
            sat, _, _ = exact_sat_and_means(model_A, U, b_all, form)
            loss = loss_A + loss_B + alpha * (1.0 - sat)

        loss.backward()
        optimizer.step()

    with torch.no_grad():
        U_end = normalize_rows(features @ W.T)
        b_end = torch.sigmoid(U_end @ v + c)

        b_eval_pred = b_end[data["b_eval_idx"]]
        b_eval_y = data["b_eval_y"]
        b_acc = (
            ((b_eval_pred >= 0.5).to(torch.float64) == b_eval_y)
            .to(torch.float64)
            .mean()
            .item()
        )
        b_auc = compute_auc(b_eval_y, b_eval_pred)
        c0_mask = b_eval_y > 0.5
        b_recall_c0 = (b_eval_pred[c0_mask] >= 0.5).to(torch.float64).mean().item()

        a_pos_pred = model_A.forward_indexed(
            [U_end, U_end, U_end], data["a_eval_pos_idx"]
        )
        a_neg_pred = model_A.forward_indexed(
            [U_end, U_end, U_end], data["a_eval_neg_idx"]
        )
        a_acc = 0.5 * (
            (a_pos_pred >= 0.5).to(torch.float64).mean().item()
            + (a_neg_pred < 0.5).to(torch.float64).mean().item()
        )

        exact_sat, exact_mean_A, _ = exact_sat_and_means(model_A, U_end, b_end, form)

    return {
        "b_acc": b_acc,
        "b_auc": b_auc,
        "b_recall_c0": b_recall_c0,
        "a_acc": a_acc,
        "exact_sat": exact_sat.item(),
        "exact_mean_A": exact_mean_A.item(),
    }


def run_part2_single(form: str, gamma: float, seed: int, steps: int):
    noise_s = 0.5
    alpha = 1.0
    data = generate_dataset(seed, noise_s)
    features = data["features"]
    classes = data["classes"]

    torch.manual_seed(20000 + seed)
    W = nn.Parameter(torch.randn(D_EMB, F_DIM) / math.sqrt(F_DIM))
    v = nn.Parameter(torch.randn(D_EMB) / math.sqrt(D_EMB))
    c = nn.Parameter(torch.zeros(()))
    model_A = build_predicate(form, K=K_ARITY, d=D_EMB, chi=CHI, q=Q_A, m=M_A)
    model_D = build_predicate(form, K=2, d=D_EMB, chi=CHI, q=Q_D, m=M_D)

    params = [W, v, c] + list(model_A.parameters()) + list(model_D.parameters())
    optimizer = torch.optim.Adam(params, lr=LR)

    with torch.no_grad():
        U_init = normalize_rows(features @ W.T)
        erank_start, _ = rho_stats(U_init)
        satD_start = contract_binary(model_D, U_init, form).item()

    traj_seed0 = {}
    if seed == 0:
        traj_seed0["0"] = {"erank": erank_start, "satD": satD_start}

    for step in range(1, steps + 1):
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

        sat, _, _ = exact_sat_and_means(model_A, U, b_all, form)
        loss = loss_A + loss_B + alpha * (1.0 - sat)

        if gamma != 0.0:
            satD = contract_binary(model_D, U, form)
            loss = loss + gamma * (1.0 - satD)

        loss.backward()
        optimizer.step()

        if seed == 0 and step % 100 == 0:
            with torch.no_grad():
                U_step = normalize_rows(features @ W.T)
                er_step, _ = rho_stats(U_step)
                satD_step = contract_binary(model_D, U_step, form).item()
                traj_seed0[str(step)] = {"erank": er_step, "satD": satD_step}

    with torch.no_grad():
        U_end = normalize_rows(features @ W.T)
        b_end = torch.sigmoid(U_end @ v + c)

        b_eval_pred = b_end[data["b_eval_idx"]]
        b_eval_y = data["b_eval_y"]
        b_acc = (
            ((b_eval_pred >= 0.5).to(torch.float64) == b_eval_y)
            .to(torch.float64)
            .mean()
            .item()
        )

        a_pos_pred = model_A.forward_indexed(
            [U_end, U_end, U_end], data["a_eval_pos_idx"]
        )
        a_neg_pred = model_A.forward_indexed(
            [U_end, U_end, U_end], data["a_eval_neg_idx"]
        )
        a_acc = 0.5 * (
            (a_pos_pred >= 0.5).to(torch.float64).mean().item()
            + (a_neg_pred < 0.5).to(torch.float64).mean().item()
        )

        satD_end = contract_binary(model_D, U_end, form).item()
        erank_end, max_eig_end = rho_stats(U_end)
        max_eig_sq_end = max_eig_end * max_eig_end
        cos_diff, cos_same = cosine_stats(U_end, classes)

    metrics = {
        "satD": satD_end,
        "max_eig_end": max_eig_end,
        "max_eig_sq_end": max_eig_sq_end,
        "erank_start": erank_start,
        "erank_end": erank_end,
        "cos_diff": cos_diff,
        "cos_same": cos_same,
        "b_acc": b_acc,
        "a_acc": a_acc,
    }
    return metrics, traj_seed0


def main():
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    logger = TeeLogger("g1c_axiom.log")
    t_total0 = time.perf_counter()

    try:
        part0_res = run_part0(logger)

        steps = STEPS
        forms = ["P", "S"]
        noises = [0.5, 1.0, 1.5, 2.0]
        alphas = [0.0, 1.0, 10.0]
        gammas = [0.0, 1.0, 10.0, 100.0]

        p1_conditions = [
            (form, s, alpha) for form in forms for s in noises for alpha in alphas
        ]
        p2_conditions = [(form, gamma) for form in forms for gamma in gammas]
        total_conditions = len(p1_conditions) + len(p2_conditions)

        p1_metric_keys = [
            "b_acc",
            "b_auc",
            "b_recall_c0",
            "a_acc",
            "exact_sat",
            "exact_mean_A",
        ]
        p2_metric_keys = [
            "satD",
            "max_eig_end",
            "max_eig_sq_end",
            "erank_start",
            "erank_end",
            "cos_diff",
            "cos_same",
            "b_acc",
            "a_acc",
        ]

        logger.log(
            f"=== PART 1: LABEL EFFICIENCY WITH HEADROOM "
            f"({len(p1_conditions)} conditions x {len(SEEDS)} seeds x {steps} steps) ==="
        )
        p1_results = []
        p1_lookup = {}

        for idx, (form, s, alpha) in enumerate(p1_conditions, start=1):
            t0 = time.perf_counter()
            per_seed = []
            for seed in SEEDS:
                m = run_part1_single(form, alpha, s, seed, steps)
                per_seed.append({"seed": seed, "metrics": m})

            summary = {}
            for k in p1_metric_keys:
                mean_v, std_v = mean_std([row["metrics"][k] for row in per_seed])
                summary[k] = {"mean": mean_v, "std": std_v}

            elapsed = time.perf_counter() - t0
            entry = {
                "form": form,
                "s": s,
                "alpha": alpha,
                "steps": steps,
                "elapsed_sec": elapsed,
                "summary": summary,
                "per_seed": per_seed,
            }
            p1_results.append(entry)
            p1_lookup[(form, s, alpha)] = entry

            logger.log(
                f"[P1 {idx:02d}/{len(p1_conditions)}] Form={form} s={s:<3g} alpha={alpha:<4g} | "
                f"B_acc={summary['b_acc']['mean']:.4f}+/-{summary['b_acc']['std']:.4f} "
                f"B_auc={summary['b_auc']['mean']:.4f}+/-{summary['b_auc']['std']:.4f} "
                f"B_rec0={summary['b_recall_c0']['mean']:.4f}+/-{summary['b_recall_c0']['std']:.4f} "
                f"A_acc={summary['a_acc']['mean']:.4f}+/-{summary['a_acc']['std']:.4f} "
                f"sat={summary['exact_sat']['mean']:.4f} "
                f"meanA={summary['exact_mean_A']['mean']:.4f} ({elapsed:.2f}s)"
            )

            if idx == 1:
                est_total = elapsed * total_conditions
                logger.log(
                    f"  [Timing estimate after condition 1: {elapsed:.2f}s/cond -> ~{est_total:.1f}s total for {total_conditions} conditions]"
                )
                if est_total > 1500.0:
                    scale = 1500.0 / est_total
                    new_steps = max(200, int(steps * scale))
                    logger.log(
                        f"  [Timing adjustment: estimated {est_total:.1f}s > 1500s; reducing steps from {steps} to {new_steps}]"
                    )
                    steps = new_steps

        # Paired differences for Part 1
        paired_diffs = []
        for form in forms:
            for s in noises:
                b0 = [r["metrics"]["b_acc"] for r in p1_lookup[(form, s, 0.0)]["per_seed"]]
                b1 = [r["metrics"]["b_acc"] for r in p1_lookup[(form, s, 1.0)]["per_seed"]]
                b10 = [r["metrics"]["b_acc"] for r in p1_lookup[(form, s, 10.0)]["per_seed"]]

                d_1_0 = [x - y for x, y in zip(b1, b0)]
                d_10_0 = [x - y for x, y in zip(b10, b0)]

                m1, sd1 = mean_std(d_1_0)
                imp1 = sum(1 for d in d_1_0 if d > 0.0)
                m10, sd10 = mean_std(d_10_0)
                imp10 = sum(1 for d in d_10_0 if d > 0.0)

                paired_diffs.append(
                    {
                        "form": form,
                        "s": s,
                        "alpha1_minus_0": {
                            "mean": m1,
                            "std": sd1,
                            "improved_count": imp1,
                            "per_seed": d_1_0,
                        },
                        "alpha10_minus_0": {
                            "mean": m10,
                            "std": sd10,
                            "improved_count": imp10,
                            "per_seed": d_10_0,
                        },
                    }
                )

        logger.log("")
        logger.log("=== PART 1 SUMMARY TABLE (mean +/- std over 5 seeds) ===")
        p1_header = (
            f"{'Form':<4} {'s':<4} {'alpha':<5} | "
            f"{'B_acc':<15} {'B_auc':<15} {'B_rec0':<15} | "
            f"{'A_acc':<15} {'exact_sat':<15} {'mean_A':<15}"
        )
        logger.log(p1_header)
        logger.log("-" * len(p1_header))
        for c in p1_results:
            sm = c["summary"]

            def fmt(k):
                return f"{sm[k]['mean']:.4f}+/-{sm[k]['std']:.4f}".ljust(15)

            logger.log(
                f"{c['form']:<4} {c['s']:<4g} {c['alpha']:<5g} | "
                f"{fmt('b_acc')} {fmt('b_auc')} {fmt('b_recall_c0')} | "
                f"{fmt('a_acc')} {fmt('exact_sat')} {fmt('exact_mean_A')}"
            )

        logger.log("")
        logger.log("=== PART 1 PAIRED DIFFERENCES ON B_ACC (over 5 seeds) ===")
        pd_header = (
            f"{'Form':<4} {'s':<4} | "
            f"{'a=1 - a=0 (mean+/-std)':<23} {'imp':<4} | "
            f"{'a=10 - a=0 (mean+/-std)':<23} {'imp':<4}"
        )
        logger.log(pd_header)
        logger.log("-" * len(pd_header))
        for pd in paired_diffs:
            d1 = pd["alpha1_minus_0"]
            d10 = pd["alpha10_minus_0"]
            s1 = f"{d1['mean']:+.4f}+/-{d1['std']:.4f}".ljust(23)
            s10 = f"{d10['mean']:+.4f}+/-{d10['std']:.4f}".ljust(23)
            logger.log(
                f"{pd['form']:<4} {pd['s']:<4g} | "
                f"{s1} {d1['improved_count']}/5  | "
                f"{s10} {d10['improved_count']}/5"
            )

        logger.log("")
        logger.log(
            f"=== PART 2: UNIVERSAL AXIOM AND COLLAPSE "
            f"({len(p2_conditions)} conditions x {len(SEEDS)} seeds x {steps} steps) ==="
        )
        p2_results = []
        p2_lookup = {}

        for idx, (form, gamma) in enumerate(p2_conditions, start=1):
            t0 = time.perf_counter()
            per_seed = []
            traj_seed0 = None
            for seed in SEEDS:
                m, traj = run_part2_single(form, gamma, seed, steps)
                per_seed.append({"seed": seed, "metrics": m})
                if seed == 0:
                    traj_seed0 = traj

            summary = {}
            for k in p2_metric_keys:
                mean_v, std_v = mean_std([row["metrics"][k] for row in per_seed])
                summary[k] = {"mean": mean_v, "std": std_v}

            elapsed = time.perf_counter() - t0
            entry = {
                "form": form,
                "gamma": gamma,
                "steps": steps,
                "elapsed_sec": elapsed,
                "summary": summary,
                "per_seed": per_seed,
                "seed0_every_100": traj_seed0,
            }
            p2_results.append(entry)
            p2_lookup[(form, gamma)] = entry

            logger.log(
                f"[P2 {idx:02d}/{len(p2_conditions)}] Form={form} gamma={gamma:<5g} | "
                f"satD={summary['satD']['mean']:.4f}+/-{summary['satD']['std']:.4f} "
                f"lmax={summary['max_eig_end']['mean']:.4f} "
                f"lmax2={summary['max_eig_sq_end']['mean']:.4f} "
                f"erank={summary['erank_start']['mean']:.3f}->{summary['erank_end']['mean']:.3f}+/-{summary['erank_end']['std']:.3f} "
                f"cos_d={summary['cos_diff']['mean']:.4f} cos_s={summary['cos_same']['mean']:.4f} "
                f"B_acc={summary['b_acc']['mean']:.4f} A_acc={summary['a_acc']['mean']:.4f} ({elapsed:.2f}s)"
            )
            traj_str = " ".join(
                f"{st}:({traj_seed0[str(st)]['erank']:.3f},{traj_seed0[str(st)]['satD']:.4f})"
                for st in range(0, steps + 1, 100)
                if str(st) in traj_seed0
            )
            logger.log(f"  [Seed 0 every 100 steps step:(erank,satD)] {traj_str}")

        logger.log("")
        logger.log("=== PART 2 SUMMARY TABLE (mean +/- std over 5 seeds) ===")
        p2_header = (
            f"{'Form':<4} {'gamma':<5} | "
            f"{'satD':<15} {'lam_max':<15} {'lam_max^2':<15} | "
            f"{'erank_start':<15} {'erank_end':<15} | "
            f"{'cos_diff':<15} {'cos_same':<15} | "
            f"{'B_acc':<15} {'A_acc':<15}"
        )
        logger.log(p2_header)
        logger.log("-" * len(p2_header))
        for c in p2_results:
            sm = c["summary"]

            def fmt(k):
                return f"{sm[k]['mean']:.4f}+/-{sm[k]['std']:.4f}".ljust(15)

            logger.log(
                f"{c['form']:<4} {c['gamma']:<5g} | "
                f"{fmt('satD')} {fmt('max_eig_end')} {fmt('max_eig_sq_end')} | "
                f"{fmt('erank_start')} {fmt('erank_end')} | "
                f"{fmt('cos_diff')} {fmt('cos_same')} | "
                f"{fmt('b_acc')} {fmt('a_acc')}"
            )

        # Deliverable section 4 checks
        logger.log("")
        logger.log("=== DELIVERABLE SECTION 4 STATEMENT CHECKS ===")
        s_below_09 = [
            s for s in noises if p1_lookup[("S", s, 0.0)]["summary"]["b_acc"]["mean"] < 0.9
        ]
        stmt1 = len(s_below_09) > 0
        logger.log(
            f"1. {'met' if stmt1 else 'not met'} | Form S alpha=0 B_acc by s: "
            + ", ".join(
                f"s={s:g}:{p1_lookup[('S', s, 0.0)]['summary']['b_acc']['mean']:.4f}"
                for s in noises
            )
        )

        pd_by_s = {pd["s"]: pd for pd in paired_diffs if pd["form"] == "S"}
        qualifying_s = []
        for s in s_below_09:
            for key, a_lbl in [("alpha1_minus_0", "1"), ("alpha10_minus_0", "10")]:
                d = pd_by_s[s][key]
                if d["mean"] >= 0.05 and d["improved_count"] >= 4:
                    qualifying_s.append(
                        f"(s={s:g}, alpha={a_lbl}: diff={d['mean']:+.4f}, imp={d['improved_count']}/5)"
                    )
        stmt2 = len(qualifying_s) > 0
        logger.log(
            f"2. {'met' if stmt2 else 'not met'} | "
            + (
                "qualifying: " + "; ".join(qualifying_s)
                if qualifying_s
                else "no (s, alpha) in {s where alpha=0 < 0.9} achieved mean diff >= 0.05 and >= 4/5 improved: "
                + "; ".join(
                    f"s={s:g} a=1:{pd_by_s[s]['alpha1_minus_0']['mean']:+.4f}({pd_by_s[s]['alpha1_minus_0']['improved_count']}/5) "
                    f"a=10:{pd_by_s[s]['alpha10_minus_0']['mean']:+.4f}({pd_by_s[s]['alpha10_minus_0']['improved_count']}/5)"
                    for s in s_below_09
                )
            )
        )

        a_drops = []
        stmt3 = True
        for form in forms:
            for s in noises:
                a0 = p1_lookup[(form, s, 0.0)]["summary"]["a_acc"]["mean"]
                a10 = p1_lookup[(form, s, 10.0)]["summary"]["a_acc"]["mean"]
                drop = a0 - a10
                a_drops.append(f"Form {form} s={s:g}: {a0:.4f}->{a10:.4f} (drop={drop:+.4f})")
                if drop > 0.05:
                    stmt3 = False
        logger.log(f"3. {'met' if stmt3 else 'not met'} | " + "; ".join(a_drops))

        max_violation = -1e9
        stmt4 = True
        for g_val in gammas:
            for row in p2_lookup[("P", g_val)]["per_seed"]:
                viol = row["metrics"]["satD"] - row["metrics"]["max_eig_sq_end"]
                if viol > max_violation:
                    max_violation = viol
                if row["metrics"]["satD"] > row["metrics"]["max_eig_sq_end"] + 1e-9:
                    stmt4 = False
        logger.log(
            f"4. {'met' if stmt4 else 'not met'} | Form P max(satD - lambda_max^2) across all gammas/seeds = {max_violation:.3e} (threshold 1e-9)"
        )

        p_100 = p2_lookup[("P", 100.0)]["summary"]
        stmt5 = (p_100["erank_end"]["mean"] < 1.5) or (p_100["satD"]["mean"] < 0.6)
        logger.log(
            f"5. {'met' if stmt5 else 'not met'} | Form P gamma=100: erank_end={p_100['erank_end']['mean']:.4f}, satD={p_100['satD']['mean']:.4f}"
        )

        s_0 = p2_lookup[("S", 0.0)]["summary"]
        s_100 = p2_lookup[("S", 100.0)]["summary"]
        er_diff = abs(s_100["erank_end"]["mean"] - s_0["erank_end"]["mean"])
        b_diff = abs(s_100["b_acc"]["mean"] - s_0["b_acc"]["mean"])
        stmt6 = (s_100["satD"]["mean"] >= 0.9) and (er_diff <= 0.3) and (b_diff <= 0.02)
        logger.log(
            f"6. {'met' if stmt6 else 'not met'} | Form S gamma=100 vs gamma=0: "
            f"satD={s_100['satD']['mean']:.4f}, "
            f"erank_end={s_100['erank_end']['mean']:.4f} vs {s_0['erank_end']['mean']:.4f} (|diff|={er_diff:.4f}), "
            f"B_acc={s_100['b_acc']['mean']:.4f} vs {s_0['b_acc']['mean']:.4f} (|diff|={b_diff:.4f})"
        )

        all_results = {
            "config": {
                "seeds": SEEDS,
                "steps_initial": STEPS,
                "steps_used": steps,
                "lr": LR,
                "N": N_ENT,
                "K_A": K_ARITY,
                "K_D": 2,
                "d": D_EMB,
                "f_dim": F_DIM,
                "chi": CHI,
                "q_A": Q_A,
                "m_A": M_A,
                "q_D": Q_D,
                "m_D": M_D,
                "std_type": "sample (unbiased, ddof=1)",
            },
            "part0": part0_res,
            "part1": {
                "conditions": p1_results,
                "paired_differences": paired_diffs,
            },
            "part2": {
                "conditions": p2_results,
            },
        }
        with open("results.json", "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)

        total_elapsed = time.perf_counter() - t_total0
        logger.log("")
        logger.log(f"Finished in {total_elapsed:.2f}s. Wrote results.json and g1c_axiom.log.")
    finally:
        logger.close()


if __name__ == "__main__":
    main()
