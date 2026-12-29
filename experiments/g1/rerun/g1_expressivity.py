import json
import math
import random
import sys
import time
import numpy as np
import scipy.stats
import torch

from g1_models import FormM, FormN, FormP, FormS, normalize_rows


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


def bce_loss(g: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    g_c = g.clamp(1e-6, 1.0 - 1e-6)
    return -(y * torch.log(g_c) + (1.0 - y) * torch.log(1.0 - g_c)).mean()


def compute_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos_mask = labels >= 0.5
    n_pos = int(pos_mask.sum())
    n_neg = int((~pos_mask).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = scipy.stats.rankdata(scores, method="average")
    rank_sum_pos = float(ranks[pos_mask].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def eval_metrics(model, U_list, idx_list, y: torch.Tensor) -> dict:
    with torch.no_grad():
        g = model.forward_indexed(U_list, idx_list)
        loss = bce_loss(g, y).item()
        g_np = g.cpu().numpy()
        y_np = y.cpu().numpy()
        pos_mask = y_np >= 0.5
        neg_mask = ~pos_mask
        mean_g_pos = float(g_np[pos_mask].mean())
        mean_g_neg = float(g_np[neg_mask].mean())
        acc = float(((g_np >= 0.5) == pos_mask).mean())
        auc = float(compute_auc(g_np, y_np))
    return {
        "mean_g_pos": mean_g_pos,
        "mean_g_neg": mean_g_neg,
        "acc": acc,
        "auc": auc,
        "loss": float(loss),
    }


def make_task_a(C: int, seed: int, d: int = 8, K: int = 3):
    set_all_seeds(seed)
    n_ent = 60
    assert n_ent % C == 0
    per_class = n_ent // C
    classes = np.repeat(np.arange(C), per_class)

    # C random orthonormal prototypes in R^d
    Q, _ = torch.linalg.qr(torch.randn(d, C), mode="reduced")
    protos = Q.T  # (C, d)

    eps = torch.randn(n_ent, d) * (0.3 / math.sqrt(d))
    U = normalize_rows(protos[torch.as_tensor(classes, dtype=torch.long)] + eps)
    U_list = [U, U, U]

    # Enumerate all positive tuples (all 3 in same class)
    pos_all = []
    for c in range(C):
        members = np.where(classes == c)[0]
        for i in members:
            for j in members:
                for k in members:
                    pos_all.append((int(i), int(j), int(k)))
    rng = np.random.default_rng(seed)
    pos_perm = rng.permutation(len(pos_all))
    pos_selected = [pos_all[idx] for idx in pos_perm[:4000]]
    pos_train = pos_selected[:2000]
    pos_test = pos_selected[2000:4000]

    # Sample 4000 unique negative tuples
    neg_set = set()
    neg_list = []
    while len(neg_list) < 4000:
        batch = rng.integers(0, n_ent, size=(8192, K))
        for row in batch:
            i, j, k = int(row[0]), int(row[1]), int(row[2])
            if not (classes[i] == classes[j] == classes[k]):
                t = (i, j, k)
                if t not in neg_set:
                    neg_set.add(t)
                    neg_list.append(t)
                    if len(neg_list) == 4000:
                        break
    neg_train = neg_list[:2000]
    neg_test = neg_list[2000:4000]

    def pack(pos_tuples, neg_tuples):
        tuples = pos_tuples + neg_tuples
        labels = [1.0] * len(pos_tuples) + [0.0] * len(neg_tuples)
        arr = np.array(tuples, dtype=np.int64)
        idx_list = [torch.as_tensor(arr[:, col], dtype=torch.long) for col in range(K)]
        y = torch.tensor(labels, dtype=torch.float64)
        return idx_list, y

    train_idx, train_y = pack(pos_train, neg_train)
    test_idx, test_y = pack(pos_test, neg_test)
    return {
        "name": f"Task_A_C{C}",
        "has_test": True,
        "U_list": U_list,
        "train_idx": train_idx,
        "train_y": train_y,
        "test_idx": test_idx,
        "test_y": test_y,
    }


def make_task_b(seed: int, d: int = 8, K: int = 3):
    set_all_seeds(seed)
    n_ent = 60
    s = torch.rand(n_ent, dtype=torch.float64)
    eps = torch.randn(n_ent, d - 2, dtype=torch.float64) * 0.1
    raw = torch.cat(
        [
            torch.cos(0.5 * math.pi * s).unsqueeze(1),
            torch.sin(0.5 * math.pi * s).unsqueeze(1),
            eps,
        ],
        dim=1,
    )
    U = normalize_rows(raw)
    U_list = [U, U, U]
    s_np = s.numpy()

    rng = np.random.default_rng(seed)
    pos_set, neg_set = set(), set()
    pos_list, neg_list = [], []
    while len(pos_list) < 4000 or len(neg_list) < 4000:
        batch = rng.integers(0, n_ent, size=(16384, K))
        sums = s_np[batch[:, 0]] + s_np[batch[:, 1]] + s_np[batch[:, 2]]
        for idx in range(len(batch)):
            t = (int(batch[idx, 0]), int(batch[idx, 1]), int(batch[idx, 2]))
            if sums[idx] >= 1.8:
                if len(pos_list) < 4000 and t not in pos_set:
                    pos_set.add(t)
                    pos_list.append(t)
            else:
                if len(neg_list) < 4000 and t not in neg_set:
                    neg_set.add(t)
                    neg_list.append(t)

    def pack(pos_tuples, neg_tuples):
        tuples = pos_tuples + neg_tuples
        labels = [1.0] * len(pos_tuples) + [0.0] * len(neg_tuples)
        arr = np.array(tuples, dtype=np.int64)
        idx_list = [torch.as_tensor(arr[:, col], dtype=torch.long) for col in range(K)]
        y = torch.tensor(labels, dtype=torch.float64)
        return idx_list, y

    train_idx, train_y = pack(pos_list[:2000], neg_list[:2000])
    test_idx, test_y = pack(pos_list[2000:4000], neg_list[2000:4000])
    return {
        "name": "Task_B",
        "has_test": True,
        "U_list": U_list,
        "train_idx": train_idx,
        "train_y": train_y,
        "test_idx": test_idx,
        "test_y": test_y,
    }


def make_task_c(M: int, seed: int, d: int = 8, K: int = 3):
    set_all_seeds(seed)
    n_ent = 30
    U_list = [normalize_rows(torch.randn(n_ent, d)) for _ in range(K)]
    rng = np.random.default_rng(seed)
    chosen = set()
    tuples = []
    while len(tuples) < 2 * M:
        row = rng.integers(0, n_ent, size=K)
        t = (int(row[0]), int(row[1]), int(row[2]))
        if t not in chosen:
            chosen.add(t)
            tuples.append(t)
    arr = np.array(tuples, dtype=np.int64)
    idx_list = [torch.as_tensor(arr[:, col], dtype=torch.long) for col in range(K)]
    y = torch.tensor([1.0] * M + [0.0] * M, dtype=torch.float64)
    return {
        "name": f"Task_C_M{M}",
        "has_test": False,
        "U_list": U_list,
        "train_idx": idx_list,
        "train_y": y,
        "test_idx": None,
        "test_y": None,
    }


def build_model(cfg: dict, K: int = 3, d: int = 8):
    form = cfg["form"]
    if form == "P":
        return FormP(K=K, d=d, chi=cfg["chi"])
    if form == "S":
        chi = cfg["chi"]
        return FormS(K=K, d=d, chi_list=[1] + [chi] * K, q=cfg["q"], m=cfg["m"])
    if form == "N":
        return FormN(K=K, d=d, chi=cfg["chi"])
    if form == "M":
        return FormM(K=K, d=d)
    raise ValueError(f"Unknown form {form}")


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_run(cfg: dict, task: dict, lr: float, seed: int, steps: int = 2000):
    set_all_seeds(seed)
    model = build_model(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    U_list = task["U_list"]
    train_idx = task["train_idx"]
    train_y = task["train_y"]

    for _ in range(steps):
        optimizer.zero_grad()
        g = model.forward_indexed(U_list, train_idx)
        loss = bce_loss(g, train_y)
        loss.backward()
        optimizer.step()

    train_metrics = eval_metrics(model, U_list, train_idx, train_y)
    test_metrics = None
    if task["has_test"]:
        test_metrics = eval_metrics(model, U_list, task["test_idx"], task["test_y"])
    return train_metrics, test_metrics


def aggregate_runs(runs: list) -> dict:
    keys = ["mean_g_pos", "mean_g_neg", "acc", "auc", "loss"]
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in runs], dtype=np.float64)
        out[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "values": [float(v) for v in vals],
        }
    return out


def fmt_ms(stat: dict, decimals: int = 4) -> str:
    return f"{stat['mean']:.{decimals}f}±{stat['std']:.{decimals}f}"


def print_task_table(task_name: str, has_test: bool, cfg_results: list):
    print(f"\n=== {task_name} ===")
    if has_test:
        header = (
            f"{'Config':<11} {'Params':>6} {'LR':>6} | "
            f"{'Tr_G+':>13} {'Tr_G-':>13} {'Tr_Acc':>13} {'Tr_AUC':>13} {'Tr_Loss':>13} | "
            f"{'Te_G+':>13} {'Te_G-':>13} {'Te_Acc':>13} {'Te_AUC':>13}"
        )
        print(header)
        print("-" * len(header))
        for item in cfg_results:
            tr = item["train"]
            te = item["test"]
            print(
                f"{item['config']:<11} {item['params']:>6d} {item['chosen_lr']:>6.3f} | "
                f"{fmt_ms(tr['mean_g_pos']):>13} {fmt_ms(tr['mean_g_neg']):>13} "
                f"{fmt_ms(tr['acc']):>13} {fmt_ms(tr['auc']):>13} {fmt_ms(tr['loss']):>13} | "
                f"{fmt_ms(te['mean_g_pos']):>13} {fmt_ms(te['mean_g_neg']):>13} "
                f"{fmt_ms(te['acc']):>13} {fmt_ms(te['auc']):>13}"
            )
    else:
        header = (
            f"{'Config':<11} {'Params':>6} {'LR':>6} | "
            f"{'G+':>13} {'G-':>13} {'Acc':>13} {'AUC':>13} {'Loss':>13}"
        )
        print(header)
        print("-" * len(header))
        for item in cfg_results:
            tr = item["train"]
            print(
                f"{item['config']:<11} {item['params']:>6d} {item['chosen_lr']:>6.3f} | "
                f"{fmt_ms(tr['mean_g_pos']):>13} {fmt_ms(tr['mean_g_neg']):>13} "
                f"{fmt_ms(tr['acc']):>13} {fmt_ms(tr['auc']):>13} {fmt_ms(tr['loss']):>13}"
            )


def main():
    t0 = time.time()
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)

    logger = TeeLogger("g1_expressivity.log")
    sys.stdout = logger
    try:
        configs = [
            {"name": "P_chi2", "form": "P", "chi": 2},
            {"name": "P_chi4", "form": "P", "chi": 4},
            {"name": "P_chi8", "form": "P", "chi": 8},
            {"name": "S_q1_chi4", "form": "S", "q": 1, "chi": 4, "m": 2},
            {"name": "S_q1_chi8", "form": "S", "q": 1, "chi": 8, "m": 4},
            {"name": "S_q2_chi4", "form": "S", "q": 2, "chi": 4, "m": 2},
            {"name": "S_q2_chi8", "form": "S", "q": 2, "chi": 8, "m": 4},
            {"name": "S_q4_chi4", "form": "S", "q": 4, "chi": 4, "m": 2},
            {"name": "S_q4_chi8", "form": "S", "q": 4, "chi": 8, "m": 4},
            {"name": "N_chi4", "form": "N", "chi": 4},
            {"name": "N_chi8", "form": "N", "chi": 8},
            {"name": "M", "form": "M"},
        ]

        print("Trainable parameter counts:")
        param_counts = {}
        for cfg in configs:
            set_all_seeds(0)
            n_p = count_params(build_model(cfg))
            param_counts[cfg["name"]] = n_p
            print(f"  {cfg['name']:<11}: {n_p}")
        sys.stdout.flush()

        tasks = [
            make_task_a(C=3, seed=1001),
            make_task_a(C=6, seed=1002),
            make_task_b(seed=1003),
            make_task_c(M=8, seed=1004),
            make_task_c(M=32, seed=1005),
            make_task_c(M=128, seed=1006),
        ]

        lrs = [0.003, 0.01, 0.03]
        seeds = [101, 102, 103]
        steps = 2000

        all_results = {
            "settings": {
                "K": 3,
                "d": 8,
                "steps": steps,
                "lrs": lrs,
                "seeds": seeds,
                "dtype": "float64",
                "num_threads": 2,
            },
            "param_counts": param_counts,
            "tasks": {},
        }

        print("\nRunning experiments...", flush=True)
        for task in tasks:
            t_task = time.time()
            task_name = task["name"]
            cfg_results = []
            task_dict = {"has_test": task["has_test"], "configs": {}}

            for cfg in configs:
                t_cfg = time.time()
                lr_records = {}
                best_lr = None
                best_loss = float("inf")

                for lr in lrs:
                    tr_runs = []
                    te_runs = []
                    for seed in seeds:
                        tr_m, te_m = train_one_run(cfg, task, lr=lr, seed=seed, steps=steps)
                        tr_runs.append(tr_m)
                        if te_m is not None:
                            te_runs.append(te_m)
                    tr_agg = aggregate_runs(tr_runs)
                    te_agg = aggregate_runs(te_runs) if task["has_test"] else None
                    lr_records[str(lr)] = {"train": tr_agg, "test": te_agg}
                    mean_loss = tr_agg["loss"]["mean"]
                    if mean_loss < best_loss:
                        best_loss = mean_loss
                        best_lr = lr

                chosen = lr_records[str(best_lr)]
                item = {
                    "config": cfg["name"],
                    "params": param_counts[cfg["name"]],
                    "chosen_lr": best_lr,
                    "train": chosen["train"],
                    "test": chosen["test"],
                    "all_lrs": lr_records,
                }
                cfg_results.append(item)
                task_dict["configs"][cfg["name"]] = item
                elapsed_cfg = time.time() - t_cfg
                print(
                    f"  [{task_name}] {cfg['name']:<11} best_lr={best_lr:<5} "
                    f"train_loss={best_loss:.4f} ({elapsed_cfg:.1f}s)",
                    flush=True,
                )

            all_results["tasks"][task_name] = {
                "has_test": task["has_test"],
                "results": cfg_results,
            }
            print(f"Finished {task_name} in {time.time() - t_task:.1f}s", flush=True)

        print("\n" + "=" * 80)
        print("SUMMARY TABLES (mean±std over 3 seeds at chosen lr)")
        print("=" * 80)
        for task in tasks:
            task_name = task["name"]
            print_task_table(
                task_name,
                task["has_test"],
                all_results["tasks"][task_name]["results"],
            )

        with open("results.json", "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)

        print(f"\nTotal runtime: {time.time() - t0:.1f}s. Saved results.json.", flush=True)
    finally:
        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    main()
