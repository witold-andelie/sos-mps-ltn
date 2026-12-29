"""LSTM baseline for FD001 RUL. Model selection on the validation engines only."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cmapss import load_npz, phm08_score, rmse
from util import (
    Tee,
    WallClock,
    count_params,
    print_resource_end,
    save_json,
    set_seed,
    setup_device,
)


class RULLSTM(nn.Module):
    def __init__(self, hidden1: int, hidden2: int, dropout: float = 0.2):
        super().__init__()
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.dropout = dropout
        self.lstm1 = nn.LSTM(14, hidden1, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden2, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.lstm1(x)
        y = self.drop1(y)
        y, _ = self.lstm2(y)
        y = self.drop2(y[:, -1, :])
        return self.head(y).squeeze(-1)


def loaders(split: dict, batch: int, with_val: bool, device_cpu: bool = True):
    def make(X, y, shuffle):
        ds = TensorDataset(
            torch.from_numpy(np.ascontiguousarray(X)),
            torch.from_numpy(np.ascontiguousarray(y)),
        )
        return DataLoader(ds, batch_size=batch, shuffle=shuffle, drop_last=False)

    out = {"tr": make(split["X_tr"], split["y_tr"], True)}
    if with_val:
        out["va"] = make(split["X_va"], split["y_va"], False)
    if "X_te" in split:
        out["te"] = make(split["X_te"], split["y_te"], False)
        out["te_raw"] = split["yraw_te"]
        out["te_capped"] = split["y_te"]
    return out


@torch.no_grad()
def eval_rmse(model, loader, device) -> float:
    model.eval()
    sq = 0.0
    n = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        pred = model(xb)
        sq += torch.sum((pred - yb) ** 2).item()
        n += yb.numel()
    return float(np.sqrt(sq / max(n, 1)))


@torch.no_grad()
def predict(model, loader, device) -> np.ndarray:
    model.eval()
    outs = []
    for xb, _ in loader:
        outs.append(model(xb.to(device)).detach().cpu().numpy())
    return np.concatenate(outs, axis=0)


def train_one(
    model,
    loaders_,
    device,
    epochs: int,
    lr: float,
    patience: int,
    clock: WallClock,
    use_val: bool,
):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_rmse = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    history = []
    stalled = 0
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        if clock.expired():
            print(f"wall-clock stop at epoch {ep}")
            break
        model.train()
        total = 0.0
        n = 0
        for xb, yb in loaders_["tr"]:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * yb.numel()
            n += yb.numel()
        tr_rmse = float(np.sqrt(total / max(n, 1)))
        rec = {"epoch": ep, "train_mse_sqrt": tr_rmse}
        if use_val:
            va = eval_rmse(model, loaders_["va"], device)
            rec["val_rmse"] = va
            if va < best_rmse - 1e-4:
                best_rmse = va
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stalled = 0
            else:
                stalled += 1
            print(f"epoch {ep:03d}  train_rmse={tr_rmse:.4f}  val_rmse={va:.4f}  "
                  f"best={best_rmse:.4f}@{best_epoch}  stalled={stalled}")
            if stalled >= patience:
                print(f"early stop at epoch {ep}, best epoch {best_epoch}")
                break
        else:
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_rmse = tr_rmse
            print(f"epoch {ep:03d}  train_rmse={tr_rmse:.4f}")
        history.append(rec)
    model.load_state_dict(best_state)
    model.to(device)
    train_s = time.perf_counter() - t0
    return {
        "best_epoch": best_epoch,
        "best_val_rmse": best_rmse if use_val else None,
        "history": history,
        "train_seconds": train_s,
        "epochs_ran": len(history),
    }


def evaluate_test(model, loaders_, device) -> dict:
    pred = predict(model, loaders_["te"], device)
    y_c = loaders_["te_capped"]
    y_u = loaders_["te_raw"]
    return {
        "test_rmse_capped": rmse(pred, y_c),
        "test_rmse_uncapped": rmse(pred, y_u),
        "test_phm_capped": phm08_score(pred, y_c),
        "test_phm_uncapped": phm08_score(pred, y_u),
        "pred": pred.tolist(),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["val", "final"], required=True)
    p.add_argument("--hidden1", type=int, default=0)
    p.add_argument("--hidden2", type=int, default=0)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=str, default="0,1,2")
    return p.parse_args()


def main():
    args = parse_args()
    device = setup_device()
    clock = WallClock(28 * 60)
    if args.phase == "val":
        split = load_npz(Path("data/split_val.npz"))
        ld = loaders(split, args.batch, with_val=True)
        configs = []
        if args.hidden1 and args.hidden2:
            configs = [(args.hidden1, args.hidden2)]
        else:
            configs = [(32, 64), (64, 64)]
        tried = []
        best = None
        for h1, h2 in configs:
            set_seed(args.seed)
            model = RULLSTM(h1, h2, args.dropout).to(device)
            npar = count_params(model)
            print(f"=== LSTM h={h1}/{h2} dropout={args.dropout} params={npar} seed={args.seed}")
            rec = train_one(
                model, ld, device, args.epochs, args.lr, args.patience, clock, True
            )
            va = eval_rmse(model, ld["va"], device)
            rec.update(
                {
                    "hidden1": h1,
                    "hidden2": h2,
                    "dropout": args.dropout,
                    "params": npar,
                    "val_rmse": va,
                    "seed": args.seed,
                }
            )
            print(f"config h={h1}/{h2} val_rmse={va:.4f} best_epoch={rec['best_epoch']}")
            tried.append(rec)
            if best is None or va < best["val_rmse"]:
                best = rec
                torch.save(model.state_dict(), "results/lstm_val_best.pt")
        out = {"phase": "val", "tried": tried, "selected": {
            "hidden1": best["hidden1"],
            "hidden2": best["hidden2"],
            "dropout": best["dropout"],
            "val_rmse": best["val_rmse"],
            "best_epoch": best["best_epoch"],
            "params": best["params"],
        }}
        resources = print_resource_end()
        out["resources"] = resources
        save_json("results/lstm_val.json", out)
        print("SELECTED", out["selected"])
        return 0

    # final: retrain on all 100 engines for selected epochs, 3 seeds, test eval
    split = load_npz(Path("data/split_full.npz"))
    ld = loaders(split, args.batch, with_val=False)
    h1, h2 = args.hidden1, args.hidden2
    if not (h1 and h2):
        sel = Path("results/lstm_val.json")
        import json
        with open(sel, encoding="utf-8") as f:
            payload = json.load(f)
        h1 = payload["selected"]["hidden1"]
        h2 = payload["selected"]["hidden2"]
        if args.epochs == 50:
            args.epochs = int(payload["selected"]["best_epoch"])
        args.dropout = float(payload["selected"].get("dropout", args.dropout))
    seeds = [int(s) for s in args.seeds.split(",") if s]
    seed_rows = []
    for seed in seeds:
        set_seed(seed)
        model = RULLSTM(h1, h2, args.dropout).to(device)
        npar = count_params(model)
        print(f"=== FINAL LSTM h={h1}/{h2} epochs={args.epochs} seed={seed} params={npar}")
        rec = train_one(
            model, ld, device, args.epochs, args.lr, patience=10**9, clock=clock, use_val=False
        )
        tes = evaluate_test(model, ld, device)
        rec.update(tes)
        rec.update({"seed": seed, "hidden1": h1, "hidden2": h2, "params": npar,
                    "dropout": args.dropout, "epochs": args.epochs})
        print(
            f"seed {seed}  test_rmse_capped={tes['test_rmse_capped']:.4f}  "
            f"uncapped={tes['test_rmse_uncapped']:.4f}  "
            f"phm_capped={tes['test_phm_capped']:.2f}"
        )
        rec.pop("pred", None)
        seed_rows.append(rec)
        torch.save(model.state_dict(), f"results/lstm_final_seed{seed}.pt")
    caps = np.array([r["test_rmse_capped"] for r in seed_rows])
    uncs = np.array([r["test_rmse_uncapped"] for r in seed_rows])
    phms = np.array([r["test_phm_capped"] for r in seed_rows])
    summary = {
        "phase": "final",
        "hidden1": h1,
        "hidden2": h2,
        "dropout": args.dropout,
        "epochs": args.epochs,
        "params": seed_rows[0]["params"],
        "seeds": seeds,
        "per_seed": seed_rows,
        "test_rmse_capped_mean": float(caps.mean()),
        "test_rmse_capped_std": float(caps.std(ddof=1) if len(caps) > 1 else 0.0),
        "test_rmse_uncapped_mean": float(uncs.mean()),
        "test_rmse_uncapped_std": float(uncs.std(ddof=1) if len(uncs) > 1 else 0.0),
        "test_phm_capped_mean": float(phms.mean()),
        "test_phm_capped_std": float(phms.std(ddof=1) if len(phms) > 1 else 0.0),
    }
    resources = print_resource_end()
    summary["resources"] = resources
    save_json("results/lstm_final.json", summary)
    print("FINAL SUMMARY", {k: summary[k] for k in summary if k not in ("per_seed", "resources")})
    return 0


if __name__ == "__main__":
    Path("results").mkdir(parents=True, exist_ok=True)
    args = parse_args()
    tag = f"lstm_{args.phase}"
    if args.hidden1:
        tag += f"_h{args.hidden1}_{args.hidden2}"
    if args.phase == "final":
        tag += f"_seed{args.seed}" if args.seed and args.seeds == "0,1,2" else "_final"
    log = f"results/{tag}.log"
    # parse_args already consumed argv; reopen by reconstructing
    with Tee(log):
        print("log", log)
        sys.exit(main())
