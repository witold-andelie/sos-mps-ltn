"""G-MPS / N-MPS / D-MPS training. Selection on validation engines only."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cmapss import (
    N_X,
    N_X_BINS,
    N_Y_BINS,
    bin_centres,
    block_average,
    load_npz,
    phm08_score,
    rmse,
)
from mps_core import MPSCore, central_80_cover, insert_y, local_feature_map, make_dims
from util import Tee, WallClock, print_resource_end, save_json, set_seed, setup_device

D_FEAT = 2  # continuous local map phi(x)=[1-x, x]


def ypos_to_site(ypos: str) -> int:
    if ypos == "end":
        return N_X  # 84, last of 85 sites
    if ypos == "mid":
        return 3 * 14  # after 3 time-blocks (42)
    raise ValueError(ypos)


def kind_of(model_name: str) -> str:
    return {"gmps": "born", "nmps": "nn", "dmps": "disc"}[model_name]


def build_model(model_name: str, chi: int, ypos: str, device, dtype):
    kind = kind_of(model_name)
    y_site = ypos_to_site(ypos)
    if kind == "disc":
        d_x, d_y = D_FEAT, 1
    else:
        d_x, d_y = N_X_BINS, N_Y_BINS
    dims = make_dims(N_X, d_x, d_y, y_site)
    m = MPSCore(dims, chi=chi, kind=kind, y_site=y_site, dtype=dtype)
    return m.to(device)


def make_loader(disc, y, ybin, batch, shuffle):
    ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(disc.astype(np.int64))),
        torch.from_numpy(np.ascontiguousarray(y.astype(np.float32))),
        torch.from_numpy(np.ascontiguousarray(ybin.astype(np.int64))),
    )
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, drop_last=False)


def make_feat_loader(feat, y, batch, shuffle):
    dummy = np.zeros((feat.shape[0],), np.int64)
    ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(feat.astype(np.float32))),
        torch.from_numpy(np.ascontiguousarray(y.astype(np.float32))),
        torch.from_numpy(dummy),
    )
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, drop_last=False)


@torch.no_grad()
def eval_generative(model, loader, device) -> dict:
    model.eval()
    centres = torch.from_numpy(bin_centres()).to(device)
    sq_mean = 0.0
    sq_med = 0.0
    nll_sum = 0.0
    cover = 0.0
    n = 0
    preds_mean = []
    for xb, yb, ybin in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        ybin = ybin.to(device)
        p = model.cond_probs(xb)
        mean = (p * centres).sum(dim=-1)
        cdf = p.cumsum(dim=-1)
        med_idx = (cdf >= 0.5).to(torch.long).argmax(dim=-1)
        med = centres[med_idx]
        nll = -torch.log(p.gather(1, ybin.view(-1, 1)).clamp_min(1e-30)).squeeze(1)
        cov = central_80_cover(p, ybin).to(torch.float32)
        b = yb.numel()
        sq_mean += torch.sum((mean - yb) ** 2).item()
        sq_med += torch.sum((med - yb) ** 2).item()
        nll_sum += nll.sum().item()
        cover += cov.sum().item()
        n += b
        preds_mean.append(mean.detach().cpu().numpy())
    pred = np.concatenate(preds_mean, axis=0)
    return {
        "rmse_mean": float(np.sqrt(sq_mean / max(n, 1))),
        "rmse_median": float(np.sqrt(sq_med / max(n, 1))),
        "nll": nll_sum / max(n, 1),
        "cover80": cover / max(n, 1),
        "pred": pred,
        "n": n,
    }


@torch.no_grad()
def eval_disc(model, loader, device) -> dict:
    model.eval()
    sq = 0.0
    n = 0
    preds = []
    for xb, yb, _ in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        if xb.dtype.is_floating_point:
            pred = model.disc_predict_feat(local_feature_map(xb))
        else:
            pred = model.disc_predict(xb)
        sq += torch.sum((pred - yb) ** 2).item()
        n += yb.numel()
        preds.append(pred.detach().cpu().numpy())
    pred = np.concatenate(preds, axis=0)
    return {"rmse_mean": float(np.sqrt(sq / max(n, 1))), "pred": pred, "n": n}


def train_one(model, kind, ld, device, epochs, lr, patience, clock, use_val):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stalled = 0
    history = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        if clock.expired():
            print(f"wall-clock stop at epoch {ep}")
            break
        model.train()
        total = 0.0
        n = 0
        for xb, yb, ybin in ld["tr"]:
            xb = xb.to(device)
            yb = yb.to(device)
            ybin = ybin.to(device)
            opt.zero_grad(set_to_none=True)
            if kind == "disc":
                if xb.dtype.is_floating_point:
                    pred = model.disc_predict_feat(local_feature_map(xb))
                else:
                    pred = model.disc_predict(xb)
                loss = torch.mean((pred - yb) ** 2)
            else:
                s = insert_y(xb, ybin, model.y_site)
                loss = model.joint_nll(s).mean()
            if not torch.isfinite(loss):
                print(f"non-finite loss at epoch {ep}, skip step")
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * yb.numel()
            n += yb.numel()
        tr_loss = total / max(n, 1)
        rec = {"epoch": ep, "train_loss": tr_loss}
        if use_val:
            if kind == "disc":
                va = eval_disc(model, ld["va"], device)
            else:
                va = eval_generative(model, ld["va"], device)
            va_rmse = va["rmse_mean"]
            rec["val_rmse"] = va_rmse
            rec["val_nll"] = va.get("nll")
            rec["val_cover80"] = va.get("cover80")
            rec["val_rmse_median"] = va.get("rmse_median")
            print(
                f"epoch {ep:03d}  train_loss={tr_loss:.4f}  val_rmse={va_rmse:.4f}"
                + (f"  val_nll={va['nll']:.4f}  cover80={va['cover80']:.3f}" if kind != "disc" else "")
                + f"  best={best:.4f}@{best_epoch}"
            )
            if va_rmse < best - 1e-4:
                best = va_rmse
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stalled = 0
            else:
                stalled += 1
            if stalled >= patience:
                print(f"early stop at epoch {ep}, best epoch {best_epoch}")
                break
        else:
            best_epoch = ep
            best = tr_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"epoch {ep:03d}  train_loss={tr_loss:.4f}")
        history.append(rec)
    model.load_state_dict(best_state)
    model.to(device)
    return {
        "best_epoch": best_epoch,
        "best_val_rmse": best if use_val else None,
        "history": history,
        "train_seconds": time.perf_counter() - t0,
        "epochs_ran": len(history),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["gmps", "nmps", "dmps"], required=True)
    p.add_argument("--phase", choices=["val", "final"], required=True)
    p.add_argument("--chi", type=int, default=0)
    p.add_argument("--ypos", choices=["end", "mid", ""], default="")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--tag", type=str, default="")
    return p.parse_args()


def test_metrics(model, kind, ld, split, device) -> dict:
    if kind == "disc":
        te_loader = make_feat_loader(block_average(split["X_te"]), split["y_te"], 256, False)
    else:
        te_loader = make_loader(split["disc_te"], split["y_te"], split["ybin_te"], 256, False)
    if kind == "disc":
        ev = eval_disc(model, te_loader, device)
        pred = ev["pred"]
        extra = {}
    else:
        ev = eval_generative(model, te_loader, device)
        pred = ev["pred"]
        extra = {
            "test_nll": ev["nll"],
            "test_cover80": ev["cover80"],
            "test_rmse_median_capped": ev["rmse_median"],
        }
    y_c = split["y_te"]
    y_u = split["yraw_te"]
    out = {
        "test_rmse_capped": rmse(pred, y_c),
        "test_rmse_uncapped": rmse(pred, y_u),
        "test_phm_capped": phm08_score(pred, y_c),
        "test_phm_uncapped": phm08_score(pred, y_u),
        **extra,
    }
    return out


def main():
    args = parse_args()
    device = setup_device()
    dtype = torch.float32
    clock = WallClock(28 * 60)
    kind = kind_of(args.model)

    if args.phase == "val":
        split = load_npz(Path("data/split_val.npz"))
        if kind == "disc":
            ld = {
                "tr": make_feat_loader(block_average(split["X_tr"]), split["y_tr"], args.batch, True),
                "va": make_feat_loader(block_average(split["X_va"]), split["y_va"], args.batch, False),
            }
        else:
            ld = {
                "tr": make_loader(split["disc_tr"], split["y_tr"], split["ybin_tr"], args.batch, True),
                "va": make_loader(split["disc_va"], split["y_va"], split["ybin_va"], args.batch, False),
            }
        chis = [args.chi] if args.chi else [8, 16, 32]
        yposs = [args.ypos] if args.ypos else ["end", "mid"]
        tried = []
        best = None
        for chi in chis:
            for ypos in yposs:
                if clock.expired():
                    print("wall-clock: stopping remaining configs")
                    break
                set_seed(args.seed)
                model = build_model(args.model, chi, ypos, device, dtype)
                npar = model.n_parameters()
                print(f"=== {args.model} chi={chi} ypos={ypos} params={npar} seed={args.seed}")
                rec = train_one(
                    model, kind, ld, device, args.epochs, args.lr, args.patience, clock, True
                )
                if kind == "disc":
                    va = eval_disc(model, ld["va"], device)
                else:
                    va = eval_generative(model, ld["va"], device)
                row = {
                    "chi": chi,
                    "ypos": ypos,
                    "y_site": ypos_to_site(ypos),
                    "params": npar,
                    "val_rmse": va["rmse_mean"],
                    "val_rmse_median": va.get("rmse_median"),
                    "val_nll": va.get("nll"),
                    "val_cover80": va.get("cover80"),
                    "best_epoch": rec["best_epoch"],
                    "train_seconds": rec["train_seconds"],
                    "epochs_ran": rec["epochs_ran"],
                    "history": rec["history"],
                    "seed": args.seed,
                }
                print(
                    f"config chi={chi} ypos={ypos} val_rmse={row['val_rmse']:.4f} "
                    f"epoch={row['best_epoch']} params={npar}"
                )
                tried.append(row)
                if best is None or row["val_rmse"] < best["val_rmse"]:
                    best = {k: row[k] for k in row if k != "history"}
                    torch.save(
                        model.state_dict(),
                        f"results/{args.model}_val_best.pt",
                    )
        out = {
            "phase": "val",
            "model": args.model,
            "tried": tried,
            "selected": {k: best[k] for k in best if k != "history"} if best else None,
        }
        resources = print_resource_end()
        out["resources"] = resources
        tag = args.tag or f"{args.model}_val"
        save_json(f"results/{tag}.json", out)
        print("SELECTED", out["selected"])
        return 0

    # final
    split = load_npz(Path("data/split_full.npz"))
    if kind == "disc":
        ld = {
            "tr": make_feat_loader(block_average(split["X_tr"]), split["y_tr"], args.batch, True),
        }
    else:
        ld = {
            "tr": make_loader(split["disc_tr"], split["y_tr"], split["ybin_tr"], args.batch, True),
        }
    chi, ypos, n_epochs = args.chi, args.ypos, args.epochs
    if not chi or not ypos:
        # load selected from val json
        path = Path(f"results/{args.model}_val.json")
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        sel = payload["selected"]
        chi = chi or int(sel["chi"])
        ypos = ypos or sel["ypos"]
        if args.epochs == 30:
            n_epochs = int(sel["best_epoch"])
    seeds = [int(s) for s in args.seeds.split(",") if s]
    seed_rows = []
    for seed in seeds:
        set_seed(seed)
        model = build_model(args.model, chi, ypos, device, dtype)
        npar = model.n_parameters()
        print(f"=== FINAL {args.model} chi={chi} ypos={ypos} epochs={n_epochs} seed={seed} params={npar}")
        rec = train_one(
            model, kind, ld, device, n_epochs, args.lr, patience=10**9, clock=clock, use_val=False
        )
        tes = test_metrics(model, kind, ld, split, device)
        rec.update(tes)
        rec.update({"seed": seed, "chi": chi, "ypos": ypos, "params": npar, "epochs": n_epochs})
        print(
            f"seed {seed}  test_rmse_capped={tes['test_rmse_capped']:.4f}  "
            f"uncapped={tes['test_rmse_uncapped']:.4f}  phm={tes['test_phm_capped']:.2f}"
            + (f"  nll={tes.get('test_nll')}  cover80={tes.get('test_cover80')}" if kind != "disc" else "")
        )
        seed_rows.append({k: v for k, v in rec.items() if k != "history"})
        torch.save(model.state_dict(), f"results/{args.model}_final_seed{seed}.pt")
    caps = np.array([r["test_rmse_capped"] for r in seed_rows])
    uncs = np.array([r["test_rmse_uncapped"] for r in seed_rows])
    phms = np.array([r["test_phm_capped"] for r in seed_rows])
    summary = {
        "phase": "final",
        "model": args.model,
        "chi": chi,
        "ypos": ypos,
        "epochs": n_epochs,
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
    if kind != "disc":
        nlls = np.array([r["test_nll"] for r in seed_rows])
        covs = np.array([r["test_cover80"] for r in seed_rows])
        summary["test_nll_mean"] = float(nlls.mean())
        summary["test_nll_std"] = float(nlls.std(ddof=1) if len(nlls) > 1 else 0.0)
        summary["test_cover80_mean"] = float(covs.mean())
        summary["test_cover80_std"] = float(covs.std(ddof=1) if len(covs) > 1 else 0.0)
    resources = print_resource_end()
    summary["resources"] = resources
    tag = args.tag or f"{args.model}_final"
    save_json(f"results/{tag}.json", summary)
    print("FINAL SUMMARY", {k: summary[k] for k in summary if k not in ("per_seed", "resources")})
    return 0


if __name__ == "__main__":
    Path("results").mkdir(parents=True, exist_ok=True)
    args = parse_args()
    tag = args.tag or f"{args.model}_{args.phase}"
    if args.chi:
        tag += f"_chi{args.chi}"
    if args.ypos:
        tag += f"_{args.ypos}"
    log = f"results/{tag}.log"
    with Tee(log):
        print("log", log, "argv", sys.argv)
        sys.exit(main())
