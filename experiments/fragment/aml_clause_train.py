"""Training with a clause whose antecedent is learned: exact against sampled quantification over all temporal 3-walks (AML).

Predicate  L(e) = "transfer e is laundering", an MLP on the edge features (one hidden layer of 32 units).
Theory     A_pos  = forall_2 e in labelled laundering edges: L(e)
           A_neg  = forall_2 e in labelled other edges: not L(e)
           A_rule = forall_p (e1, e2, e3) in all temporal 3-walks of the training graph: L(e1) and L(e3) -> L(e2)
           loss = 1 - (A_pos + A_neg + A_rule) / 3      (without the rule: 1 - (A_pos + A_neg) / 2)
A random share `rho` of the training edges is labelled; the rule sees all training edges. The rule was chosen because it has the
highest confidence among the two-premise chain rules on the training labels (explore_rules.py).
Methods    none     no rule
           exact    the scalar recursion of clause_walks.py over all 27,440,166 walks, every step
           uniform  B walks drawn uniformly at every step, plug-in value 1 - (mean of v^p)^(1/p)
Logged every `--every` steps: exact A_rule, the concentration kappa = N sum v^(2p) / (sum v^p)^2 (exact), and for `uniform` the relative
error of the sampled mean of v^p. At the end: PR-AUC and F1 (threshold chosen on validation) on the test edges.
Run:  python aml_clause_train.py --out results_aml_clause.json          (all methods, seeds 0 to 4)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve

from clause_walks import AXW, TemporalWalkIndex, count, walk_product_sum

HERE = pathlib.Path(__file__).resolve().parent
os.chdir(AXW)
from axw_core import UniformWalkSampler  # noqa: E402
from g4a2_common import load_aml_npz  # noqa: E402

K, D, EPS = 3, 1440.0, 1e-30
dev = torch.device("cuda")


def rule_factors(a, p):
    return [a ** p, (1 - a) ** p, a ** p]


def truth(net, X):
    return torch.sigmoid(net(X).squeeze(1).double())


def exact_rule(a, index, N, p):
    return 1 - (walk_product_sum(rule_factors(a, p), index) / N + EPS) ** (1 / p)


@torch.no_grad()
def diagnostics(a, index, N, p):
    s1 = float(walk_product_sum(rule_factors(a, p), index))
    s2 = float(walk_product_sum(rule_factors(a, 2 * p), index))
    ante = float(walk_product_sum([a, torch.ones_like(a), a], index))
    both = float(walk_product_sum([a, a, a], index))
    return dict(A_rule=1 - (s1 / N + EPS) ** (1 / p), r=s1 / N, kappa=N * s2 / s1 ** 2, soft_confidence=both / ante, soft_support=ante)


def best_f1_threshold(y, s):
    pr, rc, th = precision_recall_curve(y, s)
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[min(int(np.argmax(f)), len(th) - 1)])


def f1(y, s, th):
    h = s >= th
    tp = float((h & (y > 0)).sum())
    return 2 * tp / max(1.0, float(h.sum()) + float((y > 0).sum()))


def run(cfg, G):
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    lab = torch.as_tensor(rng.random(G["n"]) < cfg["rho"], device=dev)
    pos, neg = torch.nonzero(lab & (G["y"] > 0)).squeeze(1), torch.nonzero(lab & (G["y"] == 0)).squeeze(1)
    net = torch.nn.Sequential(torch.nn.Linear(G["X"].shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 1)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    gen = torch.Generator(device=dev).manual_seed(1000 + cfg["seed"])
    p, curve, errs, zero, times = cfg["p"], [], [], 0, []
    fact_ids = torch.cat([pos, neg])
    for step in range(cfg["steps"] + 1):
        if step % cfg["every"] == 0:
            with torch.no_grad():
                a = truth(net, G["X"])
            curve.append(dict(step=step, **diagnostics(a, G["index"], G["N"], p)))
        if step == cfg["steps"]:
            break
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if cfg["method"] == "exact":
            a = truth(net, G["X"])
            rule, al = exact_rule(a, G["index"], G["N"], p), a[fact_ids]
        elif cfg["method"] == "uniform":
            walks = G["sampler"].sample(cfg["B"], gen)
            z = truth(net, G["X"][torch.cat([fact_ids, walks.reshape(-1)])])
            al, aw = z[: fact_ids.numel()], z[fact_ids.numel():].view(-1, K)
            rule = 1 - (((aw[:, 0] * (1 - aw[:, 1]) * aw[:, 2]) ** p).mean() + EPS) ** (1 / p)
        else:
            al, rule = truth(net, G["X"][fact_ids]), None
        A_pos = 1 - (((1 - al[: pos.numel()]) ** 2).mean() + EPS).sqrt()
        A_neg = 1 - ((al[pos.numel():] ** 2).mean() + EPS).sqrt()
        sat = (A_pos + A_neg) / 2 if rule is None else (A_pos + A_neg + rule) / 3
        opt.zero_grad(set_to_none=True)
        (1 - sat).backward()
        opt.step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        if cfg["method"] == "uniform" and step % cfg["every"] == 0:
            errs.append(float((1 - rule.detach()) ** p / curve[-1]["r"]) - 1)
    with torch.no_grad():
        a = truth(net, G["X"]).cpu().numpy()
        sv, st = (torch.cat([truth(net, x.to(dev)) for x in G[k].split(500_000)]).cpu().numpy() for k in ("Xval", "Xtest"))
    th = best_f1_threshold(G["yval"], sv)
    unl = ~lab.cpu().numpy()
    ytr = G["y"].cpu().numpy()
    ck = HERE / "ckpt"
    ck.mkdir(exist_ok=True)
    torch.save(net.state_dict(), ck / f"clause_{cfg['method']}_p{p:g}_B{cfg['B'] or 0}_s{cfg['seed']}.pt")
    return dict(cfg=cfg, n_pos=int(pos.numel()), n_neg=int(neg.numel()), A_pos=float(A_pos.detach()), A_neg=float(A_neg.detach()), final=curve[-1], curve=curve,
                sampled_rel_error=errs, step_s=float(np.median(times)), test_pr_auc=float(average_precision_score(G["ytest"], st)),
                test_f1=f1(G["ytest"], st, th), val_pr_auc=float(average_precision_score(G["yval"], sv)),
                unlabelled_train_pr_auc=float(average_precision_score(ytr[unl], a[unl])))


def load():
    data = load_aml_npz()
    n, nv = data["n_train"], data["n_val"]
    y = (data["label"] > 0).astype(np.int64)
    index = TemporalWalkIndex(data["src"][:n], data["dst"][:n], data["t"][:n], D, device=dev)
    X = torch.from_numpy(data["X_edge"].astype(np.float32))
    return dict(n=n, X=X[:n].to(dev), y=torch.as_tensor(y[:n], device=dev), index=index, N=float(count(index, K)), sampler=UniformWalkSampler(index, K),
                Xval=X[n:nv], yval=y[n:nv], Xtest=X[nv:], ytest=y[nv:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--p", type=float, nargs="+", default=[1.0, 2.0, 6.0])
    ap.add_argument("--B", type=int, nargs="+", default=[1024, 8192, 65536])
    ap.add_argument("--rho", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    G = load()
    runs, t0 = [], time.perf_counter()
    for seed in a.seeds:
        base = dict(seed=seed, rho=a.rho, steps=a.steps, lr=a.lr, every=a.every)
        todo = [dict(base, method="none", B=None, p=q) for q in a.p[:1]]
        for q in a.p:
            todo += [dict(base, method="exact", B=None, p=q)] + [dict(base, method="uniform", B=B, p=q) for B in a.B]
        for cfg in todo:
            r = run(cfg, G)
            runs.append(r)
            f = r["final"]
            e = float(np.median(r["sampled_rel_error"])) if r["sampled_rel_error"] else float("nan")
            print(f"seed {seed} {cfg['method']:8s} p={cfg['p']:.0f} B={cfg['B']}: A_rule {f['A_rule']:.5f} kappa {f['kappa']:.2e} conf {f['soft_confidence']:.3f} "
                  f"A_pos {r['A_pos']:.3f} A_neg {r['A_neg']:.3f} | test AP {r['test_pr_auc']:.4f} F1 {r['test_f1']:.4f} unl AP {r['unlabelled_train_pr_auc']:.4f} | "
                  f"step {1000 * r['step_s']:.1f} ms | sampled/exact-1: median {e:+.2f} ({time.perf_counter() - t0:.0f}s)", flush=True)
            (HERE / a.out).write_text(json.dumps(dict(N_w=G["N"], gpu=torch.cuda.get_device_name(0), runs=runs), indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
