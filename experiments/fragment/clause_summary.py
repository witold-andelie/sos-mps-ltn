"""Summary of the clause runs of aml_clause_train.py, recomputed from the saved networks (no value is taken from the training log except step times).

For each of the 65 networks: A_pos, A_neg on the labelled training edges, A_rule for p = 1, 2, 6 by the scalar recursion over all 27,440,166
temporal 3-walks, and the test PR-AUC. Sat = (A_pos + A_neg + A_rule(p)) / 3 with the exponent p used in training. As a cross-check, A_rule of the
exact runs is computed a second time by listing every walk. Differences to the exact runs are paired by seed (95 % t intervals, n = 5).
Run: py -3.13 -X utf8 clause_summary.py          (GPU; about 2 GB)
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import average_precision_score

HERE = pathlib.Path(__file__).resolve().parent
from aml_clause_train import exact_rule, load, truth  # noqa: E402  (changes the working directory)
from clause_walks import enumerate_walks  # noqa: E402

dev = torch.device("cuda")
SEEDS = range(5)


def paired(x, e):
    d = np.asarray(x) - np.asarray(e)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    return dict(mean=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h))


def main():
    G = load()
    log = {(r["cfg"]["method"], r["cfg"]["p"], r["cfg"]["B"] or 0, r["cfg"]["seed"]): r for r in json.loads((HERE / "results_aml_clause.json").read_text(encoding="utf-8"))["runs"]}
    walks = torch.cat([w.to(torch.int32) for w in enumerate_walks(G["index"], 3)])
    assert walks.shape[0] == int(G["N"])
    val, worst = {}, dict(enumeration=0.0, log=0.0, ap=0.0)
    for (method, p, B, seed), r in log.items():
        net = torch.nn.Sequential(torch.nn.Linear(G["X"].shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 1)).to(dev)
        net.load_state_dict(torch.load(HERE / "ckpt" / f"clause_{method}_p{p:g}_B{B}_s{seed}.pt", map_location=dev))
        lab = torch.as_tensor(np.random.default_rng(seed).random(G["n"]) < r["cfg"]["rho"], device=dev)
        with torch.no_grad():
            a = truth(net, G["X"])
            pos, neg = a[lab & (G["y"] > 0)], a[lab & (G["y"] == 0)]
            assert pos.numel() == r["n_pos"] and neg.numel() == r["n_neg"]
            Ap, An = 1 - float(((1 - pos) ** 2).mean().sqrt()), 1 - float((neg ** 2).mean().sqrt())
            rule = {q: float(exact_rule(a, G["index"], G["N"], q)) for q in (1.0, 2.0, 6.0)}
            if method == "exact":
                tot = sum(float(((a[w[:, 0].long()] * (1 - a[w[:, 1].long()]) * a[w[:, 2].long()]) ** p).sum()) for w in walks.split(4_000_000))
                worst["enumeration"] = max(worst["enumeration"], abs(1 - (tot / G["N"]) ** (1 / p) - rule[p]))
            st = torch.cat([truth(net, x.to(dev)) for x in G["Xtest"].split(500_000)]).cpu().numpy()
        ap = float(average_precision_score(G["ytest"], st))
        worst["log"] = max(worst["log"], abs(rule[p] - r["final"]["A_rule"]))
        worst["ap"] = max(worst["ap"], abs(ap - r["test_pr_auc"]))
        for q in ((1.0, 2.0, 6.0) if method == "none" else (p,)):
            val.setdefault((method, q, B), {})[seed] = dict(A_pos=Ap, A_neg=An, A_rule=rule[q], Sat=(Ap + An + rule[q]) / 3, test_pr_auc=ap, step_ms=1000 * r["step_s"])
    out = []
    for p in (1.0, 2.0, 6.0):
        ex = [val["exact", p, 0][s] for s in SEEDS]
        for method, B in [("none", 0), ("exact", 0), ("uniform", 1024), ("uniform", 8192), ("uniform", 65536)]:
            rs = [val[method, p, B][s] for s in SEEDS]
            row = dict(p=p, method=method, B=B)
            for k in rs[0]:
                x = np.array([r[k] for r in rs])
                row[k] = dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), seeds=x.tolist())
                if method != "exact" and k != "step_ms":
                    row[k]["minus_exact"] = paired(x, [e[k] for e in ex])
            viol, ref = np.array([1 - r["Sat"] for r in rs]), np.array([1 - e["Sat"] for e in ex])
            row["relative_increase_of_violation"] = float(viol.mean() / ref.mean() - 1)
            out.append(row)
            d = row["Sat"].get("minus_exact")
            t = row["test_pr_auc"].get("minus_exact")
            print(f"p={p:g} {method:8s} B={B:6d}  A_rule {row['A_rule']['mean']:.4f}  A_pos {row['A_pos']['mean']:.3f}  A_neg {row['A_neg']['mean']:.3f}  Sat {row['Sat']['mean']:.4f} +- {row['Sat']['sd']:.4f}"
                  + (f"  minus exact {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]  violation {100 * row['relative_increase_of_violation']:+.1f} %" if d else " " * 62)
                  + f"  | test PR-AUC {row['test_pr_auc']['mean']:.4f} +- {row['test_pr_auc']['sd']:.4f}" + (f" {t['mean']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}]" if t else "")
                  + f" | step {row['step_ms']['mean']:.1f} ms")
    print(f"largest differences: recursion - enumeration {worst['enumeration']:.1e} (15 exact runs), recomputed - logged A_rule {worst['log']:.1e}, test PR-AUC {worst['ap']:.1e}")
    (HERE / "results_clause_summary.json").write_text(json.dumps(dict(worst=worst, rows=out), indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
