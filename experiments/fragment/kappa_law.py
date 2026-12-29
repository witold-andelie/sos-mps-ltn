"""When does sampling suffice? Concentration kappa and sampled violation on trained models (Proposition 7, Corollaries 2 and 3).

For every setting the violations v = (1 - t)^p of the sentence are tabulated over ALL groundings, for the predicate at the end of the exact
training run. From the table: the share s of guarded groundings (1 without a guard), kappa_S = E_S[v^2] / E_S[v]^2, kappa = kappa_S / s, the
true violation m = E_S[v]^(1/p), and for batch sizes B the mean of the sampled violation over R batches of independent uniform draws
  no guard   m_B  = (batch mean of v)^(1/p)
  guard      m~_B = (mean of v over the guarded draws)^(1/p), 0 when the batch has none (the sentence is left out of the step)
divided by m, with the lower bound (1 + (kappa - 1) / B)^(-(1 - 1/p)) (no guard) or its mean over the number of guarded draws (guard).
For the guards also the stratified sampler: B / 2 draws from the guarded groundings, with the lower bound (1 + (kappa_S - 1) / (B / 2))^(-(1 - 1/p)).
Settings
  clause       forall_p e1, e2, e3 on 27,440,166 temporal walks: L(e1) and L(e3) -> L(e2), p = 1, 2, 6      (aml_clause_train.py)
  AML guard    forall_2 walks that contain a laundering edge: P, share 0.00147                             (experiments/axw, exact runs)
  P2B 1/16     forall_2 same-class triples: P                                                               (experiments/p2b, cfgA, exact runs)
  P2B 1/512    forall_2 same-class 4-tuples: P                                                              (experiments/p2b, cfgB, exact runs)
Run: py -3.13 -X utf8 kappa_law.py            (GPU; about 3 GB)
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
P2B = HERE.parent / "p2b"
BS = [2 ** k for k in range(4, 21)]
R = 2000
dev = torch.device("cuda")


def law(v, s, p, gen):
    """v: violations (1 - t)^p on the guarded groundings (all groundings if s = 1), s: share of guarded groundings."""
    v = v.double()
    mean, a = float(v.mean()), 1 - 1 / p
    kS = float((v ** 2).mean()) / mean ** 2
    m, kappa, rows = mean ** (1 / p), kS / s, []
    v32 = v.float()

    def sampled(n, B):
        got = []
        for part in n.split(max(1, 2 ** 26 // B)):
            idx = torch.randint(v.numel(), (int(part.sum()),), device=dev, generator=gen)
            row = torch.repeat_interleave(torch.arange(part.numel(), device=dev), part)
            tot = torch.zeros(part.numel(), dtype=torch.float64, device=dev).index_add_(0, row, v32[idx].double())
            got.append(torch.where(part > 0, (tot / part.clamp_min(1)) ** (1 / p), torch.zeros_like(tot)))
        return torch.cat(got)

    for B in BS:
        reps = R if B <= 2 ** 14 else R // 10
        n = torch.full((reps,), B, device=dev) if s == 1 else torch.binomial(torch.full((reps,), float(B), device=dev), torch.full((reps,), s, device=dev), generator=gen).long()
        mb = sampled(n, B)
        nn = n.double()
        low = float(torch.where(nn > 0, (1 + (kS - 1) / nn.clamp_min(1)) ** -a, torch.zeros_like(nn)).mean()) if s < 1 else (1 + (kappa - 1) / B) ** -a
        up = 1.0 if s == 1 else 1 - (1 - s) ** B
        rows.append(dict(B=B, n_eff=B / kappa, ratio=float(mb.mean()) / m, ratio_se=float(mb.std() / reps ** 0.5) / m, lower=low, upper=up,
                         rel_sd=float(mb.std()) / m, absent=float((n == 0).double().mean())))
        if s < 1:
            st = sampled(torch.full((reps,), B // 2, device=dev), B)
            rows[-1]["stratified"] = dict(n_eff=B / 2 / kS, ratio=float(st.mean()) / m, ratio_se=float(st.std() / reps ** 0.5) / m, lower=(1 + (kS - 1) / (B // 2)) ** -a)
    return dict(share=s, kappa_S=kS, kappa=kappa, m=m, rows=rows)


def clause_values(p, seed, G):
    from aml_clause_train import truth
    net = torch.nn.Sequential(torch.nn.Linear(G["X"].shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 1)).to(dev)
    net.load_state_dict(torch.load(HERE / "ckpt" / f"clause_exact_p{p:g}_B0_s{seed}.pt", map_location=dev))
    with torch.no_grad():
        a = truth(net, G["X"])
        w = G["walks"]
        return torch.cat([(a[w[i:i + 4_000_000, 0].long()] * (1 - a[w[i:i + 4_000_000, 1].long()]) * a[w[i:i + 4_000_000, 2].long()]) ** p
                          for i in range(0, w.shape[0], 4_000_000)])


def axw_values(seed, G):
    from g4a2_common import WalkClassifier
    ck = torch.load(f"runs/exact_s{seed}/ckpt.pt", map_location=dev, weights_only=False)
    model = WalkClassifier(feat_dim=G["X"].shape[1], mode="exact", K=3).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    with torch.no_grad():
        U = model.encode_all(G["X"], chunk_size=500_000)
        w = G["walks"][G["inS"]].long()
        g = torch.cat([model.W.forward_indexed([U] * 3, [x[:, k] for k in range(3)]).double() for x in w.split(500_000)])
    return (1 - g) ** 2


def p2b_values(cfg_name, seed):
    from p2b_core import CONFIGS, generate_class_data, make_form_s
    cfg = CONFIGS[cfg_name]
    U, labels = generate_class_data(cfg["N"], cfg["C"], cfg["d"], cfg["data_seed"], device=dev)
    model = make_form_s(cfg["K"], cfg["d"], cfg["chi_list"], cfg["q"], cfg["m"], seed=0, device=dev)
    ck = torch.load(P2B / "ckpt" / f"{cfg_name}_exact_seed{seed}_final.pt", map_location=dev)
    with torch.no_grad():
        for q, w in zip(model.Theta, ck["Theta"]):
            q.copy_(w.to(dev))
        members = [torch.nonzero(labels == c).squeeze(1) for c in range(cfg["C"])]
        tup = torch.cat([torch.cartesian_prod(*[x] * cfg["K"]) for x in members])
        g = model.forward_indexed([U] * cfg["K"], [tup[:, k] for k in range(cfg["K"])]).double()
    return (1 - g) ** 2, tup.shape[0] / cfg["N"] ** cfg["K"]


def main():
    out, t0 = {}, time.perf_counter()
    gen = torch.Generator(device=dev).manual_seed(7)

    def add(name, p, seed, v, s):
        r = dict(p=p, seed=seed, **law(v, s, p, gen))
        out.setdefault(name, []).append(r)
        print(f"{name:12s} p={p:g} seed {seed}: groundings {v.numel():>10,} share {s:.3e} kappa_S {r['kappa_S']:.3g} kappa {r['kappa']:.3g} m {r['m']:.4g} | " +
              " ".join(f"{x['ratio']:.3f}" for x in r["rows"]) + ("  | stratified " + " ".join(f"{x['stratified']['ratio']:.3f}" for x in r["rows"][:8]) if s < 1 else "")
              + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)
        for x in r["rows"]:
            for y in [x] + ([dict(x["stratified"], upper=1.0)] if "stratified" in x else []):
                assert y["lower"] - 4 * y["ratio_se"] - 1e-6 <= y["ratio"] <= y["upper"] + 4 * y["ratio_se"] + 1e-6, (name, p, seed, y)

    print("batch sizes", BS)
    sys.path.insert(0, str(P2B))
    for cfg_name in ("cfgA", "cfgB"):
        for seed in range(5):
            add(f"p2b_{cfg_name}", 2.0, seed, *p2b_values(cfg_name, seed))
    sys.path.remove(str(P2B))
    sys.modules.pop("ref_g1_models", None)

    from aml_clause_train import load            # changes the working directory to experiments/axw
    from clause_walks import enumerate_walks
    G = load()
    G["walks"] = torch.cat([w.to(torch.int32) for w in enumerate_walks(G["index"], 3)])
    assert G["walks"].shape[0] == int(G["N"])
    G["inS"] = torch.cat([(G["y"][w.long()] > 0).any(1) for w in G["walks"].split(4_000_000)])
    s = float(G["inS"].double().mean())
    for seed in range(5):
        add("aml_guard", 2.0, seed, axw_values(seed, G), s)
    for p in (1.0, 2.0, 6.0):
        for seed in range(5):
            add(f"clause_p{p:g}", p, seed, clause_values(p, seed, G), 1)
    (HERE / "results_kappa_law.json").write_text(json.dumps(dict(BS=BS, R=R, settings=out), indent=1), encoding="utf-8", newline="\n")
    print("bounds of Proposition 7 and Corollary 3 hold in every cell (within 4 standard errors)")


if __name__ == "__main__":
    main()
