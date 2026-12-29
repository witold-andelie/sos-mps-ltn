"""G1D: does Form S avoid collapse under a universal theory that has no trivial model?

Follow-up to G1c part 2 (2026-11-18, raised by a reviewer): the G1c theory T1 = "for all x, y: D(x, y)" with an
otherwise unconstrained binary predicate D is satisfied by the trivial model D = 1, so any predicate class that can
represent a (near) constant satisfies it without moving the embeddings. G1D compares, with jointly trained embeddings,

  T1  for all pairs (x, y): D(x, y)                                   (has the trivial model D = 1)
  T2  for all same-class pairs D(x, y) and for all different-class pairs not D(x, y), over the pairs of the
      "theory entities" (2/3 of the entities of each class)          (no constant model; needs class structure)

for the binary predicate D in four classes: Form P (pure state, chi = 4), Form S (chi = 4, q = 4, m = 4: the G1c
setting), Form S (chi = 4, q = 2, m = 2) and an MLP. Quantifiers are p = 1 means over all pairs (exact: with 60
entities every pair is enumerated). The encoder is linear on 16-dimensional features (class prototypes + noise 0.5),
followed by unit normalization; a unary class-0 classifier is trained on 2 labeled entities per class as the "other
task". Grid: d in {8, 16}, C in {3, 6}, axiom weight in {0, 10, 100}, seeds 0-4, 1500 Adam steps, learning rate 0.01.

Reported per run: satisfaction of T1 and T2, standard deviation of D over all pairs (a near-constant D has std ~0),
AUC of D for same vs different class on theory pairs and on pairs with a held-out entity, effective rank and
lambda_max^2 of rho, mean |cosine| within and across classes, unary accuracy on unlabeled entities.
Run from this folder: python g1d_theories.py [--quick]
"""
import argparse
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from ref_g1_models import FormP, FormS, normalize_rows

torch.set_default_dtype(torch.float64)
torch.set_num_threads(4)

SEEDS = [0, 1, 2, 3, 4]
STEPS = 1500
LR = 0.01
N_ENT = 60
F_DIM = 16
NOISE = 0.5
FORMS = ["P", "S44", "S22", "MLP"]
DIMS = [8, 16]
CLASSES = [3, 6]
GAMMAS = [0.0, 10.0, 100.0]
THEORIES = ["T1", "T2"]


def generate(seed: int, C: int):
    g = torch.Generator().manual_seed(30000 + 100 * C + seed)
    Q, _ = torch.linalg.qr(torch.randn(F_DIM, C, generator=g), mode="reduced")
    proto = Q.T                                   # C orthonormal prototypes in R^16
    per = N_ENT // C
    classes = torch.arange(N_ENT) // per
    features = proto[classes] + torch.randn(N_ENT, F_DIM, generator=g) * (NOISE / math.sqrt(F_DIM))
    lab_idx, in_T = [], torch.zeros(N_ENT, dtype=torch.bool)
    for c in range(C):
        idx = torch.where(classes == c)[0][torch.randperm(per, generator=g)]
        lab_idx.append(idx[:2])
        in_T[idx[: round(2 * per / 3)]] = True
    lab_idx = torch.cat(lab_idx)
    unl = torch.ones(N_ENT, dtype=torch.bool)
    unl[lab_idx] = False
    ii, jj = torch.meshgrid(torch.arange(N_ENT), torch.arange(N_ENT), indexing="ij")
    ii, jj = ii.reshape(-1), jj.reshape(-1)
    same = classes[ii] == classes[jj]
    theory_pair = in_T[ii] & in_T[jj]
    return dict(classes=classes, features=features, lab_idx=lab_idx, lab_y=(classes[lab_idx] == 0).double(),
                unl_idx=torch.where(unl)[0], ii=ii, jj=jj, same=same, theory_pair=theory_pair,
                held_pair=~theory_pair)


class MLPPred(nn.Module):
    def __init__(self, d: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * d, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward_indexed(self, U_list, idx_list):
        return torch.sigmoid(self.net(torch.cat([U_list[0][idx_list[0]], U_list[1][idx_list[1]]], -1))).squeeze(-1)


def build(form: str, d: int):
    if form == "P":
        return FormP(K=2, d=d, chi=4)
    if form == "S44":
        return FormS(K=2, d=d, chi_list=[1, 4, 4], q=4, m=4)
    if form == "S22":
        return FormS(K=2, d=d, chi_list=[1, 4, 4], q=2, m=2)
    return MLPPred(d)


def auc(pos, neg):
    if pos.numel() == 0 or neg.numel() == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).double().mean()
    eq = (pos[:, None] == neg[None, :]).double().mean()
    return float(gt + 0.5 * eq)


def sats(D, data):
    t1 = D.mean()
    tp, same = data["theory_pair"], data["same"]
    t2 = 0.5 * (D[tp & same].mean() + (1 - D[tp & ~same]).mean())
    return t1, t2


def run(form, d, C, theory, gamma, seed, steps):
    data = generate(seed, C)
    torch.manual_seed(40000 + seed)
    W = nn.Parameter(torch.randn(d, F_DIM) / math.sqrt(F_DIM))
    v = nn.Parameter(torch.randn(d) / math.sqrt(d))
    c = nn.Parameter(torch.zeros(()))
    model = build(form, d)
    opt = torch.optim.Adam([W, v, c] + list(model.parameters()), lr=LR)
    idx = [data["ii"], data["jj"]]
    for _ in range(steps):
        opt.zero_grad()
        U = normalize_rows(data["features"] @ W.T)
        b = torch.sigmoid(U[data["lab_idx"]] @ v + c)
        loss = F.binary_cross_entropy(b.clamp(1e-12, 1 - 1e-12), data["lab_y"])
        if gamma > 0:
            D = model.forward_indexed([U, U], idx)
            t1, t2 = sats(D, data)
            loss = loss + gamma * (1 - (t1 if theory == "T1" else t2))
        loss.backward()
        opt.step()
    with torch.no_grad():
        U = normalize_rows(data["features"] @ W.T)
        D = model.forward_indexed([U, U], idx)
        t1, t2 = sats(D, data)
        rho = U.T @ U / N_ENT
        ev = torch.linalg.eigvalsh(rho).clamp_min(0)
        ev = ev / ev.sum()
        nz = ev[ev > 1e-15]
        cls = data["classes"]
        cos = (U @ U.T).abs()
        eye = torch.eye(N_ENT, dtype=torch.bool)
        same_m = (cls[:, None] == cls[None, :]) & ~eye
        b_unl = torch.sigmoid(U[data["unl_idx"]] @ v + c)
        y_unl = (cls[data["unl_idx"]] == 0).double()
        tp, hp, same = data["theory_pair"], data["held_pair"], data["same"]
        return {
            "sat_T1": float(t1), "sat_T2": float(t2), "D_std_all": float(D.std()), "D_mean_all": float(D.mean()),
            "D_auc_theory": auc(D[tp & same], D[tp & ~same]), "D_auc_heldout": auc(D[hp & same], D[hp & ~same]),
            "erank": float(torch.exp(-(nz * nz.log()).sum())), "lmax_sq": float(ev.max() ** 2),
            "cos_same": float(cos[same_m].mean()), "cos_diff": float(cos[cls[:, None] != cls[None, :]].mean()),
            "unary_acc": float(((b_unl >= 0.5).double() == y_unl).double().mean()),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds, steps = (SEEDS[:1], 200) if args.quick else (SEEDS, STEPS)
    conds = [(f, d, C, "none", 0.0) for f in FORMS for d in DIMS for C in CLASSES]
    conds += [(f, d, C, th, g) for f in FORMS for d in DIMS for C in CLASSES for th in THEORIES for g in GAMMAS if g > 0]
    out = {"settings": dict(seeds=seeds, steps=steps, lr=LR, n_ent=N_ENT, f_dim=F_DIM, noise=NOISE, forms=FORMS,
                            dims=DIMS, classes=CLASSES, gammas=GAMMAS, theories=THEORIES), "runs": []}
    t0 = time.time()
    for k, (f, d, C, th, g) in enumerate(conds, 1):
        for s in seeds:
            r = run(f, d, C, th if th != "none" else "T1", g, s, steps)
            out["runs"].append(dict(form=f, d=d, C=C, theory=th, gamma=g, seed=s, **r))
        last = [x for x in out["runs"] if (x["form"], x["d"], x["C"], x["theory"], x["gamma"]) == (f, d, C, th, g)]
        mean = lambda key: sum(x[key] for x in last) / len(last)
        print(f"[{k:3d}/{len(conds)}] {f:4s} d={d:2d} C={C} {th:4s} w={g:5g} | T1 {mean('sat_T1'):.3f} T2 {mean('sat_T2'):.3f} "
              f"Dstd {mean('D_std_all'):.3f} AUCth {mean('D_auc_theory'):.3f} AUCho {mean('D_auc_heldout'):.3f} "
              f"erank {mean('erank'):.2f} lmax2 {mean('lmax_sq'):.3f} cos_diff {mean('cos_diff'):.3f} "
              f"unary {mean('unary_acc'):.3f}  ({time.time() - t0:.0f} s)", flush=True)
    with open("results_quick.json" if args.quick else "results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
