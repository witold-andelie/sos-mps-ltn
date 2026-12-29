"""Why does training with sampled quantifiers lose satisfaction: because the objective is shifted, or because the gradient is noisy?

A plug-in step with a batch of B groundings follows the gradient of m_B = (batch mean of Y)^(1/p), Y = (1 - t)^p. Its mean is the gradient of
E[m_B], another objective than m = E[Y]^(1/p) (shift), and it fluctuates around this mean (noise). Three further ways to train separate the two:

  averaged   mean of the plug-in gradients of R independent batches of size B: the same shift, 1/R of the variance of the noise
  unbiased   (1/p) E[Y]^(1/p - 1) times the gradient of the batch mean, E[Y] from the exact recursion: no shift, noise of a batch of size B
  running    the same with a moving average u <- (1 - beta) u + beta (batch mean) in place of E[Y]  (compositional gradient, Wang et al. 2017)

Settings (same data, labels, initial parameters, optimizer and number of steps as the runs they are compared with)
  clause     forall_p e1, e2, e3 on 27,440,166 temporal walks of the AML training graph: L(e1) and L(e3) -> L(e2), with two label sentences;
             p = 2 and 6, B = 1024, 8192, 65536   (aml_clause_train.py)
  guard      forall_2 same-class 4-tuples of a synthetic domain with 64^4 tuples: P, and forall_2 all other tuples: not P; share of the guard 1/512,
             B = 64, 256, 1024                     (experiments/p2b, cfgB, uniform batches; a sentence without a draw is left out of the step)
In the guard setting the batch means of `unbiased` and `running` are divided by the known shares (Horvitz-Thompson), so they are unbiased as well.
All reported truth values are exact values of the final network. `--check` compares the mean of many gradients with the exact one.

Run: py -3.13 -X utf8 shift_noise.py --check ; py -3.13 -X utf8 shift_noise.py        (about 30 minutes on an RTX 4060 Laptop GPU)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
P2B = HERE.parent / "p2b"
SEEDS = [0, 1, 2, 3, 4]
dev = torch.device("cuda")

import aml_clause_train as act  # noqa: E402  (changes the directory to experiments/axw)
from clause_walks import walk_product_sum  # noqa: E402

EPS = act.EPS
ARMS = [("averaged", None), ("unbiased", None), ("running", 0.1), ("running", 0.01)]


def copies(B):
    return 64 if B <= 8192 else 16


# ------------------------------------------------------------------------------------------------------------------ clause on AML walks
class Clause:
    def __init__(self, G, seed, rho=0.1, lr=0.01):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.G = G
        lab = torch.as_tensor(rng.random(G["n"]) < rho, device=dev)
        self.pos, self.neg = torch.nonzero(lab & (G["y"] > 0)).squeeze(1), torch.nonzero(lab & (G["y"] == 0)).squeeze(1)
        self.net = torch.nn.Sequential(torch.nn.Linear(G["X"].shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 1)).to(dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.facts = torch.cat([self.pos, self.neg])

    def params(self):
        return list(self.net.parameters())

    def mean_Y(self, p):
        """Exact mean of Y over all walks, differentiable."""
        a = act.truth(self.net, self.G["X"])
        return walk_product_sum(act.rule_factors(a, p), self.G["index"]) / self.G["N"], a[self.facts]

    def batch(self, p, B, R, gen):
        """Y for R batches of B walks, shape (R, B), and the truth values of the labelled edges."""
        walks = self.G["sampler"].sample(B * R, gen)
        z = act.truth(self.net, self.G["X"][torch.cat([self.facts, walks.reshape(-1)])])
        n = self.facts.numel()
        w = z[n:].view(-1, 3)
        return ((w[:, 0] * (1 - w[:, 1]) * w[:, 2]) ** p).view(R, B), z[:n]

    def labels_sat(self, al):
        n = self.pos.numel()
        return 1 - (((1 - al[:n]) ** 2).mean() + EPS).sqrt(), 1 - ((al[n:] ** 2).mean() + EPS).sqrt()

    def loss(self, arm, beta, p, B, gen, state):
        """Loss whose gradient is the one of the arm; the label sentences are always exact."""
        if arm == "exact":
            mu, al = self.mean_Y(p)
            viol = (mu + EPS) ** (1 / p)
        elif arm in ("plugin", "averaged"):
            Y, al = self.batch(p, B, copies(B) if arm == "averaged" else 1, gen)
            viol = ((Y.mean(1) + EPS) ** (1 / p)).mean()
        else:
            Y, al = self.batch(p, B, 1, gen)
            r = Y.mean()
            if arm == "unbiased":
                with torch.no_grad():
                    u = self.mean_Y(p)[0]
            else:
                u = state["u"] = r.detach() if "u" not in state else (1 - beta) * state["u"] + beta * r.detach()
            viol = (1 / p) * (u + EPS) ** (1 / p - 1) * r
        A_pos, A_neg = self.labels_sat(al)
        return 1 - (A_pos + A_neg + 1 - viol) / 3

    @torch.no_grad()
    def exact_values(self, p):
        mu, al = self.mean_Y(p)
        A_pos, A_neg = self.labels_sat(al)
        rule = 1 - (mu + EPS) ** (1 / p)
        return dict(A_rule=float(rule), A_pos=float(A_pos), A_neg=float(A_neg), Sat=float((rule + A_pos + A_neg) / 3))


# -------------------------------------------------------------------------------------------------------------- guard on a synthetic domain
class Guard:
    def __init__(self, core, seed):
        self.core, self.cfg = core, core.CONFIGS["cfgB"]
        c = self.cfg
        self.U, self.labels = core.generate_class_data(c["N"], c["C"], c["d"], seed=c["data_seed"], dtype=torch.float32, device=dev)
        self.info = core.DomainSamplerInfo(self.labels, c["C"], c["K"])
        self.net = core.make_form_s(c["K"], c["d"], c["chi_list"], c["q"], c["m"], seed=10_000 + 1000 + seed, dtype=torch.float32, device=dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=0.01)
        cnt = torch.bincount(self.labels, minlength=c["C"]).double()
        self.share = float((cnt ** c["K"]).sum() / float(c["N"]) ** c["K"])

    def params(self):
        return list(self.net.parameters())

    def loss(self, arm, beta, p, B, gen, state):
        core, c = self.core, self.cfg
        if arm == "exact":
            return 1 - core.exact_guarded(self.net, self.U, self.labels, c["C"])[4]
        R = copies(B) if arm == "averaged" else 1
        idx, mask = core.sample_uniform_masked(self.info, B * R, gen)
        t = self.net.forward_indexed([self.U] * c["K"], idx).view(R, B)
        g = mask.view(R, B)
        s1, s2 = ((1 - t) ** 2 * g).sum(1), (t ** 2 * ~g).sum(1)
        if arm in ("plugin", "averaged"):
            n1, n2 = g.sum(1), (~g).sum(1)
            v1 = torch.sqrt(s1 / n1.clamp_min(1) + core.EPS)
            v2 = torch.sqrt(s2 / n2.clamp_min(1) + core.EPS)
            h1, h2 = (n1 > 0).to(t.dtype), (n2 > 0).to(t.dtype)
            return ((h1 * v1 + h2 * v2) / (h1 + h2)).mean()
        r = torch.stack([s1[0] / (B * self.share), s2[0] / (B * (1 - self.share))])
        if arm == "unbiased":
            with torch.no_grad():
                u = torch.stack(core.exact_guarded(self.net, self.U, self.labels, c["C"])[:2])
        else:
            u = state["u"] = r.detach() if "u" not in state else (1 - beta) * state["u"] + beta * r.detach()
        return 0.5 * (0.5 * (u + core.EPS) ** -0.5 * r).sum()

    @torch.no_grad()
    def exact_values(self, p):
        r1, r2, A1, A2, Sat = [float(x) for x in self.core.exact_guarded(self.net, self.U, self.labels, self.cfg["C"])]
        return dict(A_guard=A1, A_rest=A2, Sat=Sat)


def train(prob, arm, beta, p, B, seed, steps=1000):
    gen = torch.Generator(device=dev).manual_seed(5000 + seed)
    state, t0 = {}, time.perf_counter()
    for _ in range(steps):
        prob.opt.zero_grad(set_to_none=True)
        prob.loss(arm, beta, p, B, gen, state).backward()
        prob.opt.step()
    torch.cuda.synchronize()
    return dict(arm=arm, beta=beta, p=p, B=B, seed=seed, copies=copies(B) if arm == "averaged" else 1, seconds=time.perf_counter() - t0, **prob.exact_values(p))


def flat_grad(prob, *args):
    for q in prob.params():
        q.grad = None
    prob.loss(*args).backward()
    return torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).reshape(-1).double() for q in prob.params()])


def check(make, name, p, B, reps):
    """Mean of `reps` gradients of the unbiased arm against the exact gradient; the plug-in mean as a contrast."""
    prob = make(0)
    gen = torch.Generator(device=dev).manual_seed(1)
    for _ in range(100):
        prob.opt.zero_grad(set_to_none=True)
        prob.loss("exact", None, p, B, gen, {}).backward()
        prob.opt.step()
    g = flat_grad(prob, "exact", None, p, B, gen, {})
    for arm in ("unbiased", "plugin"):
        S = torch.stack([flat_grad(prob, arm, None, p, B, gen, {}) for _ in range(reps)])
        q = S @ g / (g @ g)                      # projection on the exact gradient; its mean is 1 for an unbiased gradient
        print(f"check {name} p={p:g} B={B} {arm:9s}: projection on the exact gradient {float(q.mean()):.4f} +- {float(q.std() / reps ** 0.5):.4f} (standard error), "
              f"|mean - exact| / |exact| = {float((S.mean(0) - g).norm() / g.norm()):.4f}, expected from noise {float((S.std(0) / reps ** 0.5).norm() / g.norm()):.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--only", choices=["clause", "guard"])
    a = ap.parse_args()
    os.chdir(P2B)
    sys.path.insert(0, str(P2B))
    for n in ("ref_g1_models",):  # experiments/axw has a file of the same name
        sys.modules.pop(n, None)
    import p2b_core as core
    os.chdir(act.AXW)
    G = act.load() if a.only != "guard" else None
    if a.check:
        if G:
            check(lambda s: Clause(G, s), "clause", 2.0, 8192, 400)
            check(lambda s: Clause(G, s), "clause", 6.0, 1024, 4000)
            check(lambda s: Clause(G, s), "clause", 6.0, 1048576, 300)
        if a.only != "clause":
            check(lambda s: Guard(core, s), "guard", 2.0, 64, 8000)
            check(lambda s: Guard(core, s), "guard", 2.0, 1024, 8000)
        return
    out = HERE / "results_shift_noise.json"
    runs = json.loads(out.read_text(encoding="utf-8"))["runs"] if out.exists() else []
    done = {(r["setting"], r["arm"], r["beta"], r["p"], r["B"], r["seed"]) for r in runs}
    grid = []
    if a.only != "clause":
        grid += [("guard", 2.0, B) for B in (64, 256, 1024)]
    if a.only != "guard":
        grid += [("clause", p, B) for p in (6.0, 2.0) for B in (1024, 8192, 65536)]
    for setting, p, B in grid:
        for arm, beta in [("exact", None), ("plugin", None)] + ARMS:
            for seed in SEEDS:
                key = (setting, arm, beta, p, None if arm == "exact" else B, seed)
                if key in done:
                    continue
                prob = Clause(G, seed) if setting == "clause" else Guard(core, seed)
                r = dict(setting=setting, **train(prob, arm, beta, p, B, seed))
                r["B"] = key[4]
                runs.append(r)
                done.add(key)
                print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
                out.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), runs=runs), indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
