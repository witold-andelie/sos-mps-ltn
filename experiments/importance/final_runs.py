"""Importance sampling, batches of equal cost, and a falling learning rate; design and rules in DESIGN.md (fixed before the first run).

  python final_runs.py check        importance-sampled mean and gradient against the exact ones, for a fresh and for an old proposal
  python final_runs.py cost         milliseconds per step of every arm (exact steps measured before and after)
  python final_runs.py pilot | A | B | C      finished runs are kept, so every part can be restarted
"""
from __future__ import annotations

import json, pathlib, sys, time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "experiments" / "fragment"), str(HERE)]

import numpy as np
import torch

import long_clause as lc                                     # changes the directory to experiments/axw
import no_clause_equal_time as nc
from clause_walks import count
from shift_noise import Clause
from walks_by_weight import WalksByWeight
from window_sums import walk_sum

act, dev, P, SEEDS, LR = lc.act, lc.dev, 6.0, [0, 1, 2, 3, 4], 0.01
BIG, MID = 1048576, 65536
OUT, COST, NETS = HERE / "results.json", HERE / "cost.json", HERE / "nets"
FRACTIONS = (.02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0)
PILOT = [(1024, 10), (1024, 100), (16384, 10), (16384, 100)]


def factors(a, K, q):
    return [((1 - a) if k == K // 2 else a) ** q for k in range(K)]


class Mixture:
    """Half of the batch uniform, half in proportion to Y under the network of the last refresh; the weights keep the batch mean unbiased."""
    def __init__(self, prob, K, B, every):
        self.prob, self.K, self.B, self.every, self.walks, self.age = prob, K, B, every, WalksByWeight(prob.G["index"], K), 0

    @torch.no_grad()
    def refresh(self):
        a = act.truth(self.prob.net, self.prob.G["X"])
        s, c = a ** P, (1 - a) ** P
        self.ok = self.walks.refresh([c if k == self.K // 2 else s for k in range(self.K)]) > 0
        self.age = 0

    def weighted(self, gen):
        """Weighted values of Y of one batch and the truth values of the labeled transfers."""
        G, n = self.prob.G, self.B // 2
        w = torch.cat([G["sampler"].sample(self.B - n, gen), self.walks.sample(n, gen) if self.ok else G["sampler"].sample(n, gen)])
        weight = 1 / (.5 + .5 * G["N"] * self.walks.probability(w)) if self.ok else 1.0
        z = act.truth(self.prob.net, G["X"][torch.cat([self.prob.facts, w.reshape(-1)])])
        f = self.prob.facts.numel()
        t = z[f:].view(-1, self.K)
        y = torch.ones_like(t[:, 0])
        for k in range(self.K):
            y = y * ((1 - t[:, k]) if k == self.K // 2 else t[:, k])
        return weight * y ** P, z[:f]

    def loss(self, gen):
        if self.age % self.every == 0:
            self.refresh()
        self.age += 1
        Y, al = self.weighted(gen)
        A_pos, A_neg = self.prob.labels_sat(al)
        return 1 - (A_pos + A_neg + 1 - (Y.mean() + lc.sn.EPS) ** (1 / P)) / 3


def load():
    G4 = lc.load()
    graph = {"clause4": G4, "clause": dict(G4, N=float(count(G4["index"], 3)), sampler=act.UniformWalkSampler(G4["index"], 3))}
    return graph, {"clause4": lc.LongClause, "clause": Clause}


def step_function(prob, setting, arm, B, every, gen):
    if arm == "importance":
        mix = Mixture(prob, nc.LENGTH[setting], B, every)
        return lambda: mix.loss(gen)
    state = {}
    return lambda: prob.loss(arm, .01 if arm == "running" else None, P, B, gen, state)


@torch.no_grad()
def values(prob, setting):
    G, K = prob.G, nc.LENGTH[setting]
    a, one = act.truth(prob.net, G["X"]), torch.ones(G["n"], dtype=torch.float64, device=dev)
    m1, m2 = (float(walk_sum(factors(a, K, q), G["index"])) / G["N"] for q in (P, 2 * P))
    A_pos, A_neg = (float(v) for v in prob.labels_sat(a[prob.facts]))
    rule = 1 - (m1 + lc.sn.EPS) ** (1 / P)
    h = (a > .5).double()
    active = float(walk_sum([one if k == K // 2 else h for k in range(K)], G["index"]))
    both = float(walk_sum([h] * K, G["index"]))
    return dict(A_rule=rule, A_pos=A_pos, A_neg=A_neg, Sat=(rule + A_pos + A_neg) / 3, s_eff=m1 * m1 / m2 if m2 > 0 else None, active=active, both=both,
                called=float(h.sum()), called_laundering=float(h[G["y"] > 0].mean()))


def cost():
    graph, kind = load()
    def measure(setting, arm, B=None, every=None, reps=60, warm=10):
        prob, gen, ms = kind[setting](graph[setting], 0), torch.Generator(device=dev).manual_seed(0), []
        f = step_function(prob, setting, arm, B, every, gen)
        n = max(reps, 2 * (every or 1))
        for i in range(warm + n):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            prob.opt.zero_grad(set_to_none=True); f().backward(); prob.opt.step()
            torch.cuda.synchronize()
            if i >= warm:
                ms.append(1000 * (time.perf_counter() - t0))
        r = float(np.mean(ms)) if every else float(np.median(ms))              # with a proposal the mean, because only every m-th step renews it
        print(f"{setting} {arm} B={B} m={every}: {r:.3f} ms", flush=True)
        return r
    out = {}
    for setting in ("clause4", "clause"):
        first = measure(setting, "exact")
        rows = {f"importance {B} {m}": measure(setting, "importance", B, m) for B, m in PILOT}
        if setting == "clause4":
            rows.update({f"running {B}": measure(setting, "running", B) for B in (BIG, MID)}, **{f"plugin {BIG}": measure(setting, "plugin", BIG)})
        last = measure(setting, "exact")
        out[setting] = dict(rows, exact=(first + last) / 2, exact_first=first, exact_last=last)
    COST.write_text(json.dumps(out, indent=1), encoding="utf-8")


def steps(setting, arm, B, every):
    """Steps that take as long as 5,000 exact steps; milliseconds per step from `cost`."""
    c = json.loads(COST.read_text(encoding="utf-8"))[setting]
    if arm == "exact":
        return 5000
    return round(5000 * c["exact"] / c[f"importance {B} {every}" if arm == "importance" else f"{arm} {B}"])


def check():
    graph, kind = load()
    for setting in ("clause4", "clause"):
        prob, gen = kind[setting](graph[setting], 0), torch.Generator(device=dev).manual_seed(3)
        exact = lambda: prob.loss("exact", None, P, None, gen, {})  # noqa: E731
        def go(n):
            for _ in range(n):
                prob.opt.zero_grad(set_to_none=True); exact().backward(); prob.opt.step()
        def grad(loss):
            prob.opt.zero_grad(set_to_none=True); loss.backward()
            return torch.cat([q.grad.reshape(-1).double() for q in prob.params()])
        go(300)
        for B, old in ((1024, 0), (1024, 10), (1024, 100), (16384, 100)):
            mix = Mixture(prob, nc.LENGTH[setting], B, 10 ** 9)
            mix.refresh(); mix.age = 1
            go(old)
            mu = float(prob.mean_Y(P)[0].detach()); g = grad(exact())
            with torch.no_grad():
                r = torch.stack([mix.weighted(gen)[0].mean() for _ in range(400)])
            S = torch.stack([grad(mix.loss(gen)) for _ in range(400)]); q = S @ g / (g @ g)
            plain = torch.stack([grad(prob.loss("plugin", None, P, B, gen, {})) for _ in range(200)]); qp = plain @ g / (g @ g)
            print(f"{setting} B={B}, proposal {old} steps old: batch mean / exact mean {float(r.mean()) / mu:.4f} +- {float(r.std()) / mu / 20:.4f} (standard error), relative sd of one batch {float(r.std()) / mu:.3f}; "
                  f"gradient on exact gradient {float(q.mean()):.4f} +- {float(q.std()) / 20:.4f}, sd {float(q.std()):.3f}; uniform batches {float(qp.mean()):.4f}, sd {float(qp.std()):.3f}", flush=True)


def read():
    return json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else []


def train(graph, kind, part, setting, arm, B, every, seed, falling):
    key = dict(part=part, setting=setting, arm=arm, B=B, every=every, seed=seed, falling=falling)
    if any(all(r[k] == v for k, v in key.items()) for r in read()):
        return
    n = steps(setting, arm, B, every)
    prob, gen = kind[setting](graph[setting], seed), torch.Generator(device=dev).manual_seed(5000 + seed)
    f, marks, rows, seconds = step_function(prob, setting, arm, B, every, gen), {max(1, round(x * n)): x for x in FRACTIONS}, [], 0.0
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for step in range(1, n + 1):
        if falling:
            for q in prob.opt.param_groups:
                q["lr"] = LR * (1 - (step - 1) / n)
        prob.opt.zero_grad(set_to_none=True); f().backward(); prob.opt.step()
        if step in marks:
            torch.cuda.synchronize(); seconds += time.perf_counter() - t0
            rows.append(dict(step=step, time=marks[step], seconds=seconds, **values(prob, setting)))
            assert np.isfinite(rows[-1]["Sat"]), (key, step)
            torch.cuda.synchronize(); t0 = time.perf_counter()
    NETS.mkdir(exist_ok=True)
    torch.save(prob.net.state_dict(), NETS / f"{part}_{setting}_{arm}_{B}_{every}_{'falling' if falling else 'constant'}_{seed}.pt")
    OUT.write_text(json.dumps([*read(), dict(key, steps=n, curve=rows)], indent=1), encoding="utf-8")
    e = rows[-1]
    print(f"{part} {setting} {arm} B={B} m={every} {'falling' if falling else 'constant'} seed {seed}: {n} steps {seconds:.0f} s | 1-Sat {1 - e['Sat']:.4f} clause {e['A_rule']:.3f} laundering {e['A_pos']:.3f} other {e['A_neg']:.3f} | "
          f"active walks {e['active']:.0f}, conclusion on {e['both'] / e['active'] if e['active'] else float('nan'):.3f} | {time.strftime('%H:%M')}", flush=True)


def chosen():
    r = {(x["B"], x["every"]): 1 - x["curve"][-1]["Sat"] for x in read() if x["part"] == "pilot"}
    assert len(r) == len(PILOT)
    return min(r, key=r.get)


def main(part):
    if part in ("check", "cost"):
        return globals()[part]()
    graph, kind = load()
    if part == "pilot":
        for B, m in PILOT:
            train(graph, kind, part, "clause4", "importance", B, m, 100, False)
        return print("chosen for B and C:", chosen(), flush=True)
    for seed in SEEDS:
        if part == "A":
            jobs = [("clause4", "plugin", BIG, None), ("clause4", "running", BIG, None)]
        elif part == "B":
            jobs = [(s, "importance", *chosen()) for s in ("clause4", "clause")]
        else:
            jobs = [("clause4", "exact", None, None), ("clause4", "running", BIG, None), ("clause4", "running", MID, None), ("clause4", "importance", *chosen())]
        for setting, arm, B, m in jobs:
            train(graph, kind, part, setting, arm, B, m, seed, part == "C")


if __name__ == "__main__":
    main(sys.argv[1])
