"""A clause with four premises: exact against sampled quantifiers at equal training time.

equal_time.py and long_time.py compare the two for the clause with two premises, L(e1) and L(e3) -> L(e2). There the violation lies on about one walk in
10,000, and a batch of 65,536 walks (B s_eff = 7) keeps up with exact training. The effective share of a clause falls with every further premise, while
the recursion needs one more pass over the edges. This program takes the same clause one step further along the chain,

    L(e1) and L(e2) and L(e4) and L(e5) -> L(e3)        over all temporal 5-walks of the AML training graph (window 1,440 minutes),

and compares at equal time. Data, labels, network, initial parameters, optimizer, label sentences, p = 6 and random seeds are those of the study with two
premises (shift_noise.Clause).

Design, fixed on 2026-12-26 before the first training run (after `--cost` and after s_eff had been computed for the networks trained with two premises,
pilot/pilot_share.out: 1/s_eff between 0.7 and 3.1 million):
  exact       5,000 steps
  sampled     one batch per step (plugin) and a moving average of weight 0.01 (running), B = 1,024, B = 65,536 and the power of two nearest to the
              batch whose step costs as much as an exact step; as many steps as fit into the time of 5,000 exact steps (from `--cost`, rounded up)
  none        5,000 steps without the clause
  5 seeds; compared are the exact violations 1 - Sat, Sat = mean of the three truth values, at the second at which 5,000 exact steps ended
  expected    B s_eff stays below about 1 for all three batch sizes, so exact training should end with the lowest violation

Run: py -3.13 -X utf8 long_clause.py --cost        (time and memory of a step against B, about 3 minutes on an RTX 4060 Laptop GPU)
     py -3.13 -X utf8 long_clause.py               (training, about 3 hours; finished runs are kept, so it can be restarted)
     py -3.13 -X utf8 long_clause.py --check       (recursion and sampler against an enumeration of all walks, about 1 minute)
     py -3.13 -X utf8 long_clause.py --summary
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np
import torch
from scipy import stats

import shift_noise as sn
from clause_walks import TemporalWalkIndex, count, walk_product_sum
from shift_noise import Clause, dev

act = sn.act
HERE = pathlib.Path(__file__).resolve().parent
OUT, COST = HERE / "results_long_clause.json", HERE / "results_long_clause_cost.json"
K, P = 5, 6.0
EXACT_STEPS = 5000
MARKS = [100, 200, 500, 1000, 2000, 5000, 10000, 20000]


def factors(a, p):
    """Violation factors of the clause: truth of the premises, one minus truth of the conclusion in the middle; K = 3 gives the clause of the paper."""
    return [((1 - a) if k == K // 2 else a) ** p for k in range(K)]


class LongClause(Clause):
    def mean_Y(self, p):
        a = act.truth(self.net, self.G["X"])
        return walk_product_sum(factors(a, p), self.G["index"]) / self.G["N"], a[self.facts]

    def batch(self, p, B, R, gen):
        walks = self.G["sampler"].sample(B * R, gen)
        z = act.truth(self.net, self.G["X"][torch.cat([self.facts, walks.reshape(-1)])])
        n = self.facts.numel()
        w = z[n:].view(-1, K)
        y = torch.ones_like(w[:, 0])
        for k in range(K):
            y = y * ((1 - w[:, k]) if k == K // 2 else w[:, k])
        return (y ** p).view(R, B), z[:n]

    def loss(self, arm, beta, p, B, gen, state):
        if arm != "none":
            return super().loss(arm, beta, p, B, gen, state)
        A_pos, A_neg = self.labels_sat(act.truth(self.net, self.G["X"][self.facts]))
        return 1 - (A_pos + A_neg) / 2

    @torch.no_grad()
    def exact_values(self, p):
        m1, m2 = float(self.mean_Y(p)[0]), float(self.mean_Y(2 * p)[0])
        return dict(super().exact_values(p), s_eff=m1 * m1 / m2 if m2 > 0 else float("nan"))


def load():
    data = act.load_aml_npz()
    n = data["n_train"]
    index = TemporalWalkIndex(data["src"][:n], data["dst"][:n], data["t"][:n], act.D, device=dev)
    return dict(n=n, X=torch.from_numpy(data["X_edge"][:n].astype(np.float32)).to(dev), y=torch.as_tensor((data["label"][:n] > 0).astype(np.int64), device=dev),
                index=index, N=float(count(index, K)), sampler=act.UniformWalkSampler(index, K))


def cost(G):
    def measure(arm, B, reps=30, warm=5):
        prob, gen, ms = LongClause(G, 0), torch.Generator(device=dev).manual_seed(0), []
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for i in range(warm + reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            prob.opt.zero_grad(set_to_none=True)
            prob.loss(arm, None, P, B, gen, {}).backward()
            prob.opt.step()
            torch.cuda.synchronize()
            if i >= warm:
                ms.append(1000 * (time.perf_counter() - t0))
        row = dict(arm=arm, B=B, median_ms=float(np.median(ms)), peak_gb=torch.cuda.max_memory_allocated() / 1e9)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        return row
    rows = [measure("none", None), measure("exact", None)]
    for B in [2 ** k for k in range(10, 22)]:
        try:
            rows.append(measure("plugin", B))
        except torch.cuda.OutOfMemoryError:
            print("B", B, "out of memory", flush=True)
            break
    rows.append(measure("exact", None))
    e = 0.5 * (rows[1]["median_ms"] + rows[-1]["median_ms"])
    b = np.array([[r["B"], r["median_ms"]] for r in rows if r["arm"] == "plugin"])
    even = float(np.interp(e, b[:, 1], b[:, 0]))
    print(f"walks {G['N']:,.0f}; an exact step ({e:.1f} ms) costs as much as a step with a batch of {even:,.0f} walks")
    COST.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), walks=G["N"], rows=rows, break_even=even), indent=1), encoding="utf-8", newline="\n")


@torch.no_grad()
def check(G):
    """The recursion against an enumeration of all walks and against many sampled walks, for the initial networks and p = 1, 2, 6 (float64)."""
    from clause_walks import enumerate_walks
    for seed in (0, 1):
        prob = LongClause(G, seed)
        a = act.truth(prob.net, G["X"])
        s, n = {1.0: 0.0, 2.0: 0.0, 6.0: 0.0}, 0
        for w in enumerate_walks(G["index"], K, chunk=50_000):
            y = a[w[:, 0]] * a[w[:, 1]] * (1 - a[w[:, 2]]) * a[w[:, 3]] * a[w[:, 4]]
            n += w.shape[0]
            for q in s:
                s[q] += float((y ** q).sum())
        for q in s:
            exact = float(prob.mean_Y(q)[0])
            Y = prob.batch(q, 4_000_000, 1, torch.Generator(device=dev).manual_seed(7))[0].reshape(-1)
            print(f"check seed {seed} p={q:.0f}: {n:,} walks enumerated, recursion/enumeration - 1 = {exact / (s[q] / n) - 1:+.1e}, "
                  f"4,000,000 draws/recursion - 1 = {float(Y.mean()) / exact - 1:+.1e} (standard error {float(Y.std() / Y.mean()) / 2000:.1e})", flush=True)
        with torch.enable_grad():
            r = curve(LongClause(G, seed), "exact", None, None, seed, 3)[-1]
        q = LongClause(G, seed)
        for _ in range(3):
            q.opt.zero_grad(set_to_none=True)
            with torch.enable_grad():
                a = act.truth(q.net, G["X"])
                b = a.clone()
                y = 1 - (walk_product_sum([b ** 6, b ** 6, (1 - b) ** 6, b ** 6, b ** 6], G["index"]) / G["N"]) ** (1 / 6)
                A_pos, A_neg = q.labels_sat(b[q.facts])
                (1 - (A_pos + A_neg + y) / 3).backward()
            q.opt.step()
        print(f"check seed {seed}: Sat after three exact steps {r['Sat']:.12f}, from a loss written out by hand {q.exact_values(P)['Sat']:.12f}")


def curve(prob, arm, beta, B, seed, last):
    marks = [m for m in MARKS if m < last] + [last]
    gen, state, rows, seconds = torch.Generator(device=dev).manual_seed(5000 + seed), {}, [], 0.0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(1, last + 1):
        prob.opt.zero_grad(set_to_none=True)
        prob.loss(arm, beta, P, B, gen, state).backward()
        prob.opt.step()
        if step in marks:
            torch.cuda.synchronize()
            seconds += time.perf_counter() - t0
            rows.append(dict(step=step, seconds=seconds, **prob.exact_values(P)))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
    return rows


def plan():
    c = json.loads(COST.read_text(encoding="utf-8"))
    ms = {(r["arm"], r["B"]): r["median_ms"] for r in c["rows"]}
    even = 2 ** round(np.log2(c["break_even"]))
    jobs = [("exact", None, None, EXACT_STEPS), ("none", None, None, EXACT_STEPS)]
    for B in (even, 65536, 1024):
        steps = int(np.ceil(1.05 * EXACT_STEPS * ms["exact", None] / ms["plugin", B] / 1000) * 1000)
        jobs += [("running", 0.01, B, steps), ("plugin", None, B, steps)]
    return jobs


def ci(x):
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def summary():
    runs = json.loads(OUT.read_text(encoding="utf-8"))["runs"]
    get = lambda arm, B: {r["seed"]: r["curve"] for r in runs if (r["arm"], r["B"]) == (arm, B)}  # noqa: E731
    exact = get("exact", None)
    seeds = sorted(exact)
    ends = lambda c, key: np.array([c[s][-1][key] for s in seeds])  # noqa: E731
    print(f"exact: {EXACT_STEPS:,} steps in {ends(exact, 'seconds').mean():.0f} s; violation {1 - ends(exact, 'Sat').mean():.4f}; clause {1 - ends(exact, 'A_rule').mean():.4f}; "
          f"A_pos {ends(exact, 'A_pos').mean():.3f} A_neg {ends(exact, 'A_neg').mean():.3f}; 1/s_eff by step: "
          + "; ".join(f"{c['step']:,}: " + " ".join(f"{1 / exact[s][i]['s_eff']:,.0f}" for s in seeds) for i, c in enumerate(exact[seeds[0]])))
    out = []
    for arm, _, B, last in plan()[1:]:
        mine = get(arm, B)
        if len(mine) < len(seeds):
            continue
        row = dict(arm=arm, B=B, steps=last, seconds=float(np.mean([mine[s][-1]["seconds"] for s in seeds])), final={k: float(np.mean([mine[s][-1][k] for s in seeds])) for k in ("Sat", "A_rule", "A_pos", "A_neg")})
        for name, key, exact_step in (("steps1000", "step", 1000), ("steps5000", "step", 5000), ("time", "seconds", 5000)):
            e = {s: next(c for c in exact[s] if c["step"] == exact_step) for s in seeds}
            at = [e[s][key] for s in seeds]
            v = np.array([np.interp(np.log(at[i]), np.log([c[key] for c in mine[s]]), [1 - c["Sat"] for c in mine[s]]) for i, s in enumerate(seeds)])
            ev = np.array([1 - e[s]["Sat"] for s in seeds])
            row[name] = dict(exact=float(ev.mean()), other=float(v.mean()), increase=ci(100 * (v / ev - 1)), dSat=ci(ev - v))
        row["B_s_eff"] = {str(c["step"]): float(np.mean([(B or 0) * mine[s][i]["s_eff"] for s in seeds])) for i, c in enumerate(mine[seeds[0]])}
        out.append(row)
        print(f"{arm:8s} B={B} {last:,} steps in {row['seconds']:.0f} s | " + " | ".join("{} {:.4f}, {:+.1f} [{:+.1f}, {:+.1f}] %, dSat {:+.4f}".format(n, row[n]["other"], *row[n]["increase"], row[n]["dSat"][0]) for n in ("steps1000", "steps5000", "time"))
              + " | end: " + " ".join(f"{k} {v:.3f}" for k, v in row["final"].items()) + " | B s_eff " + " ".join(f"{k}: {v:.2g}" for k, v in row["B_s_eff"].items()), flush=True)
    (HERE / "results_long_clause_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


def main():
    if "--summary" in sys.argv:
        return summary()
    G = load()
    if "--cost" in sys.argv:
        return cost(G)
    if "--check" in sys.argv:
        return check(G)
    runs = json.loads(OUT.read_text(encoding="utf-8"))["runs"] if OUT.exists() else []
    done = {(r["arm"], r["B"], r["seed"]) for r in runs}
    for arm, beta, B, last in plan():
        for seed in sn.SEEDS:
            if (arm, B, seed) in done:
                continue
            rows = curve(LongClause(G, seed), arm, beta, B, seed, last)
            runs.append(dict(arm=arm, beta=beta, B=B, seed=seed, curve=rows))
            print(arm, "B", B, "seed", seed, " ".join(f"{r['step']}:{r['Sat']:.4f}({r['seconds']:.0f}s, 1/s {1 / r['s_eff']:,.0f})" for r in rows), flush=True)
            OUT.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), walks=G["N"], runs=runs), indent=1), encoding="utf-8", newline="\n")
    summary()


if __name__ == "__main__":
    main()
