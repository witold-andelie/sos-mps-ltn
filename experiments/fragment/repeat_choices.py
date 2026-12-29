"""Do the statements on the two clauses depend on which of several exact runs with the same seed was recorded?

Exact runs with the same seed end slightly apart, because sums over walks on the GPU are not reproducible bit by bit (repeated_runs.py). Here every comparison with exact training is
computed for each choice of one exact run per seed, and for the mean of the repeats per seed. CPU, seconds; reads recorded results only.
Run: python repeat_choices.py"""
import itertools
import json
import pathlib

import numpy as np
from scipy import stats

E = pathlib.Path(__file__).resolve().parent
KEYS = ("Sat", "A_rule", "A_pos", "A_neg")


def load(name):
    d = json.loads((E / name).read_text(encoding="utf-8"))
    return d["runs"] if isinstance(d, dict) and "runs" in d else d


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def at(curve, sec, key):
    return float(np.interp(np.log(sec), np.log([c["seconds"] for c in curve]), [c[key] for c in curve]))


def last(curve, step=5000):
    return next(c for c in curve if c["step"] == step)


exact = {"clause": {}, "clause4": {}}                                     # setting -> seed -> list of (source, values after 5,000 steps); the first one gives the time
early = {}                                                                # seed -> list of (source, values after 1,000 steps), two premises
# results_clause_summary.json holds the values of the kept networks, as in the text; results_aml_clause.json has A_pos and A_neg from before the last update (up to 0.03 apart)
table = {(r["method"], r["B"]): r for r in json.loads((E / "results_clause_summary.json").read_text(encoding="utf-8"))["rows"] if r["p"] == 6.0}
at_end = lambda m, B: {s: {k: table[m, B][k]["seeds"][s] for k in KEYS} for s in range(5)}
for s, v in at_end("exact", 0).items():
    early.setdefault(s, []).append(("table", v))
for r in load("results_shift_noise.json"):
    if r["arm"] == "exact" and r["setting"] == "clause" and float(r["p"]) == 6.0:
        early[r["seed"]].append(("shift_noise", {k: r[k] for k in KEYS}))
for f, n in (("results_equal_time.json", "equal_time"), ("results_share_over_time.json", "share_over_time")):
    for r in load(f):
        if r["arm"] == "exact" and r["setting"] == "clause" and float(r["p"]) == 6.0:
            early[r["seed"]].append((n, last(r["curve"], 1000)))
for r in load("results_equal_time.json"):
    if r["arm"] == "exact" and r["setting"] == "clause" and float(r["p"]) == 6.0:
        exact["clause"].setdefault(r["seed"], []).append(("recorded", last(r["curve"])))
for r in load("results_long_clause.json"):
    if r["arm"] == "exact":
        exact["clause4"].setdefault(r["seed"], []).append(("recorded", last(r["curve"])))
for r in load("results_share_over_time.json"):
    if r["arm"] == "exact" and r["setting"] == "clause" and float(r["p"]) == 6.0:
        exact["clause"][r["seed"]].append(("share_over_time", last(r["curve"])))
networks = E / "results_exact_networks.json"                               # written by exact_networks.py
if networks.is_file():
    for r in json.loads(networks.read_text(encoding="utf-8")):
        if r["step"] == 5000:
            exact[r["setting"]][r["seed"]].append(("exact_networks", r))
        if r["step"] == 1000 and r["setting"] == "clause":
            early[r["seed"]].append(("exact_networks", r))

others = {}                                                               # (setting, name) -> {seed: curve}
for r in load("results_no_clause_equal_time.json"):
    others.setdefault((r["setting"], "labels alone"), {})[r["seed"]] = r["curve"]
for r in load("results_long_clause.json"):
    if r["arm"] != "exact" and r.get("B"):
        others.setdefault(("clause4", f"{r['arm']} {r['B']:,}"), {})[r["seed"]] = r["curve"]
small = {}
for r in load("results_small_batch.json"):                                 # sums without a subtraction, as in the text
    small.setdefault(("clause4", f"{r['arm']} {r['B']:,}"), {})[r["seed"]] = r["curve"]
others.update(small)
for r in load("results_long_time.json"):
    if r["setting"] == "clause" and r["arm"] != "exact" and r.get("B") and float(r["p"]) == 6.0:
        others.setdefault(("clause", f"{r['arm']} {r['B']:,}"), {})[r["seed"]] = r["curve"]

for setting in ("clause", "clause4"):
    ex = exact[setting]
    print(f"\n=== {setting}: exact runs per seed " + ", ".join(f"{s}: {len(v)}" for s, v in sorted(ex.items())))
    for s, v in sorted(ex.items()):
        print("   seed", s, "  ".join(f"{n} Sat {x['Sat']:.4f} clause {x['A_rule']:.4f} laundering {x['A_pos']:.4f} other {x['A_neg']:.4f}" for n, x in v))
    spread = {k: max(abs(a[1][k] - b[1][k]) for v in ex.values() for a, b in itertools.combinations(v, 2)) if any(len(v) > 1 for v in ex.values()) else float("nan") for k in KEYS}
    print("   largest difference between exact runs with the same seed after 5,000 steps:", {k: round(x, 4) for k, x in spread.items()})
    seeds = sorted(ex)
    choices = list(itertools.product(*[range(len(ex[s])) for s in seeds]))
    for (st, name), curves in others.items():
        if st != setting or set(curves) != set(seeds):
            continue
        out = {}
        o = {k: np.array([at(curves[s], ex[s][0][1]["seconds"], k) for s in seeds]) for k in KEYS}
        for ch in choices + ["mean"]:
            e = {k: np.array([np.mean([x[k] for _, x in ex[s]]) if ch == "mean" else ex[s][ch[i]][1][k] for i, s in enumerate(seeds)]) for k in KEYS}
            out[ch] = dict(violation=ci(100 * ((1 - o["Sat"]) / (1 - e["Sat"]) - 1)), clause=ci(e["A_rule"] - o["A_rule"]), laundering=ci(e["A_pos"] - o["A_pos"]), other=ci(e["A_neg"] - o["A_neg"]))
        print(f"   -- {name} against exact ({len(choices)} choices)")
        for q in ("violation", "clause", "laundering", "other"):
            sig = lambda c: 1 if c[1] > 0 else -1 if c[2] < 0 else 0
            v = [out[c][q] for c in choices]
            first, mean = out[choices[0]][q], out["mean"][q]
            f = "{:+.1f} [{:+.1f}, {:+.1f}] %" if q == "violation" else "{:+.4f} [{:+.4f}, {:+.4f}]"
            print(f"      {q:10s} recorded {f.format(*first)}   mean of repeats {f.format(*mean)}   detectable in {sum(sig(c) != 0 for c in v)} of {len(v)} choices, sign of the mean the same in {sum(np.sign(c[0]) == np.sign(first[0]) for c in v)}"
                  + ("" if len({sig(c) for c in v}) == 1 else "   <-- depends on the run"))


# ------------------------------------------------------------------------------------------------------------- after the same number of steps
def verdict(name, o, runs, seeds, relative=False):
    """o: values of the other training by seed; runs: seed -> list of exact runs. Prints exact minus other for the recorded run, the mean of the repeats, and all choices."""
    ch = list(itertools.product(*[range(len(runs[s])) for s in seeds]))
    for k in KEYS:
        f = lambda e: ci(100 * ((1 - o[k]) / (1 - e) - 1)) if relative else ci(e - o[k])
        first = f(np.array([runs[s][0][1][k] for s in seeds]))
        mean = f(np.array([np.mean([x[k] for _, x in runs[s]]) for s in seeds]))
        res = [f(np.array([runs[s][c[i]][1][k] for i, s in enumerate(seeds)])) for c in ch]
        det = sum(1 for r in res if r[1] > 0 or r[2] < 0)
        print(f"      {k:7s} recorded {first[0]:+.4f} [{first[1]:+.4f}, {first[2]:+.4f}]   mean of repeats {mean[0]:+.4f} [{mean[1]:+.4f}, {mean[2]:+.4f}]   detectable in {det} of {len(ch)} choices"
              + ("" if det in (0, len(ch)) else "   <-- depends on the run"))


print("\n=== two premises, 1,000 steps: exact runs per seed " + ", ".join(f"{s}: {len(v)}" for s, v in sorted(early.items())))
for s, v in sorted(early.items()):
    print("   seed", s, "  ".join(f"{n} {x['Sat']:.4f}" for n, x in v))
print("   largest difference between exact runs with the same seed:", {k: round(max(abs(a[1][k] - b[1][k]) for v in early.values() for a, b in itertools.combinations(v, 2)), 4) for k in KEYS})
seeds = list(range(5))
alone = at_end("none", 0)
print("   -- exact minus labels alone, 1,000 steps each (text: 0.025 [0.017, 0.034])")
verdict("labels", {k: np.array([alone[s][k] for s in seeds]) for k in KEYS}, early, seeds)
for B in (1024, 8192, 65536):
    v = at_end("uniform", B)
    print(f"   -- exact minus uniform batches of {B:,}, 1,000 steps each (text: 0.067 [0.057, 0.078], 0.041 [0.029, 0.053], 0.023 [0.017, 0.029])")
    verdict(str(B), {k: np.array([v[s][k] for s in seeds]) for k in KEYS}, early, seeds)
for setting, text in (("clause", "0.015 [0.004, 0.026]"), ("clause4", "0.008 [-0.002, 0.019]")):
    o = {r["seed"]: last(r["curve"], 5000) for r in load("results_no_clause_equal_time.json") if r["setting"] == setting}
    print(f"   -- {setting}: exact minus labels alone, 5,000 steps each (text: {text})")
    verdict(setting, {k: np.array([o[s][k] for s in seeds]) for k in KEYS}, exact[setting], seeds)


# ------------------------------------------------------------------------------------- two premises with ten seeds (more_seeds.py), and the divided schedule (labels_first.py)
def choices_of(name, f, runs):
    """f(values of the exact run, seed) for every choice of one exact run per seed: interval of the recorded runs and the number of choices whose interval excludes zero"""
    seeds = sorted(runs)
    res = [ci(np.array([f(runs[s][c], s) for s, c in zip(seeds, ch)])) for ch in itertools.product(*[range(len(runs[s])) for s in seeds])]
    det = sum(r[1] > 0 or r[2] < 0 for r in res)
    print(f"      {name:46s} recorded {res[0][0]:+.4f} [{res[0][1]:+.4f}, {res[0][2]:+.4f}]   zero excluded in {det} of {len(res)} choices" + ("" if det in (0, len(res)) else "   <-- depends on the run"))


more = {(r["arm"], r["seed"]): r["curve"] for r in load("results_more_seeds.json")}
ten = {s: [v for _, v in exact["clause"][s]] for s in range(5)} | {s: [last(more["exact", s])] for s in range(5, 10)}
alone_time = {s: {k: at(others["clause", "labels alone"][s], ten[s][0]["seconds"], k) for k in KEYS} for s in range(5)} | {s: max(more["labels alone", s], key=lambda c: c["step"]) for s in range(5, 10)}
alone_steps = {s: last(others["clause", "labels alone"][s]) for s in range(5)} | {s: last(more["labels alone", s]) for s in range(5, 10)}
print("\n=== two premises, ten seeds (seeds 5 to 9 have one exact run each)")
print("   -- labels alone against exact at the time of 5,000 exact steps")
choices_of("violation of the labels alone against exact, %", lambda e, s: 100 * ((1 - alone_time[s]["Sat"]) / (1 - e["Sat"]) - 1), ten)
for k in KEYS[1:]:
    choices_of(f"{k}, exact minus labels alone", lambda e, s, k=k: e[k] - alone_time[s][k], ten)
print("   -- exact minus labels alone, 5,000 steps each")
choices_of("Sat", lambda e, s: e["Sat"] - alone_steps[s]["Sat"], ten)
for setting in ("clause4", "clause"):
    end = {r["seed"]: r["curve"][-1] for r in load("results_labels_first.json") if r["setting"] == setting and r["arm"] == "exact"}
    print(f"=== {setting}: labels alone in the first half of the time, exact steps in the second, against exact steps throughout")
    runs = {s: [v for _, v in exact[setting][s]] for s in range(5)}
    choices_of("violation, %", lambda e, s, end=end: 100 * ((1 - end[s]["Sat"]) / (1 - e["Sat"]) - 1), runs)
    choices_of("clause, divided minus throughout", lambda e, s, end=end: end[s]["A_rule"] - e["A_rule"], runs)
