"""How far apart do exact training runs with the same seed end? (AML walks, clauses with two and with four premises, p = 6)

Sums on the GPU are not reproducible bit by bit, so two exact runs with the same seed separate after some tens of steps. Several programs of this folder trained the same exact runs; this one
collects their recorded truth values and prints the largest difference between two runs with the same seed. Training on the labels alone contains no sum over walks and repeats bit by bit.

Run: py -3.13 -X utf8 repeated_runs.py      (CPU, reads recorded results only)
"""
import itertools
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
KEYS = ("Sat", "A_rule", "A_pos", "A_neg")
NAMES = {"clause": "two premises", "clause4": "four premises"}


def load(name):
    d = json.loads((HERE / name).read_text(encoding="utf-8"))
    return d["runs"] if isinstance(d, dict) and "runs" in d else d


runs = {}                                                      # (clause, step, seed) -> list of (program, truth values)
for r in json.loads((HERE / "results_clause_summary.json").read_text(encoding="utf-8"))["rows"]:
    if r["method"] == "exact" and float(r["p"]) == 6:
        for s in range(5):
            runs.setdefault(("clause", 1000, s), []).append(("aml_clause_train", {k: r[k]["seeds"][s] for k in KEYS}))
for r in load("results_shift_noise.json"):
    if r["arm"] == "exact" and r["setting"] == "clause" and float(r["p"]) == 6:
        runs.setdefault(("clause", 1000, r["seed"]), []).append(("shift_noise", r))
for name in ("equal_time", "share_over_time", "long_clause"):
    for r in load(f"results_{name}.json"):
        setting = "clause4" if name == "long_clause" else r["setting"]
        if r["arm"] == "exact" and setting in NAMES and float(r.get("p", 6)) == 6:
            for c in r["curve"]:
                if c["step"] in (1000, 2000, 5000):
                    runs.setdefault((setting, c["step"], r["seed"]), []).append((name, c))
for r in load("results_exact_networks.json"):
    runs.setdefault((r["setting"], r["step"], r["seed"]), []).append(("exact_networks", r))

for setting, name in NAMES.items():
    for step in (1000, 2000, 5000):
        group = {s: v for (a, b, s), v in sorted(runs.items()) if (a, b) == (setting, step)}
        spread = {k: max(abs(a[1][k] - b[1][k]) for v in group.values() for a, b in itertools.combinations(v, 2)) for k in KEYS}
        print(f"{name}, {step:,} steps, runs per seed {[len(v) for v in group.values()]}: largest difference with the same seed in Sat {spread['Sat']:.4f}, clause {spread['A_rule']:.4f}, "
              f"labeled laundering transfers {spread['A_pos']:.4f}, other labeled transfers {spread['A_neg']:.4f}")
        for s, v in group.items():
            print(f"   seed {s}: " + "  ".join(f"{p} {x['Sat']:.4f}" for p, x in v))
