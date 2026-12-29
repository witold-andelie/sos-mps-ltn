"""Rows of the two tables of the paper that the runs of this folder feed, from the stored results (CPU, seconds).

(a) trainings that took as long as 5,000 exact steps: violation 1 - Sat, change against exact training in percent (mean and half-width of the 95 % t interval, paired by seed),
    truth values of the clause and of the sentences on the labeled laundering and on the other labeled transfers;
(b) walks on which all premises have a truth value above 0.5: mean, smallest and largest number over the seeds, share of them on which the middle transfer has one too,
    share of all laundering transfers of the training graph with a truth value above 0.5."""
import json
import pathlib

import numpy as np
from scipy import stats

H = pathlib.Path(__file__).resolve().parent
F = H.parent / "fragment"
load = lambda f: json.loads(pathlib.Path(f).read_text(encoding="utf-8"))  # noqa: E731
runs, exact, labels, act = load(H / "results.json"), load(H / "exact_stored.json"), load(H / "labels_stored.json"), load(H / "activation.json")
SEEDS, BIG, MID = range(5), 1048576, 65536


def end(part, setting, arm, B, falling):
    d = {r["seed"]: r["curve"][-1] for r in runs if (r["part"], r["setting"], r["arm"], r["B"], r["falling"]) == (part, setting, arm, B, falling)}
    return [d[s] for s in SEEDS]


def recorded(file, setting):
    """Exact runs with the constant learning rate that the paper reports."""
    d = {r["seed"]: next(c for c in r["curve"] if c["step"] == 5000) for r in load(F / file)["runs"] if r["arm"] == "exact" and r.get("setting", setting) == setting}
    return [d[s] for s in SEEDS]


four, two = recorded("results_long_clause.json", "clause4"), recorded("results_equal_time.json", "clause")
falling = end("C", "clause4", "exact", None, True)
A = [("four premises, exact", four, four),
     ("four premises, importance sampling", end("B", "clause4", "importance", 1024, False), four),
     ("four premises, falling rate, exact", falling, falling),
     ("four premises, falling rate, moving average, B = 1,048,576", end("C", "clause4", "running", BIG, True), falling),
     ("four premises, falling rate, moving average, B = 65,536", end("C", "clause4", "running", MID, True), falling),
     ("four premises, falling rate, importance sampling", end("C", "clause4", "importance", 1024, True), falling),
     ("two premises, exact", two, two),
     ("two premises, importance sampling", end("B", "clause", "importance", 1024, False), two)]
print("(a) trainings of equal length")
for name, x, ref in A:
    change = [100 * ((1 - a["Sat"]) / (1 - b["Sat"]) - 1) for a, b in zip(x, ref)]
    half = stats.t.ppf(.975, 4) * np.std(change, ddof=1) / 5 ** .5
    text = "      --     " if x is ref else f"{np.mean(change):+5.1f} +- {half:4.1f}"
    print(f"{name:60s} 1 - Sat {np.mean([1 - a['Sat'] for a in x]):.3f} | {text} | " + " ".join(f"{np.mean([a[k] for a in x]):.3f}" for k in ("A_rule", "A_pos", "A_neg")))

stored = lambda d, setting: [d[setting][str(s)] for s in SEEDS]  # noqa: E731
B = [("four premises, exact", stored(exact, "clause4")),
     ("four premises, one batch, B = 1,048,576", end("A", "clause4", "plugin", BIG, False)),
     ("four premises, moving average, B = 1,048,576", end("A", "clause4", "running", BIG, False)),
     ("four premises, importance sampling", end("B", "clause4", "importance", 1024, False)),
     ("four premises, labels alone", stored(labels, "clause4")),
     ("four premises, labels alone, then exact", act["4 premises, equal time: labels then exact"]),
     ("four premises, labels alone, then one batch", act["4 premises, equal time: labels then one batch 1,048,576"]),
     ("four premises, labels alone, then moving average", act["4 premises, equal time: labels then moving average 1,048,576"]),
     ("four premises, falling rate, exact", falling),
     ("four premises, falling rate, moving average, B = 1,048,576", end("C", "clause4", "running", BIG, True)),
     ("four premises, falling rate, moving average, B = 65,536", end("C", "clause4", "running", MID, True)),
     ("four premises, falling rate, importance sampling", end("C", "clause4", "importance", 1024, True)),
     ("two premises, exact", stored(exact, "clause")),
     ("two premises, importance sampling", end("B", "clause", "importance", 1024, False)),
     ("two premises, labels alone, then exact", act["2 premises, equal time: labels then exact"]),
     ("two premises, labels alone, then moving average", act["2 premises, equal time: labels then moving average 65,536"])]
print("\n(b) walks on which all premises hold")
for name, x in B:
    n = [a["active"] for a in x]
    share = [a["share"] if "share" in a else a["both"] / a["active"] for a in x]
    found = [a["recall"] if "recall" in a else a["called_laundering"] for a in x]
    print(f"{name:60s} {np.mean(n):7,.0f} ({min(n):,.0f} to {max(n):,.0f}) | middle transfer too {100 * np.mean(share):3.0f} % | laundering transfers {100 * np.mean(found):3.0f} %")
