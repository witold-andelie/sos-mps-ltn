"""Summary of equal_time.py: violation 1 - Sat after sampled training relative to exact training, at equal steps, at equal time and after more steps.

  equal steps   both after 1,000 steps
  equal time    sampled after 10,000 steps against exact training at the same second, interpolated between its marks (linear in the logarithm of time)
  ten for one   sampled after 10,000 steps against exact after 1,000 steps (the seconds of both are printed)
  more steps    both after 5,000 steps; sampled after 10,000 against exact after 5,000
  catch-up      first recorded step at which the mean of exact training is at least the mean of the sampled runs after 10,000 steps, and its seconds
All differences are paired by seed, with 95 % t intervals (n = 5), in percent of the exact violation.
Run: py -3.13 -X utf8 equal_time_summary.py
"""
import json
import pathlib

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
runs = json.loads((HERE / "results_equal_time.json").read_text(encoding="utf-8"))["runs"]


def get(setting, arm, B, step, key="Sat"):
    d = {r["seed"]: next((c[key] for c in r["curve"] if c["step"] == step), None) for r in runs if (r["setting"], r["arm"], r["B"]) == (setting, arm, B)}
    return np.array([d[s] for s in range(5)]) if len(d) == 5 and None not in d.values() else None


def ci(x):
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def exact_at(setting, seconds):
    """Sat of exact training at the given seconds, one value per seed."""
    marks = [100, 200, 500, 1000, 2000, 5000]
    sec, sat = (np.array([get(setting, "exact", None, m, k) for m in marks]) for k in ("seconds", "Sat"))
    return np.array([np.interp(np.log(seconds[i]), np.log(sec[:, i]), sat[:, i]) for i in range(5)])


fmt = lambda x: "{:+6.1f} [{:+6.1f}, {:+6.1f}]".format(*x)  # noqa: E731
out = []
for setting in ("clause", "guard"):
    marks = [100, 200, 500, 1000, 2000, 5000]
    ex = {s: get(setting, "exact", None, s) for s in marks}
    if ex[1000] is None:
        continue
    print(f"\n{setting}: exact   Sat " + "  ".join(f"{s}: {ex[s].mean():.4f}" for s in marks) + f"   seconds for 1,000 steps {get(setting, 'exact', None, 1000, 'seconds').mean():.1f}")
    print("   exact after 5,000 against 1,000 steps: change of Sat {:+.4f} [{:+.4f}, {:+.4f}]".format(*ci(ex[5000] - ex[1000])))
    for B in sorted({r["B"] for r in runs if r["setting"] == setting and r["B"]}):
        for arm in ("plugin", "running"):
            s = {k: get(setting, arm, B, k) for k in marks + [10000]}
            if s[10000] is None:
                continue
            rel = lambda a, b: ci(100 * ((1 - s[a]) / (1 - ex[b]) - 1))  # noqa: E731
            same = exact_at(setting, get(setting, arm, B, 10000, "seconds"))
            row = dict(setting=setting, arm=arm, B=B, Sat={str(k): float(v.mean()) for k, v in s.items()}, equal_steps=rel(1000, 1000), equal_time=ci(100 * ((1 - s[10000]) / (1 - same) - 1)), ten_for_one=rel(10000, 1000),
                       both_5000=rel(5000, 5000), sampled_10000_exact_5000=rel(10000, 5000), seconds_10000=float(get(setting, arm, B, 10000, "seconds").mean()),
                       seconds_exact_1000=float(get(setting, "exact", None, 1000, "seconds").mean()), dSat_equal_time=ci(s[10000] - same), dSat_equal_steps=ci(s[1000] - ex[1000]),
                       dSat_5000=ci(s[5000] - ex[5000]), dSat_10000_5000=ci(s[10000] - ex[5000]))
            reached = next((k for k in marks if ex[k].mean() >= s[10000].mean()), None)
            row["exact_reaches_it_after"] = reached and dict(step=reached, seconds=float(get(setting, "exact", None, reached, "seconds").mean()))
            out.append(row)
            print(f"  B={B:6d} {arm:8s} Sat " + " ".join(f"{k}: {v.mean():.4f}" for k, v in s.items() if k >= 1000) + f"  {row['seconds_10000']:.0f} s | increase of the violation (%): equal steps {fmt(row['equal_steps'])}"
                  f"  equal time {fmt(row['equal_time'])}  both 5,000 {fmt(row['both_5000'])}  10,000 / 5,000 {fmt(row['sampled_10000_exact_5000'])}"
                  + (f"  exact is there after {reached} steps, {row['exact_reaches_it_after']['seconds']:.0f} s" if reached else "  not reached by exact training"))
(HERE / "results_equal_time_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
