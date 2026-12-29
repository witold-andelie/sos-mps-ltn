"""Sums over walks: errors of ST and KN with the time each really had (stored results, no new run), and the error of ST scaled to 2.0 s with one over the square root of the time."""
import json, math
import pathlib
HERE = pathlib.Path(__file__).resolve().parent
rows, at2 = [], []
for K, f in ((3,"K3_part1"),(3,"K3_part2"),(4,"K4_part1"),(4,"K4_part2")):
    d = json.load(open(HERE / f"results_{f}.json", encoding="utf-8"))
    for D, r in d["regimes"].items():
        ex = r["timings"]["EX_grad_s"]; exv = r["timings"]["EX_nograd_s"]
        s, k = r["Q1"]["ST"]["1x"], r["Q1"]["KN"]["1x"]
        ts, tk = s["mean_time_s"], k["mean_time_s"]
        raw = k["rel_rmse"]/s["rel_rmse"]; eq = raw*math.sqrt(tk/ts)
        rows.append((raw, eq)); at2.append((100 * s["rel_rmse"] * math.sqrt(ts / 2.0), 100 * s["rel_rmse"] * math.sqrt(ex / 2.0)))
        print(f"K={K} D={D:>6} exact {ex:5.1f} s (value {exv:5.1f})  ST {ts:5.1f} s {ts/ex:4.2f} err {s['rel_rmse']*100:.4f}% n={s['repeats']}  KN {tk:5.1f} s {tk/ex:4.2f} err {k['rel_rmse']*100:.2f}% n={k['repeats']}  ratio {raw:5.0f}  scaled to equal time {eq:5.0f}")
print("raw", min(r[0] for r in rows), max(r[0] for r in rows), " equal time", min(r[1] for r in rows), max(r[1] for r in rows))
print(f"error of ST scaled to 2.0 s: at most {max(a[0] for a in at2):.3f} % from the time it really had, at most {max(a[1] for a in at2):.3f} % if it had needed all the time of the exact evaluation (the limit given in the paper)")
