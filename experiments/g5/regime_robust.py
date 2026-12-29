"""How firm is the factor between KN and ST? (1) each budget of the runs scaled to equal time, (2) both budgets pooled, (3) interval from the chi-square law of a mean square error with few repetitions.
Existing result files only."""
import json, math
import pathlib
HERE = pathlib.Path(__file__).resolve().parent
from scipy.stats import f as F
tot = []
for K, f in ((3,"K3_part1"),(3,"K3_part2"),(4,"K4_part1"),(4,"K4_part2")):
    d = json.load(open(HERE / f"results_{f}.json", encoding="utf-8"))
    for D, r in d["regimes"].items():
        def c(e):   # error^2 * time = constant for a Monte Carlo mean; pooled over budgets, weighted by repetitions
            q = [(r["Q1"][e][b]["rel_rmse"]**2 * r["Q1"][e][b]["mean_time_s"], r["Q1"][e][b]["repeats"]) for b in ("0.1x","1x")]
            n = sum(x[1] for x in q); return sum(a*b for a,b in q)/n, n, [x[0] for x in q]
        s, ns, sq = c("ST"); k, nk, kq = c("KN")
        ratio = math.sqrt(k/s); lo, hi = math.sqrt(k/s/F.ppf(.975,nk,ns)), math.sqrt(k/s/F.ppf(.025,nk,ns))
        single = [math.sqrt(a/b) for a,b in zip(kq,sq)]
        tot.append((ratio, lo))
        print(f"K={K} D={D:>6}  small budget {single[0]:6.0f}  large budget {single[1]:6.0f}  pooled {ratio:6.0f}  95% [{lo:.0f}, {hi:.0f}]  n ST {ns} KN {nk}")
print("smallest pooled", min(t[0] for t in tot), "smallest lower limit", min(t[1] for t in tot))
