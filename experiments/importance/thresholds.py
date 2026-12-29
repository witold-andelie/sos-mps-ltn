"""Activity of the premises at other thresholds than 0.5, and without a threshold (soft share = sum of premises times conclusion / sum of premises), for all saved networks of four premises.
Evaluation of stored networks only. Writes thresholds.json."""
import json, pathlib, sys
H = pathlib.Path(__file__).resolve().parent; R = H.parents[1]; sys.path[:0] = [str(H)]
import numpy as np, torch
from scipy import stats
import final_runs as fr
from window_sums import walk_sum
graph, kind = fr.load(); G, K, W = graph['clause4'], 5, R / 'work' / 'longclause'
N = H / 'nets'
sets = {'exact constant': [W / 'exact' / f'clause4_{i}_5000.pt' for i in range(5)], 'one batch constant': [N / f'A_clause4_plugin_1048576_None_constant_{i}.pt' for i in range(5)],
        'moving average constant': [N / f'A_clause4_running_1048576_None_constant_{i}.pt' for i in range(5)], 'importance constant': [N / f'B_clause4_importance_1024_10_constant_{i}.pt' for i in range(5)],
        'labels alone': [W / f'labels_only_{i}.pt' for i in range(5)], 'exact falling': [N / f'C_clause4_exact_None_None_falling_{i}.pt' for i in range(5)],
        'moving average falling': [N / f'C_clause4_running_1048576_None_falling_{i}.pt' for i in range(5)], '65,536 falling': [N / f'C_clause4_running_65536_None_falling_{i}.pt' for i in range(5)],
        'importance falling': [N / f'C_clause4_importance_1024_10_falling_{i}.pt' for i in range(5)]}
prob = kind['clause4'](G, 0); one = torch.ones(G['n'], dtype=torch.float64, device=fr.dev); out = {}
S = lambda h: (float(walk_sum([one if k == K // 2 else h for k in range(K)], G['index'])), float(walk_sum([h] * K, G['index'])))
with torch.no_grad():
    for n, files in sets.items():
        rows = []
        for f in files:
            prob.net.load_state_dict(torch.load(f, map_location=fr.dev)); a = fr.act.truth(prob.net, G['X'])
            rows.append({str(t): S((a > t).double()) for t in (.3, .5, .7)} | {'soft': S(a)})
        out[n] = rows
y = (G['y'] > 0).double(); out['true labels'] = [{'0.5': S(y)}]
(H / 'thresholds.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
hw = lambda x: stats.t.ppf(.975, len(x) - 1) * np.std(x, ddof=1) / len(x) ** .5
for n, rows in out.items():
    print(f'{n:26s}', ' | '.join(f"{k}: {np.mean([r[k][0] for r in rows]):,.0f} walks, {100 * np.nanmean([r[k][1] / r[k][0] if r[k][0] else np.nan for r in rows]):.1f} %" for k in rows[0]))
for a, b in (('one batch constant', 'exact constant'), ('moving average constant', 'exact constant'), ('importance constant', 'exact constant'), ('labels alone', 'exact constant'), ('moving average falling', 'exact falling'), ('65,536 falling', 'exact falling'), ('importance falling', 'exact falling')):
    t = f'{a} minus {b}: '
    for k in ('0.3', '0.5', '0.7', 'soft'):
        sh = lambda r: r[k][1] / r[k][0] if r[k][0] else np.nan
        d = np.array([100 * (sh(x) - sh(z)) for x, z in zip(out[a], out[b])]); ok = np.isfinite(d); d = d[ok]
        t += f'{k}: {np.mean(d):+.1f} [{np.mean(d) - hw(d):+.1f}, {np.mean(d) + hw(d):+.1f}] n={len(d)}; '
    print(t)
