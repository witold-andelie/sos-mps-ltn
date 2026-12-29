"""How far the walks on which all premises hold agree with the true labels, for the stored networks (evaluation only, no training). A premise holds if its truth value is above 0.5.
precision: share of these walks on which all premises are laundering transfers by the true labels; coverage: share of the walks with truly laundering premises that are found; middle: share on which the middle transfer is labeled laundering."""
import json, pathlib, sys
H = pathlib.Path(__file__).resolve().parent; R = H.parents[1]; A = H; sys.path[:0] = [str(A)]
import numpy as np, torch
from scipy import stats
import final_runs as fr
from window_sums import walk_sum
graph, kind = fr.load(); W, N = R / 'work' / 'longclause', A / 'nets'
five = lambda t: [pathlib.Path(str(t).replace('#', str(i))) for i in range(5)]
sets = {'clause4': {'exact': five(W / 'exact/clause4_#_5000.pt'), 'one batch, equal cost': five(N / 'A_clause4_plugin_1048576_None_constant_#.pt'), 'moving average, equal cost': five(N / 'A_clause4_running_1048576_None_constant_#.pt'),
                    'importance sampling': five(N / 'B_clause4_importance_1024_10_constant_#.pt'), 'labels alone': five(W / 'labels_only_#.pt'), 'exact, falling': five(N / 'C_clause4_exact_None_None_falling_#.pt'),
                    'moving average, equal cost, falling': five(N / 'C_clause4_running_1048576_None_falling_#.pt'), 'moving average 65,536, falling': five(N / 'C_clause4_running_65536_None_falling_#.pt'), 'importance sampling, falling': five(N / 'C_clause4_importance_1024_10_falling_#.pt')},
        'clause': {'exact': five(W / 'exact/clause_#_5000.pt'), 'importance sampling': five(N / 'B_clause_importance_1024_10_constant_#.pt')}}
ci = lambda d: '%.1f [%.1f, %.1f]' % (np.mean(d), np.mean(d) - stats.t.ppf(.975, len(d) - 1) * np.std(d, ddof=1) / len(d) ** .5, np.mean(d) + stats.t.ppf(.975, len(d) - 1) * np.std(d, ddof=1) / len(d) ** .5); out = {}
with torch.no_grad():
    for c, group in sets.items():
        G = graph[c]; K = 5 if c == 'clause4' else 3; prob = kind[c](G, 0); one = torch.ones(G['n'], dtype=torch.float64, device=fr.dev); y = (G['y'] > 0).double()
        S = lambda prem, mid: float(walk_sum([mid if k == K // 2 else prem for k in range(K)], G['index'])); true = S(y, one); print(c, 'walks with truly laundering premises', true, 'middle too', S(y, y)); out[c] = {}
        for n, files in group.items():
            rows = []
            for f in files:
                prob.net.load_state_dict(torch.load(f, map_location=fr.dev)); h = (fr.act.truth(prob.net, G['X']) > .5).double(); p = S(h, one)
                rows.append(dict(walks=p, both=S(h, h), true_premises=S(h * y, one), middle_true=S(h, y), called=float(h.sum()), called_true=float((h * y).sum()), laundering=float(y.sum())))
            out[c][n] = rows
            print(f'{n:36s} walks {np.mean([r["walks"] for r in rows]):7,.0f} | share with the middle above 0.5 {100 * np.mean([r["both"] / r["walks"] for r in rows]):3.0f} % | precision {ci([100 * r["true_premises"] / r["walks"] for r in rows])} | coverage {ci([100 * r["true_premises"] / true for r in rows])}'
                  f' | middle labeled laundering {ci([100 * r["middle_true"] / r["walks"] for r in rows])} | all transfers called {np.mean([r["called"] for r in rows]):9,.0f}, of them laundering {100 * np.mean([r["called_true"] / r["called"] for r in rows]):.2f} %')
for a, b in (('importance sampling', 'exact'), ('importance sampling', 'labels alone'), ('exact', 'labels alone'), ('one batch, equal cost', 'exact'), ('moving average, equal cost', 'exact')):
    x, z = out['clause4'][a], out['clause4'][b]; print(f'{a} minus {b}: precision', ci([100 * (r['true_premises'] / r['walks'] - s['true_premises'] / s['walks']) for r, s in zip(x, z)]), '| coverage', ci([100 * (r['true_premises'] - s['true_premises']) / 980 for r, s in zip(x, z)]), '| middle labeled', ci([100 * (r['middle_true'] / r['walks'] - s['middle_true'] / s['walks']) for r, s in zip(x, z)]))
(H / 'true_premises.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
