"""Every comparison of these runs with exact training at the constant rate, for each choice of one recorded exact run per seed (sums over walks on a GPU are not reproducible bit by bit).
Reads stored results only."""
import itertools, json, pathlib
import numpy as np
from scipy import stats
Q = pathlib.Path(__file__).resolve().parents[2]; F = Q / 'experiments' / 'fragment'; R = pathlib.Path(__file__).resolve().parent
J = lambda p: json.loads(p.read_text(encoding='utf-8')); runs_of = lambda n: (lambda d: d['runs'] if isinstance(d, dict) and 'runs' in d else d)(J(F / n))
last = lambda c, s=5000: next(x for x in c if x['step'] == s)
exact = {'clause': {}, 'clause4': {}}
for r in runs_of('results_equal_time.json'):
    if r['arm'] == 'exact' and r['setting'] == 'clause' and float(r['p']) == 6 and r['seed'] < 5: exact['clause'].setdefault(r['seed'], []).append(last(r['curve']))
for r in runs_of('results_long_clause.json'):
    if r['arm'] == 'exact': exact['clause4'].setdefault(r['seed'], []).append(last(r['curve']))
for r in runs_of('results_share_over_time.json'):
    if r['arm'] == 'exact' and r['setting'] == 'clause' and float(r['p']) == 6 and r['seed'] < 5: exact['clause'][r['seed']].append(last(r['curve']))
for r in J(F / 'results_exact_networks.json'):
    if r['step'] == 5000 and r['seed'] < 5: exact[r['setting']][r['seed']].append(r)
runs = J(R / 'results.json')
def get(part, setting, arm, B, falling, i=-1): return {r['seed']: r['curve'][i] for r in runs if (r['part'], r['setting'], r['arm'], r['B'], r['falling']) == (part, setting, arm, B, falling)}
lab = {int(k): v for k, v in J(R / 'labels_stored.json')['clause4'].items()}
def ci(x): x = np.asarray(x, float); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5; return x.mean(), x.mean() - h, x.mean() + h
def study(name, setting, a, f):
    ex = exact[setting]; seeds = sorted(ex); res = [ci([f(a[s], e) for s, e in zip(seeds, c)]) for c in itertools.product(*[ex[s] for s in seeds])]
    m = [r[0] for r in res]; out = sum(r[1] > 0 or r[2] < 0 for r in res)
    print(f'{name:62s} choices {len(res):3d}  first [{res[0][0]:+8.3f}: {res[0][1]:+8.3f}, {res[0][2]:+8.3f}]  mean {min(m):+8.3f} to {max(m):+8.3f}  excludes zero in {out}')
pct = lambda x, e: 100 * ((1 - x['Sat']) / (1 - e['Sat']) - 1); d = lambda k: lambda x, e: x[k] - e[k]
print({k: {s: len(v) for s, v in e.items()} for k, e in exact.items()})
for n, st, a in (('importance, four premises', 'clause4', get('B', 'clause4', 'importance', 1024, False)), ('importance, two premises', 'clause', get('B', 'clause', 'importance', 1024, False)),
                 ('one batch, equal cost, new runs', 'clause4', get('A', 'clause4', 'plugin', 1048576, False)), ('moving average, equal cost, new runs', 'clause4', get('A', 'clause4', 'running', 1048576, False)),
                 ('importance at a tenth of the time, four premises', 'clause4', get('B', 'clause4', 'importance', 1024, False, 2))):
    study(n + ': violation, %', st, a, pct)
    for k in ('A_rule', 'A_pos', 'A_neg'): study(n + ': ' + k, st, a, d(k))
C0 = get('C', 'clause4', 'exact', None, True)
study('exact, falling against constant: violation, %', 'clause4', C0, pct)
