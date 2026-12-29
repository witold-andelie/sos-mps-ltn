"""Importance sampling against batches of equal cost, and at a tenth of the time. Stored results only. Writes extra_numbers.md."""
import json, pathlib
import numpy as np
from scipy import stats
Q = pathlib.Path(__file__).resolve().parents[2]; R = pathlib.Path(__file__).resolve().parent; F = Q / 'experiments' / 'fragment'
J = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8')); runs = J(R / 'results.json'); out = []
def p(s): out.append(s); print(s)
def get(part, setting, arm, B, falling, i=-1): return {r['seed']: r['curve'][i] for r in runs if (r['part'], r['setting'], r['arm'], r['B'], r['falling']) == (part, setting, arm, B, falling)}
def ci(x): x = np.asarray(x, float); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5; return f'{x.mean():+.4f} [{x.mean() - h:+.4f}, {x.mean() + h:+.4f}]'
def cmp(n, a, b):
    s = sorted(set(a) & set(b)); assert len(s) == 5
    p(f'{n}: violation, % ' + ci([100 * ((1 - a[i]['Sat']) / (1 - b[i]['Sat']) - 1) for i in s]) + ''.join(f'; {k} ' + ci([a[i][k] - b[i][k] for i in s]) for k in ('A_rule', 'A_pos', 'A_neg') ))
A1, A2, B4, B2 = get('A', 'clause4', 'plugin', 1048576, False), get('A', 'clause4', 'running', 1048576, False), get('B', 'clause4', 'importance', 1024, False), get('B', 'clause', 'importance', 1024, False)
C0, C1, C2, C3 = get('C', 'clause4', 'exact', None, True), get('C', 'clause4', 'running', 1048576, True), get('C', 'clause4', 'running', 65536, True), get('C', 'clause4', 'importance', 1024, True)
old = {}
for x in J(F / 'results_long_clause.json')['runs']:
    if x.get('B') == 1048576: old.setdefault(x['arm'], {})[x['seed']] = x['curve'][-1]
p('## importance sampling against batches of equal cost, four premises')
cmp('constant, against one batch (new runs)', B4, A1); cmp('constant, against moving average (new runs)', B4, A2)
for k in old: cmp(f'constant, against {k} (runs of the paper)', B4, old[k])
cmp('falling, against moving average 1,048,576', C3, C1); cmp('falling, against moving average 65,536', C3, C2)
p('## a tenth of the time: importance sampling against the final values of exact training, falling rate')
cmp('falling', get('C', 'clause4', 'importance', 1024, True, 2), C0)
a = get('B', 'clause4', 'importance', 1024, False, 2); b = get('C', 'clause4', 'importance', 1024, True, 2)
p('steps and seconds at a tenth of the time: ' + str([(e.get('step'), round(e['seconds'], 1)) for e in a.values()]) + str([(e.get('step'), round(e['seconds'], 1)) for e in b.values()]))
p('## truth values that change: means'); 
for n, x in (('importance constant', B4), ('importance falling', C3), ('exact falling', C0), ('importance two premises', B2)): p(n + ' ' + ' '.join(f'{k} {np.mean([e[k] for e in x.values()]):.4f}' for k in ('Sat', 'A_rule', 'A_pos', 'A_neg')))
(pathlib.Path(__file__).parent / 'extra_numbers.md').write_text('\n'.join(out) + '\n', encoding='utf-8')
