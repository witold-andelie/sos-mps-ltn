"""Paired comparisons at the end of the equal training time (DESIGN.md); written before the first evaluated run.

Change of the violation 1 - Sat per seed in percent and differences of the truth values, mean with 95 % t interval over seeds 0 to 4, as in long_clause.py --summary.
References with constant learning rate: the exact runs that the paper reports (results_long_clause.json, results_equal_time.json) and, as a check, the repeated exact runs whose
networks were saved (work/longclause/exact). Numbers of active walks always come from saved networks. References of part C: the exact runs of part C itself."""
import json, pathlib, sys
import numpy as np
from scipy import stats
H = pathlib.Path(__file__).resolve().parent; R = H.parents[1]
F = R / 'experiments' / 'fragment'
ci = lambda x: (lambda m, h: (m, m - h, m + h))(np.mean(x), stats.t.ppf(.975, len(x) - 1) * np.std(x, ddof=1) / len(x) ** .5)
runs = json.loads((H / 'results.json').read_text(encoding='utf-8'))
KEYS = ('A_rule', 'A_pos', 'A_neg'); NAME = dict(A_rule='clause', A_pos='laundering', A_neg='other')
def recorded(setting):
    r = json.loads((F / ('results_long_clause.json' if setting == 'clause4' else 'results_equal_time.json')).read_text(encoding='utf-8'))['runs']
    return {x['seed']: next(c for c in x['curve'] if c['step'] == 5000) for x in r if x['arm'] == 'exact' and x.get('setting', 'clause4') == setting}
stored = json.loads((H / 'exact_stored.json').read_text(encoding='utf-8')) if (H / 'exact_stored.json').exists() else {}
def line(name, e):
    s = sorted(e); a = [e[i].get('active') for i in s]
    v = [1 - e[i]['Sat'] for i in s]
    t = f"{name:44s} 1-Sat {np.mean(v):.4f} +- {np.std(v, ddof=1) if len(v) > 1 else 0:.4f} | " + ' '.join(f"{NAME[k]} {np.mean([e[i][k] for i in s]):.3f}" for k in KEYS)
    if None not in a:
        q = [e[i]['both'] / e[i]['active'] if e[i]['active'] else np.nan for i in s]
        t += f" | active walks {np.mean(a):,.0f} ({min(a):,.0f}-{max(a):,.0f}), conclusion {np.nanmean(q):.3f}, runs without {sum(x == 0 for x in a)}"
    return t
def compare(a, b):
    s = sorted(set(a) & set(b))
    if len(s) < 5: return f'only {len(s)} seeds'
    d = ci([100 * ((1 - a[i]['Sat']) / (1 - b[i]['Sat']) - 1) for i in s])
    return 'violation {:+.1f} [{:+.1f}, {:+.1f}] % | '.format(*d) + ' | '.join('{} {:+.3f} [{:+.3f}, {:+.3f}]'.format(NAME[k], *ci([a[i][k] - b[i][k] for i in s])) for k in KEYS)
groups = {}
for r in runs:
    groups.setdefault((r['part'], r['setting'], r['falling'], r['arm'], r['B'], r['every']), {})[r['seed']] = r['curve'][-1]
print('--- pilot (seed 100, not evaluated)')
for k, e in groups.items():
    if k[0] == 'pilot': print(line(f'{k[3]} B={k[4]} m={k[5]}', e))
for setting in ('clause4', 'clause'):
    for falling in (False, True):
        g = {f'{k[3]} B={k[4]} m={k[5]}': e for k, e in groups.items() if k[0] != 'pilot' and k[1] == setting and k[2] == falling}
        if not g: continue
        print(f"\n--- {'four' if setting == 'clause4' else 'two'} premises, {'falling' if falling else 'constant'} learning rate")
        ref = {'exact (paper)': recorded(setting), **({'exact (saved networks)': {int(i): v for i, v in stored[setting].items()}} if setting in stored else {})} if not falling else {n: e for n, e in g.items() if n.startswith('exact')}
        for n, e in {**ref, **g}.items(): print(line(n, e))
        for rn, re in ref.items():
            for n, e in g.items():
                if n != rn: print(f'   {n} against {rn}: {compare(e, re)}')
        names = [n for n in g if not n.startswith('exact')]
        for n in names:
            if n.startswith('importance'):
                for m in names:
                    if m != n: print(f'   {n} against {m}: {compare(g[n], g[m])}')
        if falling:
            for n, e in g.items():
                c = {k: v for k, v in groups.items() if k[1] == setting and not k[2] and k[0] != 'pilot' and f'{k[3]} B={k[4]} m={k[5]}' == n}
                base = next(iter(c.values()), None) or (recorded(setting) if n.startswith('exact') else None)
                if base: print(f'   {n}: falling against constant: {compare(e, base)}')
