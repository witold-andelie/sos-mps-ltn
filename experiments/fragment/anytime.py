"""Stored curves only: violation and clause truth of the four-premise study at several cut-off times (interpolated in log time)."""
import json, pathlib, numpy as np
d = json.loads((pathlib.Path(__file__).resolve().parent / 'results_long_clause.json').read_text(encoding='utf-8'))['runs']
runs = d if isinstance(d, list) else list(d.values())
def at(c, t, key):
    ts = np.array([x['seconds'] for x in c]); v = np.array([x[key] for x in c], float); ok = np.isfinite(v) & (ts > 0)
    ts, v = ts[ok], v[ok]
    return np.interp(np.log(t), np.log(ts), v) if ts[-1] >= t * .9 else np.nan
ex = {r['seed']: r['curve'] for r in runs if r['arm'] == 'exact'}
arms = sorted({(r['arm'], r['B'] or 0) for r in runs})
for t in (30, 60, 120, 200, 300, 350):
    print(f'--- {t} s: exact violation {np.nanmean([1-at(c,t,"Sat") for c in ex.values()]):.3f}, clause {np.nanmean([at(c,t,"A_rule") for c in ex.values()]):.3f}')
    for a, B in arms:
        if a in ('exact',): continue
        q = [(100*((1-at(r['curve'],t,'Sat'))/(1-at(ex[r['seed']],t,'Sat'))-1), at(r['curve'],t,'A_rule')-at(ex[r['seed']],t,'A_rule')) for r in runs if r['arm']==a and (r['B'] or 0)==B]
        q = np.array(q); n = np.isfinite(q[:,0]).sum()
        if n > 1:
            h = 2.776*np.nanstd(q,0,ddof=1)/n**.5
            print(f'   {a:8s} B={B:8d} n={n}: violation {np.nanmean(q[:,0]):+6.1f}% +- {h[0]:5.1f}   clause {np.nanmean(q[:,1]):+.3f} +- {h[1]:.3f}')
