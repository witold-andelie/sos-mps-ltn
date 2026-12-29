"""Independent check of the final values: every saved network of the last runs, every walk listed one by one in float64 (no recursion, no code of final_runs.py for the values).
Compared with results.json: 1 - Sat, the three truth values, the walks with all premises above 0.5 and those with the conclusion above 0.5 as well."""
import json, pathlib, sys
H = pathlib.Path(__file__).resolve().parent; R = H.parents[1]
sys.path[:0] = [str(R / 'experiments' / 'fragment'), str(H)]
import numpy as np, torch
import aml_clause_train as act
from clause_walks import enumerate_walks
runs = [r for r in json.loads((H / 'results.json').read_text(encoding='utf-8')) if r['part'] != 'pilot']
exact = json.loads((H / 'exact_stored.json').read_text(encoding='utf-8'))
G = act.load(); dev = act.dev; n = G['n']
X, y = G['X'], G['y']
def labeled(seed):
    lab = torch.as_tensor(np.random.default_rng(seed).random(n) < .1, device=dev)
    return torch.nonzero(lab & (y > 0)).squeeze(1), torch.nonzero(lab & (y == 0)).squeeze(1)
def truth(file):
    s = torch.load(file, map_location=dev)                                  # one hidden layer, ReLU, sigmoid, written out by hand
    with torch.no_grad():
        return torch.sigmoid((torch.relu(X @ s['0.weight'].T + s['0.bias']) @ s['2.weight'].T + s['2.bias']).squeeze(1).double())
worst = {}
for setting, K in (('clause4', 5), ('clause', 3)):
    items = [(f"{r['part']} {r['arm']} B={r['B']} {'falling' if r['falling'] else 'constant'} seed {r['seed']}", r['seed'], r['curve'][-1],
              H / 'nets' / f"{r['part']}_{setting}_{r['arm']}_{r['B']}_{r['every']}_{'falling' if r['falling'] else 'constant'}_{r['seed']}.pt") for r in runs if r['setting'] == setting]
    items += [(f'stored exact seed {i}', int(i), v, R / 'work' / 'longclause' / 'exact' / f'{setting}_{i}_5000.pt') for i, v in exact[setting].items()]
    A = torch.stack([truth(f) for *_, f in items])                           # networks x edges
    total, active, both, N = torch.zeros(len(items), dtype=torch.float64, device=dev), torch.zeros(len(items), device=dev, dtype=torch.float64), torch.zeros(len(items), device=dev, dtype=torch.float64), 0
    for w in enumerate_walks(G['index'], K, chunk=20_000):
        for b in w.split(400_000):
            mid = A[:, b[:, K // 2]]
            v, on = 1 - mid, torch.ones_like(mid, dtype=torch.bool)
            for k in range(K):
                if k != K // 2:
                    a = A[:, b[:, k]]
                    v = v * a; on &= a > .5
            total += (v ** 6).sum(1); active += on.sum(1); both += (on & (mid > .5)).sum(1); N += len(b)
    print(setting, 'walks listed', f'{N:,}', 'networks', len(items), flush=True)
    for j, (name, seed, e, _) in enumerate(items):
        pos, neg = labeled(seed)
        rule = 1 - (float(total[j]) / N + 1e-30) ** (1 / 6)
        p, q = 1 - float(((1 - A[j, pos]) ** 2).mean()) ** .5, 1 - float((A[j, neg] ** 2).mean()) ** .5
        d = dict(rule=abs(rule - e['A_rule']), pos=abs(p - e['A_pos']), neg=abs(q - e['A_neg']), Sat=abs((rule + p + q) / 3 - e['Sat']), active=abs(float(active[j]) - e['active']), both=abs(float(both[j]) - e['both']))
        for k, x in d.items():
            worst[k] = max(worst.get(k, 0), x)
        print(f'{setting} {name}: 1-Sat {1 - (rule + p + q) / 3:.4f} active {int(active[j])} both {int(both[j])}', '' if max(d['Sat'], d['rule']) < 1e-6 and d['active'] == d['both'] == 0 else f'DIFFERS {d}', flush=True)
print('largest differences:', {k: f'{v:.1e}' for k, v in worst.items()})
