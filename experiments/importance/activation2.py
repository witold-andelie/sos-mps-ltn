"""Continuation of activation.py: the two stored networks of B = 1,024 (four premises), every seed of the four-premise groups, and a timing of the power."""
import json, pathlib, sys, time
import numpy as np, torch
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments' / 'fragment'))
import aml_clause_train as act
from clause_walks import count, walk_product_sum
W = ROOT / 'work' / 'longclause'; K = 5; mid = 2
G = act.load(); y = G['y'].double(); one = torch.ones_like(y); N = float(count(G['index'], K))
def ev(f):
    net = torch.nn.Sequential(torch.nn.Linear(G['X'].shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 1)).to(act.dev)
    net.load_state_dict(torch.load(f, map_location=act.dev))
    with torch.no_grad():
        a = act.truth(net, G['X']); r = []
        for th in (.3, .5, .7):
            h = (a > th).double(); p = float(walk_product_sum([one if k == mid else h for k in range(K)], G['index'])); b = float(walk_product_sum([h] * K, G['index']))
            t = float(walk_product_sum([one if k == mid else h * y for k in range(K)], G['index']))
            r.append(f'>{th}: {p:.0f} walks, conclusion {b / p if p else float("nan"):.3f}, premises truly laundering {t / p if p else float("nan"):.3f}')
        v = float(walk_product_sum([(1 - a if k == mid else a) ** 6 for k in range(K)], G['index']) / N) ** (1 / 6)
    return f'clause {1 - v:.3f} | ' + ' | '.join(r) + f' | called on laundering {float(((a > .5).double() * y).sum() / y.sum()):.3f}'
for f in ('small_batch_plugin_4.pt', 'small_batch_running_2.pt'): print(f, ev(W / f))
for s in range(5): print('exact', s, ev(W / 'exact' / f'clause4_{s}_5000.pt'))
for s in range(5): print('labels alone', s, ev(W / f'labels_only_{s}.pt'))
act.torch.cuda.synchronize()
print('timing of the clause (3 positions, value and gradient, factors only)')
for dt in (torch.float32, torch.float64):
    for p in (2.0, 6.0):
        ts = []
        for i in range(8):
            a = torch.rand(G['n'], device=act.dev, dtype=dt, requires_grad=True); torch.cuda.synchronize(); t0 = time.perf_counter()
            walk_product_sum([a ** p, (1 - a) ** p, a ** p], G['index']).backward(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        print(dt, p, f'{1000 * np.median(ts[1:]):.1f} ms')
