"""Are the premises of the clause active?  Exact evaluation of STORED networks only (no training).

For every stored network: number of walks on which all premises are called suspicious (truth value above 0.5), share of these walks on which the
conclusion is called suspicious as well, the soft versions of both (sum of the premise product; the conclusion weighted by it), the truth value of
the clause for p = 6, and the mean truth value on all laundering transfers of the training graph.  All sums over walks come from the recursion.
"""
import json, pathlib, sys, time
import numpy as np, torch
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments' / 'fragment'))
import aml_clause_train as act                      # changes the working directory
from clause_walks import count, walk_product_sum
F, W = ROOT / 'experiments' / 'fragment', ROOT / 'work' / 'longclause'
SETS = {}
for m, B in (('none', 0), ('exact', 0), ('uniform', 1024), ('uniform', 8192), ('uniform', 65536)):
    SETS[f'2 premises, 1,000 steps: {m} {B or ""}'.strip()] = (3, F / 'ckpt' / f'clause_{m}_p{1 if m == "none" else 6}_B{B}_s{{}}.pt', range(5))
SETS['2 premises, equal time: exact'] = (3, W / 'exact' / 'clause_{}_5000.pt', range(5))
SETS['2 premises, equal time: labels then exact'] = (3, W / 'labels_first' / 'clause_exact_{}.pt', range(5))
SETS['2 premises, equal time: labels then moving average 65,536'] = (3, W / 'labels_first' / 'clause_running_{}.pt', range(5))
SETS['2 premises: labels alone, 117,000 steps'] = (3, W / 'labels_only_{}.pt', range(5))
SETS['4 premises, equal time: exact'] = (5, W / 'exact' / 'clause4_{}_5000.pt', range(5))
SETS['4 premises, equal time: labels alone'] = (5, W / 'labels_only_{}.pt', range(5))
SETS['4 premises, equal time: labels then exact'] = (5, W / 'labels_first' / 'clause4_exact_{}.pt', range(5))
SETS['4 premises, equal time: labels then one batch 1,048,576'] = (5, W / 'labels_first' / 'clause4_plugin_{}.pt', range(5))
SETS['4 premises, equal time: labels then moving average 1,048,576'] = (5, W / 'labels_first' / 'clause4_running_{}.pt', range(5))
t0 = time.time(); G = act.load(); y = G['y'].double(); one = torch.ones_like(y)
def sums(a, K):
    mid = K // 2
    prem = [one if k == mid else a for k in range(K)]
    return float(walk_product_sum(prem, G['index'])), float(walk_product_sum([a] * K, G['index']))
N = {K: float(count(G['index'], K)) for K in (3, 5)}
for K in (3, 5):
    p, b = sums(y, K); print(f'true labels, K = {K}: walks {N[K]:.0f}, premises hold on {p:.0f}, conclusion too on {b / p:.3f} of them, clause (p = 6) {1 - ((p - b) / N[K]) ** (1 / 6):.3f}')
out = {}
with torch.no_grad():
    for name, (K, path, seeds) in SETS.items():
        rows = []
        for s in seeds:
            f = pathlib.Path(str(path).format(s))
            if not f.is_file(): print('missing', f.name); continue
            net = torch.nn.Sequential(torch.nn.Linear(G['X'].shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 1)).to(act.dev)
            net.load_state_dict(torch.load(f, map_location=act.dev)); a = act.truth(net, G['X']); h = (a > .5).double(); mid = K // 2
            hp, hb = sums(h, K); sp, sb = sums(a, K)
            v = walk_product_sum([(1 - a if k == mid else a) ** 6 for k in range(K)], G['index'])
            rows.append(dict(seed=s, clause=1 - float(v / N[K]) ** (1 / 6), edges=float(h.sum()), active=hp, share=hb / hp if hp else float('nan'), soft_mass=sp, soft_share=sb / sp, on_laundering=float((a * y).sum() / y.sum()), recall=float((h * y).sum() / y.sum())))
        out[name] = rows
        m = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        print(f"{name:62s} n={len(rows)} clause {m['clause'].mean():.3f} | suspicious edges {m['edges'].mean():9.0f} | active walks {m['active'].mean():9.0f} (min {m['active'].min():.0f}, max {m['active'].max():.0f}) conclusion holds on {np.nanmean(m['share']):.3f} +- {np.nanstd(m['share'], ddof=1):.3f} | soft mass {m['soft_mass'].mean():9.0f} share {m['soft_share'].mean():.3f} +- {m['soft_share'].std(ddof=1):.3f} | laundering transfers: truth {m['on_laundering'].mean():.3f}, called {m['recall'].mean():.3f}", flush=True)
(pathlib.Path(__file__).resolve().parent / 'activation.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
print(f'{time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB')
