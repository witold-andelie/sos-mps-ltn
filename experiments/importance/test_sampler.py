"""The sampler against an enumeration on small random temporal graphs (CPU, float64)."""
import itertools, pathlib, sys
import numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R / 'experiments' / 'axw'), str(pathlib.Path(__file__).resolve().parent)]
from aml_walks import TemporalWalkIndex
from walks_by_weight import WalksByWeight
rng = np.random.default_rng(1); worst_p = worst_z = 0.0; pvals = []
from scipy import stats
for case in range(30):
    K = int(rng.integers(2, 6)); E = int(rng.integers(10, 26)); V = 5; D = int(rng.integers(8, 40))
    src, dst, t = rng.integers(0, V, E), rng.integers(0, V, E), rng.integers(0, 60, E)
    ix = TemporalWalkIndex(src, dst, t, D)
    walks = [(e,) for e in range(E)]
    for _ in range(K - 1):
        walks = [w + (f,) for w in walks for f in range(E) if dst[w[-1]] == src[f] and 0 < t[f] - t[w[-1]] <= D]
    if len(walks) < 3: continue
    g = [torch.as_tensor(rng.random(E) ** 6 * (rng.random(E) > .2)) for _ in range(K)]
    s = WalksByWeight(ix, K); Z = s.refresh(g)
    y = np.array([np.prod([float(g[k][w[k]]) for k in range(K)]) for w in walks])
    if y.sum() == 0: continue
    worst_z = max(worst_z, abs(Z / y.sum() - 1))
    q = s.probability(torch.as_tensor(np.array(walks))).numpy(); worst_p = max(worst_p, np.abs(q - y / y.sum()).max())
    n = 200_000; d = s.sample(n, torch.Generator().manual_seed(case)).numpy()
    code = {w: i for i, w in enumerate(walks)}
    c = np.zeros(len(walks))
    for w, m in zip(*np.unique(d, axis=0, return_counts=True)): c[code[tuple(int(x) for x in w)]] += m       # a draw that is no walk raises KeyError
    keep = y / y.sum() * n >= 5
    if keep.sum() > 1:
        f, o = np.append((y / y.sum() * n)[keep], (y / y.sum() * n)[~keep].sum()), np.append(c[keep], c[~keep].sum())
        f, o = (f[:-1], o[:-1]) if f[-1] < 1e-9 else (f, o)
        pvals.append(stats.chi2.sf(((o - f) ** 2 / f).sum(), len(f) - 1))
print(f'{len(pvals)} graphs; largest relative error of Z {worst_z:.1e}; largest error of a probability {worst_p:.1e}; chi-square p values: min {min(pvals):.3f}, share below 0.05: {np.mean(np.array(pvals) < .05):.2f}')
