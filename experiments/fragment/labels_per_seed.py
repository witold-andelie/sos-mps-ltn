"""How many labeled laundering and other transfers the seeds give in the clause studies (every training transfer is labeled with probability 0.1)."""
import pathlib
import numpy as np
with np.load(pathlib.Path(__file__).resolve().parents[1] / "axw" / "prep" / "aml.npz", allow_pickle=False) as d:
    y = (d["label"] > 0)
n = int(0.6 * len(y)); y = y[:n]
out = []
for s in range(10):
    lab = np.random.default_rng(s).random(n) < 0.1
    out.append((s, int((lab & y).sum()), int((lab & ~y).sum())))
print(n, out)
print("laundering", min(o[1] for o in out), max(o[1] for o in out), " others", min(o[2] for o in out), max(o[2] for o in out))
