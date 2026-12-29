"""How far apart the lower bound for a sampled quantifier and the reported value can be (stored results only, seconds on a CPU).

Clause with two premises, p = 6, batches of 8,192 walks: mean over five seeds of the effective number of violated groundings in a batch, of the share of the violation that a
batch reports on average (simulated), and of the lower bound of the sampling law."""
import json
import pathlib

import numpy as np

d = json.loads((pathlib.Path(__file__).resolve().parent / "results_kappa_law.json").read_text(encoding="utf-8"))
rows = [next(r for r in s["rows"] if r["B"] == 8192) for s in d["settings"]["clause_p6"]]
print("seeds", len(rows), "| B * s_eff per seed", [round(r["n_eff"], 2) for r in rows])
print(f"mean B * s_eff {np.mean([r['n_eff'] for r in rows]):.2f} | reported share of the violation {np.mean([r['ratio'] for r in rows]):.2f} | lower bound {np.mean([r['lower'] for r in rows]):.2f}")
