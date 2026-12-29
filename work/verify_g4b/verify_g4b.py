"""Coordinator's independent check of G4b (grok, stopped by the time limit).

Parses the raw GETD files myself, builds my own filter, and ranks every candidate by scoring the
complete tuple with the model's own score_true (no per-position fast path), then compares the
filtered test MRR / Hits with the agent's result JSON.

run: PYTHONPATH=...\\work\\pyfix py -3.13 -X utf8 verify_g4b.py <experiments/g4b> <data/nary_fixed> <dataset> <ckpt>...
"""
import json
import os
import sys
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch

G4B, RAW, DS = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, G4B)
from kg_common import make_model  # noqa: E402

torch.set_num_threads(4)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def read(split):
    rows = []
    with open(os.path.join(RAW, DS, f"{split}.txt"), encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if p:
                rows.append(p)
    return rows


splits = {s: read(s) for s in ("train", "valid", "test")}
rel_id, ent_id = {}, {}
for s in ("train", "valid", "test"):
    for p in splits[s]:
        rel_id.setdefault(p[0], len(rel_id))
        for e in p[1:]:
            ent_id.setdefault(e, len(ent_id))
K = len(splits["train"][0]) - 1
arr = {s: np.array([[rel_id[p[0]]] + [ent_id[e] for e in p[1:]] for p in rows], np.int64)
       for s, rows in splits.items()}
known = set(map(tuple, np.concatenate(list(arr.values())).tolist()))
n_ent = len(ent_id)
print(f"{DS}: K={K} n_ent={n_ent} n_rel={len(rel_id)} sizes "
      f"{[len(arr[s]) for s in ('train', 'valid', 'test')]}")

for ck in sys.argv[4:]:
    payload = torch.load(ck, map_location="cpu", weights_only=False)
    a = payload["args"]
    ns = SimpleNamespace(**{k: a.get(k) for k in ("d", "dr", "chi", "q", "m", "hidden", "split_cut", "model")})
    for k, dflt in (("d", 32), ("dr", 16), ("chi", 8), ("q", 2), ("m", 1), ("hidden", 64), ("split_cut", 0)):
        if getattr(ns, k) is None:
            setattr(ns, k, dflt)
    kind = payload.get("kind") or a.get("model")
    ns.model = kind
    model = make_model(kind, n_ent, len(rel_id), K, ns)
    model.load_state_dict(payload["state_dict"])
    model.to(dev).eval()
    ranks = []
    cand = torch.arange(n_ent, device=dev)
    with torch.no_grad():
        for row in arr["test"]:
            for pos in range(K):
                ents = torch.as_tensor(row[1:], device=dev).repeat(n_ent, 1)
                ents[:, pos] = cand
                rel = torch.full((n_ent,), int(row[0]), device=dev)
                s = model.score_true(rel, ents).double().cpu().numpy()
                true_e = row[1 + pos]
                keep = np.ones(n_ent, bool)
                # filter: drop candidates that form a known fact, except the true one
                key_rows = np.repeat(row[None, :], n_ent, 0); key_rows[:, 1 + pos] = np.arange(n_ent)
                for e in np.flatnonzero(s > s[true_e]):
                    if tuple(key_rows[e].tolist()) in known:
                        keep[e] = False
                ranks.append(int(((s > s[true_e]) & keep).sum()) + 1)
    r = np.array(ranks, float)
    mine = dict(mrr=float(np.mean(1 / r)), hits1=float(np.mean(r <= 1)),
                hits3=float(np.mean(r <= 3)), hits10=float(np.mean(r <= 10)), n=len(r))
    name = os.path.basename(ck).replace(".pt", ".json")
    theirs = json.load(open(os.path.join(G4B, "results", name)))
    t = theirs.get("test", theirs.get("test_metrics"))
    print(f"{name}\n  mine   {mine}\n  agent  { {k: t[k] for k in ('mrr', 'hits1', 'hits3', 'hits10')} }")
