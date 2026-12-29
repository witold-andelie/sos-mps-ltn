"""Coordinator's check of C1 (C-MAPSS FD001), with its own data pipeline.

1. LSTM on the raw 30 x 14 windows (reproduces the baseline level independently).
2. Controls on the inputs the MPS models saw: the 6 x 14 block averages, continuous and as
   10-bin one-hot codes. If a plain MLP on these inputs is as good as the LSTM, the MPS gap is the
   model; if it is as bad as the MPS, the gap is the coarse input.

run: PYTHONPATH=...\\work\\pyfix py -3.13 -X utf8 verify_c1.py <dir with train_FD001.txt ...>
"""
import sys

import numpy as np
import torch
import torch.nn as nn

D = sys.argv[1]
SENS = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]
COLS = [4 + s for s in SENS]  # columns: unit, cycle, 3 settings, s1..s21
CAP, W = 125, 30
torch.set_num_threads(4)
dev = "cuda"

tr = np.loadtxt(f"{D}/train_FD001.txt")
te = np.loadtxt(f"{D}/test_FD001.txt")
rul_te = np.loadtxt(f"{D}/RUL_FD001.txt")
print("rows", tr.shape, te.shape, len(rul_te), "engines", len(np.unique(tr[:, 0])), len(np.unique(te[:, 0])))
lo, hi = tr[:, COLS].min(0), tr[:, COLS].max(0)
scale = lambda a: (a[:, COLS] - lo) / (hi - lo)

Xtr, ytr = [], []
for u in np.unique(tr[:, 0]):
    rows = tr[tr[:, 0] == u]
    x = scale(rows)
    r = np.minimum(len(rows) - np.arange(1, len(rows) + 1), CAP)
    for e in range(W, len(rows) + 1):
        Xtr.append(x[e - W:e]); ytr.append(r[e - 1])
Xte = []
for u in np.unique(te[:, 0]):
    rows = te[te[:, 0] == u]
    assert len(rows) >= W
    Xte.append(scale(rows)[-W:])
Xtr, ytr, Xte = np.array(Xtr, np.float32), np.array(ytr, np.float32), np.array(Xte, np.float32)
yte = np.minimum(rul_te, CAP).astype(np.float32)
print("windows", Xtr.shape, Xte.shape, "test RUL > cap:", int((rul_te > CAP).sum()))

blk = lambda X: X.reshape(len(X), 6, 5, 14).mean(2).reshape(len(X), 84)
Btr, Bte = blk(Xtr), blk(Xte)
edges = np.quantile(Btr, np.linspace(0, 1, 11)[1:-1], axis=0)  # (9, 84)
dig = lambda B: (B[:, None, :] > edges[None]).sum(1)            # (n, 84) in 0..9
onehot = lambda Dg: np.eye(10, dtype=np.float32)[Dg].reshape(len(Dg), 840)
Otr, Ote = onehot(dig(Btr)), onehot(dig(Bte))


class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.LSTM(14, 64, batch_first=True)
        self.l2 = nn.LSTM(64, 64, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        h, _ = self.l1(x)
        h, _ = self.l2(self.drop(h))
        return self.head(self.drop(h[:, -1])).squeeze(-1)


def mlp(n_in):
    return nn.Sequential(nn.Linear(n_in, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1), nn.Flatten(0))


def fit(make, Xa, Xb, epochs, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = make().to(dev)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    Xa_t, ya_t = torch.as_tensor(Xa, device=dev), torch.as_tensor(ytr, device=dev)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xa_t), device=dev)
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            loss = ((model(Xa_t[idx]) - ya_t[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(torch.as_tensor(Xb, device=dev)).cpu().numpy()
    return float(np.sqrt(((pred - yte) ** 2).mean()))


for name, make, Xa, Xb in [
    ("LSTM 64/64 on raw 30x14 windows", LSTM, Xtr, Xte),
    ("MLP on 84 block averages (continuous)", lambda: mlp(84), Btr, Bte),
    ("MLP on 84 x 10-bin one-hot (the MPS input)", lambda: mlp(840), Otr, Ote),
]:
    r = [fit(make, Xa, Xb, 30, s) for s in (0, 1, 2)]
    print(f"{name}: test RMSE (capped truth) {np.mean(r):.3f} +- {np.std(r, ddof=1):.3f}  seeds {[round(v, 3) for v in r]}")
print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
