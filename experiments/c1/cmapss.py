"""C-MAPSS FD001 loading, windows, scaling, discretisation, metrics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA_DIR = Path("data")
RUL_CAP = 125
WIN_LEN = 30
N_BLOCKS = 6
BLOCK = 5  # 6 * 5 = 30
N_SENSORS = 14
N_X = N_BLOCKS * N_SENSORS  # 84
N_X_BINS = 10
N_Y_BINS = 25
Y_BIN_WIDTH = 5.0

# 1-based sensor indices that are non-constant on FD001 (standard 14).
SENSOR_IDS = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]
# File columns: 0 unit, 1 cycle, 2-4 settings, 5-25 sensors s1..s21.
SENSOR_COLS = [4 + s for s in SENSOR_IDS]  # 6,7,8,11,...


def load_raw(path: Path) -> np.ndarray:
    arr = np.loadtxt(path)
    if arr.ndim != 2:
        raise ValueError(f"{path} is not 2-D")
    return arr


def engines(arr: np.ndarray) -> dict[int, np.ndarray]:
    units = arr[:, 0].astype(int)
    out = {}
    for u in np.unique(units):
        out[int(u)] = arr[units == u]
    return out


def piecewise_rul(n_cycles: int, cap: int = RUL_CAP) -> np.ndarray:
    raw = np.arange(n_cycles, 0, -1) - 1  # at last cycle, RUL=0
    # At cycle k (1-based), RUL = n_cycles - k. Row i (0-based) is cycle i+1,
    # so RUL = n_cycles - (i+1) = n_cycles - i - 1. Last row RUL=0.
    return np.minimum(raw, cap).astype(np.float32)


def minmax_fit(train_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = train_rows[:, SENSOR_COLS]
    lo = x.min(axis=0)
    hi = x.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return lo.astype(np.float32), span.astype(np.float32)


def minmax_apply(rows: np.ndarray, lo: np.ndarray, span: np.ndarray) -> np.ndarray:
    x = rows[:, SENSOR_COLS].astype(np.float32)
    return (x - lo) / span


def windows_from_engine(scaled_14: np.ndarray, rul: np.ndarray, pad: bool):
    """Return (W,30,14) windows and (W,) RUL of the last timestep of each window.

    Training: pad=False, skip engines shorter than WIN_LEN.
    Test: pad=True, left-pad with the first row if n < WIN_LEN.
    """
    n = scaled_14.shape[0]
    padded = 0
    seq = scaled_14
    rul_use = rul
    if n < WIN_LEN:
        if not pad:
            return (
                np.zeros((0, WIN_LEN, N_SENSORS), np.float32),
                np.zeros((0,), np.float32),
                0,
            )
        pad_n = WIN_LEN - n
        seq = np.concatenate(
            [np.repeat(scaled_14[:1], pad_n, axis=0), scaled_14], axis=0
        )
        # RUL is defined on original rows; padded prefix is not used as labels
        # except that we still take the last window, whose label is last-cycle RUL.
        rul_use = np.concatenate([np.repeat(rul[:1], pad_n), rul])
        padded = 1
        n = WIN_LEN
    n_win = n - WIN_LEN + 1
    X = np.empty((n_win, WIN_LEN, N_SENSORS), np.float32)
    y = np.empty((n_win,), np.float32)
    for i in range(n_win):
        X[i] = seq[i : i + WIN_LEN]
        y[i] = rul_use[i + WIN_LEN - 1]
    return X, y, padded


def block_average(X: np.ndarray) -> np.ndarray:
    """(W,30,14) -> (W,84) time-block major, sensor minor."""
    w = X.shape[0]
    blocks = X.reshape(w, N_BLOCKS, BLOCK, N_SENSORS).mean(axis=2)
    return blocks.reshape(w, N_X).astype(np.float32)


def quantile_edges(feat: np.ndarray, n_bins: int = N_X_BINS) -> np.ndarray:
    """(84, n_bins-1) interior quantile edges fitted on training windows."""
    qs = np.linspace(1.0 / n_bins, 1.0 - 1.0 / n_bins, n_bins - 1)
    edges = np.stack([np.quantile(feat[:, j], qs) for j in range(feat.shape[1])], axis=0)
    return edges.astype(np.float32)


def digitize_features(feat: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Map each of 84 channels to 0..n_bins-1 via searchsorted on quantile edges."""
    w, d = feat.shape
    out = np.empty((w, d), np.int16)
    for j in range(d):
        out[:, j] = np.searchsorted(edges[j], feat[:, j], side="right")
        # searchsorted right: 0 if x <= e0?  side='right' -> first index with e > x,
        # so x < e0 -> 0, x >= last -> n_edges = n_bins-1. Clamp to n_bins-1 already.
        out[:, j] = np.clip(out[:, j], 0, N_X_BINS - 1)
    return out


def rul_to_bin(rul: np.ndarray) -> np.ndarray:
    """25 bins of width 5 over [0, 125]. RUL=125 -> last bin."""
    b = np.floor(rul / Y_BIN_WIDTH).astype(np.int16)
    return np.clip(b, 0, N_Y_BINS - 1)


def bin_centres() -> np.ndarray:
    return (np.arange(N_Y_BINS, dtype=np.float32) + 0.5) * Y_BIN_WIDTH


def phm08_score(pred: np.ndarray, true: np.ndarray) -> float:
    d = pred - true
    s = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(s.sum())


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def build_split(
    train_arr: np.ndarray,
    test_arr: np.ndarray | None,
    rul_test: np.ndarray | None,
    train_units: list[int],
    val_units: list[int] | None,
    fit_units: list[int],
):
    """Build LSTM sequences and discrete MPS features.

    Scaler and quantile bins are fitted on `fit_units` (subset of training
    engines) only. Test is untouched during fitting.
    """
    tr_eng = engines(train_arr)
    fit_rows = np.concatenate([tr_eng[u] for u in fit_units], axis=0)
    lo, span = minmax_fit(fit_rows)

    def pack(unit_list, src_eng, rul_mode, pad, rul_lookup=None):
        Xs, ys, yraws, units_out, padded_units = [], [], [], [], []
        for u in unit_list:
            rows = src_eng[u]
            n = rows.shape[0]
            scaled = minmax_apply(rows, lo, span)
            if rul_mode == "train":
                raw = (n - (np.arange(n) + 1)).astype(np.float32)  # last=0
                capped = np.minimum(raw, RUL_CAP)
            elif rul_mode == "test":
                # Only the last cycle has a provided RUL; windows before the
                # last one are not used at test time. Still build all windows
                # so the last window is well defined; labels on earlier windows
                # are filled with nan except we only keep the last window later.
                last_rul = float(rul_lookup[u])
                raw = np.full((n,), np.nan, np.float32)
                raw[-1] = last_rul
                capped = raw.copy()
                if last_rul > RUL_CAP:
                    capped[-1] = RUL_CAP
            else:
                raise ValueError(rul_mode)
            X, y, padded = windows_from_engine(scaled, capped, pad=pad)
            if rul_mode == "test":
                # Keep only the last window. y is capped; y_raw from file.
                if X.shape[0] == 0:
                    raise RuntimeError(f"test engine {u}: no window")
                X = X[-1:]
                y = y[-1:]
                y_raw = np.array([last_rul], np.float32)
            else:
                y_raw = y.copy()  # train raw-capped already; store capped
            if X.shape[0] == 0:
                continue
            Xs.append(X)
            ys.append(y)
            yraws.append(y_raw)
            units_out.append(np.full((X.shape[0],), u, np.int16))
            if padded:
                padded_units.append(int(u))
        X = np.concatenate(Xs, axis=0)
        y = np.concatenate(ys, axis=0)
        y_raw = np.concatenate(yraws, axis=0)
        uarr = np.concatenate(units_out, axis=0)
        return X, y, y_raw, uarr, padded_units

    X_tr, y_tr, yraw_tr, u_tr, pad_tr = pack(
        train_units, tr_eng, "train", pad=False
    )
    feat_tr = block_average(X_tr)
    edges = quantile_edges(feat_tr)
    disc_tr = digitize_features(feat_tr, edges)
    ybin_tr = rul_to_bin(y_tr)

    out = {
        "X_tr": X_tr,
        "y_tr": y_tr,
        "yraw_tr": yraw_tr,
        "u_tr": u_tr,
        "disc_tr": disc_tr,
        "ybin_tr": ybin_tr,
        "lo": lo,
        "span": span,
        "edges": edges,
        "padded_train_units": pad_tr,
    }

    if val_units:
        X_va, y_va, yraw_va, u_va, pad_va = pack(
            val_units, tr_eng, "train", pad=False
        )
        feat_va = block_average(X_va)
        out.update(
            {
                "X_va": X_va,
                "y_va": y_va,
                "yraw_va": yraw_va,
                "u_va": u_va,
                "disc_va": digitize_features(feat_va, edges),
                "ybin_va": rul_to_bin(y_va),
                "padded_val_units": pad_va,
            }
        )

    if test_arr is not None:
        te_eng = engines(test_arr)
        # RUL_FD001.txt is ordered by unit 1..100.
        rul_lookup = {i + 1: float(rul_test[i]) for i in range(len(rul_test))}
        te_units = sorted(te_eng.keys())
        X_te, y_te, yraw_te, u_te, pad_te = pack(
            te_units, te_eng, "test", pad=True, rul_lookup=rul_lookup
        )
        feat_te = block_average(X_te)
        out.update(
            {
                "X_te": X_te,
                "y_te": y_te,
                "yraw_te": yraw_te,
                "u_te": u_te,
                "disc_te": digitize_features(feat_te, edges),
                "ybin_te": rul_to_bin(y_te),
                "padded_test_units": pad_te,
            }
        )
    return out


def check_raw(train_arr, test_arr, rul) -> dict:
    checks = {}
    checks["train_rows"] = int(train_arr.shape[0])
    checks["train_cols"] = int(train_arr.shape[1])
    checks["train_engines"] = int(len(np.unique(train_arr[:, 0])))
    checks["test_rows"] = int(test_arr.shape[0])
    checks["test_cols"] = int(test_arr.shape[1])
    checks["test_engines"] = int(len(np.unique(test_arr[:, 0])))
    checks["n_rul"] = int(rul.reshape(-1).shape[0])
    expected = {
        "train_rows": 20631,
        "train_cols": 26,
        "train_engines": 100,
        "test_rows": 13096,
        "test_cols": 26,
        "test_engines": 100,
        "n_rul": 100,
    }
    checks["expected"] = expected
    checks["ok"] = all(checks[k] == expected[k] for k in expected)
    return checks


def save_npz(path: Path, split: dict) -> None:
    arrays = {k: v for k, v in split.items() if isinstance(v, np.ndarray)}
    meta = {k: v for k, v in split.items() if not isinstance(v, np.ndarray)}
    np.savez_compressed(path, **arrays)
    meta_path = path.with_suffix(".meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")


def load_npz(path: Path) -> dict:
    data = np.load(path, allow_pickle=False)
    out = {k: data[k] for k in data.files}
    meta_path = path.with_suffix(".meta.json")
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        out.update(meta)
    return out
