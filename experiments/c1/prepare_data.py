"""Build val-split and full-split arrays. Never fits on the test set."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from cmapss import (
    SENSOR_COLS,
    SENSOR_IDS,
    build_split,
    check_raw,
    engines,
    load_raw,
    save_npz,
)
from util import Tee, print_resource_end, save_json, setup_device


def summarize(name: str, split: dict) -> dict:
    info = {
        "name": name,
        "n_train_windows": int(split["X_tr"].shape[0]),
        "n_train_engines": int(len(np.unique(split["u_tr"]))),
        "X_tr_shape": list(split["X_tr"].shape),
        "disc_tr_shape": list(split["disc_tr"].shape),
        "y_tr_min": float(split["y_tr"].min()),
        "y_tr_max": float(split["y_tr"].max()),
        "padded_train_units": list(split.get("padded_train_units", [])),
    }
    if "X_va" in split:
        info.update(
            {
                "n_val_windows": int(split["X_va"].shape[0]),
                "n_val_engines": int(len(np.unique(split["u_va"]))),
                "y_va_min": float(split["y_va"].min()),
                "y_va_max": float(split["y_va"].max()),
            }
        )
    if "X_te" in split:
        info.update(
            {
                "n_test_windows": int(split["X_te"].shape[0]),
                "n_test_engines": int(len(np.unique(split["u_te"]))),
                "padded_test_units": list(split["padded_test_units"]),
                "n_test_padded": int(len(split["padded_test_units"])),
                "y_te_capped_min": float(split["y_te"].min()),
                "y_te_capped_max": float(split["y_te"].max()),
                "y_te_raw_min": float(split["yraw_te"].min()),
                "y_te_raw_max": float(split["yraw_te"].max()),
                "n_test_raw_gt_125": int((split["yraw_te"] > 125).sum()),
            }
        )
    return info


def main() -> int:
    setup_device()
    train = load_raw(Path("data/train_FD001.txt"))
    test = load_raw(Path("data/test_FD001.txt"))
    rul = np.loadtxt(Path("data/RUL_FD001.txt"))
    checks = check_raw(train, test, rul)
    print("raw checks", checks)
    if not checks["ok"]:
        print("DATA CHECK FAILED")
        return 1

    # Confirm the 14 sensors are the non-constant ones among s1..s21.
    sens = train[:, 5:26]
    stds = sens.std(axis=0)
    const = [i + 1 for i, s in enumerate(stds) if s < 1e-8]
    nonconst = [i + 1 for i, s in enumerate(stds) if s >= 1e-8]
    print("constant sensors (1-based):", const)
    print("non-constant sensors (1-based):", nonconst)
    print("selected SENSOR_IDS:", SENSOR_IDS)
    if nonconst != SENSOR_IDS:
        print("WARNING: selected sensors differ from empirically non-constant set")

    tr_eng = engines(train)
    te_eng = engines(test)
    print("train engine length min/max",
          min(v.shape[0] for v in tr_eng.values()),
          max(v.shape[0] for v in tr_eng.values()))
    print("test engine length min/max",
          min(v.shape[0] for v in te_eng.values()),
          max(v.shape[0] for v in te_eng.values()))
    short_test = [u for u, v in te_eng.items() if v.shape[0] < 30]
    print("test engines shorter than 30 cycles:", short_test)

    # Val split: engines 1-80 train, 81-100 val. Fit scaler/bins on 1-80.
    val_split = build_split(
        train, None, None,
        train_units=list(range(1, 81)),
        val_units=list(range(81, 101)),
        fit_units=list(range(1, 81)),
    )
    save_npz(Path("data/split_val.npz"), val_split)
    info_val = summarize("val", val_split)
    print("val split", info_val)

    # Full split: engines 1-100 train, test last windows. Fit on 1-100.
    full_split = build_split(
        train, test, rul,
        train_units=list(range(1, 101)),
        val_units=None,
        fit_units=list(range(1, 101)),
    )
    save_npz(Path("data/split_full.npz"), full_split)
    info_full = summarize("full", full_split)
    print("full split", info_full)
    print("test engines left-padded with the first row:",
          info_full["padded_test_units"],
          "count", info_full["n_test_padded"])

    resources = print_resource_end()
    save_json(
        "results/prepare_data.json",
        {
            "checks": checks,
            "constant_sensors": const,
            "nonconstant_sensors": nonconst,
            "sensor_ids": SENSOR_IDS,
            "sensor_cols": SENSOR_COLS,
            "short_test_engines": short_test,
            "val": info_val,
            "full": info_full,
            "resources": resources,
        },
    )
    return 0


if __name__ == "__main__":
    Path("results").mkdir(parents=True, exist_ok=True)
    with Tee("results/prepare_data.log"):
        sys.exit(main())
