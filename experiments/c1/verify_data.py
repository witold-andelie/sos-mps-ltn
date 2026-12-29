"""Extract FD001 files, check counts, write data/SOURCE.md."""
from __future__ import annotations

import hashlib
import sys
import zipfile
from datetime import date
from pathlib import Path

import numpy as np

from cmapss import check_raw, load_raw
from util import Tee, print_resource_end, save_json, setup_device

ZIP_PATH = Path("data/CMAPSSData.zip")
URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
LANDING = "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data"
NEEDED = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    setup_device()
    if not ZIP_PATH.exists():
        print(f"MISSING {ZIP_PATH}")
        return 1
    Path("data").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as z:
        names = z.namelist()
        print("zip entries:")
        for n in names:
            info = z.getinfo(n)
            print(f"  {n:40s} {info.file_size:10d}")
        for n in NEEDED:
            if n not in names:
                print(f"MISSING in zip: {n}")
                return 1
            dest = Path("data") / n
            dest.write_bytes(z.read(n))
            print(f"extracted {dest}  {dest.stat().st_size} bytes")

    train = load_raw(Path("data/train_FD001.txt"))
    test = load_raw(Path("data/test_FD001.txt"))
    rul = np.loadtxt(Path("data/RUL_FD001.txt"))
    checks = check_raw(train, test, rul)
    print("checks:", checks)
    if not checks["ok"]:
        print("DATA CHECK FAILED — stop")
        print_resource_end()
        save_json("results/verify_data.json", {"ok": False, "checks": checks})
        return 1

    # Extra: column count already 26. Print unique units.
    print(f"train units: {sorted(np.unique(train[:,0].astype(int)))[:5]} ... "
          f"{sorted(np.unique(train[:,0].astype(int)))[-3:]}")
    print(f"test units:  {sorted(np.unique(test[:,0].astype(int)))[:5]} ... "
          f"{sorted(np.unique(test[:,0].astype(int)))[-3:]}")

    files = [ZIP_PATH] + [Path("data") / n for n in NEEDED]
    hashes = {}
    sizes = {}
    for p in files:
        hashes[p.name] = sha256(p)
        sizes[p.name] = p.stat().st_size
        print(f"SHA-256 {p.name:20s} {sizes[p.name]:10d}  {hashes[p.name]}")

    today = date.today().isoformat()
    source = f"""# C-MAPSS FD001 source

- Landing page: {LANDING}
- Download URL: {URL}
- Retrieved: {today}
- Archive: `data/CMAPSSData.zip`

The zip is the official `CMAPSSData.zip` from the NASA Open Data Portal dataset
"CMAPSS Jet Engine Simulated Data". Only FD001 files are used.

| file | bytes | SHA-256 |
| --- | ---: | --- |
| CMAPSSData.zip | {sizes['CMAPSSData.zip']} | `{hashes['CMAPSSData.zip']}` |
| train_FD001.txt | {sizes['train_FD001.txt']} | `{hashes['train_FD001.txt']}` |
| test_FD001.txt | {sizes['test_FD001.txt']} | `{hashes['test_FD001.txt']}` |
| RUL_FD001.txt | {sizes['RUL_FD001.txt']} | `{hashes['RUL_FD001.txt']}` |

## Row checks (this run)

- train: {checks['train_engines']} engines, {checks['train_rows']} rows, {checks['train_cols']} columns
- test: {checks['test_engines']} engines, {checks['test_rows']} rows, {checks['test_cols']} columns
- RUL: {checks['n_rul']} values
- all expected values matched: {checks['ok']}
"""
    Path("data/SOURCE.md").write_text(source, encoding="utf-8")
    print("wrote data/SOURCE.md")
    resources = print_resource_end()
    save_json(
        "results/verify_data.json",
        {"ok": True, "checks": checks, "sha256": hashes, "sizes": sizes,
         "url": URL, "date": today, "resources": resources},
    )
    return 0


if __name__ == "__main__":
    Path("results").mkdir(parents=True, exist_ok=True)
    with Tee("results/verify_data.log"):
        sys.exit(main())
