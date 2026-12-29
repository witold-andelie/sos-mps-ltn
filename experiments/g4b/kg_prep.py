"""Prepare n-ary KG splits from GETD text files into pickle-free npz."""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import numpy as np

EXPECTED = {
    "JF17K-3": (27635, 3454, 3455, 11541, 104, 3, "space"),
    "JF17K-4": (7607, 951, 951, 6536, 23, 4, "tab"),
    "WikiPeople-3": (20656, 2582, 2582, 12270, 66, 3, "space"),
    "WikiPeople-4": (12150, 1519, 1519, 9528, 50, 4, "tab"),
}


class Tee:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.file = open(path, "w", encoding="utf-8")
        self._stdout = sys.stdout
        sys.stdout = self

    def write(self, data):
        self._stdout.write(data)
        self.file.write(data)
        self.file.flush()

    def flush(self):
        self._stdout.flush()
        self.file.flush()

    def close(self):
        if sys.stdout is self:
            sys.stdout = self._stdout
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def parse_line(line: str, sep: str, K: int):
    line = line.strip()
    if not line:
        return None
    parts = line.split("\t") if sep == "tab" else line.split()
    if len(parts) != K + 1:
        raise ValueError(f"expected {K + 1} fields, got {len(parts)}: {line[:120]!r}")
    return parts


def read_split(path: str, sep: str, K: int):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parsed = parse_line(line, sep, K)
            if parsed is not None:
                rows.append(parsed)
    return rows


def encode(rows, rel2id, ent2id):
    out = np.empty((len(rows), len(rows[0])), dtype=np.int64)
    for i, parts in enumerate(rows):
        out[i, 0] = rel2id[parts[0]]
        for j in range(1, len(parts)):
            out[i, j] = ent2id[parts[j]]
    return out


def process_dataset(name: str, data_dir: str, out_dir: str, quick: bool) -> None:
    n_tr, n_va, n_te, n_ent_e, n_rel_e, K, sep = EXPECTED[name]
    dpath = os.path.join(data_dir, name)
    train_rows = read_split(os.path.join(dpath, "train.txt"), sep, K)
    valid_rows = read_split(os.path.join(dpath, "valid.txt"), sep, K)
    test_rows = read_split(os.path.join(dpath, "test.txt"), sep, K)
    if quick:
        train_rows = train_rows[: min(256, len(train_rows))]
        valid_rows = valid_rows[: min(64, len(valid_rows))]
        test_rows = test_rows[: min(64, len(test_rows))]

    rels = []
    ents = []
    seen_r, seen_e = set(), set()
    for split in (train_rows, valid_rows, test_rows):
        for parts in split:
            if parts[0] not in seen_r:
                seen_r.add(parts[0])
                rels.append(parts[0])
            for e in parts[1:]:
                if e not in seen_e:
                    seen_e.add(e)
                    ents.append(e)
    rel2id = {s: i for i, s in enumerate(rels)}
    ent2id = {s: i for i, s in enumerate(ents)}
    train = encode(train_rows, rel2id, ent2id)
    valid = encode(valid_rows, rel2id, ent2id)
    test = encode(test_rows, rel2id, ent2id)
    n_ent = len(ents)
    n_rel = len(rels)

    print(
        f"{name}: train={train.shape[0]} valid={valid.shape[0]} test={test.shape[0]} "
        f"n_ent={n_ent} n_rel={n_rel} K={K} sep={sep}"
    )
    if not quick:
        got = (train.shape[0], valid.shape[0], test.shape[0], n_ent, n_rel)
        exp = (n_tr, n_va, n_te, n_ent_e, n_rel_e)
        if got != exp:
            print(f"WARNING count mismatch {name}: got {got} expected {exp}")
        else:
            print(f"{name}: counts match expected {exp}")

    rel_tr = Counter(int(x) for x in train[:, 0])
    rel_te = Counter(int(x) for x in test[:, 0])
    n_ok = 0
    for r in range(n_rel):
        if rel_tr[r] >= 30 and rel_te[r] >= 10:
            n_ok += 1
    print(
        f"{name}: relations with >=30 train and >=10 test: {n_ok}/{n_rel}; "
        f"train rel min/max {min(rel_tr.values())}/{max(rel_tr.values())}"
    )

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{name}.npz")
    n_train_rel = np.zeros((n_rel,), dtype=np.int64)
    n_valid_rel = np.zeros((n_rel,), dtype=np.int64)
    n_test_rel = np.zeros((n_rel,), dtype=np.int64)
    for r, c in rel_tr.items():
        n_train_rel[r] = c
    for r, c in Counter(int(x) for x in valid[:, 0]).items():
        n_valid_rel[r] = c
    for r, c in rel_te.items():
        n_test_rel[r] = c
    np.savez(
        out_path,
        train=train,
        valid=valid,
        test=test,
        n_ent=np.int64(n_ent),
        n_rel=np.int64(n_rel),
        K=np.int64(K),
        n_train_rel=n_train_rel,
        n_valid_rel=n_valid_rel,
        n_test_rel=n_test_rel,
    )
    loaded = np.load(out_path, allow_pickle=False)
    assert loaded["train"].shape == train.shape
    print(f"wrote {out_path} keys={list(loaded.keys())}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="prep")
    args = p.parse_args()
    log_path = "kg_prep_quick.log" if args.quick else "kg_prep.log"
    with Tee(log_path):
        print(f"kg_prep.py quick={args.quick}")
        for name in ("JF17K-3", "JF17K-4", "WikiPeople-3", "WikiPeople-4"):
            process_dataset(name, args.data_dir, args.out_dir, args.quick)
        print("done")


if __name__ == "__main__":
    main()
