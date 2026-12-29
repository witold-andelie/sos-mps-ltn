# Stats for GETD-style txt splits and NaLP/HypE mixed-arity files.
import json
import os
import sys
from collections import Counter


def split_fields(line):
    if "\t" in line:
        return line.split("\t"), "tab"
    return line.split(), "space"


def stats_txt_dir(dataset_dir):
    print("===", dataset_dir, "===")
    names = sorted(os.listdir(dataset_dir))
    print("files:", ", ".join(names))
    all_ent = set()
    all_rel = set()
    for split in ("train.txt", "valid.txt", "test.txt"):
        path = os.path.join(dataset_dir, split)
        if not os.path.isfile(path):
            print(split, "MISSING")
            continue
        n = 0
        arity = Counter()
        sep = None
        first3 = []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                fields, this_sep = split_fields(line)
                if sep is None:
                    sep = this_sep
                if fields and fields[0].startswith("instance"):
                    fields = fields[1:]
                    this_sep = this_sep + "+instance_id"
                    if sep in ("tab", "space"):
                        sep = this_sep
                n += 1
                arity[len(fields)] += 1
                all_rel.add(fields[0])
                all_ent.update(fields[1:])
                if len(first3) < 3:
                    first3.append(line)
        print(split, "rows:", n, "sep:", sep, "field_counts:", dict(sorted(arity.items())))
        if split == "train.txt":
            print("  first_3_train:")
            for r in first3:
                print("   ", r)
            print("  format: relation is field 0; remaining fields are entities")
    print("distinct_relations:", len(all_rel))
    print("distinct_entities:", len(all_ent))


def stats_json_dir(dataset_dir):
    print("===", dataset_dir, "(json) ===")
    names = sorted(os.listdir(dataset_dir))
    print("files:", ", ".join(names))
    all_ent = set()
    all_rel = set()
    for split in ("n-ary_train.json", "n-ary_valid.json", "n-ary_test.json"):
        path = os.path.join(dataset_dir, split)
        if not os.path.isfile(path):
            print(split, "MISSING")
            continue
        n = 0
        arity = Counter()
        first3 = []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                n += 1
                ar = obj.get("N")
                if ar is None:
                    keys = [k for k in obj.keys() if k != "N"]
                    ar = len({k.rsplit("_", 1)[0] for k in keys})
                arity[ar] += 1
                for k, v in obj.items():
                    if k == "N":
                        continue
                    rel = k.rsplit("_", 1)[0]
                    all_rel.add(rel)
                    if isinstance(v, list):
                        all_ent.update(str(x) for x in v)
                    else:
                        all_ent.add(str(v))
                if len(first3) < 3:
                    first3.append(line)
        print(split, "rows:", n, "arity_N_counts:", dict(sorted(arity.items())))
        if split == "n-ary_train.json":
            print("  first_3_train:")
            for r in first3:
                print("   ", r)
            print("  format: one JSON object per line; keys ROLE_h/ROLE_t (relation=ROLE); N=arity")
    print("distinct_relations:", len(all_rel))
    print("distinct_entities:", len(all_ent))


def main(argv):
    for d in argv[1:]:
        files = os.listdir(d)
        if any(name.endswith(".json") for name in files):
            stats_json_dir(d)
        else:
            stats_txt_dir(d)


if __name__ == "__main__":
    main(sys.argv)
