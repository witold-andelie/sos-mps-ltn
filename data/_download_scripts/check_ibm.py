# IBM AML HI-Small checks. Reads the CSV line-by-line (no pandas).
import csv
import os
import sys
from collections import Counter


def check_trans(path):
    n_data = 0
    n_launder = 0
    first_row = None
    last_row = None
    first3 = []
    min_ts = None
    max_ts = None
    pairs = set()
    header = None
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            n_data += 1
            if first_row is None:
                first_row = row
            last_row = row
            if len(first3) < 3:
                first3.append(row)
            ts = row[0]
            if min_ts is None or ts < min_ts:
                min_ts = ts
            if max_ts is None or ts > max_ts:
                max_ts = ts
            if row[-1].strip() == "1":
                n_launder += 1
            pairs.add((row[1], row[2]))
            pairs.add((row[3], row[4]))
    print("=== HI-Small_Trans.csv ===")
    print("path:", path)
    print("size_bytes:", os.path.getsize(path))
    print("header:", ",".join(header))
    print("n_data_rows:", n_data)
    print("n_laundering_1:", n_launder)
    if n_launder:
        print("ratio_all_over_laundering:", round(n_data / n_launder, 4))
    print("first_row_timestamp:", first_row[0] if first_row else None)
    print("last_row_timestamp:", last_row[0] if last_row else None)
    print("min_timestamp:", min_ts)
    print("max_timestamp:", max_ts)
    print("n_distinct_bank_account_pairs:", len(pairs))
    print("first_3_data_rows:")
    for r in first3:
        print(" ", ",".join(r))
    print(
        "agrees_published_approx: n_data~5e6=%s n_accounts~515k=%s ratio~981=%s"
        % (
            4_800_000 <= n_data <= 5_200_000,
            480_000 <= len(pairs) <= 550_000,
            n_launder > 0 and 900 <= (n_data / n_launder) <= 1100,
        )
    )


def check_patterns(path):
    begin = Counter()
    end = Counter()
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.startswith("BEGIN LAUNDERING ATTEMPT"):
                rest = line.split(" - ", 1)[-1]
                kind = rest.split(":", 1)[0].strip()
                begin[kind] += 1
            elif line.startswith("END LAUNDERING ATTEMPT"):
                rest = line.split(" - ", 1)[-1]
                kind = rest.split(":", 1)[0].strip()
                end[kind] += 1
    print("=== HI-Small_Patterns.txt ===")
    print("path:", path)
    print("size_bytes:", os.path.getsize(path))
    print("begin_blocks_by_type:")
    for k, v in sorted(begin.items()):
        print(" ", k, v)
    print("end_blocks_by_type:")
    for k, v in sorted(end.items()):
        print(" ", k, v)
    print("n_begin:", sum(begin.values()))
    print("n_end:", sum(end.values()))


def main(argv):
    trans = argv[1]
    patterns = argv[2]
    check_trans(trans)
    check_patterns(patterns)


if __name__ == "__main__":
    main(sys.argv)
