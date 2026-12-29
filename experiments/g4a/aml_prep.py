import csv
import os
import sys
import time
from datetime import datetime
import numpy as np


EPOCH = datetime(1970, 1, 1)


class TeeLogger:
    """Write stdout to both console and a log file."""

    def __init__(self, log_path: str):
        self.terminal = sys.stdout
        self.log = open(log_path, "w", encoding="utf-8")

    def write(self, message: str):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def parse_patterns(path: str):
    """Parse HI-Small_Patterns.txt into a map from full row text to (type_name, pat_id)."""
    pattern_map = {}
    type_names = set()
    num_blocks = 0
    num_lines = 0
    dup_in_patterns = 0

    current_type = None
    current_id = -1

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if line.startswith("BEGIN LAUNDERING ATTEMPT - "):
                rest = line[len("BEGIN LAUNDERING ATTEMPT - "):]
                current_type = rest.split(":", 1)[0].strip()
                current_id = num_blocks
                num_blocks += 1
                type_names.add(current_type)
            elif line.startswith("END LAUNDERING ATTEMPT"):
                current_type = None
                current_id = -1
            elif line and current_type is not None:
                num_lines += 1
                if line in pattern_map:
                    dup_in_patterns += 1
                else:
                    pattern_map[line] = (current_type, current_id)

    sorted_types = sorted(type_names)
    type_to_code = {name: i for i, name in enumerate(sorted_types)}
    pattern_code_map = {
        text: (type_to_code[tname], pid) for text, (tname, pid) in pattern_map.items()
    }
    return pattern_code_map, sorted_types, num_blocks, num_lines, dup_in_patterns


def main():
    t0 = time.perf_counter()
    logger = TeeLogger("aml_prep.log")
    sys.stdout = logger
    try:
        print("Stage 1: Parsing data/HI-Small_Patterns.txt ...")
        pattern_map, pat_type_names, num_blocks, num_pat_lines, dup_in_pat = parse_patterns(
            os.path.join("data", "HI-Small_Patterns.txt")
        )
        print(
            f"  Pattern blocks: {num_blocks}, pattern lines: {num_pat_lines}, "
            f"unique pattern lines: {len(pattern_map)}, duplicate lines in patterns file: {dup_in_pat}"
        )
        print(f"  Pattern types ({len(pat_type_names)}): {pat_type_names}")
        assert len(pat_type_names) <= 127

        print("Stage 2: Reading data/HI-Small_Trans.csv in chunks of 500,000 rows ...")
        chunk_size = 500_000
        acct_dict = {}
        cur_dict = {}
        fmt_dict = {}
        date_cache = {}
        pattern_match_counts = {}

        chunks_src = []
        chunks_dst = []
        chunks_t = []
        chunks_amt_paid = []
        chunks_amt_recv = []
        chunks_cur_pay = []
        chunks_cur_recv = []
        chunks_fmt = []
        chunks_same_bank = []
        chunks_label = []
        chunks_orig_row = []
        chunks_pat_type = []
        chunks_pat_id = []

        # Preallocate temporary chunk buffers
        buf_src = np.empty(chunk_size, dtype=np.int32)
        buf_dst = np.empty(chunk_size, dtype=np.int32)
        buf_t = np.empty(chunk_size, dtype=np.int64)
        buf_amt_paid = np.empty(chunk_size, dtype=np.float64)
        buf_amt_recv = np.empty(chunk_size, dtype=np.float64)
        buf_cur_pay = np.empty(chunk_size, dtype=np.int8)
        buf_cur_recv = np.empty(chunk_size, dtype=np.int8)
        buf_fmt = np.empty(chunk_size, dtype=np.int8)
        buf_same_bank = np.empty(chunk_size, dtype=np.int8)
        buf_label = np.empty(chunk_size, dtype=np.int8)
        buf_orig_row = np.empty(chunk_size, dtype=np.int32)
        buf_pat_type = np.empty(chunk_size, dtype=np.int8)
        buf_pat_id = np.empty(chunk_size, dtype=np.int32)

        idx_in_buf = 0
        row_idx = 0
        min_min_val = None
        max_min_val = None
        min_ts_str = None
        max_ts_str = None

        def flush_buf(n: int):
            chunks_src.append(buf_src[:n].copy())
            chunks_dst.append(buf_dst[:n].copy())
            chunks_t.append(buf_t[:n].copy())
            chunks_amt_paid.append(buf_amt_paid[:n].copy())
            chunks_amt_recv.append(buf_amt_recv[:n].copy())
            chunks_cur_pay.append(buf_cur_pay[:n].copy())
            chunks_cur_recv.append(buf_cur_recv[:n].copy())
            chunks_fmt.append(buf_fmt[:n].copy())
            chunks_same_bank.append(buf_same_bank[:n].copy())
            chunks_label.append(buf_label[:n].copy())
            chunks_orig_row.append(buf_orig_row[:n].copy())
            chunks_pat_type.append(buf_pat_type[:n].copy())
            chunks_pat_id.append(buf_pat_id[:n].copy())

        csv_path = os.path.join("data", "HI-Small_Trans.csv")
        with open(csv_path, "r", encoding="utf-8") as f:
            header = f.readline().rstrip("\r\n")
            expected_header = (
                "Timestamp,From Bank,Account,To Bank,Account,"
                "Amount Received,Receiving Currency,Amount Paid,Payment Currency,"
                "Payment Format,Is Laundering"
            )
            if header != expected_header:
                print(f"  Warning: unexpected header: {header}")

            for raw_line in f:
                line = raw_line.rstrip("\r\n")
                if '"' in line:
                    parts = next(csv.reader([line]))
                else:
                    parts = line.split(",")

                ts = parts[0]
                d_str = ts[:10]
                d_days = date_cache.get(d_str)
                if d_days is None:
                    d_days = (datetime.strptime(d_str, "%Y/%m/%d") - EPOCH).days
                    date_cache[d_str] = d_days
                mins = d_days * 1440 + int(ts[11:13]) * 60 + int(ts[14:16])

                if min_min_val is None or mins < min_min_val:
                    min_min_val = mins
                    min_ts_str = ts
                if max_min_val is None or mins > max_min_val:
                    max_min_val = mins
                    max_ts_str = ts

                from_bank = parts[1]
                from_acct = parts[2]
                to_bank = parts[3]
                to_acct = parts[4]

                k_src = f"{from_bank}\x00{from_acct}"
                s_id = acct_dict.get(k_src)
                if s_id is None:
                    s_id = len(acct_dict)
                    acct_dict[k_src] = s_id

                k_dst = f"{to_bank}\x00{to_acct}"
                d_id = acct_dict.get(k_dst)
                if d_id is None:
                    d_id = len(acct_dict)
                    acct_dict[k_dst] = d_id

                amt_recv = float(parts[5])
                cur_r_str = parts[6]
                amt_paid = float(parts[7])
                cur_p_str = parts[8]
                fmt_str = parts[9]
                lbl = int(parts[10])

                cr_id = cur_dict.get(cur_r_str)
                if cr_id is None:
                    cr_id = len(cur_dict)
                    cur_dict[cur_r_str] = cr_id

                cp_id = cur_dict.get(cur_p_str)
                if cp_id is None:
                    cp_id = len(cur_dict)
                    cur_dict[cur_p_str] = cp_id

                f_id = fmt_dict.get(fmt_str)
                if f_id is None:
                    f_id = len(fmt_dict)
                    fmt_dict[fmt_str] = f_id

                pat_info = pattern_map.get(line)
                if pat_info is not None:
                    ptype, pid = pat_info
                    pattern_match_counts[line] = pattern_match_counts.get(line, 0) + 1
                else:
                    ptype, pid = -1, -1

                buf_src[idx_in_buf] = s_id
                buf_dst[idx_in_buf] = d_id
                buf_t[idx_in_buf] = mins
                buf_amt_paid[idx_in_buf] = amt_paid
                buf_amt_recv[idx_in_buf] = amt_recv
                buf_cur_pay[idx_in_buf] = cp_id
                buf_cur_recv[idx_in_buf] = cr_id
                buf_fmt[idx_in_buf] = f_id
                buf_same_bank[idx_in_buf] = 1 if from_bank == to_bank else 0
                buf_label[idx_in_buf] = lbl
                buf_orig_row[idx_in_buf] = row_idx
                buf_pat_type[idx_in_buf] = ptype
                buf_pat_id[idx_in_buf] = pid

                idx_in_buf += 1
                row_idx += 1
                if idx_in_buf == chunk_size:
                    flush_buf(chunk_size)
                    idx_in_buf = 0
                    print(f"  Read {row_idx:,} rows ...")

        if idx_in_buf > 0:
            flush_buf(idx_in_buf)
        print(f"  Finished reading {row_idx:,} rows in {time.perf_counter() - t0:.2f}s.")

        num_accounts = len(acct_dict)
        del acct_dict, pattern_map

        assert len(cur_dict) <= 127
        assert len(fmt_dict) <= 127

        print("Stage 3: Concatenating, canonicalizing code tables, and sorting ...")
        src = np.concatenate(chunks_src); del chunks_src
        dst = np.concatenate(chunks_dst); del chunks_dst
        t_raw = np.concatenate(chunks_t); del chunks_t
        t = (t_raw - min_min_val).astype(np.int32); del t_raw
        amt_paid = np.concatenate(chunks_amt_paid); del chunks_amt_paid
        amt_recv = np.concatenate(chunks_amt_recv); del chunks_amt_recv
        cur_pay = np.concatenate(chunks_cur_pay); del chunks_cur_pay
        cur_recv = np.concatenate(chunks_cur_recv); del chunks_cur_recv
        fmt = np.concatenate(chunks_fmt); del chunks_fmt
        same_bank = np.concatenate(chunks_same_bank); del chunks_same_bank
        label = np.concatenate(chunks_label); del chunks_label
        orig_row = np.concatenate(chunks_orig_row); del chunks_orig_row
        pat_type = np.concatenate(chunks_pat_type); del chunks_pat_type
        pat_id = np.concatenate(chunks_pat_id); del chunks_pat_id

        # Canonicalize currency and format codes alphabetically
        cur_names = sorted(cur_dict.keys())
        cur_lut = np.empty(len(cur_dict), dtype=np.int8)
        for new_i, name in enumerate(cur_names):
            cur_lut[cur_dict[name]] = new_i
        cur_pay = cur_lut[cur_pay]
        cur_recv = cur_lut[cur_recv]

        fmt_names = sorted(fmt_dict.keys())
        fmt_lut = np.empty(len(fmt_dict), dtype=np.int8)
        for new_i, name in enumerate(fmt_names):
            fmt_lut[fmt_dict[name]] = new_i
        fmt = fmt_lut[fmt]

        # Sort stably by (t, orig_row)
        order = np.lexsort((orig_row, t))
        src = src[order]
        dst = dst[order]
        t = t[order]
        amt_paid = amt_paid[order]
        amt_recv = amt_recv[order]
        cur_pay = cur_pay[order]
        cur_recv = cur_recv[order]
        fmt = fmt[order]
        same_bank = same_bank[order]
        label = label[order]
        orig_row = orig_row[order]
        pat_type = pat_type[order]
        pat_id = pat_id[order]
        del order

        print("Stage 4: Saving prep/aml.npz ...")
        os.makedirs("prep", exist_ok=True)
        np.savez(
            os.path.join("prep", "aml.npz"),
            src=src,
            dst=dst,
            t=t,
            amt_paid=amt_paid,
            amt_recv=amt_recv,
            cur_pay=cur_pay,
            cur_recv=cur_recv,
            fmt=fmt,
            same_bank=same_bank,
            label=label,
            orig_row=orig_row,
            pat_type=pat_type,
            pat_id=pat_id,
            cur_names=np.array(cur_names, dtype=str),
            fmt_names=np.array(fmt_names, dtype=str),
            pat_type_names=np.array(pat_type_names, dtype=str),
            num_accounts=np.int64(num_accounts),
        )

        # Verify allow_pickle=False loadability of metadata keys
        with np.load(os.path.join("prep", "aml.npz"), allow_pickle=False) as chk:
            _ = chk["cur_names"]
            _ = chk["fmt_names"]
            _ = chk["pat_type_names"]

        print("Stage 5: Summary statistics")
        E = len(src)
        n_pos = int(label.sum())
        ambig_texts = sum(1 for c in pattern_match_counts.values() if c > 1)
        ambig_rows = sum(c for c in pattern_match_counts.values() if c > 1)
        unmatched_pat_lines = len(pattern_match_counts)
        print(f"  E = {E}")
        print(f"  num_accounts = {num_accounts}")
        print(f"  num_positives = {n_pos} ({n_pos / E:.6%})")
        print(
            f"  time_range = [{min_ts_str}, {max_ts_str}] "
            f"(t in [0, {int(t[-1])}] minutes = {int(t[-1]) / 1440.0:.3f} days)"
        )
        print(f"  self_transfers (src == dst) = {int((src == dst).sum())} (positives: {int(((src == dst) & (label == 1)).sum())})")
        print(f"  unique pattern lines matched in CSV = {unmatched_pat_lines}")
        print(f"  ambiguous pattern texts (>1 match in CSV) = {ambig_texts}, ambiguous CSV rows = {ambig_rows}")

        has_pat = pat_type >= 0
        n_has_pat = int(has_pat.sum())
        all_pat_pos = bool(np.all(label[has_pat] == 1)) if n_has_pat > 0 else True
        n_pat_neg = int(((has_pat) & (label == 0)).sum())
        n_pos_no_pat = int(((~has_pat) & (label == 1)).sum())
        print(f"  rows with pat_type >= 0 = {n_has_pat}")
        print(f"  every row with pat_type >= 0 has label 1: {all_pat_pos} (pat_type>=0 & label==0: {n_pat_neg}, pat_type==-1 & label==1: {n_pos_no_pat})")

        print("  Positives per payment format:")
        for code, fname in enumerate(fmt_names):
            mask = fmt == code
            tot = int(mask.sum())
            pos = int(label[mask].sum())
            rate = (pos / tot) if tot > 0 else 0.0
            print(f"    {fname:16s}: total={tot:9d}, pos={pos:6d}, rate={rate:.6%}")

        print("  Rows per pattern type:")
        for code, pname in enumerate(pat_type_names):
            cnt = int((pat_type == code).sum())
            print(f"    {pname:18s}: {cnt:6d}")

        n_train = int(0.6 * E)
        n_val = int(0.8 * E)
        splits = [
            ("train", 0, n_train),
            ("val", n_train, n_val),
            ("test", n_val, E),
        ]
        print("  Positives per split (60/20/20 by sorted position):")
        for sname, s0, s1 in splits:
            cnt = s1 - s0
            pos = int(label[s0:s1].sum())
            print(f"    {sname:5s} [{s0}:{s1}]: n={cnt:9d}, pos={pos:6d}, frac={pos / cnt:.6%}")

        print(f"Done in {time.perf_counter() - t0:.2f}s.")
    finally:
        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    main()
