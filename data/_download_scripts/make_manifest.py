# Write MANIFEST.tsv: relative_path, size_bytes, sha256, source_url
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOWNLOADS = os.path.join(ROOT, "downloads")

SOURCES = {
    os.path.join("downloads", "ibm_aml", "HI-Small_Trans.csv"):
        "https://www.kaggle.com/api/v1/datasets/download/ealtman2019/ibm-transactions-for-anti-money-laundering-aml/HI-Small_Trans.csv",
    os.path.join("downloads", "ibm_aml", "HI-Small_Patterns.txt"):
        "https://www.kaggle.com/api/v1/datasets/download/ealtman2019/ibm-transactions-for-anti-money-laundering-aml/HI-Small_Patterns.txt",
    os.path.join("downloads", "ibm_aml", "HI-Small_accounts.csv"):
        "https://www.kaggle.com/api/v1/datasets/download/ealtman2019/ibm-transactions-for-anti-money-laundering-aml/HI-Small_accounts.csv",
    os.path.join("downloads", "nary_fixed", "LICENSE"):
        "https://github.com/liuyuaa/GETD/blob/master/LICENSE",
    os.path.join("downloads", "nary_fixed", "README.md"):
        "https://github.com/liuyuaa/GETD/blob/master/README.md",
    os.path.join("downloads", "nary_fixed", "JF17K-3", "train.txt"):
        "https://raw.githubusercontent.com/liuyuaa/GETD/master/Nary%20code/data/JF17K-3/train.txt",
    os.path.join("downloads", "nary_fixed", "JF17K-3", "valid.txt"):
        "https://raw.githubusercontent.com/liuyuaa/GETD/master/Nary%20code/data/JF17K-3/valid.txt",
    os.path.join("downloads", "nary_fixed", "JF17K-3", "test.txt"):
        "https://raw.githubusercontent.com/liuyuaa/GETD/master/Nary%20code/data/JF17K-3/test.txt",
    os.path.join("downloads", "nary_fixed", "JF17K-4", "train.txt"):
        "https://raw.githubusercontent.com/liuyuaa/GETD/master/Nary%20code/data/JF17K-4/train.txt",
    os.path.join("downloads", "nary_fixed", "JF17K-4", "valid.txt"):
        "https://raw.githubusercontent.com/liuyuaa/GETD/master/Nary%20code/data/JF17K-4/valid.txt",
    os.path.join("downloads", "nary_fixed", "JF17K-4", "test.txt"):
        "https://raw.githubusercontent.com/liuyuaa/GETD/master/Nary%20code/data/JF17K-4/test.txt",
    os.path.join("downloads", "nary_fixed", "WikiPeople-3", "train.txt"):
        "https://raw.githubusercontent.com/liuyuaa/GETD/master/Nary%20code/data/WikiPeople-3/train.txt",
    os.path.join("downloads", "nary_fixed", "WikiPeople-3", "valid.txt"):
        "https://raw.githubusercontent.com/liuyuaa/GETD/master/Nary%20code/data/WikiPeople-3/valid.txt",
    os.path.join("downloads", "nary_fixed", "WikiPeople-3", "test.txt"):
        "https://raw.githubusercontent.com/liuyuaa/GETD/master/Nary%20code/data/WikiPeople-3/test.txt",
    os.path.join("downloads", "nary_fixed", "WikiPeople-4", "train.txt"):
        "https://raw.githubusercontent.com/liuyuaa/GETD/master/Nary%20code/data/WikiPeople-4/train.txt",
    os.path.join("downloads", "nary_fixed", "WikiPeople-4", "valid.txt"):
        "https://raw.githubusercontent.com/liuyuaa/GETD/master/Nary%20code/data/WikiPeople-4/valid.txt",
    os.path.join("downloads", "nary_fixed", "WikiPeople-4", "test.txt"):
        "https://raw.githubusercontent.com/liuyuaa/GETD/master/Nary%20code/data/WikiPeople-4/test.txt",
    os.path.join("downloads", "nary_full", "JF17K", "train.txt"):
        "https://raw.githubusercontent.com/ServiceNow/HypE/master/data/JF17K/train.txt",
    os.path.join("downloads", "nary_full", "JF17K", "valid.txt"):
        "https://raw.githubusercontent.com/ServiceNow/HypE/master/data/JF17K/valid.txt",
    os.path.join("downloads", "nary_full", "JF17K", "test.txt"):
        "https://raw.githubusercontent.com/ServiceNow/HypE/master/data/JF17K/test.txt",
    os.path.join("downloads", "nary_full", "JF17K", "test_2.txt"):
        "https://raw.githubusercontent.com/ServiceNow/HypE/master/data/JF17K/test_2.txt",
    os.path.join("downloads", "nary_full", "JF17K", "test_3.txt"):
        "https://raw.githubusercontent.com/ServiceNow/HypE/master/data/JF17K/test_3.txt",
    os.path.join("downloads", "nary_full", "JF17K", "test_4.txt"):
        "https://raw.githubusercontent.com/ServiceNow/HypE/master/data/JF17K/test_4.txt",
    os.path.join("downloads", "nary_full", "JF17K", "test_5.txt"):
        "https://raw.githubusercontent.com/ServiceNow/HypE/master/data/JF17K/test_5.txt",
    os.path.join("downloads", "nary_full", "JF17K", "test_6.txt"):
        "https://raw.githubusercontent.com/ServiceNow/HypE/master/data/JF17K/test_6.txt",
    os.path.join("downloads", "nary_full", "JF17K", "README.md"):
        "https://raw.githubusercontent.com/ServiceNow/HypE/master/README.md",
    os.path.join("downloads", "nary_full", "WikiPeople", "n-ary_train.json"):
        "https://raw.githubusercontent.com/gsp2014/NaLP/master/data/WikiPeople/n-ary_train.json",
    os.path.join("downloads", "nary_full", "WikiPeople", "n-ary_valid.json"):
        "https://raw.githubusercontent.com/gsp2014/NaLP/master/data/WikiPeople/n-ary_valid.json",
    os.path.join("downloads", "nary_full", "WikiPeople", "n-ary_test.json"):
        "https://raw.githubusercontent.com/gsp2014/NaLP/master/data/WikiPeople/n-ary_test.json",
    os.path.join("downloads", "nary_full", "WikiPeople", "README.md"):
        "https://raw.githubusercontent.com/gsp2014/NaLP/master/README.md",
    os.path.join("downloads", "nary_full", "WikiPeople", "LICENSE"):
        "https://raw.githubusercontent.com/gsp2014/WikiPeople/master/LICENSE",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main():
    out_path = os.path.join(ROOT, "MANIFEST.tsv")
    rows = []
    for dirpath, dirnames, filenames in os.walk(DOWNLOADS):
        dirnames.sort()
        for name in sorted(filenames):
            abs_path = os.path.join(dirpath, name)
            rel = os.path.relpath(abs_path, ROOT).replace("/", "\\")
            size = os.path.getsize(abs_path)
            digest = sha256_file(abs_path)
            url = SOURCES.get(rel, "UNKNOWN")
            rows.append((rel, str(size), digest, url))
    rows.sort()
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write("\t".join(row) + "\n")
    print("wrote", out_path, "n_files", len(rows))
    for row in rows:
        print("\t".join(row))


if __name__ == "__main__":
    main()
