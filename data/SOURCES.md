# Dataset download report (task DL)

All kept files are under `downloads\`. SHA-256 and sizes are in `MANIFEST.tsv`.
Checks used `py -3.13 -I -X utf8 scripts\check_ibm.py` and `scripts\check_nary.py` (chunked/line reads; no pandas on the 476 MB CSV).

## 1. IBM AML HI-Small

**Source used:** Kaggle public API (no credentials). Each file redirected to `storage.googleapis.com/kagglesdsdata/...` with `Content-Type: text/csv` or text.

- Trans: `https://www.kaggle.com/api/v1/datasets/download/ealtman2019/ibm-transactions-for-anti-money-laundering-aml/HI-Small_Trans.csv`
- Patterns: same endpoint with `HI-Small_Patterns.txt`
- Accounts (nice-to-have): same with `HI-Small_accounts.csv`

Kaggle dataset page: `https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml`

**License / terms at source:** Kaggle dataset page: "License: Community Data License Agreement - Sharing - Version 1.0". IBM/AML-Data README: "the actual data is released under the CDLA-Sharing-1.0 license".

**Kept files:** `downloads\ibm_aml\HI-Small_Trans.csv` (475,664,283 bytes), `HI-Small_Patterns.txt` (323,844), `HI-Small_accounts.csv` (34,053,187). Header of accounts: `Bank Name,Bank ID,Account Number,Entity ID,Entity Name`.

### HI-Small_Trans.csv checks

- Header: `Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering`
- Data rows: **5,078,345**
- `Is Laundering = 1`: **5,177** (ratio all/illicit = **980.94**)
- Distinct `(bank, account)` pairs on either side: **515,088**
- First-row timestamp: `2022/09/01 00:20`; last-row timestamp: `2022/09/10 23:37`
- Min timestamp: `2022/09/01 00:00`; max timestamp: `2022/09/18 16:18`
- First 3 data rows:
  - `2022/09/01 00:20,010,8000EBD30,010,8000EBD30,3697.34,US Dollar,3697.34,US Dollar,Reinvestment,0`
  - `2022/09/01 00:20,03208,8000F4580,001,8000F5340,0.01,US Dollar,0.01,US Dollar,Cheque,0`
  - `2022/09/01 00:00,03209,8000F4670,03209,8000F4670,14675.57,US Dollar,14675.57,US Dollar,Reinvestment,0`

**Agreement with published HI-Small figures** (~5M txns, ~515k accounts, ~1 illicit per 981): **yes** (exact 5,078,345 / 515,088 / 980.94).

**Oddity:** Altman et al. describe HI-Small as 10 days (1–10 Sep 2022). Min/max timestamps span to **18 Sep 2022**; first/last *rows* stay within 1–10 Sep. File is not strictly time-sorted.

### HI-Small_Patterns.txt

370 BEGIN blocks and 370 END blocks, matched by type:

| Type | Count |
| --- | ---: |
| BIPARTITE | 49 |
| CYCLE | 54 |
| FAN-IN | 40 |
| FAN-OUT | 48 |
| GATHER-SCATTER | 51 |
| RANDOM | 41 |
| SCATTER-GATHER | 44 |
| STACK | 43 |

## 2. GETD fixed-arity (JF17K-3/4, WikiPeople-3/4)

**Source used:** `https://codeload.github.com/liuyuaa/GETD/zip/refs/heads/master` (extracted `Nary code/data/<name>/{train,valid,test}.txt`; kept `LICENSE` and `README.md`; deleted code, `GETD.png`, binary-KG data, and the zip).

**License:** GETD `LICENSE`: "MIT License" / "Copyright (c) 2020 liuyuaa".

**Format:** one fact per line; **relation is field 0**; remaining fields are entities. JF17K-3 and WikiPeople-3 are space-separated (4 fields = 3-ary). JF17K-4 and WikiPeople-4 are tab-separated (5 fields = 4-ary).

| Dataset | files | train | valid | test | #ent | #rel | arity (fields) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| JF17K-3 | train/valid/test.txt | 27635 | 3454 | 3455 | 11541 | 104 | 4 (all) |
| JF17K-4 | train/valid/test.txt | 7607 | 951 | 951 | 6536 | 23 | 5 (all) |
| WikiPeople-3 | train/valid/test.txt | 20656 | 2582 | 2582 | 12270 | 66 | 4 (all) |
| WikiPeople-4 | train/valid/test.txt | 12150 | 1519 | 1519 | 9528 | 50 | 5 (all) |

These **match GETD paper Table 3** (arxiv `https://arxiv.org/pdf/2007.03988`, also WWW ’20 doi 10.1145/3366423.3380188).

First 3 train rows (JF17K-3): `base.webvideo.internet_video_performance 03ylqnw 0y8cn42 0yc4ld6` ; `protected_sites.natural_or_cultural_site_listing 02kdkvt 01cq1t 017g60` ; `base.contractbridge.bridge_tournament_standings 02x7dhp 05bbqcd 05bbqcj`.

### Baseline table (paper Tables 4–5)

Quoted from `https://arxiv.org/pdf/2007.03988` (page with Tables 4 and 5). Metrics: MRR / Hits@10 / Hits@3 / Hits@1.

**WikiPeople-3:** RAE 0.239 / 0.379 / 0.252 / 0.168; NaLP 0.301 / 0.445 / 0.327 / 0.226; n-CP 0.330 / 0.496 / 0.356 / 0.250; n-TuckER 0.365 / 0.548 / 0.400 / 0.274; **GETD 0.373 / 0.558 / 0.401 / 0.284**.

**WikiPeople-4:** RAE 0.150 / 0.273 / 0.149 / 0.080; NaLP 0.342 / 0.540 / 0.400 / 0.237; n-CP 0.265 / 0.445 / 0.315 / 0.169; n-TuckER 0.362 / 0.570 / 0.432 / 0.246; **GETD 0.386 / 0.596 / 0.462 / 0.265**.

**JF17K-3:** RAE 0.505 / 0.644 / 0.532 / 0.430; NaLP 0.515 / 0.679 / 0.552 / 0.431; n-CP 0.700 / 0.827 / 0.736 / 0.635; n-TuckER 0.727 / 0.852 / 0.761 / 0.664; **GETD 0.732 / 0.856 / 0.764 / 0.669**.

**JF17K-4:** RAE 0.707 / 0.835 / 0.751 / 0.636; NaLP 0.719 / 0.805 / 0.742 / 0.673; n-CP 0.787 / 0.890 / 0.821 / 0.733; n-TuckER 0.804 / 0.902 / 0.841 / 0.748; **GETD 0.810 / 0.913 / 0.844 / 0.755**.

GETD GitHub README (`https://github.com/liuyuaa/GETD/blob/master/README.md`) repeats only GETD rows; it lists WikiPeople-3 Hits@10 as **0.588**, while the paper table is **0.558**.

## 3. Mixed-arity full JF17K and WikiPeople

### JF17K (HypE)

**Source:** `https://codeload.github.com/ServiceNow/HypE/zip/refs/heads/master` (GitHub redirects ElementAI/HypE here). Kept `data/JF17K/*` and HypE `README.md`; deleted other datasets, code, zip.

**License:** not stated in the HypE README kept with the files.

**Files:** `train.txt`, `valid.txt`, `test.txt`, plus arity test slices `test_2.txt`…`test_6.txt`.

Tab-separated; relation is field 0 (train/valid). `test.txt` prefixes each row with `instanceN`. Mixed arity (fields after the relation = 2–6).

| split | rows | field counts after dropping instance id |
| --- | ---: | --- |
| train | 61911 | 3:36293, 4:18846, 5:5641, 6:1113, 7:18 |
| valid | 15822 | 3:9271, 4:4968, 5:1296, 6:284, 7:3 |
| test | 24915 | 3:10758, 4:10736, 5:2572, 6:833, 7:16 |

Distinct relations **327**, entities **29,177**. First 3 train: `cvg.musical_game_song_relationship	01cz4n8	02plp2	06ztwyd` ; same relation with `066kp` ; `tennis.tennis_tournament_championship	0l6c9	0hgst`.

### WikiPeople (NaLP)

**Source:** `https://codeload.github.com/gsp2014/NaLP/zip/refs/heads/master` (`data/WikiPeople/n-ary_{train,valid,test}.json`). LICENSE from `https://raw.githubusercontent.com/gsp2014/WikiPeople/master/LICENSE`. Kept NaLP README.

**License:** WikiPeople LICENSE: "Apache License" / "Version 2.0, January 2004". NaLP README: not stated.

One JSON object per line; main relation as `Pxx_h` / `Pxx_t`; extra roles as keys whose values may be lists; `N` is arity.

| split | rows | N distribution |
| --- | ---: | --- |
| n-ary_train.json | 305725 | 2:270179, 3:20509, 4:12319, 5:2039, 6:607, 7:43, 8:26, 9:3 |
| n-ary_valid.json | 38223 | 2:33845, 3:2669, 4:1422, 5:230, 6:56, 7:1 |
| n-ary_test.json | 38281 | 2:33890, 3:2642, 4:1447, 5:245, 6:55, 7:1, 8:1 |

Distinct relations **193**, entities **47,765**. Matches WikiPeople README train/valid/test totals (305,725 / 38,223 / 38,281) and binary/n-ary split. First 3 train rows: `{"P21_h": "Q1000727", "P21_t": "Q6581097", "N": 2}` and two `P27` facts for the same head.

## Failures / unused paths

- Kaggle single-file download **worked**; Hugging Face mirrors were not needed; whole Kaggle archive was not downloaded.
- Author PDF `http://www.cse.ust.hk/~qyaoaa/papers/WWW-2020-GETD.pdf` and ACM `doi/pdf/10.1145/3366423.3380188` returned HTTP 403. Tables taken from arXiv 2007.03988.
- GETD README Hits@10 WikiPeople-3 (0.588) disagrees with the paper table (0.558).
