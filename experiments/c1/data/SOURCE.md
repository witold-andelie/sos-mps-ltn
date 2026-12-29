# C-MAPSS FD001 source

- Landing page: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
- Download URL: https://data.nasa.gov/docs/legacy/CMAPSSData.zip
- Retrieved: 2026-11-14
- Archive: `data/CMAPSSData.zip`

The zip is the official `CMAPSSData.zip` from the NASA Open Data Portal dataset
"CMAPSS Jet Engine Simulated Data". Only FD001 files are used.

| file | bytes | SHA-256 |
| --- | ---: | --- |
| CMAPSSData.zip | 12425978 | `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f` |
| train_FD001.txt | 3515356 | `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8` |
| test_FD001.txt | 2228855 | `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851` |
| RUL_FD001.txt | 429 | `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca` |

## Row checks (this run)

- train: 100 engines, 20631 rows, 26 columns
- test: 100 engines, 13096 rows, 26 columns
- RUL: 100 values
- all expected values matched: True
