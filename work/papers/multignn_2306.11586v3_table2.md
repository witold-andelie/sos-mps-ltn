# Multi-GNN (Egressy et al., AAAI 2024), arXiv 2306.11586v3 — AML results

Source: https://arxiv.org/html/2306.11586 (v3, 04 Jan 2024), read 2026-11-13 by a web-fetch sub-agent.

Table 2, "Minority class F1 scores (%) for the AML and ETH tasks." Mean ± std over 5 seeds.

| Model | Small HI | Small LI | Medium HI | Medium LI | ETH |
|---|---|---|---|---|---|
| LightGBM+GFs | 62.86 ± 0.25 | 20.83 ± 1.50 | 59.48 ± 0.15 | 20.85 ± 0.38 | 53.20 ± 0.60 |
| XGBoost+GFs | 63.23 ± 0.17 | 27.30 ± 0.33 | 65.70 ± 0.26 | 28.16 ± 0.14 | 49.40 ± 0.54 |
| GIN | 28.70 ± 1.13 | 7.90 ± 2.78 | 42.20 ± 0.44 | 3.86 ± 3.62 | 26.92 ± 7.52 |
| PNA | 56.77 ± 2.41 | 14.85 ± 1.46 | 59.71 ± 1.91 | 27.73 ± 1.65 | 51.49 ± 4.26 |
| GIN+EU | 47.73 ± 7.86 | 20.62 ± 2.41 | 49.26 ± 4.02 | 6.19 ± 8.32 | 33.92 ± 7.34 |
| R-GCN | 41.78 ± 0.48 | 7.43 ± 0.38 | OOM | OOM | OOM |
| GIN+EgoIDs | 39.65 ± 4.73 | 14.98 ± 2.66 | 45.26 ± 2.16 | 11.17 ± 6.41 | 26.01 ± 2.27 |
| GIN+Ports | 54.85 ± 0.89 | 21.41 ± 2.40 | 54.22 ± 1.94 | 10.51 ± 12.82 | 32.96 ± 0.25 |
| GIN+ReverseMP | 46.79 ± 4.97 | 15.98 ± 4.39 | 51.93 ± 2.90 | 14.00 ± 9.34 | 36.86 ± 8.12 |
| +Ports | 56.85 ± 2.64 | 23.80 ± 4.07 | 57.15 ± 0.76 | 11.39 ± 8.36 | 42.51 ± 7.16 |
| +EgoIDs (Multi-GIN) | 57.15 ± 4.99 | 22.12 ± 2.88 | 56.23 ± 1.51 | 14.55 ± 2.91 | 42.86 ± 2.53 |
| Multi-GIN+EU | 64.79 ± 1.22 | 26.88 ± 6.63 | 58.92 ± 1.83 | 16.30 ± 4.73 | 48.37 ± 6.62 |
| Multi-PNA | 64.59 ± 3.60 | 30.65 ± 2.00 | 65.67 ± 2.66 | 33.23 ± 1.31 | 65.28 ± 2.89 |
| Multi-PNA+EU | 68.16 ± 2.65 | 33.07 ± 2.63 | 66.48 ± 1.63 | 36.07 ± 1.17 | 66.58 ± 1.60 |

Table 13, recall (%) by pattern on Small HI (Fan-in, Fan-out, Cycle, S-G, G-S, B-C, none):
- GIN: 40.65, 64.89, 44.44, 51.46, 47.24, 34.85, 4.31
- Multi-GIN+EU: 88.62, 95.42, 57.58, 88.28, 94.49, 57.58, 1.35
- Multi-PNA: 85.37, 93.13, 61.62, 93.72, 92.65, 54.55, 0.54

Protocol: minority-class F1; 60/20/20 temporal split (train graph = train edges, validation graph adds
validation edges, test graph = all edges; only the split's own edges are scored); 5 seeds with the
best-validation hyper-parameters; node IDs removed from features; edge readout from the edge and both
endpoint embeddings; 2 GNN layers; 100 one-hop and 100 two-hop sampled neighbours. GFs = graph-pattern
features from a graph-mining library (bicliques left out). Table 4 lists the Small HI illicit ratio
as 0.07 % (our count of the downloaded file: 5,177 / 5,078,345 = 0.10 %).
