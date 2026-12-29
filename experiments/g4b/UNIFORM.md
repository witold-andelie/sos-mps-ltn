# KG under one protocol (kg_uniform.py), 2026-11-16/17

Protocol: see the docstring of `kg_uniform.py` (fixed before the runs). Results: `results_uniform/`
(64 runs = 4 models x 4 data sets x (2 learning rates for seed 0 + seeds 1, 2 at the chosen rate)) and
`results_uniform/chosen_lr.json`. Log of the last (completing) session: `logs/kg_uniform.log`.
Checkpoints (`ckpt_uniform/`, 214 MB) are not in the repository.

Test MRR, mean +- sd over seeds 0 to 2 at the chosen learning rate:

| data set | Form S | FormN | n-CP | MLP |
|---|---|---|---|---|
| JF17K-3 | 0.3064 +- 0.0026 (60-min limit) | 0.3733 +- 0.0127 | 0.6747 +- 0.0048 | 0.5874 +- 0.0036 |
| JF17K-4 | 0.3167 +- 0.0348 | 0.4738 +- 0.0073 | 0.7772 +- 0.0042 | 0.7429 +- 0.0044 |
| WikiPeople-3 | 0.1369 +- 0.0118 | 0.2090 +- 0.0038 | 0.2860 +- 0.0025 | 0.2926 +- 0.0003 |
| WikiPeople-4 | 0.1119 +- 0.0132 | 0.2330 +- 0.0087 | 0.0852 +- 0.0035 | 0.2978 +- 0.0020 (60-min limit) |

All other runs stopped early (8 validations without improvement).

Run history (for the record):
- The run was started from Claude Code twice and stopped both times by Claude Code's low-memory guard
  while the session was idle; finished runs were kept (a run restarts from scratch, finished JSONs are
  skipped). The rest ran in a separate terminal.
- The laptop entered connected standby on 2026-11-17 05:15-08:20 and 08:20-09:07. The 60-minute limit is
  wall-clock time, so the two seed-0 runs of Form S on JF17K-3 that were running then were cut after 7 and
  about 8 epochs. Their result files were deleted and both runs were repeated after standby was switched
  off (valid MRR at epoch 2 reproduced exactly: 0.2248). No other run overlapped a standby period.
