# Saved networks of the clause studies

Sums over walks on a GPU are not reproducible bit by bit, so a repeated training ends close to these networks and not at them. The networks
are kept so that the reported values can be recomputed. All of them have one hidden layer of 32 units.

| Files | Training | Program in `experiments/fragment` |
|---|---|---|
| `exact/clause_<seed>_<step>.pt`, `exact/clause4_<seed>_<step>.pt` | exact quantifier, two and four premises | `exact_networks.py` |
| `labels_only_<seed>.pt` | the two sentences on labeled transfers alone, 117,000 steps | `no_clause_equal_time.py` |
| `labels_first/phase_one_*`, `labels_first/*_exact_*`, `*_plugin_*`, `*_running_*` | labels alone for half of the time; then the clause with exact steps, single batches, or a moving average | `labels_first.py` |
| `more_seeds/exact_<seed>.pt`, `more_seeds/labels_<seed>.pt` | seeds 5 to 9, two premises | `more_seeds.py` |
| `small_batch_plugin_4.pt`, `small_batch_running_2.pt` | four premises, batches of 1,024 walks | `small_batch.py` |
| `every_m/`, `reuse/` | two trials with one seed | `clause_every_m.py`, `clause_reuse.py` |
