# REPORT: Task P2W (`p = 2` quantifier on walk domains)

## 1. Implemented Files and Functions

### `p2_walks.py`
- `_phi2_1_chunk(T0, Uc)`: Two-copy step $k = 1$ channel $\Omega_1(e) = \sigma_1(u_e) \otimes \sigma_1(u_e) \in \mathbb{R}^{\chi_1^2 \times \chi_1^2}$ with 4D index ordering `[b1, b2, b1', b2']`.
- `_phi2_k_chunk(Tk, Omega_c, Uc)`: Two-copy step $k \ge 2$ channel $\Phi_k^{(2)}(\Omega; u)$ applied as two successive one-copy channels in $O(\chi^5 q)$ per edge without forming $K \otimes K$.
- `_readout_p2_tensor(Omega_K, chi_K, m)`: Readout $\sum_e \operatorname{tr}((P_m \otimes P_m) \Omega_K(e))$.
- `_apply_phi2_1(T0, U, chunk_size, use_ckpt)`, `_apply_phi2_k(Tk, S, U, chunk_size, use_ckpt)`, `_apply_phi2_k_inplace(Tk, S, U, chunk_size)`, `_apply_phi2_last_readout(Tk, S, U, m, chunk_size, use_ckpt)`: Chunked and gradient-checkpointed application of $\Phi_k^{(2)}$ and final readout.
- `forward_p2(model, U, index, chunk_size=250_000)`: Returns `(Z2, N_w)` on temporal $K$-walks using `neighbor_sum` and `count_walks` from `aml_walks.py`.
- `forall2(model, U, index, chunk_size=250_000, return_details=False)`: Computes $1 - \sqrt{1 - 2 Z / N_w + Z^{(2)} / N_w}$ using $Z$ from `forward_backward` and `(Z2, N_w)` from `forward_p2` (returns `NaN` tensor when $N_w = 0$).
- `_parse_graph_arcs(V, arcs_or_adj, dst=None, device=None)`, `neighbor_sum_graph(X, V, src, dst)`, `count_walks_graph(V, src, dst, K)`: Static directed graph helpers.
- `forward_p1_graph(model, U, arcs_or_adj, dst=None, chunk_size=250_000)`: One-copy forward recursion for $K$-vertex walks on a static directed graph; returns `(Z, N_w)`.
- `forward_p2_graph(model, U, arcs_or_adj, dst=None, chunk_size=250_000)`: Two-copy forward recursion for $K$-vertex walks on a static directed graph; returns `(Z2, N_w)`.
- `forall2_graph(model, U, arcs_or_adj, dst=None, chunk_size=250_000)`: Computes $\forall_2$ for $K$-vertex walks on a static directed graph.
- `enumerate_temporal_walks(src, dst, t, D, K)`, `brute_force_temporal(model, U, src, dst, t, D)`: Direct enumeration of temporal $K$-walks and evaluation of $Z, Z^{(2)}, N_w, \forall_2$ from `FormS` truth values.
- `enumerate_graph_walks(V, src, dst, K)`, `brute_force_graph(model, U, arcs_or_adj, dst=None)`: Direct enumeration of static-graph $K$-vertex walks and evaluation of $Z, Z^{(2)}, N_w, \forall_2$ from `FormS` truth values.

### `p2_test.py`
- `build_temporal_cases()`, `run_temporal_case(cfg)`: Runs 46 temporal walk test cases in `float64` across $|E| \in \{12, 30, 60\}$, random timestamps with ties, $D \in \{2, 5, \infty\}$, $K \in \{2, 3, 4\}$, $\chi \in \{1, 2, 3\}$, $q \in \{1, 2\}$, $d \in \{2, 3, 4\}$, $m \in \{1, 2\}$, including 5 cases with $N_w = 0$, 6 trivial-predicate ($G = 1$) cases, and 20 gradient check cases.
- `build_static_graph_cases()`, `run_static_graph_case(cfg)`: Runs 12 static directed graph walk test cases in `float64` (including 1 case with $N_w = 0$, 1 trivial-predicate case, and 10 gradient check cases).
- `main()`: Prints one line per case and final summary, writes `results_test.json` and `p2_test.log`.

### `p2_scale.py`
- `run_warmup(...)`: Runs warm-up on the first `100,000` edges before timing each `(chi, with_grad)` configuration.
- `measure_p1(...)`: Measures $p = 1$ `forward_backward` wall time and peak GPU memory for the same model and edge set.
- `_attempt_p2_single(...)`, `run_config_on_edges(...)`: Measures $p = 2$ wall time, peak GPU memory, $Z, Z^{(2)}, N_w, \forall_1, \forall_2$, and ratio to $p = 1$, trying chunk sizes `[250_000, 100_000, 50_000]` (`[100_000, 50_000]` for `--quick`) under a `7,000,000,000`-byte GPU memory limit and falling back to edge subsets `500,000 / 1,000,000 / 2,000,000` on OOM.
- `main()`: Writes `p2_scale_quick.log` / `results_scale_quick.json` (`--quick`) and `p2_scale.log` / `results_scale.json` (full run).

---

## 2. Verification Test Grid (`p2_test.py`, `results_test.json`)

- **Command**: `py -3.13 -X utf8 p2_test.py`
- **Total cases**: `58` (`46` temporal + `12` static graph)
- **Counts**: `PASS = 51`, `FAIL = 7`
- **Elapsed time**: `0.40788130000009915 s`
- **`torch.cuda.max_memory_allocated()`**: `0`

### Largest Relative Errors Across All Cases

| Domain | Metric | Largest Relative Error | Threshold |
|---|---|---:|---:|
| Temporal (`46` cases) | `rel_err_Z2` | `8.041177303993267e-09` | `1e-10` |
| Temporal (`46` cases) | `rel_err_forall2` | `1.8250120747964615e-08` | `1e-10` |
| Temporal (`20` grad cases) | `rel_err_grad_Theta_max` | `9.13586436950319e-15` | `1e-8` |
| Temporal (`20` grad cases) | `rel_err_grad_U` | `2.6363096658096092e-15` | `1e-8` |
| Static graph (`12` cases) | `rel_err_Z2` | `3.3608650372804397e-16` | `1e-10` |
| Static graph (`12` cases) | `rel_err_forall2` | `1.0536712169439966e-08` | `1e-10` |
| Static graph (`10` grad cases) | `rel_err_grad_Theta_max` | `6.2253658286521605e-15` | `1e-8` |
| Static graph (`10` grad cases) | `rel_err_grad_U` | `3.261777995935873e-16` | `1e-8` |

- All `30` gradient test cases (`20` temporal + `10` static graph) passed with relative error $\le 9.13586436950319 \times 10^{-15} < 10^{-8}$.
- All `6` zero-walk cases (`5` temporal + `1` static graph, $N_w = 0$) reported `forall2 = undefined(N_w=0)` without crashing and passed.
- All `58` cases satisfied consistency checks $Z^{(2)} \le Z$ and $Z^2 \le N_w Z^{(2)}$, and all trivial-predicate cases ($\chi = 1, G = 1$) satisfied $|Z^{(2)} - N_w| / N_w \le 7.98 \times 10^{-16} < 10^{-10}$.

### Cases That Failed (`7` of `58`)

| Case | Domain | Parameters | $N_w$ | $Z_{\text{rec}}$ | $Z^{(2)}_{\text{rec}}$ | $\forall_{2,\text{rec}}$ | `rel_err_Z2` | `rel_err_forall2` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `temp_grid_03` | temporal | `E=12 D=5.0 K=2 chi=1 q=2 d=2 m=1` | `14` | `14.0` | `14.0` | `0.9999999894632879` | `2.5376526277146434e-16` | `1.0536712169439966e-08` |
| `temp_grid_15` | temporal | `E=12 D=inf K=3 chi=1 q=2 d=2 m=1` | `5` | `5.0` | `5.0` | `0.9999999894632879` | `1.7763568394002506e-16` | `1.0536712169439966e-08` |
| `temp_grid_24` | temporal | `E=12 D=inf K=4 chi=1 q=1 d=2 m=1` | `2` | `2.5688329521802595e-05` | `3.2998643616301274e-10` | `1.2844247206045233e-05` | `8.041177303993267e-09` | `0.0` |
| `temp_grid_27` | temporal | `E=12 D=2.0 K=2 chi=1 q=2 d=2 m=1` | `7` | `7.0` | `7.0` | `0.999999992719698` | `1.2688263138573217e-16` | `4.364602833696696e-09` |
| `temp_trivial_g1_00` | temporal | `E=12 D=5.0 K=2 chi=1 q=2 d=2 m=1` | `11` | `11.0` | `11.0` | `0.9999999850988388` | `1.6148698540002278e-16` | `1.4901161193847656e-08` |
| `temp_trivial_g1_02` | temporal | `E=60 D=5.0 K=4 chi=1 q=2 d=2 m=1` | `178` | `178.00000000000003` | `178.00000000000014` | `0.9999999817498793` | `7.983626244495508e-16` | `1.8250120747964615e-08` |
| `static_graph_10` | static_graph | `V=7 A=16 K=3 chi=1 q=2 d=2 m=1` | `38` | `38.0` | `38.0` | `0.9999999894632879` | `1.8698493046318426e-16` | `1.0536712169439966e-08` |

---

## 3. Scale Benchmark on AML (`p2_scale.py`)

### 3.1 Quick Run (`py -3.13 -X utf8 p2_scale.py --quick`, `results_scale_quick.json`)
- **Edges**: first `200,000` edges, $D = 1440.0$, $K = 3$, $d = 8$, $q = 2$, $m = 2$, `float32`, GPU `NVIDIA GeForce RTX 4060 Laptop GPU` (capped at `7,000,000,000` bytes).
- **`torch.cuda.max_memory_allocated()`**: `1933941760` bytes (`1933.94 MB`).

| $\chi$ | Grad | $E$ | Status | Chunk Size | $p=2$ Wall Time (s) | `forward_p2` Only Time (s) | $p=1$ Wall Time (s) | Ratio $p=2 / p=1$ (total) | Ratio `forward_p2` / $p=1$ | $p=2$ Peak GPU Memory (bytes / MB) | $p=1$ Peak GPU Memory (bytes / MB) | $N_w$ | $Z$ | $Z^{(2)}$ | $\forall_1$ | $\forall_2$ |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2` | `False` | `200000` | `OK` | `100000` | `0.2986436` | `0.1561133` | `0.1552399` | `1.923755` | `1.005626` | `136524288` (`136.5 MB`) | `75724288` (`75.7 MB`) | `3365` | `97.71603393554688` | `5.977688789367676` | `0.029038940248305164` | `0.02855849266052246` |
| `2` | `True` | `200000` | `OK` | `100000` | `0.6763838` | `null` | `0.2863853` | `2.361797` | `null` | `173100544` (`173.1 MB`) | `101897216` (`101.9 MB`) | `3365` | `97.71603393554688` | `5.977688789367676` | `0.029038940248305164` | `0.02855849266052246` |
| `4` | `False` | `200000` | `OK` | `100000` | `1.9337623` | `1.6842538` | `0.2499104` | `7.737822` | `6.739431` | `1792773632` (`1792.8 MB`) | `165045760` (`165.0 MB`) | `3365` | `106.1578598022461` | `4.663619041442871` | `0.031547655216120685` | `0.03134596347808838` |
| `4` | `True` | `200000` | `OK` | `100000` | `4.0263896` | `null` | `0.4539887` | `8.868920` | `null` | `1933941760` (`1933.9 MB`) | `213847552` (`213.8 MB`) | `3365` | `106.1578598022461` | `4.663619041442871` | `0.031547655216120685` | `0.03134596347808838` |

### 3.2 Full AML Graph and Fallback Subsets (`py -3.13 -X utf8 p2_scale.py`, `results_scale.json`)
- **Edges**: `5,078,345` edges, $D = 1440.0$, $K = 3$, $d = 8$, $q = 2$, $m = 2$, `float32`, GPU `NVIDIA GeForce RTX 4060 Laptop GPU` (capped at `7,000,000,000` bytes).
- **`torch.cuda.max_memory_allocated()`**: `5732089344` bytes (`5732.09 MB` across completed runs; `6817426944` bytes before OOM).

| $\chi$ | Grad | $E$ | Status | Chunk Size | $p=2$ Wall Time (s) | `forward_p2` Only Time (s) | $p=1$ Wall Time (s) | Ratio $p=2 / p=1$ (total) | Ratio `forward_p2` / $p=1$ | $p=2$ Peak GPU Memory (bytes / MB) | $p=1$ Peak GPU Memory (bytes / MB) | $N_w$ | $Z$ | $Z^{(2)}$ | $\forall_1$ | $\forall_2$ |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2` | `False` | `5078345` | `OK` | `250000` | `19.9814524` | `12.7516894` | `7.2480885` | `2.756789` | `1.759318` | `1473855488` (`1473.9 MB`) | `1313936896` (`1313.9 MB`) | `48137379` | `1512935.0` | `95847.2578125` | `0.03142952589919779` | `0.030911743640899658` |
| `2` | `True` | `5078345` | `OK` | `250000` | `43.0662717` | `null` | `12.9863059` | `3.316283` | `null` | `2521084416` (`2521.1 MB`) | `1689170432` (`1689.2 MB`) | `48137379` | `1512935.0` | `95847.2578125` | `0.03142952589919779` | `0.030911743640899658` |
| `4` | `False` | `5078345` | `OOM` | `250k/100k/50k` | `OOM` | `OOM` | `26.0796815` | `OOM` | `OOM` | `5905029632` (`5905.0 MB` pre-OOM) | `2538806784` (`2538.8 MB`) | `48137379` | `1506025.0` | `OOM` | `0.03128597840775668` | `OOM` |
| `4` | `False` | `500000` | `OK` | `250000` | `10.3833679` | `9.1426886` | `1.2402386` | `8.372073` | `7.371718` | `2137824768` (`2137.8 MB`) | `386275840` (`386.3 MB`) | `105963` | `3317.67041015625` | `144.53245544433594` | `0.03130970631405538` | `0.03111165761947632` |
| `4` | `False` | `1000000` | `OK` | `250000` | `20.7516249` | `18.2725061` | `2.4779570` | `8.374490` | `7.374021` | `3201046016` (`3201.0 MB`) | `765105152` (`765.1 MB`) | `1264581` | `39610.1015625` | `1728.0118408203125` | `0.03132270812427199` | `0.031123816967010498` |
| `4` | `False` | `2000000` | `OK` | `250000` | `89.6845807` | `79.3943806` | `10.4936317` | `8.546572` | `7.565958` | `5336556032` (`5336.6 MB`) | `1014720512` (`1014.7 MB`) | `22745546` | `712927.375` | `31128.17578125` | `0.031343603490547114` | `0.031144320964813232` |
| `4` | `True` | `5078345` | `OOM` | `250k/100k/50k` | `OOM` | `OOM` | `41.5346907` | `OOM` | `OOM` | `6817426944` (`6817.4 MB` pre-OOM) | `3635329536` (`3635.3 MB`) | `48137379` | `1506025.0` | `OOM` | `0.031285978853702545` | `OOM` |
| `4` | `True` | `500000` | `OK` | `250000` | `20.8144441` | `null` | `2.0555569` | `10.125939` | `null` | `4058609664` (`4058.6 MB`) | `495129088` (`495.1 MB`) | `105963` | `3317.67041015625` | `144.53245544433594` | `0.03130970631405538` | `0.03111165761947632` |
| `4` | `True` | `1000000` | `OK` | `250000` | `41.7217964` | `null` | `4.1180183` | `10.131523` | `null` | `5732089344` (`5732.1 MB`) | `984141824` (`984.1 MB`) | `1264581` | `39610.1015625` | `1728.0118408203125` | `0.03132270812427199` | `0.031123816967010498` |
| `4` | `True` | `2000000` | `OOM` | `250k/100k/50k` | `OOM` | `OOM` | `16.6261820` | `OOM` | `OOM` | `5937572352` (`5937.6 MB` pre-OOM) | `1447733760` (`1447.7 MB`) | `22745546` | `712927.375` | `OOM` | `0.031343601644039154` | `OOM` |

---

## 4. What Did Not Work

1. **`p2_test.py` (`7` of `58` cases failed the `< 1e-10` threshold)**:
   - `temp_grid_03`, `temp_grid_15`, `temp_grid_27`, `temp_trivial_g1_00`, `temp_trivial_g1_02`, and `static_graph_10` (`chi=1, q=2, d=2, m=1`, where $G_S(w) = 1$): `rel_err_Z2` was between `1.27e-16` and `7.98e-16`, while `rel_err_forall2` was between `4.364602833696696e-09` and `1.8250120747964615e-08`.
   - `temp_grid_24` (`E=12, D=inf, K=4, chi=1, q=1, d=2, m=1`, where $Z^{(2)} = 3.2998643616301274 \times 10^{-10}$): `rel_err_forall2 = 0.0`, while `rel_err_Z2 = 8.041177303993267e-09`.
2. **`p2_scale.py` (`chi = 4` under the 7 GB GPU memory limit)**:
   - `chi = 4, with_grad = False` on the full graph (`E = 5,078,345`) raised `torch.cuda.OutOfMemoryError` at `chunk_size` `250,000` (`5905.0 MB` allocated before OOM), `100,000` (`5736.7 MB`), and `50,000` (`5680.3 MB`). On fallback edge subsets, it succeeded at `E = 500,000`, `E = 1,000,000`, and `E = 2,000,000` (`max_subset_reached = 2,000,000`).
   - `chi = 4, with_grad = True` on the full graph (`E = 5,078,345`) raised `torch.cuda.OutOfMemoryError` at `chunk_size` `250,000` (`6717.1 MB` allocated before OOM), `100,000` (`6817.4 MB`), and `50,000` (`6697.9 MB`). On fallback edge subsets, it succeeded at `E = 500,000` and `E = 1,000,000`, and raised `torch.cuda.OutOfMemoryError` at `E = 2,000,000` (`max_subset_reached = 1,000,000`).
