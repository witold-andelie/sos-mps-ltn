# P2W: exact p = 2 quantifier on walk domains

This experiment supports the paper's statements on exact quantifiers with p = 2 over walks (a matrix-product atom
of bond dimension chi needs chi^4 values per element) and part of its tests against enumeration. Formulas composed
of several atoms and other exponents are in `../fragment`.

## What is tested

- `p2_test.py`: 58 cases (46 temporal walks, 12 static graph walks) in float64. The two-copy forward
  recursion is compared with brute-force enumeration of all walks for Z, Z^(2), N_w and the p = 2
  universal quantifier; 30 cases also compare gradients. Grid: |E| in {12, 30, 60}, D in {2, 5,
  unbounded}, K in {2, 3, 4}, chi in {1, 2, 3}, q in {1, 2}, d in {2, 3, 4}, m in {1, 2}; 6 cases have
  no walk (N_w = 0).
- `p2_scale.py`: time and peak GPU memory on the full IBM AML HI-Small edge list (K = 3,
  D = 1,440, float32, d = 8, q = 2, m = 2, random unit embeddings, GPU memory capped at 7 GB),
  with and without gradients, for chi = 2 and chi = 4, next to the p = 1 recursion on the same input.
  When p = 2 does not fit, the script falls back to time-ordered prefixes of the edge list.

## Results

- Tests: all 58 cases agree with brute force. Worst relative error of Z^(2) 8.0e-9 (absolute
  1.4e-13); worst relative error of the quantifier 1.8e-8, in the cases where every walk has truth
  value 1 and the radicand is about 1e-16; worst relative gradient error 9.1e-15.
- Scale, chi = 2, full graph (5,078,345 edges): p = 2 takes 2.76 times the p = 1 time without
  gradients and 3.32 times with gradients.
- Scale, chi = 4: the full graph does not fit in 7 GB for p = 2 (with or without gradients); the
  prefix rows in `results_scale.json` give 8.4 to 10.1 times the p = 1 time. The quantifier values on
  AML come from random embeddings and a random predicate and carry no meaning about the data.

## Files

| File | What it is |
|---|---|
| `p2_walks.py` | two-copy forward recursion for temporal and static graph walks, the p = 2 quantifier, brute-force reference |
| `p2_walks.md` | derivation notes for the two-copy recursion |
| `aml_walks.py`, `ref_g1_models.py` | shared code (walk index, p = 1 recursion, Form S predicate), identical copies of the files in `../g4a2/` |
| `p2_test.py`, `p2_test.log`, `results_test.json` | correctness tests (run by the coordinator, 2026-11-15) |
| `p2_scale.py`, `p2_scale.log`, `results_scale.json` | scale runs (run by the coordinator, 2026-11-15) |
| `verify_p2w.py` | checks the results files after the runs |
| `agent/` | the first run of the same scripts by the sub-agent that wrote them; the paper uses the coordinator's runs above |
| `BRIEF.md`, `REPORT.md` | the task description given to the sub-agent and its report |

Not included: `prep/aml.npz` (213 MB, rebuilt by `../g4a/aml_prep.py`) and `rerun_*.out` files that
are byte-identical copies of the logs.

## Reproduce

```bash
python p2_test.py          # CPU is enough
python verify_p2w.py
# p2_scale.py needs prep/aml.npz from ../g4a/aml_prep.py (copy or link its prep/ folder here) and a GPU
python p2_scale.py
```

The runs used Python 3.13 with PyTorch on an NVIDIA RTX 4060 Laptop GPU (8 GB).
