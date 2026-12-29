# Symmetric states for relations

For an exponent `p` the exact quantifier of an atom `G` in matrix-product form with dimensions `r` needs the powers of `G` up to `p`. Their
states are symmetric tensors, so only the distinct entries have to be passed on: `(1 - G)^p` has matrix-product form with dimensions of at
most `C(r + p, p)` instead of `1 + r + ... + r^p`. A Form S atom with bond dimension `χ` has the dimensions `r = χ(χ + 1)/2`, because its
bond states are symmetric matrices. This is Proposition 15 of the paper, with the proof in Appendix A.

| `χ = 4` | full state | symmetric state |
|---|---|---|
| `p = 1` | 17 | 11 |
| `p = 2` | 273 | 66 |
| `p = 3` | 4,369 | 286 |

The size still grows as `χ^(2p)`, and all training runs of the paper use the full state.

## Measurements

Ternary Form S atom with `χ = 4`, `q = 2` on the AML graph, median of five runs on an RTX 4060 Laptop GPU (`reduced_state.json`). The
program for the full state does not carry the constant, so its state has 16 and 256 entries.

| Edges | `p` | State | Value | Value and gradient | Memory with gradient |
|---|---|---|---|---|---|
| 3,047,007 | 1 | full | 0.46 s | 1.9 s | 2.5 GB |
| 3,047,007 | 1 | symmetric | 0.59 s | 2.8 s | 2.3 GB |
| 3,047,007 | 2 | symmetric | 1.2 s | 6.4 s | 4.3 GB (full state: 12.6 GB) |
| 1,000,000 | 2 | full | 0.90 s | 3.2 s | 4.7 GB |
| 1,000,000 | 2 | symmetric | 0.38 s | 2.1 s | 1.6 GB |
| 1,000,000 | 3 | symmetric | 1.2 s | 6.7 s | 4.6 GB |

With the symmetric state in single precision, the violation differs from enumeration in double precision by less than 5e-9 and its
gradient by less than 7e-7 (relative). With the full state these limits are 3e-9 and 8e-7.

## Tests

| Test | Result | File |
|---|---|---|
| The recursion with the symmetric state against enumeration, temporal graphs, `K` from 2 to 5, `χ` from 2 to 4, `p` up to 4 | 48 random cases: violation to 6.7e-16, gradient to 4.1e-13 (relative) | `reduced_state_test.out` |
| The matrices of the proof, and the ranks of the unfoldings | 120 cases; with one basis vector missing the result is wrong, as it should be; the bound is attained for Form S if the first site loses weight | `check_prop15.out`, `check_prop15b.out` |
| Two free variables under an inner quantifier: the rank grows with the domain | positive definite on the vectors with sum zero for `N` = 9, 17, 33 and `p` = 2, 3, 6 in 80 digits, so the rank is at least `N - 1` | `check_prop15b.out`, `check_two_free.out` |

`check_two_free.py` also shows a case in which every batch reports the exact value and almost every batch has the gradient zero.

## How to run

```
python reduced_state.py test ; python check_prop15.py ; python check_prop15b.py ; python check_two_free.py   # CPU
python reduced_state.py                                                                                      # 8 GB GPU, about 5 minutes
```

`check_prop15b.py` and `check_two_free.py` need `mpmath`. `reduced_state.py` uses the programs in `../fragment` and `../axw` and the data in
`../axw/prep/aml.npz`.
