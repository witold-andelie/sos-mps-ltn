# QALG: checks of the quantifier-algebra statements in the paper

Small numerical checks (NumPy, seconds on a CPU) of structural statements in the paper's section on exact
quantification: the definition of the generalized-mean quantifiers over tuples, guarded sentences against guards
written as implications, the maximum over walks, and tuple quantifiers against nested ones. They support the
statements; they are not proofs. The general result and its tests are in `../fragment`.

| Check | Statement | Result |
|---|---|---|
| C1 | The LTN generalized means are quasi-arithmetic means: not associative as binary operations, but the value over a disjoint union follows from the per-part (sum of a^p, count) | exact to 1e-16 for p = 1, 2, 3; binary p = 2 mean not associative (0.6856 vs 0.5196) |
| C2 | For a crisp guard and any fuzzy implication with I(0, b) = 1 and I(1, b) = b, the universal quantifier of the implication over the whole domain equals 1 - sqrt(\|S\|/N) (1 - the quantifier restricted to S) for p = 2, and 1 - (\|S\|/N)(1 - ...) for p = 1 | exact for the Reichenbach, Lukasiewicz, Goedel, Kleene-Dienes and Goguen implications |
| C3 | Sums of G^j over a Cartesian domain follow from j-copy contractions with the j-th moments of the embeddings (mixed-product property) | equal to brute force for j = 1, 2, 3 (random Form S, K = 2, d = 2, chi = 2, q = 2) |
| C4 | A maximum over walks is not a sum-product: keeping the elementwise maximum of the bond matrices in the dynamic program gives a wrong value | 1.152 (not even a truth value) vs the true maximum 0.973 |
| nested vs joint | The relativized tuple quantifier equals nested quantifiers on a Cartesian product but not on walk domains (nested quantifiers weight a walk by inverse out-degrees) | Cartesian: equal to 1e-16; walks: 0.700 vs 0.500 (p = 1), 0.542 vs 0.360 (p = 2) |
| minimum | With min, max, 1 - a as connectives, one recursion per distinct truth value gives the exact mean of a clause over unary atoms; the matrix of min(i, j) has full rank, so no single small state does it | 300 random clauses, largest difference 2.0e-13; rank N for N = 2, 5, 9, 20 |
| S1-S7 | Batch sizes that are large enough and too small, products of shares on a Cartesian product, the constant in the root, product connectives as the bi-affine extension of the Boolean tables, sizes of the states | all pass with every batch enumerated; versions made wrong on purpose fail |
| T1-T6 | Unary atoms need p + 1 numbers; stable connectives for real p; maxima in place of sums; guards given by automata; rows of the table of LTN sentences; reverse order | all pass |

Files: `quantifier_algebra_checks.py` / `.out` (C1-C4, 14 checks), `nested_vs_joint.py` / `.out`, `minimum_thresholds.py` / `.out`,
`statement_checks.py` / `.out` (S1-S7), `statement_checks_2.py` / `.out` (T1-T6).
Run from this folder, for example `python quantifier_algebra_checks.py`.
