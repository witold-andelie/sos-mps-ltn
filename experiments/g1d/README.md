# G1D: collapse under a universal theory with and without a trivial model

Follow-up to G1c part 2 (2026-11-18). A reviewer pointed out that the G1c theory T1 = "for all x, y: D(x, y)", with an
otherwise unconstrained binary predicate D, has the trivial model D = 1, so any predicate class that can represent a
(near) constant satisfies it without moving the embeddings; "Form S does not collapse" in G1c therefore shows little.
G1D tests this and adds a theory without a constant model.

## Setting (`g1d_theories.py`)

- 60 entities in C classes (C in {3, 6}); 16-dimensional features = orthonormal class prototypes + Gaussian noise
  with standard deviation 0.5 / sqrt(16) = 0.125 per coordinate; linear encoder to d dimensions (d in {8, 16}) and unit normalization; a unary class-0 classifier trained on 2 labeled
  entities per class (the "other task").
- Binary predicate D: Form P (chi = 4), Form S (chi = 4, q = 4, m = 4: the G1c setting), Form S (chi = 4, q = 2,
  m = 2), MLP (2d -> 32 -> 1).
- Theories (p = 1 means; every pair enumerated, so exact):
  - T1: for all pairs, D (trivial model D = 1);
  - T2: for all same-class pairs D and for all different-class pairs not D, over the pairs of 2/3 of the entities of
    each class ("theory entities"); pairs with a held-out entity measure generalization.
- Axiom weight in {0, 10, 100}; seeds 0-4; 1500 Adam steps, learning rate 0.01, float64. 280 runs, 729 s on CPU.

## Results (weight 100; ranges over d in {8, 16} and C in {3, 6} of the means over 5 seeds; `results.json`)

| D | T1: std of D over pairs | T1: lambda_max(rho)^2 | T1: unary acc. | T2: satisfaction | T2: held-out AUC | T2: effective rank |
|---|---|---|---|---|---|---|
| Form P | 0.000-0.001 | 0.999-1.000 (collapse) | 0.830-0.867 | 0.613-0.666 | 0.467-0.478 | 2.64-3.16 |
| Form S q=4, m=4 | 0.000 | 0.389-0.512 | 0.996-1.000 | 0.901-0.984 | 0.946-0.995 | 2.99-4.83 |
| Form S q=2, m=2 | 0.000 | 0.461-0.621 (4 of 20 runs 0.946-0.995) | 0.963-0.996 | 0.837-0.984 | 0.788-0.995 | 2.99-4.76 |
| MLP | 0.000 | 0.411-0.596 | 0.989-1.000 | 0.957-1.000 | 0.918-1.000 | 2.14-3.81 |

Without any axiom (weight 0) the embeddings, trained only by the unary task, have effective rank 1.36-1.76 and
lambda_max^2 0.785-0.877.

Reading:
- **The reviewer is right about T1.** Every class that satisfies T1 does so with a constant D (standard deviation of D
  over all pairs 0.000). Form P can do so only by collapsing the embeddings (lambda_max^2 -> 1, effective rank 1.00;
  the bound of the pure-state proposition); Form S and the MLP do not need to, so T1 shows only the Form P limitation.
  With m < chi (q = m = 2) Form S also reached T1 by near-collapse in 4 of 20 runs.
- **T2 has no constant model.** Form P cannot satisfy it (satisfaction 0.61-0.67, held-out AUC below 0.5; the 1/C
  bound on same-class tuples); Form S and the MLP satisfy it, generalize to held-out entities, and keep the class
  structure (effective rank close to or above C, lambda_max^2 0.10-0.13 for Form S).
- In T2 all expressive classes converge to the same embedding geometry (one direction per class, classes orthogonal);
  the four Form S settings with C = 3 agree to about 1e-5, which is a property of the optimum, not a code path (the
  per-seed values differ in the fifth decimal).

## Files

| File | What it is |
|---|---|
| `g1d_theories.py` | the experiment (`--quick` for a 1-seed, 200-step smoke run) |
| `g1d_theories.log`, `results.json` | the full run |
| `results_quick.json` | the smoke run |
| `ref_g1_models.py` | Form P and Form S reference implementation (unchanged copy from `../g1c/`) |
