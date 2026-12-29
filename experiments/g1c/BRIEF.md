# Task G1c: universal axioms, embedding collapse, and label efficiency with headroom

## Rules (read first)

- Work only inside the current directory. Use relative paths only. Never touch anything outside it.
- Use file tools to read, search and write. The ONLY shell command you may run is this one,
  typed exactly as written (no extra arguments, no pipes, no redirection, no `cd`):
  - `py -3.13 -X utf8 g1c_axiom.py`
  Any other command ends the whole run immediately. Do not run a command "to wait"; use the
  tool's own command-status mechanism.
- `import torch` works. Do not add any DLL workaround.
- Start writing code early. The script must: call `torch.set_num_threads(2)`, use float64, fix
  all seeds, use under 2 GB RAM, finish in under 30 minutes, and write its complete stdout to
  `g1c_axiom.log` in addition to printing it. Print progress after every condition. If your
  first timing shows the grid will not fit, cut training steps (not conditions) and say so.
- Report raw numbers. Do not soften, explain away or round off a result that looks bad.
- Reference code (verified by an independent re-run; copy what you need):
  `ref_g1_models.py` (torch `FormP`, `FormS`), `ref_g1b_common.py` (exact contractions,
  `exact_sat_and_means`, `TeeLogger`), `ref_g1b_collapse.py` (the previous experiment: data
  generation, training loop, metrics). Build on them; keep their definitions.

## Why this task exists

The previous experiment (`ref_g1b_collapse.py`) had two flaws. The task was too easy (accuracy
of B on unlabeled entities was already 0.99 without the rule), and its rule was an implication,
which puts no pressure on the embeddings. This task fixes both.

## Common setting (same as the previous experiment unless stated)

K = 3 for A, d = 8, 60 entities, classes {0,1,2} (20 each), features f_x in R^16 =
prototype_class + eps with eps ~ N(0, (s^2 / 16) I), encoder u_x = normalize(W f_x),
A(x1,x2,x3) true iff all three are in class 0, B(x) = sigmoid(v . u_x + c) true iff class 0,
labels: 100 + 100 tuples for A, 2 entities per class for B. Adam, 1500 steps, lr 0.01,
5 seeds. Exact quantifiers only (contraction over all tuples).

## Part 0: check (printed first, one PASS/FAIL line each with the numbers)

For a binary predicate D of Form P and of Form S with random parameters, N = 9, d = 4: the
contraction for mean(D) over all 81 pairs equals brute force. For Form P also print
mean(D) and lambda_max(rho)^2 and check mean(D) <= lambda_max(rho)^2 + 1e-12.

## Part 1: label efficiency with headroom

Rule: for all x1,x2,x3: A(x1,x2,x3) -> B(x1), Reichenbach implication, mean aggregation,
sat = 1 - mean(A) + mean(A * B(x1)). Loss = BCE(A) + BCE(B) + alpha * (1 - sat).
Grid: form of A in {P (chi 4), S (chi 4, q 2, m 2)} x alpha in {0, 1, 10}
x feature noise s in {0.5, 1.0, 1.5, 2.0}.
Report per condition (mean and sample std over seeds): accuracy and AUC of B on the 54
unlabeled entities; recall of B on unlabeled class-0 entities; accuracy of A on 2000 + 2000
held-out tuples; exact sat; mean(A) over all tuples.
Also report, per (form, s), the paired difference over seeds of B accuracy between alpha = 10
and alpha = 0 and between alpha = 1 and alpha = 0: mean, std, and how many of the 5 seeds
improved.

## Part 2: a universal axiom and collapse

Feature noise s = 0.5. Keep A, B, their labels and the rule of Part 1 with alpha = 1. Add a
binary predicate D(x1,x2) with NO labels and the axiom "for all x1,x2: D(x1,x2)", i.e.
satD = mean(D) over all 60^2 pairs by contraction. Loss gets + gamma * (1 - satD).
D has the same form as A: Form P (chi 4), or Form S (chi 4, q 4, m 4).
Grid: form in {P, S} x gamma in {0, 1, 10, 100}.
Report per condition (mean and std over seeds), at the end of training:
- satD; lambda_max(rho); lambda_max(rho)^2 (the upper bound on satD for Form P);
- effective rank of rho, exp(-sum_i l_i ln l_i), at the start and at the end;
- mean pairwise |cosine| between embeddings of different classes, and of the same class;
- accuracy of B on unlabeled entities; accuracy of A on held-out tuples.
Log the effective rank and satD every 100 steps for seed 0 of every condition.

## Deliverables

`g1c_axiom.py`, `g1c_axiom.log`, `results.json`, and `REPORT.md` with:
1. What you implemented and any deviation from this brief (with the reason).
2. The complete, verbatim stdout of the script.
3. One table for Part 1, one for the paired differences, one for Part 2.
4. For each statement write "met" or "not met" with the numbers, nothing more:
   - Part 1: there is a noise level s where Form S at alpha = 0 has B accuracy below 0.9.
   - Part 1: at some such s, Form S with alpha = 1 or 10 improves B accuracy by >= 0.05 on
     average, with at least 4 of 5 seeds improved.
   - Part 1: at no s does alpha = 10 lower the accuracy of A by more than 0.05 (either form).
   - Part 2, Form P: at every gamma, satD <= lambda_max(rho)^2 + 1e-9 in every seed.
   - Part 2, Form P, gamma = 100: effective rank at the end is below 1.5, or satD is below 0.6.
   - Part 2, Form S, gamma = 100: satD >= 0.9 with effective rank at the end within 0.3 of
     its gamma = 0 value and B accuracy within 0.02 of its gamma = 0 value.
5. Anything unfinished or uncertain.
