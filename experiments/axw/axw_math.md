# Guarded p = 2 walk axioms on the AML training graph (editor's derivation, 2026-11-16)

## Domain
G_train = the first n_train = 3,047,007 edges of `prep/aml.npz` (edges are sorted by time; the split is the
one of `g4a2_common.load_aml_npz`). W = all temporal 3-walks of G_train with window D = 1,440 minutes
(`aml_walks.TemporalWalkIndex`, K = 3); N_w = |W| = 27,440,166 (coordinator count).
Edge labels y(e) in {0, 1} (laundering). Guard: S = { w in W : at least one edge of w has y = 1 }
(|S| = 40,376 by the coordinator's count, |S| / N_w = 1.47e-3); M = W \ S.

## Predicate
P(w) = G_S(u_{e1}, u_{e2}, u_{e3}) with u_e = normalize(encoder(x_e)): the encoder (feat -> 32 ReLU -> 8,
L2 normalized) and the Form S predicate W (d = 8, chi = [1, 4, 4, 4], q = 2, m = 2) of
`g4a2_common.WalkClassifier` (its head is not used). x_e = the edge features of `load_aml_npz`.

## Axioms (guarded, p = 2 = the LTN default p-mean error)
  A1 = forall w in S: P(w)       truth 1 - sqrt(r1 + eps),  r1 = (1/|S|) sum_{w in S} (1 - G(w))^2
  A2 = forall w in M: not P(w)   truth 1 - sqrt(r2 + eps),  r2 = (1/|M|) sum_{w in M} G(w)^2
  Sat = (A1 + A2) / 2,  loss = 1 - Sat,  eps = 1e-9.

## Exact evaluation (differentiable)
Let Z = sum_{w in W} G(w) (p = 1 recursion, `aml_walks.forward_backward`) and Z2 = sum_{w in W} G(w)^2
(two-copy recursion, `p2_walks.forward_p2`). S is small: enumerate it once as an explicit list of
edge-index triples (all walks of W that contain a laundering edge; e.g. for every laundering edge e and
every position k, all walks with e at position k, then de-duplicate) and evaluate G on it directly
(`FormS.forward_indexed`). Then, with s1 = sum_S G, s2 = sum_S G^2:
  r1 = (|S| - 2 s1 + s2) / |S|
  r2 = (Z2 - s2) / (N_w - |S|)
Only Z2 needs the full-graph two-copy recursion; Z is not needed for r1, r2 (keep it as a check:
Z - s1 = sum_M G).

## Sampled plug-in estimators (LTN mini-batch practice)
- uniform-masked: B walks drawn uniformly from W (draw the first edge e with probability c_1(e) / N_w,
  where c_1(e) is the number of walks starting at e from `count_walks`, then a uniform walk with e at
  position 1, e.g. with `g4a2_common.WalkSampler` restricted to position 1, or an equivalent exact
  sampler); r1_hat over the drawn walks in S, r2_hat over those in M; an axiom with no drawn walk is
  dropped from that step's loss (loss = 1 - mean of the axiom truths present).
- stratified: B/2 walks uniformly from the enumerated S, B/2 uniformly from M (uniform from W, reject
  walks in S).
