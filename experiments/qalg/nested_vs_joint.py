"""Joint (tuple) vs nested p-mean quantification.

Cartesian product: forall_p over all pairs (joint) equals forall_p x forall_p y (nested) for power means.
Walk domain (relativized): the joint quantifier over the walk set W weights every walk equally; the nested relativized
quantifier forall_p e1 [has a successor] forall_p e2 [e1 < e2] weights each walk by 1/(number of successors of its
first edge) and differs in general."""
import numpy as np

rng = np.random.default_rng(7)


def forall(v, p):
    v = np.asarray(v, dtype=float)
    return 1 - np.mean((1 - v) ** p) ** (1 / p)


for p in (1, 2):
    V = rng.random((6, 9))
    joint = forall(V.ravel(), p)
    nested = forall([forall(V[i], p) for i in range(V.shape[0])], p)
    print(f"Cartesian p={p}: joint {joint:.12f} nested {nested:.12f} |diff| {abs(joint - nested):.1e}")

# walk domain: first edges a, b; a has 1 successor, b has 3 successors
succ = {"a": ["x"], "b": ["y", "z", "w"]}
truth = {("a", "x"): 0.1, ("b", "y"): 0.9, ("b", "z"): 0.9, ("b", "w"): 0.9}
for p in (1, 2):
    joint = forall(list(truth.values()), p)
    nested = forall([forall([truth[(e1, e2)] for e2 in succ[e1]], p) for e1 in succ], p)
    print(f"Walks p={p}: joint {joint:.6f} nested {nested:.6f} |diff| {abs(joint - nested):.3f}")
