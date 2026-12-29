"""(a) Two free variables: the quantified formula need not have a small matrix-product form.
Atoms: A(x_i) with (1-A)^p = i/N, A'(z_j) with (1-A')^p = j/N, crisp B on y in {1,2}.
phi = (B(y) -> A(x)) and (not B(y) -> A'(z)), product connectives.  Violation of forall_p y. phi = ((i+j)/(2N))^(1/p).
(b) A sampled value can be right in every batch while the sampled gradient is not: constant Y, gradient on one grounding only."""
import itertools
import numpy as np, mpmath as mp
mp.mp.dps = 120
for p in (1, 2, 3, 6):
    for N in (4, 8, 16):
        a = [1 - (mp.mpf(i) / N) ** (mp.mpf(1) / p) for i in range(1, N + 1)]
        V = mp.matrix(N, N)
        for i, j in itertools.product(range(N), range(N)):
            s = mp.mpf(0)
            for b in (0, 1):
                left = 1 - b + b * a[i]; right = 1 - (1 - b) + (1 - b) * a[j]      # Reichenbach implications
                s += (1 - left * right) ** p
            V[i, j] = (s / 2) ** (mp.mpf(1) / p)
            assert abs(V[i, j] - (mp.mpf(i + j + 2) / (2 * N)) ** (mp.mpf(1) / p)) < mp.mpf(10) ** -100
        ev = mp.eigsy(V, eigvals_only=True); m = max(abs(e) for e in ev)
        print(f'p={p} N={N}: rank {sum(abs(e) > m * mp.mpf(10) ** -90 for e in ev)}, positive eigenvalues {sum(e > m * mp.mpf(10) ** -90 for e in ev)}')
M, B, p = 100_000, 1000, 2
v, g = 0.5, np.zeros(M); g[0] = 1.0                      # violation 0.5 everywhere, derivative only at grounding 0
exact = (v ** p) ** (1 / p - 1) * np.mean(v ** (p - 1) * g)
rng = np.random.default_rng(0)
hit = np.array([np.mean(rng.integers(0, M, B) == 0) for _ in range(20000)])
est = (v ** p) ** (1 / p - 1) * v ** (p - 1) * hit
print(f'constant violation: s_eff = 1, value exact in every batch; gradient: exact {exact:.1e}, mean of batches {est.mean():.1e}, batches with gradient zero {np.mean(est == 0):.3f}, relative sd {est.std() / exact:.1f}')
