"""Matrix-product truth functions and exact sums over structured sets of groundings.

A function t of a K-tuple (x_1, ..., x_K) has a matrix-product form of dimensions (D_1, ..., D_K) when
    t(x) = l^T M_K(x_K) ... M_2(x_2) M_1(x_1),      M_1(x) in R^{D_1 x 1},  M_k(x) in R^{D_k x D_{k-1}},  l in R^{D_K}.
Here every position k ranges over a finite domain, so M_k is stored as a tensor of shape (N_k, D_k, D_{k-1}).

Operations (all exact): scaling, sum (direct sum of the blocks), product (Kronecker product), integer power.
Sums over groundings:
    cartesian_sum : all tuples of X_1 x ... x X_K                      (site maps are summed first)
    chain_sum     : all tuples with (x_k, x_{k+1}) in a relation R      (forward recursion; graph or temporal walks)
    chain_marginals: the sums restricted to tuples with x_k = e, for every k and e  (forward and backward recursion)
Everything is written for clarity on small domains; the large-graph code is in clause_walks.py and in the aml_*.py scripts.
"""
from __future__ import annotations

import torch


class MP:
    """Matrix-product form: list of site tensors M[k] of shape (N_k, D_k, D_{k-1}) and a readout l of shape (D_K,)."""

    def __init__(self, M, l):
        self.M, self.l = list(M), l
        assert self.M[0].shape[2] == 1 and self.M[-1].shape[1] == l.shape[0]

    @property
    def K(self):
        return len(self.M)

    @property
    def dims(self):
        return [m.shape[1] for m in self.M]

    # ---- constructors
    @staticmethod
    def constant(c, Ns, dtype=torch.float64):
        M = [torch.ones(N, 1, 1, dtype=dtype) for N in Ns]
        return MP(M, torch.as_tensor([c], dtype=dtype))

    @staticmethod
    def unary(f, k, Ns):
        """Truth function f(x_k) given by its vector of values f (length N_k); dimension 1."""
        M = [torch.ones(N, 1, 1, dtype=f.dtype) for N in Ns]
        M[k] = f.reshape(-1, 1, 1)
        return MP(M, torch.ones(1, dtype=f.dtype))

    @staticmethod
    def form_s(T4, U, m):
        """Form S. T4[k]: (chi_k, q, chi_{k-1}, d); U[k]: (N_k, d); readout = trace over the first m bond directions."""
        M = []
        for Tk, Uk in zip(T4, U):
            Kr = torch.einsum("bqai,ni->nqba", Tk, Uk)                      # Kraus operators K^(kappa)(u): (N, q, chi, chi')
            n, q, b, a = Kr.shape
            M.append(torch.einsum("nqba,nqdc->nbdac", Kr, Kr).reshape(n, b * b, a * a))
        chi = T4[-1].shape[0]
        P = torch.zeros(chi, chi, dtype=U[0].dtype)
        P[range(m), range(m)] = 1.0
        return MP(M, P.reshape(-1))

    @staticmethod
    def nonneg(W, U):
        """A plain matrix-product function (no squaring): W[k]: (chi_k, chi_{k-1}, d) contracted with U[k] ** 2."""
        M = [torch.einsum("bai,ni->nba", Wk, Uk ** 2) for Wk, Uk in zip(W, U)]
        return MP(M, torch.ones(M[-1].shape[1], dtype=U[0].dtype) / M[-1].shape[1])

    @staticmethod
    def automaton(step, start, accept, Ns, n_states, dtype=torch.float64):
        """Indicator of the tuples accepted by a deterministic automaton. step(k, x, s) -> next state."""
        M = []
        for k, N in enumerate(Ns):
            if k == 0:
                A = torch.zeros(N, n_states, 1, dtype=dtype)
                for x in range(N):
                    A[x, step(0, x, start), 0] = 1.0
            else:
                A = torch.zeros(N, n_states, n_states, dtype=dtype)
                for x in range(N):
                    for s in range(n_states):
                        A[x, step(k, x, s), s] = 1.0
            M.append(A)
        l = torch.zeros(n_states, dtype=dtype)
        l[list(accept)] = 1.0
        return MP(M, l)

    # ---- algebra
    def scale(self, c):
        return MP(self.M, c * self.l)

    def __add__(self, other):
        M = []
        for k, (A, B) in enumerate(zip(self.M, other.M)):
            n = A.shape[0]
            if k == 0:
                M.append(torch.cat([A, B], dim=1))
            else:
                top = torch.cat([A, torch.zeros(n, A.shape[1], B.shape[2], dtype=A.dtype)], dim=2)
                bot = torch.cat([torch.zeros(n, B.shape[1], A.shape[2], dtype=A.dtype), B], dim=2)
                M.append(torch.cat([top, bot], dim=1))
        return MP(M, torch.cat([self.l, other.l]))

    def __mul__(self, other):
        M = [torch.einsum("nab,ncd->nacbd", A, B).reshape(A.shape[0], A.shape[1] * B.shape[1], A.shape[2] * B.shape[2])
             for A, B in zip(self.M, other.M)]
        return MP(M, torch.einsum("a,b->ab", self.l, other.l).reshape(-1))

    def power(self, j):
        out = self
        for _ in range(j - 1):
            out = out * self
        return out

    def reweight(self, w):
        """Multiply by prod_k w[k](x_k); the dimensions do not change."""
        return MP([M * wk.reshape(-1, 1, 1) for M, wk in zip(self.M, w)], self.l)

    # ---- evaluation
    def value(self, x):
        v = torch.ones(1, dtype=self.l.dtype)
        for k, xk in enumerate(x):
            v = self.M[k][xk] @ v
        return self.l @ v


def cartesian_sum(f: MP):
    v = torch.ones(1, dtype=f.l.dtype)
    for M in f.M:
        v = M.sum(dim=0) @ v
    return f.l @ v


def chain_sum(f: MP, R):
    """Sum of f over all (x_1, ..., x_K) with R[x_k, x_{k+1}] = 1; R is a 0/1 matrix (row precedes column)."""
    return (_forward(f, R)[-1] @ f.l).sum()


def _forward(f: MP, R):
    v = [f.M[0][:, :, 0]]                                                    # (N, D_1)
    for M in f.M[1:]:
        v.append(torch.einsum("nab,nb->na", M, R.T @ v[-1]))                 # sum over predecessors, then the site map
    return v


def chain_marginals(f: MP, R):
    """Matrix (K, N): entry (k, e) is the sum of f over the chains with x_k = e."""
    v = _forward(f, R)
    K, N = f.K, f.M[0].shape[0]
    b = f.l.expand(N, -1)                                                    # covector at position K
    out = [None] * K
    out[K - 1] = (v[K - 1] * b).sum(dim=1)
    for k in range(K - 1, 0, -1):
        b = R @ torch.einsum("nab,na->nb", f.M[k], b)                        # site map transposed, then sum over successors
        out[k - 1] = (v[k - 1] * b).sum(dim=1)
    return torch.stack(out)
