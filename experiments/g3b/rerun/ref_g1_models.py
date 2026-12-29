import math
import torch
import torch.nn as nn


def normalize_rows(x: torch.Tensor) -> torch.Tensor:
    return x / torch.linalg.norm(x, dim=-1, keepdim=True).clamp_min(1e-12)


class FormP(nn.Module):
    """Pure-state MPS predicate parameterization: G = a^2 / Z."""

    def __init__(self, K: int, d: int, chi: int):
        super().__init__()
        self.K = K
        self.d = d
        self.chi = chi
        self.chi_list = [1] + [chi] * (K - 1) + [1]
        self.A = nn.ParameterList()
        for k in range(K):
            c_in, c_out = self.chi_list[k], self.chi_list[k + 1]
            param = nn.Parameter(torch.randn(c_in, d, c_out) / math.sqrt(c_in * d))
            self.A.append(param)

    def compute_Z(self) -> torch.Tensor:
        E = torch.ones((1, 1), dtype=self.A[0].dtype, device=self.A[0].device)
        for k in range(self.K):
            Ak = self.A[k]
            EA = torch.einsum("ac,aib->cib", E, Ak)
            E = torch.einsum("cib,cid->bd", EA, Ak)
        return E[0, 0]

    def forward_indexed(self, U_list, idx_list) -> torch.Tensor:
        M0_ent = torch.einsum("ni,aib->nab", U_list[0], self.A[0])
        amp = M0_ent[idx_list[0]]  # (B, 1, chi_1)
        if self.K == 1:
            a = amp.squeeze(-1).squeeze(-1)
        else:
            for k in range(1, self.K - 1):
                Mk_ent = torch.einsum("ni,aib->nab", U_list[k], self.A[k])
                amp = torch.bmm(amp, Mk_ent[idx_list[k]])
            k_last = self.K - 1
            Mk_end = torch.einsum("ni,ai->na", U_list[k_last], self.A[k_last][:, :, 0])
            a = (amp.squeeze(1) * Mk_end[idx_list[k_last]]).sum(dim=-1)
        Z = self.compute_Z().clamp_min(1e-30)
        return (a * a) / Z

    def forward(self, u_list) -> torch.Tensor:
        amp = torch.einsum("ni,aib->nab", u_list[0], self.A[0])
        for k in range(1, self.K):
            Mk = torch.einsum("ni,aib->nab", u_list[k], self.A[k])
            amp = torch.bmm(amp, Mk)
        a = amp.squeeze(-1).squeeze(-1)
        Z = self.compute_Z().clamp_min(1e-30)
        return (a * a) / Z


class FormS(nn.Module):
    """Sum-of-squares predicate with 0 <= E <= I via QR-constrained isometries."""

    def __init__(self, K: int, d: int, chi_list, q: int, m: int):
        super().__init__()
        self.K = K
        self.d = d
        self.chi_list = list(chi_list)
        assert len(self.chi_list) == K + 1 and self.chi_list[0] == 1
        self.q = q
        self.m = m
        self.Theta = nn.ParameterList()
        for k in range(K):
            rows = self.chi_list[k + 1] * q
            cols = self.chi_list[k] * d
            param = nn.Parameter(torch.randn(rows, cols) / math.sqrt(max(rows, cols)))
            self.Theta.append(param)

    def get_T_list(self):
        T_list = []
        for k in range(self.K):
            theta = self.Theta[k]
            rows, cols = theta.shape
            if rows <= cols:
                Q, _ = torch.linalg.qr(theta.T, mode="reduced")
                T_k = Q.T
            else:
                Q, _ = torch.linalg.qr(theta, mode="reduced")
                T_k = Q
            T_list.append(T_k)
        return T_list

    def forward_indexed(self, U_list, idx_list) -> torch.Tensor:
        T_list = self.get_T_list()
        B = idx_list[0].shape[0]
        chi_1 = self.chi_list[1]
        if self.K == 1:
            T0 = T_list[0][: self.m * self.q, :].view(self.m, self.q, self.d)
            M0_ent = torch.einsum("ni,kqi->nkq", U_list[0], T0)
            M0 = M0_ent[idx_list[0]]
            return (M0 * M0).sum(dim=(1, 2))

        T0 = T_list[0].view(chi_1, self.q, self.d)
        M0_ent = torch.einsum("ni,kqi->nkq", U_list[0], T0)
        sigma_0_ent = torch.bmm(M0_ent, M0_ent.transpose(1, 2))
        sigma = sigma_0_ent[idx_list[0]]

        for k in range(1, self.K):
            chi_prev = self.chi_list[k]
            chi_next = self.chi_list[k + 1]
            if k == self.K - 1:
                Tk = T_list[k][: self.m * self.q, :].view(self.m, self.q, chi_prev, self.d)
                Mk_ent = torch.einsum("ni,kqai->nkqa", U_list[k], Tk).reshape(
                    U_list[k].shape[0], self.m * self.q, chi_prev
                )
                Ek_ent = torch.bmm(Mk_ent.transpose(1, 2), Mk_ent)
                return (sigma * Ek_ent[idx_list[k]]).sum(dim=(1, 2))
            Tk = T_list[k].view(chi_next, self.q, chi_prev, self.d)
            Mk_ent = torch.einsum("ni,kqai->nkqa", U_list[k], Tk)
            Mk = Mk_ent[idx_list[k]].reshape(B, chi_next * self.q, chi_prev)
            Sk = torch.bmm(Mk, sigma)
            Sk_r = Sk.view(B, chi_next, self.q * chi_prev)
            Mk_r = Mk.view(B, chi_next, self.q * chi_prev)
            sigma = torch.bmm(Sk_r, Mk_r.transpose(1, 2))

    def forward(self, u_list) -> torch.Tensor:
        T_list = self.get_T_list()
        B = u_list[0].shape[0]
        chi_1 = self.chi_list[1]
        if self.K == 1:
            T0 = T_list[0][: self.m * self.q, :].view(self.m, self.q, self.d)
            M0 = torch.einsum("ni,kqi->nkq", u_list[0], T0)
            return (M0 * M0).sum(dim=(1, 2))

        T0 = T_list[0].view(chi_1, self.q, self.d)
        M0 = torch.einsum("ni,kqi->nkq", u_list[0], T0)
        sigma = torch.bmm(M0, M0.transpose(1, 2))

        for k in range(1, self.K):
            chi_prev = self.chi_list[k]
            chi_next = self.chi_list[k + 1]
            if k == self.K - 1:
                out_dim = self.m
                Tk = T_list[k][: self.m * self.q, :].view(self.m, self.q, chi_prev, self.d)
            else:
                out_dim = chi_next
                Tk = T_list[k].view(chi_next, self.q, chi_prev, self.d)

            Mk = torch.einsum("ni,kqai->nkqa", u_list[k], Tk).reshape(B, out_dim * self.q, chi_prev)
            Sk = torch.bmm(Mk, sigma)
            if k == self.K - 1:
                return (Sk * Mk).sum(dim=(1, 2))
            Sk_r = Sk.view(B, out_dim, self.q * chi_prev)
            Mk_r = Mk.view(B, out_dim, self.q * chi_prev)
            sigma = torch.bmm(Sk_r, Mk_r.transpose(1, 2))

    def forward_literal(self, u_list) -> torch.Tensor:
        """Unoptimized literal kron + partial trace density propagation for verification."""
        T_list = self.get_T_list()
        B = u_list[0].shape[0]
        sigma = torch.ones((B, 1, 1), dtype=u_list[0].dtype, device=u_list[0].device)
        for k in range(self.K):
            uk = u_list[k]
            uuT = torch.bmm(uk.unsqueeze(2), uk.unsqueeze(1))  # (B, d, d)
            chi_prev = self.chi_list[k]
            chi_next = self.chi_list[k + 1]
            # Batched Kronecker product: (B, chi_prev, d, chi_prev, d) -> (B, chi_prev*d, chi_prev*d)
            X = torch.einsum("bac,bij->baicj", sigma, uuT).reshape(
                B, chi_prev * self.d, chi_prev * self.d
            )
            Tk = T_list[k]
            Y = Tk @ X @ Tk.T  # (B, chi_next*q, chi_next*q)
            Y_r = Y.view(B, chi_next, self.q, chi_next, self.q)
            sigma = torch.einsum("bkqlq->bkl", Y_r)
        return torch.diagonal(sigma, dim1=-2, dim2=-1)[:, : self.m].sum(dim=-1)


class FormN(nn.Module):
    """Monotone non-negative stochastic MPS predicate."""

    def __init__(self, K: int, d: int, chi: int):
        super().__init__()
        self.K = K
        self.d = d
        self.chi = chi
        self.chi_list = [1] + [chi] * K
        self.W = nn.ParameterList()
        for k in range(K):
            c_in, c_out = self.chi_list[k], self.chi_list[k + 1]
            self.W.append(nn.Parameter(torch.randn(c_in, d, c_out) * 0.5))
        self.readout = nn.Parameter(torch.randn(chi))

    def forward_indexed(self, U_list, idx_list) -> torch.Tensor:
        B0 = torch.softmax(self.W[0][0], dim=-1)  # (d, chi_1)
        phi0_ent = U_list[0] * U_list[0]
        v = (phi0_ent @ B0)[idx_list[0]]  # (B, chi_1)
        r = torch.sigmoid(self.readout)
        if self.K == 1:
            return (v * r.unsqueeze(0)).sum(dim=-1)
        for k in range(1, self.K - 1):
            Bk = torch.softmax(self.W[k], dim=-1)
            phik_ent = U_list[k] * U_list[k]
            Mk_ent = torch.einsum("ni,aib->nab", phik_ent, Bk)
            Mk = Mk_ent[idx_list[k]]
            v = torch.bmm(v.unsqueeze(1), Mk).squeeze(1)
        k_last = self.K - 1
        Bk_last = torch.softmax(self.W[k_last], dim=-1)
        phik_last = U_list[k_last] * U_list[k_last]
        ek_last = torch.einsum("ni,aib,b->na", phik_last, Bk_last, r)
        return (v * ek_last[idx_list[k_last]]).sum(dim=-1)

    def forward(self, u_list) -> torch.Tensor:
        B0 = torch.softmax(self.W[0][0], dim=-1)
        phi0 = u_list[0] * u_list[0]
        v = phi0 @ B0
        for k in range(1, self.K):
            Bk = torch.softmax(self.W[k], dim=-1)
            phik = u_list[k] * u_list[k]
            Mk = torch.einsum("ni,aib->nab", phik, Bk)
            v = torch.bmm(v.unsqueeze(1), Mk).squeeze(1)
        r = torch.sigmoid(self.readout)
        return (v * r.unsqueeze(0)).sum(dim=-1)


class FormM(nn.Module):
    """Reference MLP with two hidden layers of 64 ReLU units."""

    def __init__(self, K: int, d: int):
        super().__init__()
        self.K = K
        self.d = d
        self.net = nn.Sequential(
            nn.Linear(K * d, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward_indexed(self, U_list, idx_list) -> torch.Tensor:
        x = torch.cat([U_list[k][idx_list[k]] for k in range(self.K)], dim=-1)
        return self.net(x).squeeze(-1)

    def forward(self, u_list) -> torch.Tensor:
        x = torch.cat(u_list, dim=-1)
        return self.net(x).squeeze(-1)
