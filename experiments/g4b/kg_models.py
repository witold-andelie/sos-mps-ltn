"""Form-S / Form-N / n-CP / MLP models for n-ary KG predicates."""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn


def normalize_rows(x: torch.Tensor) -> torch.Tensor:
    return x / torch.linalg.norm(x, dim=-1, keepdim=True).clamp_min(1e-12)


def chi_list_sites(n_sites: int, chi: int) -> list:
    return [1] + [int(chi)] * n_sites


class FormS(nn.Module):
    """Sum-of-squares MPS with per-site physical dimensions.

    Index conventions match ref_g1_models.FormS: after QR, T is (chi_out*q, chi_in*d_k);
    the last site uses the first m*q rows. G = trace(P_m sigma_last) in [0, 1].
    """

    def __init__(self, n_sites: int, d_list: Sequence[int], chi_list, q: int, m: int):
        super().__init__()
        self.n_sites = int(n_sites)
        self.d_list = [int(x) for x in d_list]
        self.chi_list = list(chi_list)
        assert len(self.chi_list) == n_sites + 1 and self.chi_list[0] == 1
        assert len(self.d_list) == n_sites
        self.q = int(q)
        self.m = int(m)
        self.Theta = nn.ParameterList()
        for k in range(n_sites):
            rows = self.chi_list[k + 1] * q
            cols = self.chi_list[k] * self.d_list[k]
            self.Theta.append(
                nn.Parameter(torch.randn(rows, cols) / math.sqrt(max(rows, cols)))
            )

    @property
    def K(self) -> int:
        return self.n_sites

    @property
    def d(self) -> int:
        return self.d_list[-1]

    def get_T_list(self):
        T_list = []
        for k in range(self.n_sites):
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

    def get_T4_list(self, T_list=None):
        if T_list is None:
            T_list = self.get_T_list()
        out = []
        for k in range(self.n_sites):
            chi_in = self.chi_list[k]
            d_k = self.d_list[k]
            if k == self.n_sites - 1:
                Tk = T_list[k][: self.m * self.q, :].reshape(self.m, self.q, chi_in, d_k)
            else:
                chi_out = self.chi_list[k + 1]
                Tk = T_list[k].reshape(chi_out, self.q, chi_in, d_k)
            out.append(Tk)
        return out

    def forward(self, u_list) -> torch.Tensor:
        return self.forward_from_T4(self.get_T4_list(), u_list)

    def forward_from_T4(self, T4s, u_list) -> torch.Tensor:
        B = u_list[0].shape[0]
        device, dtype = u_list[0].device, u_list[0].dtype
        sigma = torch.ones((B, 1, 1), dtype=dtype, device=device)
        n = self.n_sites
        for k in range(n):
            Tk = T4s[k]
            chi_prev = Tk.shape[2]
            out_dim = Tk.shape[0]
            Mk = torch.einsum("ni,kqai->nkqa", u_list[k], Tk).reshape(
                B, out_dim * self.q, chi_prev
            )
            Sk = torch.bmm(Mk, sigma)
            if k == n - 1:
                return (Sk * Mk).sum(dim=(1, 2))
            Sk_r = Sk.view(B, out_dim, self.q * chi_prev)
            Mk_r = Mk.view(B, out_dim, self.q * chi_prev)
            sigma = torch.bmm(Sk_r, Mk_r.transpose(1, 2))
        raise RuntimeError("empty FormS")

    def sigma_after(self, T4s, u_list, upto: int) -> torch.Tensor:
        B = u_list[0].shape[0]
        device, dtype = u_list[0].device, u_list[0].dtype
        sigma = torch.ones((B, 1, 1), dtype=dtype, device=device)
        for k in range(upto):
            sigma = phi_apply(T4s[k], sigma, u_list[k])
        return sigma

    def beta_at(self, T4s, u_list, site: int) -> torch.Tensor:
        B = u_list[0].shape[0]
        device, dtype = u_list[0].device, u_list[0].dtype
        m = T4s[-1].shape[0]
        beta = torch.eye(m, dtype=dtype, device=device).unsqueeze(0).expand(B, m, m).contiguous()
        n = self.n_sites
        if site == n - 1:
            return beta
        for k in range(n - 1, site, -1):
            beta = phi_adj(T4s[k], beta, u_list[k])
        return beta

    def score_all_site_from_T4(self, T4s, u_list, site: int, U_cand: torch.Tensor, chunk: int = 4096):
        sigma = self.sigma_after(T4s, u_list, site)
        beta = self.beta_at(T4s, u_list, site)
        A = quadratic_A(T4s[site], sigma, beta)
        return quadratic_scores(U_cand, A, chunk=chunk)

    def score_all_site(self, u_list, site: int, U_cand: torch.Tensor, chunk: int = 4096):
        return self.score_all_site_from_T4(self.get_T4_list(), u_list, site, U_cand, chunk=chunk)


def phi_apply(T4: torch.Tensor, sigma: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    B = u.shape[0]
    chi_out, q, chi_in, _d = T4.shape
    Mk = torch.einsum("ni,kqai->nkqa", u, T4).reshape(B, chi_out * q, chi_in)
    Sk = torch.bmm(Mk, sigma)
    Sk_r = Sk.view(B, chi_out, q * chi_in)
    Mk_r = Mk.view(B, chi_out, q * chi_in)
    return torch.bmm(Sk_r, Mk_r.transpose(1, 2))


def phi_adj(T4: torch.Tensor, beta: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    M = torch.einsum("kqai,bi->bkqa", T4, u)
    return torch.einsum("bkqa,bkl,blqc->bac", M, beta, M)


def quadratic_A(T4: torch.Tensor, sigma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    X = torch.einsum("oqai,bac->boqci", T4, sigma)
    Y = torch.einsum("boqci,bop->bpqci", X, beta)
    A = torch.einsum("bpqci,pqcj->bij", Y, T4)
    return 0.5 * (A + A.transpose(-1, -2))


def quadratic_scores(U: torch.Tensor, A: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    n_ent = U.shape[0]
    B = A.shape[0]
    out = U.new_empty(B, n_ent)
    for s in range(0, n_ent, chunk):
        Uc = U[s : s + chunk]
        tmp = torch.einsum("nd,bde->bne", Uc, A)
        out[:, s : s + chunk] = (tmp * Uc.unsqueeze(0)).sum(dim=-1)
    return out


class FormN(nn.Module):
    """Non-negative stochastic MPS with per-site physical dimensions."""

    def __init__(self, n_sites: int, d_list: Sequence[int], chi: int):
        super().__init__()
        self.n_sites = int(n_sites)
        self.d_list = [int(x) for x in d_list]
        self.chi = int(chi)
        self.chi_list = [1] + [int(chi)] * n_sites
        self.W = nn.ParameterList()
        for k in range(n_sites):
            c_in, c_out = self.chi_list[k], self.chi_list[k + 1]
            self.W.append(nn.Parameter(torch.randn(c_in, self.d_list[k], c_out) * 0.5))
        self.readout = nn.Parameter(torch.randn(chi))

    def _B(self, k: int) -> torch.Tensor:
        return torch.softmax(self.W[k], dim=-1)

    def forward(self, u_list) -> torch.Tensor:
        B0 = torch.softmax(self.W[0][0], dim=-1)
        v = (u_list[0] * u_list[0]) @ B0
        for k in range(1, self.n_sites):
            Bk = self._B(k)
            phik = u_list[k] * u_list[k]
            Mk = torch.einsum("ni,aib->nab", phik, Bk)
            v = torch.bmm(v.unsqueeze(1), Mk).squeeze(1)
        r = torch.sigmoid(self.readout)
        return (v * r.unsqueeze(0)).sum(dim=-1)

    def score_all_site(self, u_list, site: int, U_cand: torch.Tensor, chunk: int = 4096):
        B = u_list[0].shape[0]
        r = torch.sigmoid(self.readout)
        if site == 0:
            left = None
        else:
            B0 = torch.softmax(self.W[0][0], dim=-1)
            v = (u_list[0] * u_list[0]) @ B0
            for k in range(1, site):
                Bk = self._B(k)
                phik = u_list[k] * u_list[k]
                Mk = torch.einsum("ni,aib->nab", phik, Bk)
                v = torch.bmm(v.unsqueeze(1), Mk).squeeze(1)
            left = v
        right = r.unsqueeze(0).expand(B, -1).contiguous()
        for k in range(self.n_sites - 1, site, -1):
            Bk = self._B(k)
            phik = u_list[k] * u_list[k]
            Mk = torch.einsum("ni,aib->nab", phik, Bk)
            right = torch.bmm(Mk, right.unsqueeze(-1)).squeeze(-1)
        if site == 0:
            B0 = torch.softmax(self.W[0][0], dim=-1)
            A = torch.einsum("ia,ba->bi", B0, right)
        else:
            Bk = self._B(site)
            A = torch.einsum("ba,aid,bd->bi", left, Bk, right)
        n_ent = U_cand.shape[0]
        out = U_cand.new_empty(B, n_ent)
        for s in range(0, n_ent, chunk):
            Uc = U_cand[s : s + chunk]
            phi = Uc * Uc
            out[:, s : s + chunk] = torch.einsum("nd,bd->bn", phi, A)
        return out


class NCP(nn.Module):
    """n-ary CP: score = sum_j w_r[j] prod_k e^{(k)}[j]."""

    def __init__(self, n_ent: int, n_rel: int, K: int, rank: int):
        super().__init__()
        self.K = int(K)
        self.rank = int(rank)
        self.bounded = False
        self.R = nn.Parameter(torch.empty(n_rel, rank))
        self.E = nn.ParameterList([nn.Parameter(torch.empty(n_ent, rank)) for _ in range(K)])
        nn.init.xavier_uniform_(self.R)
        for e in self.E:
            nn.init.xavier_uniform_(e)

    def score_true(self, rel: torch.Tensor, ents: torch.Tensor) -> torch.Tensor:
        v = self.R[rel]
        for k in range(self.K):
            v = v * self.E[k][ents[:, k]]
        return v.sum(dim=-1)

    def score_all_pos(self, rel: torch.Tensor, ents: torch.Tensor, pos: int, chunk: int = 4096) -> torch.Tensor:
        v = self.R[rel]
        for k in range(self.K):
            if k != pos:
                v = v * self.E[k][ents[:, k]]
        return torch.einsum("nr,br->bn", self.E[pos], v)

    def score_all_positions(self, rel, ents, chunk: int = 4096):
        return [self.score_all_pos(rel, ents, pos, chunk=chunk) for pos in range(self.K)]


class MLPPred(nn.Module):
    def __init__(self, n_ent: int, n_rel: int, K: int, d: int, d_r: int, hidden: int = 64):
        super().__init__()
        self.K = int(K)
        self.d = int(d)
        self.d_r = int(d_r)
        self.bounded = True
        self.U = nn.Parameter(normalize_rows(torch.randn(n_ent, d)))
        self.V = nn.Parameter(normalize_rows(torch.randn(n_rel, d_r)))
        self.net = nn.Sequential(
            nn.Linear(d_r + K * d, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def score_true(self, rel, ents) -> torch.Tensor:
        U, V = normalize_rows(self.U), normalize_rows(self.V)
        parts = [V[rel]] + [U[ents[:, k]] for k in range(self.K)]
        x = torch.cat(parts, dim=-1)
        return torch.sigmoid(self.net(x).squeeze(-1))

    def score_all_pos(self, rel, ents, pos: int, chunk: int = 2048) -> torch.Tensor:
        U, V = normalize_rows(self.U), normalize_rows(self.V)
        B = rel.shape[0]
        n_ent = U.shape[0]
        parts = [V[rel]] + [U[ents[:, k]] for k in range(self.K)]
        out = U.new_empty(B, n_ent)
        for s in range(0, n_ent, chunk):
            Uc = U[s : s + chunk]
            n = Uc.shape[0]
            cat = []
            for t, p in enumerate(parts):
                if t == pos + 1:
                    cat.append(Uc.unsqueeze(0).expand(B, n, self.d))
                else:
                    cat.append(p.unsqueeze(1).expand(B, n, p.shape[-1]))
            x = torch.cat(cat, dim=-1)
            logits = self.net(x.reshape(B * n, -1)).reshape(B, n)
            out[:, s : s + chunk] = torch.sigmoid(logits)
        return out

    def score_all_positions(self, rel, ents, chunk: int = 2048):
        return [self.score_all_pos(rel, ents, pos, chunk=chunk) for pos in range(self.K)]


class KGFormS(nn.Module):
    def __init__(self, n_ent, n_rel, K, d, d_r, chi, q, m):
        super().__init__()
        self.K = int(K)
        self.d = int(d)
        self.d_r = int(d_r)
        self.chi = int(chi)
        self.q = int(q)
        self.m = int(m)
        self.bounded = True
        n_sites = K + 1
        d_list = [d_r] + [d] * K
        self.U = nn.Parameter(normalize_rows(torch.randn(n_ent, d)))
        self.V = nn.Parameter(normalize_rows(torch.randn(n_rel, d_r)))
        self.core = FormS(n_sites, d_list, chi_list_sites(n_sites, chi), q, m)

    def unit_UV(self):
        return normalize_rows(self.U), normalize_rows(self.V)

    def u_list(self, rel, ents, U, V):
        return [V[rel]] + [U[ents[:, k]] for k in range(self.K)]

    def score_true(self, rel, ents) -> torch.Tensor:
        U, V = self.unit_UV()
        return self.core.forward(self.u_list(rel, ents, U, V))

    def score_all_pos(self, rel, ents, pos: int, chunk: int = 4096) -> torch.Tensor:
        U, V = self.unit_UV()
        T4s = self.core.get_T4_list()
        u = self.u_list(rel, ents, U, V)
        return self.core.score_all_site_from_T4(T4s, u, site=pos + 1, U_cand=U, chunk=chunk)

    def score_all_positions(self, rel, ents, chunk: int = 4096):
        U, V = self.unit_UV()
        T4s = self.core.get_T4_list()
        u = self.u_list(rel, ents, U, V)
        B = rel.shape[0]
        device, dtype = u[0].device, u[0].dtype
        sigma = torch.ones((B, 1, 1), dtype=dtype, device=device)
        sigmas = [sigma]
        n_sites = self.core.n_sites
        for k in range(n_sites):
            sigma = phi_apply(T4s[k], sigma, u[k])
            sigmas.append(sigma)
        m = T4s[-1].shape[0]
        beta = torch.eye(m, dtype=dtype, device=device).unsqueeze(0).expand(B, m, m).contiguous()
        betas = [None] * n_sites
        betas[n_sites - 1] = beta
        for k in range(n_sites - 1, 0, -1):
            beta = phi_adj(T4s[k], beta, u[k])
            betas[k - 1] = beta
        out = []
        for pos in range(self.K):
            site = pos + 1
            A = quadratic_A(T4s[site], sigmas[site], betas[site])
            out.append(quadratic_scores(U, A, chunk=chunk))
        return out


class KGFormN(nn.Module):
    def __init__(self, n_ent, n_rel, K, d, d_r, chi):
        super().__init__()
        self.K = int(K)
        self.d = int(d)
        self.d_r = int(d_r)
        self.bounded = True
        n_sites = K + 1
        d_list = [d_r] + [d] * K
        self.U = nn.Parameter(normalize_rows(torch.randn(n_ent, d)))
        self.V = nn.Parameter(normalize_rows(torch.randn(n_rel, d_r)))
        self.core = FormN(n_sites, d_list, chi)

    def unit_UV(self):
        return normalize_rows(self.U), normalize_rows(self.V)

    def u_list(self, rel, ents, U, V):
        return [V[rel]] + [U[ents[:, k]] for k in range(self.K)]

    def score_true(self, rel, ents) -> torch.Tensor:
        U, V = self.unit_UV()
        return self.core.forward(self.u_list(rel, ents, U, V))

    def score_all_pos(self, rel, ents, pos: int, chunk: int = 4096) -> torch.Tensor:
        U, V = self.unit_UV()
        u = self.u_list(rel, ents, U, V)
        return self.core.score_all_site(u, site=pos + 1, U_cand=U, chunk=chunk)

    def score_all_positions(self, rel, ents, chunk: int = 4096):
        return [self.score_all_pos(rel, ents, pos, chunk=chunk) for pos in range(self.K)]


class SplitFormS(nn.Module):
    """G = G_left(r, e_1..e_c) * G_right(r, e_{c+1}..e_K)."""

    def __init__(self, n_ent, n_rel, K, d, d_r, chi, q, m, cut: int):
        super().__init__()
        assert 1 <= cut <= K - 1
        self.K = int(K)
        self.cut = int(cut)
        self.d = int(d)
        self.d_r = int(d_r)
        self.bounded = True
        self.U = nn.Parameter(normalize_rows(torch.randn(n_ent, d)))
        self.VL = nn.Parameter(normalize_rows(torch.randn(n_rel, d_r)))
        self.VR = nn.Parameter(normalize_rows(torch.randn(n_rel, d_r)))
        nL = cut + 1
        nR = (K - cut) + 1
        self.left = FormS(nL, [d_r] + [d] * cut, chi_list_sites(nL, chi), q, m)
        self.right = FormS(nR, [d_r] + [d] * (K - cut), chi_list_sites(nR, chi), q, m)

    def unit_UV(self):
        return normalize_rows(self.U), normalize_rows(self.VL), normalize_rows(self.VR)

    def score_true(self, rel, ents) -> torch.Tensor:
        U, VL, VR = self.unit_UV()
        c = self.cut
        uL = [VL[rel]] + [U[ents[:, k]] for k in range(c)]
        uR = [VR[rel]] + [U[ents[:, k]] for k in range(c, self.K)]
        return self.left.forward(uL) * self.right.forward(uR)

    def score_all_pos(self, rel, ents, pos: int, chunk: int = 4096) -> torch.Tensor:
        U, VL, VR = self.unit_UV()
        c = self.cut
        uL = [VL[rel]] + [U[ents[:, k]] for k in range(c)]
        uR = [VR[rel]] + [U[ents[:, k]] for k in range(c, self.K)]
        if pos < c:
            sL = self.left.score_all_site(uL, site=pos + 1, U_cand=U, chunk=chunk)
            gR = self.right.forward(uR)
            return sL * gR.unsqueeze(1)
        sR = self.right.score_all_site(uR, site=pos - c + 1, U_cand=U, chunk=chunk)
        gL = self.left.forward(uL)
        return gL.unsqueeze(1) * sR

    def score_all_positions(self, rel, ents, chunk: int = 4096):
        return [self.score_all_pos(rel, ents, pos, chunk=chunk) for pos in range(self.K)]


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
