"""Exact-contraction MPS: Born (G-MPS), non-negative (N-MPS), discriminative (D-MPS).

Tensors A[i] have shape (chi_left, d_i, chi_right) with chi_left=1 at the
first site and chi_right=1 at the last site.

G-MPS: p(s) = |psi(s)|^2 / Z,  Z = sum_s |psi(s)|^2  (exact double-layer).
N-MPS: p(s) = psi(s) / Z with A[i] >= 0,  Z = sum_s psi(s)  (exact all-ones).
D-MPS: scalar contraction of one-hot (slice) inputs with an output site of
physical dimension 1; trained with MSE, no partition function.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _chi_pair(n: int, i: int, chi: int) -> tuple[int, int]:
    cl = 1 if i == 0 else chi
    cr = 1 if i == n - 1 else chi
    return cl, cr


def make_dims(n_x: int, d_x: int, d_y: int, y_site: int) -> list[int]:
    dims = [d_x] * n_x
    dims.insert(y_site, d_y)
    return dims


class MPSCore(nn.Module):
    """Unconstrained or non-negative MPS with exact Z."""

    def __init__(
        self,
        dims: Sequence[int],
        chi: int,
        kind: str,
        y_site: int,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if kind not in ("born", "nn", "disc"):
            raise ValueError(kind)
        self.dims = list(dims)
        self.n = len(self.dims)
        self.chi = int(chi)
        self.kind = kind
        self.y_site = int(y_site)
        self.param_dtype = dtype
        raw = []
        for i, d in enumerate(self.dims):
            cl, cr = _chi_pair(self.n, i, chi)
            t = torch.empty(cl, d, cr, dtype=dtype)
            raw.append(nn.Parameter(t))
        self.raw = nn.ParameterList(raw)
        self.reset_parameters()
        # Discriminative affine readout. Unused for generative models.
        # Bias starts near the mean capped RUL of FD001 windows (~80).
        self.bias = nn.Parameter(torch.tensor(80.0, dtype=dtype))
        self.scale = nn.Parameter(torch.tensor(5.0, dtype=dtype))

    def reset_parameters(self) -> None:
        chi = self.chi
        for i, p in enumerate(self.raw):
            cl, d, cr = p.shape
            with torch.no_grad():
                p.zero_()
                if self.kind == "disc":
                    # Isometric-ish: identity on the bond for every physical
                    # slice, plus small noise, so 84-site contractions stay O(1).
                    p.zero_()
                    k = min(cl, cr)
                    eye = torch.eye(k, dtype=p.dtype, device=p.device) / math.sqrt(max(d, 1))
                    for s in range(d):
                        p[:k, s, :k] = eye
                    p.add_(torch.randn_like(p) * (0.05 / math.sqrt(max(chi, 1))))
                    continue
                # Near-product: put a vector on the (0,:,0) slice, tiny noise elsewhere.
                vec = torch.randn(d, dtype=p.dtype) * (0.4 / math.sqrt(d))
                p[0, :, 0] = vec
                noise = 0.02 / math.sqrt(max(chi, 1))
                p.add_(torch.randn_like(p) * noise)
                if self.kind == "nn":
                    # Unconstrained raw; positivity via softplus in tensors().
                    # Shift so softplus is order 0.3.
                    p.mul_(0.5)
                    p.add_(0.2)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def tensors(self) -> list[torch.Tensor]:
        if self.kind == "nn":
            return [F.softplus(p) + 1e-6 for p in self.raw]
        return list(self.raw)

    def log_psi(self, s: torch.Tensor) -> torch.Tensor:
        """log|psi(s)| for a batch of configurations s: (B, N) int64."""
        A = self.tensors()
        v = A[0][0, s[:, 0], :]  # (B, chi)
        logp = torch.log(v.norm(dim=-1).clamp_min(1e-30))
        v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        for i in range(1, self.n):
            sl = s[:, i]
            # A[i][:, sl, :] -> (chiL, B, chiR)
            v = torch.einsum("bi,ibj->bj", v, A[i][:, sl, :])
            nrm = v.norm(dim=-1).clamp_min(1e-30)
            logp = logp + torch.log(nrm)
            v = v / nrm.unsqueeze(-1)
        # last bond is 1; residual sign/magnitude already in nrm
        return logp

    def psi_signed(self, s: torch.Tensor) -> torch.Tensor:
        """psi(s) (can be negative for born/disc). s: (B, N)."""
        A = self.tensors()
        v = A[0][0, s[:, 0], :]
        for i in range(1, self.n):
            v = torch.einsum("bi,ibj->bj", v, A[i][:, s[:, i], :])
        return v.squeeze(-1)

    def log_z(self) -> torch.Tensor:
        A = self.tensors()
        if self.kind == "born":
            return _log_z_born(A)
        if self.kind == "nn":
            return _log_z_nn(A)
        raise RuntimeError("D-MPS has no Z")

    def joint_nll(self, s: torch.Tensor) -> torch.Tensor:
        """Per-sample -log p(s). s: (B, N)."""
        lp = self.log_psi(s)
        lz = self.log_z()
        if self.kind == "born":
            return -(2.0 * lp - lz)
        if self.kind == "nn":
            return -(lp - lz)
        raise RuntimeError("D-MPS has no joint")

    def _left_right(self, x: torch.Tensor):
        """Unit left/right vectors at y_site plus log-norms. x: (B, n-1)."""
        A = self.tensors()
        y = self.y_site
        B = x.shape[0]
        logL = x.new_zeros((B,))
        if y == 0:
            L = A[0].new_ones((B, 1))
        else:
            L = A[0][0, x[:, 0], :]
            nrm = L.norm(dim=-1).clamp_min(1e-30)
            logL = logL + torch.log(nrm)
            L = L / nrm.unsqueeze(-1)
            for i in range(1, y):
                L = torch.einsum("bi,ibj->bj", L, A[i][:, x[:, i], :])
                nrm = L.norm(dim=-1).clamp_min(1e-30)
                logL = logL + torch.log(nrm)
                L = L / nrm.unsqueeze(-1)
        logR = x.new_zeros((B,))
        if y == self.n - 1:
            R = A[-1].new_ones((B, 1))
        else:
            # x[:, -1] is site n-1 (y is not last in this branch).
            # A[-1][:, s, 0] is (chi, B); transpose to (B, chi).
            R = A[-1][:, x[:, -1], 0].transpose(0, 1).contiguous()
            nrm = R.norm(dim=-1).clamp_min(1e-30)
            logR = logR + torch.log(nrm)
            R = R / nrm.unsqueeze(-1)
            for site in range(self.n - 2, y, -1):
                col = site - 1  # site > y, so x column is site-1
                R = torch.einsum("bj,ibj->bi", R, A[site][:, x[:, col], :])
                nrm = R.norm(dim=-1).clamp_min(1e-30)
                logR = logR + torch.log(nrm)
                R = R / nrm.unsqueeze(-1)
        return L, R, A[y], logL, logR

    def amplitudes_y(self, x: torch.Tensor) -> torch.Tensor:
        """psi(x, y) for all y. x: (B, n-1) -> (B, d_y)."""
        L, R, Ay, logL, logR = self._left_right(x)
        unit = torch.einsum("bi,iky,by->bk", L, Ay, R)
        scale = torch.exp(logL + logR).unsqueeze(-1)
        return unit * scale

    def log_amplitudes_y(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(log|psi(x,y)|, sign)  both (B, d_y)."""
        L, R, Ay, logL, logR = self._left_right(x)
        unit = torch.einsum("bi,iky,by->bk", L, Ay, R)
        logabs = torch.log(unit.abs().clamp_min(1e-30)) + logL.unsqueeze(-1) + logR.unsqueeze(-1)
        return logabs, unit.sign()

    def cond_probs(self, x: torch.Tensor) -> torch.Tensor:
        logabs, _ = self.log_amplitudes_y(x)
        if self.kind == "born":
            log_un = 2.0 * logabs
        elif self.kind == "nn":
            log_un = logabs  # psi >= 0
        else:
            raise RuntimeError("D-MPS has no conditional")
        return torch.softmax(log_un, dim=-1)

    def disc_predict(self, x: torch.Tensor) -> torch.Tensor:
        """Scalar MPS contraction of unit environments + affine readout.

        Left/right vectors are renormalised per site, so the contraction is
        O(1) and gradients reach every tensor. Magnitude of the raw
        contraction is absorbed into `scale` (otherwise 84 sites underflow).
        """
        L, R, Ay, _, _ = self._left_right(x)
        unit = torch.einsum("bi,iky,by->bk", L, Ay, R).squeeze(-1)
        return self.scale * unit + self.bias

    def disc_predict_feat(self, phi: torch.Tensor) -> torch.Tensor:
        """Continuous local-feature MPS regressor.

        phi: (B, n-1, d) with d = physical dim of each x-site (output site
        has physical dim 1 and is not given a feature). Same left/right
        renormalisation as the discrete case.
        """
        A = self.tensors()
        y = self.y_site
        B = phi.shape[0]
        dloc = phi.shape[-1]
        logL = phi.new_zeros((B,))
        if y == 0:
            L = A[0].new_ones((B, 1))
        else:
            # A[0]: (1, d, chi)
            L = torch.einsum("bd,idr->br", phi[:, 0], A[0])
            nrm = L.norm(dim=-1).clamp_min(1e-30)
            logL = logL + torch.log(nrm)
            L = L / nrm.unsqueeze(-1)
            for i in range(1, y):
                L = torch.einsum("bi,ids,bd->bs", L, A[i], phi[:, i])
                nrm = L.norm(dim=-1).clamp_min(1e-30)
                logL = logL + torch.log(nrm)
                L = L / nrm.unsqueeze(-1)
        logR = phi.new_zeros((B,))
        if y == self.n - 1:
            R = A[-1].new_ones((B, 1))
        else:
            R = torch.einsum("bd,ldr->bl", phi[:, -1], A[-1])
            nrm = R.norm(dim=-1).clamp_min(1e-30)
            logR = logR + torch.log(nrm)
            R = R / nrm.unsqueeze(-1)
            for site in range(self.n - 2, y, -1):
                col = site - 1
                R = torch.einsum("br,idr,bd->bi", R, A[site], phi[:, col])
                nrm = R.norm(dim=-1).clamp_min(1e-30)
                logR = logR + torch.log(nrm)
                R = R / nrm.unsqueeze(-1)
        Ay = A[y]
        unit = torch.einsum("bi,iky,by->bk", L, Ay, R).squeeze(-1)
        return self.scale * unit + self.bias


def local_feature_map(x01: torch.Tensor) -> torch.Tensor:
    """phi(x) = [1-x, x] for x in [0,1]. x01: (B, n_x) -> (B, n_x, 2)."""
    x = x01.clamp(0.0, 1.0)
    return torch.stack((1.0 - x, x), dim=-1)


def _log_z_born(A: list[torch.Tensor]) -> torch.Tensor:
    """log sum_s |psi(s)|^2 via left environment, with per-site rescaling."""
    E = A[0].new_ones((1, 1))
    logz = A[0].new_zeros(())
    for tensor in A:
        E = torch.einsum("ab,asx,bsy->xy", E, tensor, tensor)
        nrm = E.norm().clamp_min(1e-30)
        E = E / nrm
        logz = logz + torch.log(nrm)
    val = E.reshape(())
    logz = logz + torch.log(val.abs().clamp_min(1e-30))
    return logz


def _log_z_nn(A: list[torch.Tensor]) -> torch.Tensor:
    """log sum_s psi(s) by contracting each physical index with all-ones."""
    v = A[0].sum(dim=1).reshape(-1)  # (chi,)
    logz = v.new_zeros(())
    nrm = v.norm().clamp_min(1e-30)
    v = v / nrm
    logz = logz + torch.log(nrm)
    for tensor in A[1:]:
        v = torch.einsum("i,isj->j", v, tensor)
        nrm = v.norm().clamp_min(1e-30)
        v = v / nrm
        logz = logz + torch.log(nrm)
    val = v.reshape(())
    logz = logz + torch.log(val.abs().clamp_min(1e-30))
    return logz


def insert_y(x: torch.Tensor, y: torch.Tensor, y_site: int) -> torch.Tensor:
    """x: (B, n-1), y: (B,) -> full (B, n) with y at y_site."""
    return torch.cat([x[:, :y_site], y.view(-1, 1), x[:, y_site:]], dim=1)


def central_80_cover(probs: torch.Tensor, true_bin: torch.Tensor) -> torch.Tensor:
    """True bin lies in the central 80% of the discrete conditional.

    lo = smallest k with cdf[k] >= 0.10, hi = smallest k with cdf[k] >= 0.90.
    """
    cdf = probs.cumsum(dim=-1)
    # first index where cdf >= q
    lo = (cdf >= 0.10).float().argmax(dim=-1)
    hi = (cdf >= 0.90).float().argmax(dim=-1)
    return (true_bin >= lo) & (true_bin <= hi)
