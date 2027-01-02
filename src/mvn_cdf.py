from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint


__all__ = ["mvn_cdf"]

# Upper bound on (covariances * points * samples) processed at once.
_CHUNK_ELEMENTS = 2**20


def mvn_cdf(x: Tensor, cov: Tensor, n_samples: int, seed: int) -> Tensor:
    """Compute P(w <= x) for w ~ N(0, cov).

    Args:
        x: Evaluation points with shape (*batch, B, K).
        cov: Covariances with shape (*batch, K, K), each shared by B points.
        n_samples: Number of quasi-random points, used only for K >= 3.
        seed: Scrambling seed of the quasi-random points, used only for K >= 3.

    Returns:
        Probabilities with shape (*batch, B).
    """
    dim = x.shape[-1]
    if cov.shape != (*x.shape[:-2], dim, dim):
        raise ValueError(f"Incompatible shapes: x={tuple(x.shape)}, cov={tuple(cov.shape)}.")
    if dim == 0:
        return x.new_ones(x.shape[:-1])

    std = cov.diagonal(dim1=-2, dim2=-1).sqrt()
    limits = (x / std.unsqueeze(-2)).flatten(0, -3) if x.ndim > 2 else (x / std)[None]
    if dim == 1:
        return torch.special.ndtr(limits).reshape(x.shape[:-1])

    corr = (cov / (std.unsqueeze(-1) * std.unsqueeze(-2))).reshape(-1, dim, dim)
    if dim == 2:
        return _bivariate_cdf(limits, corr[:, 0, 1]).reshape(x.shape[:-1])
    return _genz_cdf(limits, corr, n_samples, seed).reshape(x.shape[:-1])


@lru_cache(maxsize=None)
def _unit_gauss_legendre(n_nodes: int) -> tuple[Tensor, Tensor]:
    """Return the nodes and weights on [0, 1]."""
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    return torch.from_numpy((nodes + 1) / 2), torch.from_numpy(weights / 2)


def _bivariate_cdf(limits: Tensor, rho: Tensor) -> Tensor:
    """Compute the standard bivariate normal CDF for limits (N, B, 2) and rho (N,)."""
    HIGH_CORRELATION = 0.925  # Switching point used by Genz (2004).
    STD_LIMIT = 37.0  # ndtr is 0 or 1 in float64 beyond it, and exp(hk / 2) cannot overflow.
    MAX_RHO = 1 - 1e-15
    # Genz's formulas are for upper tails: P(w <= x) = P(w >= -x).
    h, k = (-limits.clamp(-STD_LIMIT, STD_LIMIT)).unbind(-1)
    rho = rho.clamp(-MAX_RHO, MAX_RHO)
    is_high = rho.detach().abs() >= HIGH_CORRELATION
    low, high = (~is_high).nonzero()[:, 0], is_high.nonzero()[:, 0]
    if len(high) == 0:
        return _bivariate_tail_low_rho(h, k, rho)
    low_tail = _bivariate_tail_low_rho(h[low], k[low], rho[low])
    high_tail = _bivariate_tail_high_rho(h[high], k[high], rho[high])
    return torch.cat([low_tail, high_tail])[torch.cat([low, high]).argsort()]


def _bivariate_tail_low_rho(h: Tensor, k: Tensor, rho: Tensor) -> Tensor:
    """Integrate the density over the angle asin(correlation) from 0 to asin(rho)."""
    N_NODES = 20
    nodes, weights = _unit_gauss_legendre(N_NODES)
    angle = rho.asin().unsqueeze(-1)
    sin = (angle * nodes).sin().unsqueeze(-2)
    product, half_sq_norm = (h * k).unsqueeze(-1), ((h**2 + k**2) / 2).unsqueeze(-1)
    integrand = ((sin * product - half_sq_norm) / (1 - sin**2)).exp()
    independent = torch.special.ndtr(-h) * torch.special.ndtr(-k)
    return independent + angle * (integrand @ weights) / (2 * math.pi)


def _bivariate_tail_high_rho(h: Tensor, k: Tensor, rho: Tensor) -> Tensor:
    """Apply the |rho| ~ 1 branch of Genz's `bvnu`.

    The integral is taken from |rho| to 1 after subtracting a Taylor expansion, whose integral is
    analytic, from the nearly singular integrand.
    """
    N_NODES = 20
    rho = rho.unsqueeze(-1)
    sign = torch.where(rho > 0, 1.0, -1.0).to(rho)
    k = sign * k
    hk, gap = h * k, (h - k).abs()
    var = (1 - rho) * (1 + rho)
    c, d, std, gap_sq = (4 - hk) / 8, (12 - hk) / 80, var.sqrt(), gap**2
    expansion = (1 - c * (gap_sq - var) * (1 - d * gap_sq) / 3 + c * d * var**2) * (
        std * (-(gap_sq / var + hk) / 2).exp()
    ) - (1 - c * gap_sq * (1 - d * gap_sq) / 3) * (
        (-hk / 2).exp() * math.sqrt(2 * math.pi) * torch.special.ndtr(-gap / std) * gap
    )

    nodes, weights = _unit_gauss_legendre(N_NODES)
    sq = (std.unsqueeze(-1) * nodes) ** 2
    root = (1 - sq).sqrt()
    hk, c, d = hk.unsqueeze(-1), c.unsqueeze(-1), d.unsqueeze(-1)
    remainder = 1 + c * sq * (1 + 5 * d * sq) - (-hk / 2 * sq / (1 + root) ** 2).exp() / root
    integral = std * (((-(gap_sq.unsqueeze(-1) / sq + hk) / 2).exp() * remainder) @ weights)
    correction = (integral - expansion) / (2 * math.pi)

    # The kinks at h = k cancel out; maximum and abs both use the symmetric subgradient there.
    diff = torch.special.ndtr(k) - torch.special.ndtr(h)
    singular = torch.where(
        rho > 0, torch.special.ndtr(-torch.maximum(h, k)), (diff + diff.abs()) / 2
    )
    return singular + sign * correction


@lru_cache(maxsize=None)
def _sobol_points(dim: int, n_samples: int, seed: int) -> Tensor:
    engine = torch.quasirandom.SobolEngine(dim, scramble=True, seed=seed)
    return engine.draw(n_samples, dtype=torch.float64).T.contiguous()


def _genz_cdf(limits: Tensor, corr: Tensor, n_samples: int, seed: int) -> Tensor:
    """Estimate the CDF for limits (N, B, K) and corr (N, K, K) with Genz's estimator."""
    JITTER = 1e-12  # Absorbs the rounding errors of the conditioning in ill-conditioned cases.
    dim = limits.shape[-1]
    chol = torch.linalg.cholesky(corr + JITTER * torch.eye(dim).to(corr))
    points = _sobol_points(dim - 1, n_samples, seed)
    chunk_size = max(1, _CHUNK_ELEMENTS // (limits.shape[1] * n_samples))
    if len(limits) <= chunk_size:
        return _genz_cdf_chunk(limits, chol, points)
    # Without checkpointing, autograd would keep the intermediates of all the chunks alive.
    chunks = [
        checkpoint(_genz_cdf_chunk, *chunk, points, use_reentrant=False, preserve_rng_state=False)
        for chunk in zip(limits.split(chunk_size), chol.split(chunk_size))
    ]
    return torch.cat(chunks)


def _genz_cdf_chunk(limits: Tensor, chol: Tensor, points: Tensor) -> Tensor:
    # ndtri and its gradient explode at 0 and 1. A tiny probability makes the sample negligible.
    EPS = 1e-15
    n_covs, n_points, dim = limits.shape
    limits = (limits / chol.diagonal(dim1=-2, dim2=-1).unsqueeze(-2)).unsqueeze(-1)
    coefs = chol / chol.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)

    prob = torch.special.ndtr(limits[:, :, 0])
    total = prob
    normals: list[Tensor] = []
    for i in range(1, dim):
        normal = torch.special.ndtri((prob * points[i - 1]).clamp(EPS, 1 - EPS))
        normals.append(normal.reshape(n_covs, 1, -1))
        shift = (coefs[:, i : i + 1, :i] @ torch.cat(normals, dim=1)).reshape(normal.shape)
        prob = torch.special.ndtr(limits[:, :, i] - shift)
        total = total * prob
    return total.mean(dim=-1)
