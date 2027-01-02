from __future__ import annotations

from functools import lru_cache
import itertools
import math
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from src.mvn_cdf import mvn_cdf


__all__ = ["orthant_moment"]


class _Level(NamedTuple):
    """Index tables of all the conditioning sets C with the same size c."""

    parent: Tensor  # (nC,): index of C minus its largest element in the previous level.
    coord: Tensor  # (nC,): largest element of C.
    remaining: Tensor  # (nC, K - c): elements not in C.
    child: Tensor  # (nC, K): index of C | {k} in the next level, 0 (unused) if k is in C.


def orthant_moment(
    mean: Tensor, cov: Tensor, n_active: int, n_cdf_samples: int, cdf_seed: int
) -> Tensor:
    """Compute E[1[z >= 0] * prod_{m < n_active} z_m] for z ~ N(mean, cov) by eq:recursion.

    Args:
        mean: Means with shape (T, B, K).
        cov: Positive definite covariances with shape (T, K, K), each shared by B means.
        n_active: Number of the leading coordinates in the product.
        n_cdf_samples: Number of quasi-random points for each Gaussian CDF.
        cdf_seed: Seed for the Gaussian CDF.

    Returns:
        Orthant moments with shape (T, B).
    """
    dim = mean.shape[-1]
    if not 0 <= n_active <= dim:
        raise ValueError(f"n_active must be in [0, {dim}], but got {n_active}.")

    levels = _build_levels(dim, n_active)
    params = [(mean.unsqueeze(0), cov.unsqueeze(0))]
    for level in levels[1:]:
        params.append(_condition(*params[-1], level))
    # moments[mask][c] is Psi_{M'} for all the conditioning sets with size c, where M' is the bit
    # set of mask. It is zero if M' and C overlap because of the zeroed means and covariances.
    moments = {
        0: [
            _conditional_cdf(*param, level, n_cdf_samples, cdf_seed)
            for param, level in zip(params, levels)
        ]
    }
    densities = [_marginal_densities(*param) for param in params[:-1]]
    for mask in sorted(range(1, 2**n_active), key=int.bit_count):
        moments[mask] = [
            _apply_recurrence(*params[c], densities[c], levels[c].child, moments, mask, c)
            for c in range(n_active - mask.bit_count() + 1)
        ]
    return moments[2**n_active - 1][0][0]


@lru_cache(maxsize=None)
def _build_levels(dim: int, n_active: int) -> list[_Level]:
    subsets = [list(itertools.combinations(range(dim), c)) for c in range(n_active + 2)]
    index = {subset: i for level in subsets for i, subset in enumerate(level)}
    return [
        _Level(
            parent=torch.tensor([index[s[:-1]] for s in level]),
            coord=torch.tensor([s[-1] if s else 0 for s in level]),
            remaining=torch.from_numpy(
                np.array([np.setdiff1d(range(dim), s) for s in level], dtype=np.int64)
            ),
            child=torch.tensor(
                [
                    [index.get(tuple(sorted({*s, k})), 0) * (k not in s) for k in range(dim)]
                    for s in level
                ]
            ),
        )
        for level in subsets[:-1]
    ]


def _condition(mean: Tensor, cov: Tensor, level: _Level) -> tuple[Tensor, Tensor]:
    """Condition the parents on z_coord = 0 and zero out the conditioned coordinates."""
    parent, coord = level.parent, level.coord
    dim = mean.shape[-1]
    column = cov[parent, :, :, coord]  # (nC, T, K)
    var = column.gather(-1, coord[:, None, None].expand(-1, column.shape[1], 1))
    gain = column / var
    keep = torch.zeros(len(coord), dim).to(mean).scatter(1, level.remaining, 1.0)[:, None, None]
    child_mean = mean[parent] - mean[parent, :, :, coord].unsqueeze(-1) * gain.unsqueeze(-2)
    child_cov = cov[parent] - gain.unsqueeze(-1) * column.unsqueeze(-2)
    return child_mean * keep, child_cov * keep * keep.mT


def _conditional_cdf(
    mean: Tensor, cov: Tensor, level: _Level, n_cdf_samples: int, cdf_seed: int
) -> Tensor:
    columns = level.remaining[:, None, None, :]
    sub_cov = cov.take_along_dim(columns, dim=-1).take_along_dim(columns.mT, dim=-2)
    return mvn_cdf(mean.take_along_dim(columns, dim=-1), sub_cov, n_cdf_samples, cdf_seed)


def _marginal_densities(mean: Tensor, cov: Tensor) -> Tensor:
    """Return phi(mean_k; cov_kk) with shape (nC, T, B, K)."""
    var = cov.diagonal(dim1=-2, dim2=-1)
    safe_var = torch.where(var > 0, var, 1.0).unsqueeze(-2)
    return (-(mean**2) / (2 * safe_var)).exp() / (2 * math.pi * safe_var).sqrt()


def _apply_recurrence(
    mean: Tensor,
    cov: Tensor,
    density: Tensor,
    child: Tensor,
    moments: dict[int, list[Tensor]],
    mask: int,
    c: int,
) -> Tensor:
    """Compute moments[mask][c] by eq:recursion with m being the lowest bit of mask."""
    active = [m for m in range(mask.bit_length()) if mask >> m & 1]
    m, others = active[0], active[1:]
    rest = mask ^ (1 << m)
    result = mean[..., m] * moments[rest][c]
    for other in others:
        result = result + cov[:, :, m, other, None] * moments[rest ^ (1 << other)][c]

    outside = torch.ones(mean.shape[-1]).to(mean)
    outside[others] = 0.0
    conditioned = moments[rest][c + 1][child]  # (nC, K, T, B)
    return result + torch.einsum(
        "ctk,ctbk,cktb->ctb", cov[:, :, m] * outside, density, conditioned
    )
