from __future__ import annotations

from functools import lru_cache
import itertools

import torch
from torch import Tensor

from src.orthant_moment import orthant_moment


__all__ = ["compute_signed_vertices", "qcehvi_analytic"]


def compute_signed_vertices(box_lower: Tensor, box_upper: Tensor) -> tuple[Tensor, Tensor]:
    """Collect the finite vertices of hyperboxes with their signs summed over identical vertices.

    Args:
        box_lower: Lower bounds with shape (H, M), which may include -inf.
        box_upper: Finite upper bounds with shape (H, M).

    Returns:
        Unique vertices with shape (B, M) and their non-zero weights with shape (B,).
    """
    n_objectives = box_lower.shape[-1]
    is_lower = torch.cartesian_prod(*[torch.tensor([False, True])] * n_objectives)
    is_lower = is_lower.reshape(-1, 1, n_objectives)
    vertices = torch.where(is_lower, box_lower, box_upper)
    signs = (1 - 2 * (is_lower.sum(dim=-1) % 2)).to(box_upper).expand(vertices.shape[:-1])
    is_finite = vertices.isfinite().all(dim=-1)
    unique, inverse = vertices[is_finite].unique(dim=0, return_inverse=True)
    weights = unique.new_zeros(len(unique)).index_add(0, inverse, signs[is_finite])
    return unique[weights != 0], weights[weights != 0]


def qcehvi_analytic(
    mean: Tensor,
    cov: Tensor,
    vertices: Tensor,
    weights: Tensor,
    n_objectives: int,
    n_cdf_samples: int = 1024,
    cdf_seed: int = 0,
) -> Tensor:
    """Compute qCEHVI for minimization by thm:qehvi and cor:qcehvi.

    Args:
        mean: Posterior means with shape (*batch, Q, M + L), where the first M are objectives.
        cov: Posterior covariances with shape (*batch, Q(M + L), Q(M + L)) in the flattening order
            of mean.
        vertices: Vertices with shape (B, M) from `compute_signed_vertices`.
        weights: Weights with shape (B,) from `compute_signed_vertices`.
        n_objectives: Number of objectives M.
        n_cdf_samples: Number of quasi-random points for each Gaussian CDF with dimension >= 3.
        cdf_seed: Seed for the quasi-random points.

    Returns:
        Acquisition function values with shape (*batch,).
    """
    n_candidates, n_outputs = mean.shape[-2:]
    flat_dim = n_candidates * n_outputs
    if cov.shape != (*mean.shape[:-2], flat_dim, flat_dim):
        raise ValueError(f"Incompatible shapes: mean={tuple(mean.shape)}, cov={tuple(cov.shape)}.")

    flat_mean, flat_cov = mean.reshape(-1, flat_dim), cov.reshape(-1, flat_dim, flat_dim)
    value = mean.new_zeros(len(flat_mean))
    for size in range(1, n_candidates + 1):
        transforms = _build_transforms(n_candidates, n_objectives, n_outputs, size)
        z_dim = transforms.shape[-2]
        z_cov = transforms @ flat_cov[:, None] @ transforms.mT  # (N, T, K, K)
        z_cov = (z_cov + z_cov.mT) / 2
        offsets = torch.nn.functional.pad(vertices, (0, z_dim - n_objectives))
        z_mean = offsets - torch.einsum("tkd,nd->ntk", transforms, flat_mean).unsqueeze(-2)
        moments = orthant_moment(
            z_mean.flatten(0, 1), z_cov.flatten(0, 1), n_objectives, n_cdf_samples, cdf_seed
        )
        sign = (-1) ** (size + 1)
        value = value + sign * (moments @ weights).reshape(len(value), -1).sum(dim=-1)
    return value.reshape(mean.shape[:-2])


@lru_cache(maxsize=None)
def _build_transforms(n_candidates: int, n_objectives: int, n_outputs: int, size: int) -> Tensor:
    """Build A with shape (T, K, Q(M + L)) in z = d - A y for all pairs of a subset and q^star.

    The rows are ordered as b_m - f_m^{(q_m^star)}, f_m^{(q_m^star)} - f_m^{(q)}, and -g_l^{(q)}.
    """
    subsets = torch.tensor(list(itertools.combinations(range(n_candidates), size)))
    positions = torch.tensor(list(itertools.product(range(size), repeat=n_objectives)))
    # others[p] lists the positions in a subset except for p.
    others = torch.tensor([[p for p in range(size) if p != star] for star in range(size)]).long()
    n_terms, objectives = len(subsets) * len(positions), torch.arange(n_objectives)

    flat_dim = n_candidates * n_outputs
    one_hot = torch.eye(flat_dim, dtype=torch.float64).reshape(n_candidates, n_outputs, flat_dim)
    best = one_hot[subsets[:, positions], objectives]  # (n_subsets, size**M, M, flat_dim)
    rest = one_hot[subsets[:, others[positions]], objectives[:, None]]
    constraints = one_hot[subsets][:, None, :, n_objectives:].expand(
        -1, len(positions), -1, -1, -1
    )
    return torch.cat(
        [
            best.reshape(n_terms, n_objectives, flat_dim),
            (rest - best.unsqueeze(-2)).reshape(n_terms, n_objectives * (size - 1), flat_dim),
            constraints.reshape(n_terms, size * (n_outputs - n_objectives), flat_dim),
        ],
        dim=1,
    )
