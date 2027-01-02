from __future__ import annotations

from functools import lru_cache

from optuna._gp.qmc import sample_from_normal_sobol
import torch


__all__ = ["draw_base_samples", "qcehvi_sampling"]

# Max number of elements of the (batch, sample, subset, box, objective) tensor per chunk.
_ELEMENT_BUDGET = 2**24


def draw_base_samples(n_samples: int, dim: int, seed: int, method: str) -> torch.Tensor:
    """Draw standard normal samples (n_samples, dim) by ``method``, either "mc" or "qmc"."""
    if method == "mc":
        generator = torch.Generator().manual_seed(seed)
        return torch.randn(n_samples, dim, generator=generator, dtype=torch.float64)
    if method == "qmc":
        return sample_from_normal_sobol(dim, n_samples, seed)
    raise ValueError(f"method must be 'mc' or 'qmc', but got {method!r}.")


@lru_cache(maxsize=None)
def _subset_indices(q: int, size: int) -> torch.Tensor:
    return torch.combinations(torch.arange(q), r=size)  # (C(q, size), size)


def _feasibility(constraints: torch.Tensor, eta: float | None) -> torch.Tensor:
    if eta is None:
        indicators = (constraints <= 0).to(constraints.dtype)
    else:
        indicators = torch.sigmoid(-constraints / eta)
    return indicators.prod(dim=-1)


def _hvi(
    objectives: torch.Tensor,  # (*batch, S, Q, M)
    feasibility: torch.Tensor,  # (*batch, S, Q)
    box_lower: torch.Tensor,
    box_upper: torch.Tensor,
) -> torch.Tensor:  # (*batch, S)
    q = objectives.shape[-2]
    total = objectives.new_zeros(objectives.shape[:-2])
    for size in range(1, q + 1):
        indices = _subset_indices(q, size).to(objectives.device)
        # The intersection of the dominated regions is dominated by the element-wise max.
        corners = objectives[..., indices, :].amax(dim=-2)  # (*batch, S, C, M)
        sides = torch.relu(box_upper - torch.maximum(box_lower, corners.unsqueeze(-2)))
        volumes = sides.prod(dim=-1).sum(dim=-1)  # (*batch, S, C)
        weights = feasibility[..., indices].prod(dim=-1)
        total = total + (-1) ** (size + 1) * (weights * volumes).sum(dim=-1)
    return total


def qcehvi_sampling(
    mean: torch.Tensor,
    cov: torch.Tensor,
    box_lower: torch.Tensor,
    box_upper: torch.Tensor,
    base_samples: torch.Tensor,
    eta: float | None = None,
) -> torch.Tensor:
    """Estimate qCEHVI (*batch,) from a joint Gaussian posterior by (quasi-)Monte Carlo.

    Takes mean (*batch, Q, M+L), cov (*batch, Q(M+L), Q(M+L)), box bounds (H, M), and
    base_samples (S, Q(M+L)). ``eta=None`` uses hard feasibility indicators, otherwise they are
    relaxed to ``sigmoid(-g / eta)``.
    """
    q, n_outputs = mean.shape[-2:]
    n_boxes, n_objectives = box_lower.shape
    chol = torch.linalg.cholesky(cov)
    flat_mean = mean.flatten(-2).unsqueeze(-2)
    max_subsets = max(len(_subset_indices(q, size)) for size in range(1, q + 1))
    elements_per_sample = mean.shape[:-2].numel() * max_subsets * n_boxes * n_objectives
    chunk_size = max(1, _ELEMENT_BUDGET // elements_per_sample)

    total = mean.new_zeros(mean.shape[:-2])
    for z in base_samples.split(chunk_size):
        samples = (flat_mean + z @ chol.mT).unflatten(-1, (q, n_outputs))
        feasibility = _feasibility(samples[..., n_objectives:], eta)
        hvi = _hvi(samples[..., :n_objectives], feasibility, box_lower, box_upper)
        total = total + hvi.sum(dim=-1)
    return total / len(base_samples)
