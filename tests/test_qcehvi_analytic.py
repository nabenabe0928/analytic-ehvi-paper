from __future__ import annotations

import itertools

import numpy as np
from optuna._hypervolume import get_non_dominated_box_bounds
import pytest
import torch

from src.qcehvi_analytic import compute_signed_vertices
from src.qcehvi_analytic import qcehvi_analytic


_FRONTS = {
    2: np.array([[0.0, 1.0], [0.4, 0.5], [1.0, 0.0]]),
    3: np.array([[0.0, 1.0, 0.5], [1.0, 0.0, 1.0]]),
}


def _boxes(n_objectives: int) -> tuple[np.ndarray, np.ndarray]:
    return get_non_dominated_box_bounds(_FRONTS[n_objectives], np.full(n_objectives, 2.0))


def _vertices(n_objectives: int) -> tuple[torch.Tensor, torch.Tensor]:
    lower, upper = _boxes(n_objectives)
    return compute_signed_vertices(torch.from_numpy(lower), torch.from_numpy(upper))


def _posterior(dim: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    factor = rng.standard_normal((dim, dim + 2)) / np.sqrt(dim + 2)
    return rng.uniform(-0.3, 0.8, dim), factor @ factor.T


def _monte_carlo(
    mean: np.ndarray, cov: np.ndarray, n_objectives: int, n_candidates: int, n_samples: int
) -> tuple[float, float]:
    lower, upper = _boxes(n_objectives)
    rng = np.random.default_rng(1)
    noise = rng.standard_normal((n_samples, len(mean)))
    y = (mean + noise @ np.linalg.cholesky(cov).T).reshape(n_samples, n_candidates, -1)
    feasible = np.all(y[..., n_objectives:] <= 0, axis=-1)
    hvi = np.zeros(n_samples)
    for size in range(1, n_candidates + 1):
        for subset in map(list, itertools.combinations(range(n_candidates), size)):
            worst = y[:, subset, :n_objectives].max(axis=1)[:, None]
            volume = np.clip(upper - np.maximum(worst, lower), 0, None).prod(axis=-1).sum(axis=-1)
            hvi += (-1) ** (size + 1) * volume * feasible[:, subset].all(axis=1)
    return hvi.mean(), hvi.std() / np.sqrt(n_samples)


@pytest.mark.parametrize(
    ("n_objectives", "n_constraints", "n_candidates"),
    [(2, 0, 1), (2, 1, 1), (2, 0, 2), (2, 1, 2), (3, 0, 1)],
)
def test_matches_monte_carlo(n_objectives: int, n_constraints: int, n_candidates: int) -> None:
    n_outputs = n_objectives + n_constraints
    mean, cov = _posterior(n_candidates * n_outputs, seed=3)
    expected, stderr = _monte_carlo(mean, cov, n_objectives, n_candidates, n_samples=500_000)
    actual = qcehvi_analytic(
        torch.from_numpy(mean).reshape(n_candidates, n_outputs),
        torch.from_numpy(cov),
        *_vertices(n_objectives),
        n_objectives,
        n_cdf_samples=4096,
    )
    print(f"analytic={actual.item():.6f} mc={expected:.6f} stderr={stderr:.1e}")
    assert abs(actual.item() - expected) < 4 * stderr


def test_batch_shape() -> None:
    mean, cov = _posterior(6, seed=0)
    shifts = torch.linspace(-0.5, 0.5, 6, dtype=torch.float64).reshape(2, 3, 1, 1)
    means = torch.from_numpy(mean).reshape(2, 3) + shifts
    covs = torch.from_numpy(cov).expand(2, 3, 6, 6)
    batched = qcehvi_analytic(means, covs, *_vertices(2), 2, n_cdf_samples=128)
    assert batched.shape == (2, 3)
    single = qcehvi_analytic(means[1, 0], covs[1, 0], *_vertices(2), 2, n_cdf_samples=128)
    torch.testing.assert_close(batched[1, 0], single)


def test_signed_vertices_of_single_point_front() -> None:
    lower, upper = get_non_dominated_box_bounds(np.array([[1.0, 1.0]]), np.array([2.0, 2.0]))
    vertices, weights = compute_signed_vertices(torch.from_numpy(lower), torch.from_numpy(upper))
    # The dominated unit square is removed from the quadrant below the reference point.
    signed = {tuple(v): w for v, w in zip(vertices.tolist(), weights.tolist())}
    assert signed == {(1.0, 2.0): 1.0, (2.0, 1.0): 1.0, (1.0, 1.0): -1.0}


def test_gradient_matches_finite_differences() -> None:
    mean_np, cov_np = _posterior(6, seed=3)
    mean = torch.from_numpy(mean_np).reshape(2, 3).requires_grad_()
    cov = torch.from_numpy(cov_np).requires_grad_()
    value = qcehvi_analytic(mean, cov, *_vertices(2), 2, n_cdf_samples=256)
    grad_mean, grad_cov = torch.autograd.grad(value, (mean, cov))

    step = 1e-5
    eye = torch.eye(6, dtype=torch.float64)
    mean_steps = step * torch.cat([eye, torch.zeros(36, 6, dtype=torch.float64)])
    cov_basis = (eye[:, None, :, None] * eye[None, :, None, :]).reshape(36, 6, 6)
    cov_basis = 0.5 * (cov_basis + cov_basis.mT)
    cov_steps = step * torch.cat([torch.zeros(6, 6, 6, dtype=torch.float64), cov_basis])
    upper, lower = (
        qcehvi_analytic(
            mean.detach() + sign * mean_steps.reshape(-1, 2, 3),
            cov.detach() + sign * cov_steps,
            *_vertices(2),
            2,
            n_cdf_samples=256,
        )
        for sign in (1, -1)
    )
    numerical = (upper - lower) / (2 * step)
    symmetric_grad = 0.5 * (grad_cov + grad_cov.mT)
    torch.testing.assert_close(grad_mean.flatten(), numerical[:6], rtol=0, atol=1e-6)
    torch.testing.assert_close(symmetric_grad.flatten(), numerical[6:], rtol=0, atol=1e-6)
