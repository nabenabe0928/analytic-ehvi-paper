from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal
import torch

from src.mvn_cdf import mvn_cdf


_N_SAMPLES = 4096
_SEED = 0


def _random_cov(dim: int, seed: int) -> torch.Tensor:
    factor = np.random.default_rng(seed).standard_normal((dim, dim + 2))
    return torch.from_numpy(factor @ factor.T / (dim + 2))


def _random_points(n_points: int, dim: int, seed: int) -> torch.Tensor:
    return torch.from_numpy(np.random.default_rng(seed).uniform(-1.0, 2.0, (n_points, dim)))


@pytest.mark.parametrize(("dim", "atol"), [(1, 1e-12), (2, 1e-10), (3, 1e-3), (5, 1e-3)])
def test_matches_scipy(dim: int, atol: float) -> None:
    x, cov = _random_points(7, dim, seed=1), _random_cov(dim, seed=2)
    expected = multivariate_normal(np.zeros(dim), cov.numpy()).cdf(x.numpy())
    actual = mvn_cdf(x, cov, _N_SAMPLES, _SEED)
    np.testing.assert_allclose(actual.numpy(), expected, atol=atol)


@pytest.mark.parametrize("rho", [-0.999999, -0.95, -0.5, 0.0, 0.5, 0.92, 0.93, 0.95, 0.999999])
def test_bivariate_correlations(rho: float) -> None:
    # Near-tied limits (+-0.3) are the hard case for quadrature at |rho| close to 1.
    x = torch.tensor([[0.3, 0.3], [0.3, 0.301], [0.3, -0.3], [-1.0, 2.0]], dtype=torch.float64)
    cov = torch.tensor([[1.0, rho], [rho, 1.0]], dtype=torch.float64)
    expected = multivariate_normal(np.zeros(2), cov.numpy()).cdf(x.numpy())
    np.testing.assert_allclose(mvn_cdf(x, cov, 1, _SEED).numpy(), expected, atol=1e-10)


@pytest.mark.parametrize("dim", [0, 1, 2, 3])
def test_batch_shapes(dim: int) -> None:
    x = torch.stack([_random_points(4, dim, seed=s) for s in range(6)]).reshape(2, 3, 4, dim)
    cov = torch.stack([_random_cov(dim, seed=s) for s in range(6)]).reshape(2, 3, dim, dim)
    batched = mvn_cdf(x, cov, 64, _SEED)
    assert batched.shape == (2, 3, 4)
    torch.testing.assert_close(batched[1, 2], mvn_cdf(x[1, 2], cov[1, 2], 64, _SEED))


@pytest.mark.parametrize(("dim", "rho"), [(2, 0.5), (2, 0.95), (2, -0.95), (3, 0.5)])
def test_gradient_matches_finite_differences(dim: int, rho: float) -> None:
    x = _random_points(2, dim, seed=3).requires_grad_()
    cov = torch.eye(dim, dtype=torch.float64)
    cov[0, 1] = cov[1, 0] = rho
    cov.requires_grad_()
    direction_x, direction_cov = _random_points(2, dim, seed=4), _random_cov(dim, seed=5)
    grad_x, grad_cov = torch.autograd.grad(mvn_cdf(x, cov, 256, _SEED).sum(), (x, cov))
    actual = (grad_x * direction_x).sum() + (grad_cov * direction_cov).sum()

    step = 1e-5
    upper, lower = (
        mvn_cdf(x + h * direction_x, cov + h * direction_cov, 256, _SEED).sum()
        for h in (step, -step)
    )
    assert actual.item() == pytest.approx(((upper - lower) / (2 * step)).item(), abs=1e-7)
