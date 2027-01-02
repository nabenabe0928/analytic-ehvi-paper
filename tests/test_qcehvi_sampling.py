from __future__ import annotations

import numpy as np
from optuna._hypervolume import compute_hypervolume
import pytest
import torch

from src.box_decomposition import compute_box_bounds
import src.qcehvi_sampling as qcehvi_module
from src.qcehvi_sampling import draw_base_samples
from src.qcehvi_sampling import qcehvi_sampling


def _make_problem(
    n_objectives: int, n_constraints: int, q: int
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    gen = torch.Generator().manual_seed(0)
    n_outputs = n_objectives + n_constraints
    dim = q * n_outputs
    mean = 0.5 * torch.rand(q, n_outputs, generator=gen, dtype=torch.float64)
    mean[:, n_objectives:] -= 0.25
    root = torch.randn(dim, dim, generator=gen, dtype=torch.float64)
    cov = 0.1 * (root @ root.T / dim + 0.1 * torch.eye(dim, dtype=torch.float64))
    front = torch.rand(6, n_objectives, generator=gen, dtype=torch.float64).numpy()
    return mean, cov, front, np.full(n_objectives, 1.2)


def _bounds(front: np.ndarray, ref: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    return compute_box_bounds(torch.from_numpy(front), None, torch.from_numpy(ref))


def _brute_force(
    mean: torch.Tensor, cov: torch.Tensor, z: torch.Tensor, front: np.ndarray, ref: np.ndarray
) -> float:
    n_objectives = len(ref)
    ys = mean.numpy().ravel() + z.numpy() @ np.linalg.cholesky(cov.numpy()).T
    base = compute_hypervolume(front, ref)
    total = 0.0
    for y in ys.reshape(len(z), *mean.shape):
        feasible = np.all(y[:, n_objectives:] <= 0, axis=1)
        points = y[feasible, :n_objectives]
        points = points[np.all(points < ref, axis=1)]
        total += compute_hypervolume(np.vstack([front, points]), ref) - base
    return total / len(z)


@pytest.mark.parametrize("method", ["mc", "qmc"])
def test_draw_base_samples(method: str) -> None:
    samples = draw_base_samples(8, 3, seed=1, method=method)

    assert samples.shape == (8, 3)
    assert samples.dtype == torch.float64
    assert torch.equal(samples, draw_base_samples(8, 3, seed=1, method=method))
    assert not torch.equal(samples, draw_base_samples(8, 3, seed=2, method=method))


def test_draw_base_samples_unknown_method() -> None:
    with pytest.raises(ValueError):
        draw_base_samples(8, 3, seed=1, method="foo")


@pytest.mark.parametrize("n_objectives,n_constraints,q", [(2, 0, 1), (2, 1, 2), (3, 1, 2)])
def test_matches_brute_force(n_objectives: int, n_constraints: int, q: int) -> None:
    mean, cov, front, ref = _make_problem(n_objectives, n_constraints, q)
    z = draw_base_samples(256, mean.numel(), seed=0, method="mc")

    value = qcehvi_sampling(mean, cov, *_bounds(front, ref), z)

    expected = _brute_force(mean, cov, z, front, ref)
    assert expected > 0
    assert value.item() == pytest.approx(expected, abs=1e-9)


def test_mc_and_qmc_agree() -> None:
    mean, cov, front, ref = _make_problem(2, 1, 2)
    bounds = _bounds(front, ref)

    values = [
        qcehvi_sampling(
            mean, cov, *bounds, draw_base_samples(2**15, mean.numel(), 0, method)
        ).item()
        for method in ["mc", "qmc"]
    ]

    assert values[0] == pytest.approx(values[1], rel=0.03)


def test_batched_and_chunked(monkeypatch: pytest.MonkeyPatch) -> None:
    mean, cov, front, ref = _make_problem(2, 1, 2)
    bounds = _bounds(front, ref)
    z = draw_base_samples(64, mean.numel(), seed=0, method="qmc")
    shifts = torch.linspace(-0.1, 0.1, 6, dtype=torch.float64).reshape(2, 3, 1, 1)
    means = mean + shifts
    covs = cov.expand(2, 3, *cov.shape)
    expected = torch.stack([qcehvi_sampling(m, cov, *bounds, z) for m in means.flatten(0, 1)])

    monkeypatch.setattr(qcehvi_module, "_ELEMENT_BUDGET", 500)
    values = qcehvi_sampling(means, covs, *bounds, z)

    assert values.shape == (2, 3)
    torch.testing.assert_close(values.flatten(), expected)


@pytest.mark.parametrize("eta", [None, 0.1])
def test_constraint_gradient(eta: float | None) -> None:
    mean, cov, front, ref = _make_problem(2, 1, 2)
    mean.requires_grad_(True)
    z = draw_base_samples(64, mean.numel(), seed=0, method="qmc")

    qcehvi_sampling(mean, cov, *_bounds(front, ref), z, eta=eta).backward()

    assert mean.grad is not None
    assert torch.any(mean.grad[:, 2:] != 0) == (eta is not None)
