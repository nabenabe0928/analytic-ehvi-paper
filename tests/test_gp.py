from __future__ import annotations

import pytest
import torch

from src.gp import fit_multitask_gp
from src.gp import joint_posterior
from src.gp import MultitaskGP


_DIM = 2
_N_TASKS = 3
_UNIT_BOUNDS = torch.tensor([[0.0] * _DIM, [1.0] * _DIM], dtype=torch.float64)
_RAW_BOUNDS = torch.tensor([[-5.0, 0.0], [10.0, 1000.0]], dtype=torch.float64)
_Y_SCALES = torch.tensor([1.0, 100.0, 0.01], dtype=torch.float64)
_Y_SHIFTS = torch.tensor([5.0, -300.0, 0.2], dtype=torch.float64)


def _make_data(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(n, _DIM, generator=gen, dtype=torch.float64)
    base = torch.sin(3 * x.sum(-1))
    y = torch.stack([base, -base + x[:, 0], 0.5 * base + x[:, 1]], dim=-1)
    return x, y


def _to_raw_x(unit_x: torch.Tensor) -> torch.Tensor:
    return _RAW_BOUNDS[0] + unit_x * (_RAW_BOUNDS[1] - _RAW_BOUNDS[0])


@pytest.fixture(scope="module")
def model() -> MultitaskGP:
    x, y = _make_data(10)
    return fit_multitask_gp(x, y, _UNIT_BOUNDS, seed=0, n_iters=5, lr=0.1)


@pytest.mark.parametrize("batch_shape", [(), (4,), (2, 3)])
def test_joint_posterior(model: MultitaskGP, batch_shape: tuple[int, ...]) -> None:
    q = 2
    gen = torch.Generator().manual_seed(1)
    x = torch.rand(*batch_shape, q, _DIM, generator=gen, dtype=torch.float64)

    mean, cov = joint_posterior(model, x)

    assert mean.shape == (*batch_shape, q, _N_TASKS)
    assert cov.shape == (*batch_shape, q * _N_TASKS, q * _N_TASKS)
    torch.testing.assert_close(cov, cov.mT)
    assert torch.all(torch.linalg.eigvalsh(cov) > 0)
    for i in range(q):
        single_mean, single_cov = joint_posterior(model, x[..., i : i + 1, :])
        block = slice(i * _N_TASKS, (i + 1) * _N_TASKS)
        torch.testing.assert_close(mean[..., i : i + 1, :], single_mean)
        torch.testing.assert_close(cov[..., block, block], single_cov)


def test_raw_units_match_manually_transformed_data() -> None:
    unit_x, y = _make_data(10)
    raw_y = y * _Y_SCALES + _Y_SHIFTS
    offset, scale = raw_y.mean(0), raw_y.std(0)
    test_x, _ = _make_data(3)
    raw_model = fit_multitask_gp(_to_raw_x(unit_x), raw_y, _RAW_BOUNDS, seed=0, n_iters=5)
    ref_model = fit_multitask_gp(unit_x, (raw_y - offset) / scale, _UNIT_BOUNDS, seed=0, n_iters=5)

    mean, cov = joint_posterior(raw_model, _to_raw_x(test_x))
    ref_mean, ref_cov = joint_posterior(ref_model, test_x)

    scales = scale.repeat(len(test_x))
    torch.testing.assert_close((mean - offset) / scale, ref_mean, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(cov / torch.outer(scales, scales), ref_cov, rtol=1e-6, atol=1e-8)


def test_posterior_mean_interpolates_raw_outputs() -> None:
    unit_x, y = _make_data(20)
    x, raw_y = _to_raw_x(unit_x), y * _Y_SCALES + _Y_SHIFTS
    model = fit_multitask_gp(x, raw_y, _RAW_BOUNDS, seed=0)

    mean, _ = joint_posterior(model, x)

    assert torch.all((mean - raw_y).abs() < 0.2 * raw_y.std(0))


def test_constant_output_uses_unit_scale() -> None:
    x, y = _make_data(5)
    y[:, 1] = 0.1

    model = fit_multitask_gp(x, y, _UNIT_BOUNDS, seed=0, n_iters=2)

    assert model.y_scale[1] == 1.0


@pytest.mark.parametrize(
    "bounds", [torch.zeros(2, _DIM + 1), torch.tensor([[0.0, 1.0], [1.0, 1.0]])]
)
def test_malformed_bounds(bounds: torch.Tensor) -> None:
    x, y = _make_data(5)

    with pytest.raises(ValueError):
        fit_multitask_gp(x, y, bounds, seed=0)


def test_joint_posterior_input_gradient() -> None:
    unit_x, y = _make_data(10)
    model = fit_multitask_gp(_to_raw_x(unit_x), y, _RAW_BOUNDS, seed=0, n_iters=5)
    x = _to_raw_x(torch.tensor([[0.2, 0.7], [0.6, 0.1]], dtype=torch.float64)).requires_grad_()

    mean, cov = joint_posterior(model, x)
    (mean.sum() + cov.sum()).backward()

    assert x.grad is not None
    assert torch.all(torch.isfinite(x.grad))
    assert torch.any(x.grad != 0)


def _fit_and_predict(seed: int, global_seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = _make_data(10)
    torch.manual_seed(global_seed)
    model = fit_multitask_gp(x, y, _UNIT_BOUNDS, seed=seed, n_iters=5)
    return joint_posterior(model, x[:2] + 0.05)


def test_seed_determines_fit() -> None:
    mean, cov = _fit_and_predict(seed=0, global_seed=1)
    same_mean, same_cov = _fit_and_predict(seed=0, global_seed=2)
    _, other_cov = _fit_and_predict(seed=1, global_seed=1)

    assert torch.equal(mean, same_mean)
    assert torch.equal(cov, same_cov)
    assert not torch.allclose(cov, other_cov)


def test_fit_leaves_global_rng_unchanged() -> None:
    x, y = _make_data(5)
    torch.manual_seed(3)
    expected = torch.rand(4)

    torch.manual_seed(3)
    fit_multitask_gp(x, y, _UNIT_BOUNDS, seed=0, n_iters=2)

    assert torch.equal(torch.rand(4), expected)
