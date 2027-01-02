from __future__ import annotations

from contextlib import AbstractContextManager

import gpytorch
import torch


__all__ = ["MultitaskGP", "fit_multitask_gp", "joint_posterior"]

_MATERN_NU = 2.5
# An output whose std is at most this fraction of its largest magnitude is treated as constant.
_CONSTANT_STD_RTOL = 1e-12


def _normalize(x: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
    return (x - bounds[0]) / (bounds[1] - bounds[0])


def _output_transform(train_y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    offset = train_y.mean(dim=0)
    # The unbiased std is NaN for a single observation, which fails the comparison below.
    std = train_y.std(dim=0)
    is_varying = std > _CONSTANT_STD_RTOL * train_y.abs().amax(dim=0)
    return offset, torch.where(is_varying, std, torch.ones_like(std))


class MultitaskGP(gpytorch.models.ExactGP):
    """Multi-output GP on unit-cube inputs and standardized outputs.

    The constructor takes raw data and bounds (2, D), while ``forward`` works in the transformed
    space. Use ``joint_posterior`` to get the posterior in raw units.
    """

    bounds: torch.Tensor
    y_offset: torch.Tensor
    y_scale: torch.Tensor

    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor, bounds: torch.Tensor) -> None:
        dim, num_tasks = train_x.shape[-1], train_y.shape[-1]
        if bounds.shape != (2, dim) or not torch.all(bounds[1] > bounds[0]):
            raise ValueError(f"bounds must be (2, {dim}) with upper > lower, but got {bounds}.")
        offset, scale = _output_transform(train_y)
        likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=num_tasks)
        super().__init__(_normalize(train_x, bounds), (train_y - offset) / scale, likelihood)
        self.register_buffer("bounds", bounds.clone())
        self.register_buffer("y_offset", offset)
        self.register_buffer("y_scale", scale)
        self.mean_module = gpytorch.means.MultitaskMean(
            gpytorch.means.ConstantMean(), num_tasks=num_tasks
        )
        self.covar_module = gpytorch.kernels.MultitaskKernel(
            gpytorch.kernels.MaternKernel(nu=_MATERN_NU, ard_num_dims=dim),
            num_tasks=num_tasks,
            rank=num_tasks,
        )

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultitaskMultivariateNormal:
        return gpytorch.distributions.MultitaskMultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


def _exact_computations() -> AbstractContextManager:
    # GPyTorch switches to iterative approximations for large matrices by default.
    return gpytorch.settings.fast_computations(
        covar_root_decomposition=False, log_prob=False, solves=False
    )


def fit_multitask_gp(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    bounds: torch.Tensor,
    seed: int,
    n_iters: int = 100,
    lr: float = 0.1,
) -> MultitaskGP:
    """Fit a multi-output GP and return it in eval mode.

    Takes train_x (N, D), train_y (N, M+L), and the search space bounds (2, D), all in raw units.
    ``seed`` determines the random initialization, and the global torch RNG is left unchanged.
    """
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = MultitaskGP(train_x.double(), train_y.double(), bounds.double()).double()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        model.train()
        with _exact_computations():
            for _ in range(n_iters):
                optimizer.zero_grad()
                loss = -mll(model(*model.train_inputs), model.train_targets)
                loss.backward()
                optimizer.step()
    return model.eval()


def joint_posterior(model: MultitaskGP, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the latent joint posterior in raw output units at raw x (*batch, Q, D).

    The outputs are mean (*batch, Q, M+L) and covariance (*batch, Q(M+L), Q(M+L)) in the
    interleaved order, i.e., the flat index is q * (M+L) + j.
    """
    with _exact_computations(), gpytorch.settings.fast_pred_var(False):
        posterior = model(_normalize(x, model.bounds))
        mean = posterior.mean * model.y_scale + model.y_offset
        cov = posterior.covariance_matrix
    scales = model.y_scale.repeat(x.shape[-2])
    return mean, 0.5 * (cov + cov.mT) * torch.outer(scales, scales)
