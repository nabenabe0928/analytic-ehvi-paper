from __future__ import annotations

import numpy as np
from scipy.stats import multivariate_normal
from scipy.stats import norm
import torch

from src.orthant_moment import orthant_moment


_N_SAMPLES = 4096
_SEED = 0


def test_diagonal_covariance() -> None:
    mean = np.random.default_rng(0).uniform(-1.0, 1.0, (2, 3, 4))
    var = np.random.default_rng(1).uniform(0.5, 1.5, (2, 4))
    std = np.sqrt(var)[:, None]
    cdf = norm.cdf(mean / std)
    psi = mean * cdf + std * norm.pdf(mean / std)
    expected = psi[..., :2].prod(axis=-1) * cdf[..., 2:].prod(axis=-1)

    cov = torch.diag_embed(torch.from_numpy(var))
    actual = orthant_moment(torch.from_numpy(mean), cov, 2, _N_SAMPLES, _SEED)
    np.testing.assert_allclose(actual.numpy(), expected, atol=1e-3)


def test_two_dimensional_closed_form() -> None:
    """Compare with eq:two."""
    m1, m2, s11, s22, s12 = 0.4, -0.3, 1.2, 0.8, -0.5
    cov = np.array([[s11, s12], [s12, s22]])
    det = s11 * s22 - s12**2
    joint = multivariate_normal(np.zeros(2), cov)
    pdf1, pdf2 = norm.pdf(m1, scale=np.sqrt(s11)), norm.pdf(m2, scale=np.sqrt(s22))
    cdf2_given_1 = norm.cdf((m2 - s12 * m1 / s11) / np.sqrt(det / s11))
    cdf1_given_2 = norm.cdf((m1 - s12 * m2 / s22) / np.sqrt(det / s22))
    expected = (
        (m1 * m2 + s12) * joint.cdf([m1, m2])
        + det * joint.pdf([m1, m2])
        + m2 * s11 * pdf1 * cdf2_given_1
        + m1 * s22 * pdf2 * cdf1_given_2
    )
    mean = torch.tensor([[[m1, m2]]], dtype=torch.float64)
    actual = orthant_moment(mean, torch.from_numpy(cov)[None], 2, 1, _SEED)
    np.testing.assert_allclose(actual.item(), expected, atol=1e-9)


def test_matches_monte_carlo() -> None:
    rng = np.random.default_rng(0)
    factor = rng.standard_normal((4, 6)) / np.sqrt(6)
    cov, mean = factor @ factor.T, np.array([0.5, -0.2, 0.3, 0.6])
    z = mean + rng.standard_normal((10**6, 6)) @ factor.T
    samples = np.all(z >= 0, axis=1) * z[:, 0] * z[:, 1]
    stderr = samples.std() / np.sqrt(len(samples))

    actual = orthant_moment(
        torch.from_numpy(mean)[None, None], torch.from_numpy(cov)[None], 2, _N_SAMPLES, _SEED
    )
    assert abs(actual.item() - samples.mean()) < 4 * stderr
