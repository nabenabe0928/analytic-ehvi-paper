r"""Experiment A: accuracy-cost trade-offs of EHVI by the closed form, MC, and QMC.

Run: uv run python -m src.exp_accuracy_cost
Output: assets/accuracy-cost.pdf

The posterior is z = -f ~ N((t, t), [[1, rho], [rho, 1]]) with an empty Pareto archive and the
reference point at the origin, so that the HVI of one sample is max(z_1, 0) * max(z_2, 0). The
mean t is calibrated to each target probability of improvement p = P(z_1 > 0, z_2 > 0).
"""

from __future__ import annotations

from collections.abc import Callable
import math
from pathlib import Path
import time
from typing import NamedTuple

import matplotlib as mpl


mpl.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr
import torch

from src.box_decomposition import compute_box_bounds
from src.qcehvi_analytic import compute_signed_vertices
from src.qcehvi_analytic import qcehvi_analytic
from src.qcehvi_sampling import draw_base_samples
from src.qcehvi_sampling import qcehvi_sampling


_RHO = 0.5
_N_OBJECTIVES = 2
_TARGET_PROBS = (1e-1, 1e-2, 1e-3, 1e-4)
_SAMPLE_SIZES = tuple(2**exponent for exponent in (3, 5, 7, 9, 11))
_N_REPS = 30
_SAMPLING_METHODS = {"mc": "IID MC", "qmc": "QMC"}
_OUTPUT_PATH = Path("assets/accuracy-cost.pdf")


class _Result(NamedTuple):
    prob: float
    mean_shift: float  # t
    reference: float
    ours_rrmse: float
    sampling_rrmse: dict[str, list[float]]  # method -> RRMSE for each sample size.
    ours_runtime: float
    equal_time_sample_size: float


def _integrate_given_common_factor(
    integrand: Callable[[float], float], mean_shift: float
) -> float:
    """Integrate E_u[integrand(m(u) / sigma)] for z_i = t + sqrt(rho) u + sqrt(1 - rho) eps_i."""
    sigma = math.sqrt(1 - _RHO)

    def weighted(u: float) -> float:
        density = math.exp(-0.5 * u * u) / math.sqrt(2 * math.pi)
        return density * integrand((mean_shift + math.sqrt(_RHO) * u) / sigma)

    value, _ = quad(weighted, -np.inf, np.inf, epsabs=0.0, epsrel=1e-13, limit=500)
    return value


def _improvement_prob(mean_shift: float) -> float:
    return _integrate_given_common_factor(lambda s: ndtr(s) ** 2, mean_shift)


def _reference_ehvi(mean_shift: float) -> float:
    sigma = math.sqrt(1 - _RHO)

    def squared_expected_relu(s: float) -> float:
        density = math.exp(-0.5 * s * s) / math.sqrt(2 * math.pi)
        return (sigma * (s * ndtr(s) + density)) ** 2

    return _integrate_given_common_factor(squared_expected_relu, mean_shift)


def _calibrate_mean_shift(prob: float) -> float:
    search_range = (-10.0, 10.0)
    return brentq(
        lambda t: math.log(_improvement_prob(t)) - math.log(prob), *search_range, xtol=1e-14
    )


def _median_runtime(fn: Callable[[], object], n_warmups: int, n_repeats: int) -> float:
    for _ in range(n_warmups):
        fn()
    runtimes = []
    for _ in range(n_repeats):
        start = time.perf_counter()
        fn()
        runtimes.append(time.perf_counter() - start)
    return float(np.median(runtimes))


def _find_equal_time_sample_size(
    evaluate: Callable[[torch.Tensor], object], dim: int, target_runtime: float
) -> float:
    """Find the sample size whose sampling runtime matches target_runtime by doubling.

    Base samples are drawn beforehand as in the sample average approximation, so only the
    acquisition function evaluation is timed.
    """
    max_exponent = 22
    previous = None
    for exponent in range(max_exponent + 1):
        n_samples = 2**exponent
        base_samples = draw_base_samples(n_samples, dim, seed=0, method="mc")
        runtime = _median_runtime(lambda: evaluate(base_samples), n_warmups=10, n_repeats=300)
        if runtime >= target_runtime:
            if previous is None:
                return float(n_samples)
            # Log-log interpolation between the bracketing sample sizes.
            slope = math.log(n_samples / previous[0]) / math.log(runtime / previous[1])
            return previous[0] * (target_runtime / previous[1]) ** slope
        previous = (n_samples, runtime)
    return math.inf


def _compute_rrmse(estimates: list[float], reference: float) -> float:
    relative_errors = (np.asarray(estimates) - reference) / reference
    return float(np.sqrt(np.mean(relative_errors**2)))


def _run(prob: float) -> _Result:
    mean_shift = _calibrate_mean_shift(prob)
    reference = _reference_ehvi(mean_shift)
    # The source code assumes minimization, so the posterior of f = -z is passed.
    mean = torch.full((1, _N_OBJECTIVES), -mean_shift, dtype=torch.float64)
    cov = torch.full((_N_OBJECTIVES, _N_OBJECTIVES), _RHO, dtype=torch.float64)
    cov.fill_diagonal_(1.0)
    empty_archive = torch.empty((0, _N_OBJECTIVES), dtype=torch.float64)
    ref_point = torch.zeros(_N_OBJECTIVES, dtype=torch.float64)
    box_lower, box_upper = compute_box_bounds(empty_archive, None, ref_point)
    vertices, weights = compute_signed_vertices(box_lower, box_upper)

    def evaluate_ours() -> torch.Tensor:
        return qcehvi_analytic(mean, cov, vertices, weights, n_objectives=_N_OBJECTIVES)

    def evaluate_sampling(base_samples: torch.Tensor) -> torch.Tensor:
        return qcehvi_sampling(mean, cov, box_lower, box_upper, base_samples)

    sampling_rrmse: dict[str, list[float]] = {method: [] for method in _SAMPLING_METHODS}
    for method, rrmse in sampling_rrmse.items():
        for size_index, n_samples in enumerate(_SAMPLE_SIZES):
            seeds = range(size_index * _N_REPS, (size_index + 1) * _N_REPS)
            estimates = [
                evaluate_sampling(draw_base_samples(n_samples, _N_OBJECTIVES, seed, method)).item()
                for seed in seeds
            ]
            rrmse.append(_compute_rrmse(estimates, reference))

    ours_runtime = _median_runtime(evaluate_ours, n_warmups=20, n_repeats=300)
    return _Result(
        prob=prob,
        mean_shift=mean_shift,
        reference=reference,
        # The closed form with M = 2 is deterministic, so that a single evaluation suffices.
        ours_rrmse=_compute_rrmse([evaluate_ours().item()], reference),
        sampling_rrmse=sampling_rrmse,
        ours_runtime=ours_runtime,
        equal_time_sample_size=_find_equal_time_sample_size(
            evaluate_sampling, _N_OBJECTIVES, ours_runtime
        ),
    )


def _report(results: list[_Result]) -> None:
    for result in results:
        print(
            f"p={result.prob:.0e} t={result.mean_shift:+.6f} ref={result.reference:.12e} "
            f"ours_rrmse={result.ours_rrmse:.2e} ours_runtime={result.ours_runtime * 1e6:.0f}us "
            f"equal_time_S=2^{math.log2(result.equal_time_sample_size):.2f}"
        )
        for method, rrmse in result.sampling_rrmse.items():
            print(f"  {method:>3}: " + " ".join(f"{value:.2e}" for value in rrmse))
        bounds = [math.sqrt((1 - result.prob) / (s * result.prob)) for s in _SAMPLE_SIZES]
        print("  lb : " + " ".join(f"{value:.2e}" for value in bounds))


def _plot(results: list[_Result]) -> None:
    ours_color, bound_color, time_color = "#0F766E", "#0F172A", "#475569"
    sampling_styles = {"mc": ("#1D4ED8", "o"), "qmc": ("#C2410C", "s")}
    installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
    mpl.rcParams.update(
        {
            "font.family": "Times New Roman"
            if "Times New Roman" in installed_fonts
            else "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    column_width = 3.25
    fig, axes = plt.subplots(2, 2, figsize=(column_width, 3.1), sharex=True, sharey=True)
    finite_equal_times = [
        r.equal_time_sample_size for r in results if math.isfinite(r.equal_time_sample_size)
    ]
    x_min = _SAMPLE_SIZES[0] / 2
    x_max = 2 * max([_SAMPLE_SIZES[-1], *finite_equal_times])
    bound_sizes = np.geomspace(x_min, x_max, 50)
    for ax, result in zip(axes.flat, results):
        # A zero error cannot be drawn on a log scale, so it is floored at the machine epsilon.
        ours_rrmse = max(result.ours_rrmse, np.finfo(np.float64).eps)
        ax.axhline(ours_rrmse, color=ours_color, lw=1.4, label="Ours")
        for method, (color, marker) in sampling_styles.items():
            ax.plot(
                _SAMPLE_SIZES,
                result.sampling_rrmse[method],
                color=color,
                marker=marker,
                ms=3.2,
                lw=1.1,
                label=_SAMPLING_METHODS[method],
            )
        bound = np.sqrt((1 - result.prob) / (bound_sizes * result.prob))
        ax.plot(bound_sizes, bound, color=bound_color, lw=0.9, ls="--", label="Lower bound")
        if math.isfinite(result.equal_time_sample_size):
            ax.axvline(
                result.equal_time_sample_size, color=time_color, lw=0.9, ls=":", label="Equal time"
            )
        ax.set_title(rf"$p = 10^{{{round(math.log10(result.prob))}}}$", pad=2.5)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(x_min, x_max)
        ax.grid(color="#CBD5E1", lw=0.4, alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Sample size $S$", fontsize=8.5, y=0.0)
    fig.supylabel("Relative RMSE", fontsize=8.5, x=0.0)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.97),
        ncol=3,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.2,
    )
    fig.tight_layout(pad=0.4, h_pad=0.6, w_pad=0.6)
    _OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(_OUTPUT_PATH, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    results = [_run(prob) for prob in _TARGET_PROBS]
    _report(results)
    _plot(results)


if __name__ == "__main__":
    main()
