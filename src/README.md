# Experiment Code

qCEHVI (minimization, feasible iff `g <= 0`) computed by MC, QMC, and the closed form in `main.tex`.

| File | Role |
|---|---|
| `gp.py` | GPyTorch multitask GP over objectives and constraints. Inputs are normalized and outputs standardized inside, so callers use raw units. |
| `box_decomposition.py` | Box decomposition of the non-dominated space from the feasible observations (wraps Optuna). |
| `qcehvi_sampling.py` | MC / QMC qCEHVI. |
| `qcehvi_analytic.py` | Closed-form qCEHVI. |
| `orthant_moment.py`, `mvn_cdf.py` | Orthant moments and the Gaussian CDF used by the closed form. |
| `fig1.py` | Conceptual figure. |
| `exp_accuracy_cost.py` | Accuracy-cost trade-offs of the closed form, MC, and QMC (`uv run python -m src.exp_accuracy_cost`). |

The posterior is `mean` of shape `(*batch, Q, M + L)` (objectives first) and `cov` of shape `(*batch, Q(M + L), Q(M + L))` with flat index `q * (M + L) + j`.

## Usage

Run from the repository root.

```python
from src.box_decomposition import compute_box_bounds
from src.gp import fit_multitask_gp
from src.gp import joint_posterior
from src.qcehvi_analytic import compute_signed_vertices
from src.qcehvi_analytic import qcehvi_analytic
from src.qcehvi_sampling import draw_base_samples
from src.qcehvi_sampling import qcehvi_sampling


# train_x: (N, D), train_y: (N, M + L), bounds: (2, D), x: (*batch, Q, D), all float64.
model = fit_multitask_gp(train_x, train_y, bounds, seed=0)
mean, cov = joint_posterior(model, x)
box_lower, box_upper = compute_box_bounds(train_y[:, :M], train_y[:, M:], ref_point)

vertices, weights = compute_signed_vertices(box_lower, box_upper)  # Once per Pareto front.
analytic = qcehvi_analytic(mean, cov, vertices, weights, n_objectives=M)

base_samples = draw_base_samples(n_samples=1024, dim=Q * (M + L), seed=0, method="qmc")  # or "mc"
sampled = qcehvi_sampling(mean, cov, box_lower, box_upper, base_samples)
```

## Notes

- The Gaussian CDF is exact up to dimension 2 and uses Genz integration with fixed Sobol points from dimension 3; raise `n_cdf_samples` in `qcehvi_analytic` for higher accuracy.
- `qcehvi_sampling` uses hard feasibility indicators by default; `eta` enables the sigmoid relaxation.
- CPU and float64 only.

## Tests

```sh
uv run python -m pytest tests
```
