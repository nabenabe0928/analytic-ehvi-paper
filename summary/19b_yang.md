# Yang et al. (2019): Multi-Objective Bayesian Global Optimization Using EHVI Gradient

**Motivation:** An exact gradient makes maximizing EHVI more efficient.

- **Achievement:** Exact analytical gradient of 2-objective EHVI.
- **Assumptions:** Independent Gaussian objectives, noise-free data, minimization, 2 objectives.
- **Time complexity:** O(n log n) for n Pareto points, excluding GP prediction.
- **q-batch:** No.
- **Constraints:** No black-box constraints (input bounds only).
- **Gradients:** Yes, 2 objectives only.
- **Correlated posterior:** No.
