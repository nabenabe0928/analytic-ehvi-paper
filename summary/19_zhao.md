# Zhao et al. (2019): Fast Exact Computation of Expected HyperVolume Improvement

**Motivation:** Existing exact EHVI algorithms are complex and slow, especially beyond 3 objectives.

- **Achievement:** Simple O(m) closed form per box that works with any box decomposition.
- **Assumptions:** Independent Gaussian objectives, minimization.
- **Time complexity:** n = Pareto points, m = objectives. Grid O(m n^m); WFG-based worst case O(m 2^n); CLM-based Theta(n log n) for m = 3.
- **q-batch:** No.
- **Constraints:** No.
- **Gradients:** No.
- **Correlated posterior:** No.
