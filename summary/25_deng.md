# Deng et al. (AAAI 2025): EHVI Is a Particular Hypervolume Improvement

**Motivation:** EHVI and qEHVI are expensive to compute, especially for many objectives.

- **Achievement:** Exact EHVI and qEHVI computed with any hypervolume algorithm.
- **Assumptions:** Independent objectives, maximization.
- **Time complexity:** n = Pareto points, m = objectives, fixed m and q. Theta(n log n) for m = 2, 3; O~(n^(m/3)) for m >= 4.
- **q-batch:** Yes.
- **Constraints:** No (future work).
- **Gradients:** Yes for m = 2, 3, via the chain rule.
- **Correlated posterior:** Across q points only, not across objectives.
