# Yang et al. (2019): Efficient Computation of EHVI Using Box Decomposition Algorithms

**Motivation:** Fast exact EHVI had not been generalized beyond 3 objectives.

- **Achievement:** Exact EHVI for any number of objectives via box decomposition.
- **Assumptions:** Independent Gaussian objectives, noise-free data, maximization.
- **Time complexity:** n = Pareto points, m = objectives. O(n log n) for m = 2, 3; O(2^(m-1) n^floor(m/2)) for m >= 4.
- **q-batch:** No.
- **Constraints:** No.
- **Gradients:** No.
- **Correlated posterior:** No.
