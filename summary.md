# 11_emmerich.pdf
- Achievement: Exact EHVI as a sum over grid cells; monotonicity in the standard deviation proven for up to 2 objectives.
- Assumptions: Independent objectives.
- Not addressed for analytical EHVI: Time complexity, q-batch, Constraints, Gradients, Correlated posterior.

# 16_shah.pdf
- Achievement: Approximate closed-form EHVI for correlated objectives (the independent case is restated from prior work).
- Correlated posterior: Across objectives, approximate.
- Not addressed for analytical EHVI: Time complexity, q-batch, Constraints, Gradients (available but no formulas provided), Correlated posterior.

# 19_yang.pdf
- Achievement: Exact EHVI for any number of objectives via box decomposition.
- Assumptions: Independent objectives, noise-free.
- Time complexity: n = Pareto points, m = objectives. O(n log n) for m = 2, 3; O(2^(m-1) n^floor(m/2)) for m >= 4.
- Not addressed for analytical EHVI: q-batch, Constraints, Gradients, Correlated posterior.

# 19_zhao.pdf
- Achievement: Simple O(m) closed form per box that works with any box decomposition.
- Assumptions: Independent objectives.
- Time complexity: n = Pareto points, m = objectives. Grid O(m n^m); WFG-based worst case O(m 2^n); CLM-based Theta(n log n) for m = 3.
- Not addressed for analytical EHVI: Time complexity, q-batch, Constraints, Gradients, Correlated posterior.

# 19b_yang.pdf
- Achievement: Exact analytical gradient of 2-objective EHVI.
- Assumptions: Independent objectives, noise-free, 2 objectives.
- Time complexity: O(n log n) for n Pareto points, excluding GP prediction.
- Gradients: Yes, 2 objectives only.
- Not addressed for analytical EHVI: Time complexity, q-batch, Constraints, Correlated posterior.

# 22_rahat.pdf
- Achievement: No new analytical form; a Gauss-Hermite quadrature approximation of EHVI.
- Time complexity: One hypervolume improvement evaluation per quadrature node; the node count grows exponentially with the number of objectives.
- Correlated posterior: Across objectives, numerical.
- Not addressed for analytical EHVI: q-batch, Constraints, Gradients.

# 23_yang.pdf
- Achievement: Not EHVI; an analytical correlated probability of improvement. Exact correlated EHVI is future work.
- Assumptions: 2 objectives.
- Time complexity: O(n log n) for n Pareto points.
- Correlated posterior: Across objectives.
- Not addressed for analytical EHVI: q-batch, Constraints, Gradients.

# 25_deng.pdf
- Achievement: Exact EHVI and qEHVI computed with any hypervolume algorithm.
- Assumptions: Independent objectives.
- Time complexity: n = Pareto points, m = objectives, fixed m and q. Theta(n log n) for m = 2, 3; O~(n^(m/3)) for m >= 4.
- q-batch: Yes. (Correlation across q points only)
- Gradients: Yes for m = 2, 3, via the chain rule.
- Not addressed for analytical EHVI: Constraints, Gradients.
