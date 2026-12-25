# Independent Objectives
## 08_emmerich.pdf
- Achievement: First direct closed-form computation of EHVI for 2 or more objectives.
- Key trick: In each grid cell, split the improvement into a part that factorizes over objectives and a constant volume correction.
- Time complexity: n = Pareto points. At most quadratic in n for 2 objectives; not given for 3 or more.
- Not addressed for analytical EHVI: q-batch, Constraints, Gradients, Correlated posterior.

## 11_emmerich.pdf
- Achievement: Adds a proof of monotonicity in the standard deviation (up to 2 objectives) to the 2008 closed-form computation (08_emmerich).
- Key trick: In each grid cell, split the improvement into a part that factorizes over objectives and a constant volume correction.
- Not addressed for analytical EHVI: Time complexity, q-batch, Constraints, Gradients, Correlated posterior.

## 19_yang.pdf (yang2019efficient)
- Achievement: Faster exact closed-form EHVI for any number of objectives.
- Key trick: Partition the non-dominated region into few boxes (n+1 for m = 2, 2n+1 for m = 3, LKF17-based for m >= 4) instead of grid cells.
- Time complexity: n = Pareto points, m = objectives. O(n log n) for m = 2, 3; O(2^(m-1) n^floor(m/2)) for m >= 4.
- Not addressed for analytical EHVI: q-batch, Constraints, Gradients, Correlated posterior.

## 19_zhao.pdf
- Achievement: Simpler exact closed-form EHVI, O(m) per box, that works with any box decomposition.
- Key trick: Swap the expectation and the volume integral (Fubini), so that the integrand is a product of univariate normal CDFs.
- Time complexity: n = Pareto points, m = objectives. Grid O(m n^m); WFG-based worst case O(m 2^n); CLM-based Theta(n log n) for m = 3.
- Not addressed for analytical EHVI: q-batch, Constraints, Gradients, Correlated posterior.

## 19b_yang.pdf (M=2; yang2019multi)
- Achievement: Exact closed-form gradient of 2-objective EHVI with respect to the candidate point.
- Key trick: Differentiate each stripe's closed-form term and apply the chain rule through the GP mean and standard deviation.
- Time complexity: O(n log n) for n Pareto points, excluding GP prediction.
- Gradients: Yes, 2 objectives only.
- Not addressed for analytical EHVI: q-batch, Constraints, Correlated posterior.

## 25_deng.pdf
- Achievement: Exact EHVI (closed-form transformation) and qEHVI (up to multivariate normal CDFs), both computable with any hypervolume algorithm.
- Key trick: Map each coordinate through univariate EI, so that EHVI becomes one hypervolume improvement (qEHVI: inclusion-exclusion over candidate subsets).
- Time complexity: n = Pareto points, m = objectives, fixed m and q. Theta(n log n) for m = 2, 3; O~(n^(m/3)) for m >= 4.
- q-batch: Yes. (Correlation across q points only)
- Gradients: O(n log n) for m = 2, 3, via the chain rule; only mentioned as computable for m >= 4.
- Not addressed for analytical EHVI: Constraints, Correlated posterior across objectives.

# Correlated GP Posterior
## 16_shah.pdf
- Achievement: Approximate closed-form EHVI (in the math level) for correlated objectives; its formulas, including the independent case cited from prior work, integrate each cell only over y inside that cell and thus underestimate EHVI for 2 or more objectives.
- Key trick: Moment-match each objective's factor of the integrand to a scaled Gaussian, so that its product with the correlated posterior integrates analytically.
- Gradients: Mentioned as available; no formulas provided.
- Not addressed for analytical EHVI: Time complexity, q-batch, Constraints.

## 22_rahat.pdf
- Achievement: Numerical approximation of EHVI by Gauss-Hermite quadrature; no new analytical form.
- Key trick: Rotate and scale the quadrature nodes by the posterior covariance, and prune low-weight nodes.
- Time complexity: One hypervolume improvement evaluation per quadrature node; the node count grows exponentially with the number of objectives.
- Not addressed for analytical EHVI: q-batch, Constraints, Gradients.

## 23_yang.pdf (M=2; Not EHVI)
- Achievement: Not EHVI; exact correlated probability of improvement, closed form up to the bivariate normal CDF. Exact correlated EHVI is future work.
- Key trick: Write each box probability as an inclusion-exclusion of four bivariate normal CDFs.
- Time complexity: O(n log n) for n Pareto points.
- Not addressed for analytical EHVI: q-batch, Constraints, Gradients.
