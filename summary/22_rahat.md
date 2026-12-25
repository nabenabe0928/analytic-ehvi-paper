# Rahat et al. (2022): Efficient Approximation of EHVI Using Gauss-Hermite Quadrature

**Motivation:** Exact EHVI is costly for many objectives, and Monte Carlo is not cheap.

- **Achievement:** No new analytical form; a Gauss-Hermite quadrature approximation of EHVI.
- **Assumptions:** Gaussian posterior (independent or correlated), minimization.
- **Time complexity:** One hypervolume improvement evaluation per quadrature node; the node count grows exponentially with the number of objectives.
- **q-batch:** No.
- **Constraints:** No.
- **Gradients:** No.
- **Correlated posterior:** Across objectives, numerical.
