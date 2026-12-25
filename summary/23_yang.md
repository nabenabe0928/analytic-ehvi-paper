# Yang et al. (GECCO 2023): Correlated Probability of Improvement

**Motivation:** Acquisition functions lack an exact formula that accounts for correlated objectives.

- **Achievement:** Not EHVI; an analytical correlated probability of improvement. Exact correlated EHVI is future work.
- **Assumptions:** Correlated Gaussian posterior, minimization, 2 objectives.
- **Time complexity:** O(n log n) for n Pareto points.
- **q-batch:** No.
- **Constraints:** No (explicitly excluded).
- **Gradients:** No.
- **Correlated posterior:** Across objectives.
