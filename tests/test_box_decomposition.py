from __future__ import annotations

import torch

from src.box_decomposition import compute_box_bounds


_REF = torch.tensor([4.0, 4.0], dtype=torch.float64)


def test_boxes_cover_non_dominated_area_of_feasible_front() -> None:
    # (0, 0) is infeasible and (5, 0) does not dominate the reference point.
    objectives = torch.tensor([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0], [0.0, 0.0], [5.0, 0.0]])
    constraints = torch.tensor([[-1.0], [0.0], [-1.0], [1.0], [-1.0]])

    lower, upper = compute_box_bounds(objectives, constraints, _REF)

    assert lower.dtype == upper.dtype == torch.float64
    area = (upper - lower.clamp_min(0.0)).clamp_min(0.0).prod(-1).sum()
    assert area.item() == 16.0 - 6.0


def test_no_feasible_point_gives_single_infinite_box() -> None:
    lower, upper = compute_box_bounds(torch.ones(2, 2), torch.ones(2, 1), _REF)

    assert torch.equal(lower, torch.full((1, 2), -torch.inf, dtype=torch.float64))
    assert torch.equal(upper, _REF[None])
