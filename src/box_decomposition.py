from __future__ import annotations

from optuna._hypervolume import get_non_dominated_box_bounds
import torch


__all__ = ["compute_box_bounds"]


def compute_box_bounds(
    objective_values: torch.Tensor,
    constraint_values: torch.Tensor | None,
    ref_point: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose the non-dominated space of the feasible observations into boxes.

    Takes objective values (N, M), constraint values (N, L) or None, and the reference point (M,),
    and returns the lower and upper bounds, each (H, M). Minimization is assumed.
    """
    ref = ref_point.detach().cpu().to(torch.float64)
    values = objective_values.detach().cpu().to(torch.float64)
    is_valid = torch.all(values < ref, dim=-1)
    if constraint_values is not None:
        is_valid &= torch.all(constraint_values.detach().cpu() <= 0, dim=-1)

    if not torch.any(is_valid):
        return torch.full((1, len(ref)), -torch.inf, dtype=torch.float64), ref[None].clone()

    lower, upper = get_non_dominated_box_bounds(values[is_valid].numpy(), ref.numpy())
    return torch.from_numpy(lower), torch.from_numpy(upper)
