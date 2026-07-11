"""ADE / FDE — the same displacement metrics used by the Argoverse
forecasting leaderboard, so results here are directly comparable to
published baselines.
"""

import torch


def ade(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Average Displacement Error: mean L2 distance over all future timesteps.

    pred, target: (..., T, 2). Returns a scalar averaged over all leading dims.
    """
    dist = torch.linalg.norm(pred - target, dim=-1)  # (..., T)
    return dist.mean()


def fde(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Final Displacement Error: L2 distance at the last future timestep.

    pred, target: (..., T, 2). Returns a scalar averaged over all leading dims.
    """
    dist = torch.linalg.norm(pred[..., -1, :] - target[..., -1, :], dim=-1)  # (...,)
    return dist.mean()
