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


def min_ade(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Multi-modal ADE: for each sample, take the candidate mode with the
    lowest ADE against ground truth, then average over the batch.

    pred: (B, K, T, 2) — K candidate trajectories per sample.
    target: (B, T, 2).
    """
    dist = torch.linalg.norm(pred - target.unsqueeze(1), dim=-1)  # (B, K, T)
    ade_per_mode = dist.mean(dim=-1)  # (B, K)
    return ade_per_mode.min(dim=1).values.mean()


def min_fde(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Multi-modal FDE: for each sample, take the candidate mode with the
    lowest FDE against ground truth, then average over the batch.

    pred: (B, K, T, 2) — K candidate trajectories per sample.
    target: (B, T, 2).
    """
    dist = torch.linalg.norm(pred[:, :, -1, :] - target[:, -1:, :], dim=-1)  # (B, K)
    return dist.min(dim=1).values.mean()


def max_ade(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Worst-of-K ADE: for each sample, take the candidate mode with the
    *highest* ADE against ground truth, then average over the batch. A
    complement to min_ade -- characterizes how bad the worst mode in the set
    is, not just how good the best one is (a model can have great minADE by
    having one lucky good mode while the rest are poor).

    pred: (B, K, T, 2) — K candidate trajectories per sample.
    target: (B, T, 2).
    """
    dist = torch.linalg.norm(pred - target.unsqueeze(1), dim=-1)  # (B, K, T)
    ade_per_mode = dist.mean(dim=-1)  # (B, K)
    return ade_per_mode.max(dim=1).values.mean()


def max_fde(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Worst-of-K FDE: for each sample, take the candidate mode with the
    *highest* FDE against ground truth, then average over the batch.

    pred: (B, K, T, 2) — K candidate trajectories per sample.
    target: (B, T, 2).
    """
    dist = torch.linalg.norm(pred[:, :, -1, :] - target[:, -1:, :], dim=-1)  # (B, K)
    return dist.max(dim=1).values.mean()


def miss_rate(pred: torch.Tensor, target: torch.Tensor, threshold: float = 2.0) -> torch.Tensor:
    """Fraction of scenes "missed": the best-of-K mode (by FDE) still misses
    ground truth by more than `threshold` meters. Same 2.0m threshold as the
    Argoverse leaderboard's official Miss Rate definition.

    pred: (B, K, T, 2) — K candidate trajectories per sample.
    target: (B, T, 2).
    """
    dist = torch.linalg.norm(pred[:, :, -1, :] - target[:, -1:, :], dim=-1)  # (B, K)
    best_fde = dist.min(dim=1).values  # (B,)
    return (best_fde > threshold).float().mean()
