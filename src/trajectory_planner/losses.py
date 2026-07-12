"""Loss functions, keyed by model type so `train.py` can stay model-agnostic."""

import torch
import torch.nn.functional as F

from trajectory_planner.data.collate import Batch


def single_mode_loss(model: torch.nn.Module, batch: Batch) -> torch.Tensor:
    pred = model(batch.past, batch.neighbor_past, batch.neighbor_mask)
    return F.smooth_l1_loss(pred, batch.future)


def multimodal_loss(model: torch.nn.Module, batch: Batch, cls_weight: float = 1.0) -> torch.Tensor:
    """Winner-takes-all (MTP-style): only the closest-to-ground-truth mode is
    regressed against, while a classification loss teaches the probability
    head to predict which mode will win. Avoids all modes collapsing to the
    mean trajectory, which a naive average-over-all-modes loss would cause.
    """
    trajs, logits = model(
        batch.past, batch.neighbor_past, batch.neighbor_mask, batch.map_polylines, batch.map_point_mask
    )  # (B,K,T,2), (B,K)
    target = batch.future.unsqueeze(1)  # (B, 1, T, 2)
    dist = torch.linalg.norm(trajs - target, dim=-1).mean(dim=-1)  # (B, K) per-mode ADE
    winner = dist.argmin(dim=1)  # (B,)

    b = torch.arange(trajs.shape[0], device=trajs.device)
    reg_loss = F.smooth_l1_loss(trajs[b, winner], batch.future)
    cls_loss = F.cross_entropy(logits, winner)
    return reg_loss + cls_weight * cls_loss
