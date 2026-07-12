"""Loss functions, keyed by model type so `train.py` can stay model-agnostic."""

import torch
import torch.nn.functional as F

from trajectory_planner.data.collate import Batch
from trajectory_planner.geometry import wrap_angle

MAX_ACCEL = 4.0  # m/s^2 -- comfortable-driving longitudinal accel/braking bound
MAX_LATERAL_ACCEL = 4.0  # m/s^2 -- comfortable-driving cornering (centripetal) bound


def single_mode_loss(model: torch.nn.Module, batch: Batch) -> torch.Tensor:
    pred = model(batch.past, batch.neighbor_past, batch.neighbor_mask)
    return F.smooth_l1_loss(pred, batch.future)


def trajectory_kinematics(trajs: torch.Tensor, dt: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    """Derives implied longitudinal and lateral (centripetal) acceleration
    from predicted positions via double finite-differencing. Shared by
    plausibility_penalty (training) and scripts/check_plausibility.py
    (diagnostic) so the two can't drift apart.

    trajs: (B, K, T, 2). Returns (accel, lateral_accel), each (B, K, T-2).
    """
    velocity = (trajs[:, :, 1:, :] - trajs[:, :, :-1, :]) / dt  # (B, K, T-1, 2)
    speed = torch.linalg.norm(velocity, dim=-1)  # (B, K, T-1)
    heading = torch.atan2(velocity[..., 1], velocity[..., 0])  # (B, K, T-1)

    accel = (speed[:, :, 1:] - speed[:, :, :-1]) / dt  # (B, K, T-2)
    turn_rate = wrap_angle(heading[:, :, 1:] - heading[:, :, :-1]) / dt  # (B, K, T-2)
    lateral_accel = speed[:, :, 1:] * turn_rate  # (B, K, T-2)
    return accel, lateral_accel


def plausibility_penalty(trajs: torch.Tensor, dt: float = 0.1) -> torch.Tensor:
    """Soft penalty for kinematically implausible predicted trajectories,
    applied to *every* one of the K modes -- not just the winning one -- since
    the goal is bounding how bad the worst mode in the set can be, not
    optimizing the single mode already being pulled toward ground truth.

    Bounds longitudinal acceleration and lateral (centripetal) acceleration
    -- speed * turn_rate -- rather than a flat turn-rate limit, since that
    correctly allows sharp turns at low speed and restricts them at high
    speed, matching how vehicles actually corner.

    trajs: (B, K, T, 2) predicted positions, any consistent local frame.
    """
    accel, lateral_accel = trajectory_kinematics(trajs, dt)
    accel_penalty = torch.relu(accel.abs() - MAX_ACCEL) ** 2
    lateral_penalty = torch.relu(lateral_accel.abs() - MAX_LATERAL_ACCEL) ** 2
    return accel_penalty.mean() + lateral_penalty.mean()


def multimodal_loss(
    model: torch.nn.Module,
    batch: Batch,
    cls_weight: float = 1.0,
    plausibility_weight: float = 0.0,
) -> torch.Tensor:
    """Winner-takes-all (MTP-style): only the closest-to-ground-truth mode is
    regressed against, while a classification loss teaches the probability
    head to predict which mode will win. Avoids all modes collapsing to the
    mean trajectory, which a naive average-over-all-modes loss would cause.

    plausibility_weight (default 0, off) adds a kinematic-plausibility
    penalty -- see plausibility_penalty -- to bound the worst-case mode
    without reducing mode diversity (unlike shrinking K, this doesn't trade
    away coverage of legitimate maneuvers). Applied only to the *non-winning*
    modes: an earlier version penalized every mode including the winner and
    found a much steeper accuracy cost than expected (minADE nearly doubled
    even at a tiny weight) -- because traj_head is one shared linear layer
    producing all K modes at once, constraining the other modes' smoothness
    was fighting the winner's own regression signal. Excluding the winner
    lets it optimize purely for accuracy while still bounding every other
    mode that could end up being the worst one.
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
    loss = reg_loss + cls_weight * cls_loss

    k = trajs.shape[1]
    if plausibility_weight > 0 and k > 1:
        non_winner_mask = torch.ones(trajs.shape[0], k, dtype=torch.bool, device=trajs.device)
        non_winner_mask[b, winner] = False
        non_winner_trajs = trajs[non_winner_mask].view(trajs.shape[0], k - 1, *trajs.shape[2:])
        loss = loss + plausibility_weight * plausibility_penalty(non_winner_trajs)
    return loss
