"""Batched torch equivalents of data/dataset.py's per-scenario numpy rotation
convention, used to re-center a sliding window onto a new reference frame
mid-batch (needed for closed-loop training, where each virtual rollout step
re-centers on the agent's just-predicted position/heading).
"""

import torch


def rotation_matrix(theta: torch.Tensor) -> torch.Tensor:
    """theta: (B,) -> (B, 2, 2). Same convention as dataset._rotation_matrix:
    rotates world-frame vectors into the local frame where heading `theta`
    becomes 0."""
    c, s = torch.cos(theta), torch.sin(theta)
    row0 = torch.stack([c, s], dim=-1)
    row1 = torch.stack([-s, c], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return (angle + torch.pi) % (2 * torch.pi) - torch.pi


def recenter_window(
    window: torch.Tensor, new_origin: torch.Tensor, new_theta: torch.Tensor
) -> torch.Tensor:
    """Re-expresses a (B, T, 5) [x, y, vx, vy, heading] window -- currently in
    some local frame -- into a new local frame centered at `new_origin` (B, 2)
    with heading `new_theta` (B,), both given in the window's current frame.
    """
    rot = rotation_matrix(new_theta)  # (B, 2, 2)
    pos = window[..., :2] - new_origin.unsqueeze(1)
    pos_local = torch.einsum("bij,btj->bti", rot, pos)
    vel_local = torch.einsum("bij,btj->bti", rot, window[..., 2:4])
    heading_local = wrap_angle(window[..., 4] - new_theta.unsqueeze(1))
    return torch.cat([pos_local, vel_local, heading_local.unsqueeze(-1)], dim=-1)


def uncenter_point(
    point: torch.Tensor, origin: torch.Tensor, theta: torch.Tensor
) -> torch.Tensor:
    """Inverse of `recenter_window` for a single (B, 5) point: given a point
    expressed in the frame centered at (origin, theta) -- both given in some
    outer/parent frame -- returns the point re-expressed in that outer frame.
    """
    rot = rotation_matrix(theta)  # (B, 2, 2): outer -> inner
    inv_rot = rot.transpose(-1, -2)  # inner -> outer (rotation matrices are orthonormal)
    pos_outer = torch.einsum("bij,bj->bi", inv_rot, point[..., :2]) + origin
    vel_outer = torch.einsum("bij,bj->bi", inv_rot, point[..., 2:4])
    heading_outer = wrap_angle(point[..., 4] + theta)
    return torch.cat([pos_outer, vel_outer, heading_outer.unsqueeze(-1)], dim=-1)
