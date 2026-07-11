import math

import torch

from trajectory_planner.metrics import ade, fde


def test_ade_fde_zero_for_identical_trajectories():
    traj = torch.randn(4, 60, 2)
    assert ade(traj, traj).item() == 0.0
    assert fde(traj, traj).item() == 0.0


def test_ade_fde_known_constant_offset():
    pred = torch.zeros(1, 3, 2)
    target = torch.zeros(1, 3, 2)
    target[0, :, 0] = 3.0  # constant offset of 3 in x for every timestep
    assert math.isclose(ade(pred, target).item(), 3.0, abs_tol=1e-5)
    assert math.isclose(fde(pred, target).item(), 3.0, abs_tol=1e-5)


def test_fde_only_uses_last_timestep():
    pred = torch.zeros(1, 2, 2)
    target = torch.zeros(1, 2, 2)
    target[0, 0, 0] = 100.0  # large error at first step, ignored by FDE
    target[0, 1, 0] = 5.0  # error at final step
    assert math.isclose(fde(pred, target).item(), 5.0, abs_tol=1e-5)
    assert math.isclose(ade(pred, target).item(), 52.5, abs_tol=1e-5)
