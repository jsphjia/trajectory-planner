import math

import torch

from trajectory_planner.metrics import ade, fde, max_ade, max_fde, min_ade, min_fde, miss_rate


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


def test_min_ade_fde_pick_the_best_mode():
    target = torch.zeros(1, 3, 2)
    target[0, :, 0] = 5.0  # ground truth is constant offset of 5 in x

    pred = torch.zeros(1, 3, 3, 2)  # (B=1, K=3, T=3, 2)
    pred[0, 0, :, 0] = 0.0  # mode 0: off by 5 the whole way (worst)
    pred[0, 1, :, 0] = 5.0  # mode 1: exact match (best)
    pred[0, 2, :, 0] = 4.0  # mode 2: off by 1 (middle)

    assert math.isclose(min_ade(pred, target).item(), 0.0, abs_tol=1e-5)
    assert math.isclose(min_fde(pred, target).item(), 0.0, abs_tol=1e-5)


def test_min_ade_fde_averages_over_batch_after_picking_best_mode():
    target = torch.zeros(2, 2, 2)
    pred = torch.zeros(2, 2, 2, 2)  # (B=2, K=2, T=2, 2)
    # sample 0: best mode has ADE/FDE 0
    pred[0, 0, :, 0] = 0.0
    pred[0, 1, :, 0] = 10.0
    # sample 1: best mode has ADE/FDE 2
    pred[1, 0, :, 0] = 2.0
    pred[1, 1, :, 0] = 20.0

    assert math.isclose(min_ade(pred, target).item(), 1.0, abs_tol=1e-5)  # mean(0, 2)
    assert math.isclose(min_fde(pred, target).item(), 1.0, abs_tol=1e-5)


def test_max_ade_fde_pick_the_worst_mode():
    target = torch.zeros(1, 3, 2)
    target[0, :, 0] = 5.0  # ground truth is constant offset of 5 in x

    pred = torch.zeros(1, 3, 3, 2)  # (B=1, K=3, T=3, 2)
    pred[0, 0, :, 0] = 0.0  # mode 0: off by 5 the whole way (worst)
    pred[0, 1, :, 0] = 5.0  # mode 1: exact match (best)
    pred[0, 2, :, 0] = 4.0  # mode 2: off by 1 (middle)

    assert math.isclose(max_ade(pred, target).item(), 5.0, abs_tol=1e-5)
    assert math.isclose(max_fde(pred, target).item(), 5.0, abs_tol=1e-5)


def test_max_ade_fde_averages_over_batch_after_picking_worst_mode():
    target = torch.zeros(2, 2, 2)
    pred = torch.zeros(2, 2, 2, 2)  # (B=2, K=2, T=2, 2)
    # sample 0: worst mode has ADE/FDE 10
    pred[0, 0, :, 0] = 0.0
    pred[0, 1, :, 0] = 10.0
    # sample 1: worst mode has ADE/FDE 20
    pred[1, 0, :, 0] = 2.0
    pred[1, 1, :, 0] = 20.0

    assert math.isclose(max_ade(pred, target).item(), 15.0, abs_tol=1e-5)  # mean(10, 20)
    assert math.isclose(max_fde(pred, target).item(), 15.0, abs_tol=1e-5)


def test_max_ade_fde_equals_min_when_k_is_one():
    target = torch.zeros(3, 2, 2)
    pred = torch.randn(3, 1, 2, 2)
    assert math.isclose(max_ade(pred, target).item(), min_ade(pred, target).item(), abs_tol=1e-5)
    assert math.isclose(max_fde(pred, target).item(), min_fde(pred, target).item(), abs_tol=1e-5)


def test_miss_rate_all_hit_when_best_mode_within_threshold():
    target = torch.zeros(2, 1, 2)
    pred = torch.zeros(2, 2, 1, 2)
    pred[0, 0, 0, 0] = 1.0  # best-mode FDE = 1.0m, within default 2.0m threshold
    pred[1, 0, 0, 0] = 1.9  # best-mode FDE = 1.9m, still within threshold
    assert miss_rate(pred, target).item() == 0.0


def test_miss_rate_all_miss_when_best_mode_exceeds_threshold():
    target = torch.zeros(2, 1, 2)
    pred = torch.zeros(2, 2, 1, 2)
    pred[0, :, 0, 0] = 5.0  # every mode misses by 5m
    pred[1, :, 0, 0] = 10.0  # every mode misses by 10m
    assert miss_rate(pred, target).item() == 1.0


def test_miss_rate_averages_hits_and_misses():
    target = torch.zeros(4, 1, 2)
    pred = torch.zeros(4, 1, 1, 2)  # K=1, so "best" mode is the only mode
    pred[0, 0, 0, 0] = 1.0  # hit (within 2.0m)
    pred[1, 0, 0, 0] = 2.0  # hit (exactly at threshold, not a miss)
    pred[2, 0, 0, 0] = 2.01  # miss (just over threshold)
    pred[3, 0, 0, 0] = 100.0  # miss
    assert math.isclose(miss_rate(pred, target).item(), 0.5, abs_tol=1e-5)


def test_miss_rate_custom_threshold():
    target = torch.zeros(1, 1, 2)
    pred = torch.zeros(1, 1, 1, 2)
    pred[0, 0, 0, 0] = 3.0
    assert miss_rate(pred, target, threshold=2.0).item() == 1.0
    assert miss_rate(pred, target, threshold=5.0).item() == 0.0
