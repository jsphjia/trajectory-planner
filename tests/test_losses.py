from pathlib import Path

import pytest
import torch

from trajectory_planner.data.collate import Batch
from trajectory_planner.data.dataset import NUM_FUTURE, NUM_OBS, TrajectoryDataset
from trajectory_planner.losses import (
    MAX_ACCEL,
    MAX_LATERAL_ACCEL,
    ROAD_ADHERENCE_CAP,
    ROAD_ADHERENCE_TOLERANCE,
    multimodal_loss,
    plausibility_penalty,
    road_adherence_penalty,
)

DATA_DIR = Path(__file__).parent.parent / "data" / "val"


def _straight_constant_speed_traj(speed: float = 10.0, steps: int = 60, dt: float = 0.1):
    """A perfectly straight, constant-speed trajectory: zero acceleration,
    zero turn rate -- should incur no plausibility penalty at all."""
    t = torch.arange(steps, dtype=torch.float32) * dt
    x = speed * t
    y = torch.zeros(steps)
    return torch.stack([x, y], dim=-1)  # (T, 2)


def test_zero_penalty_for_straight_constant_speed_trajectory():
    traj = _straight_constant_speed_traj()
    trajs = traj.view(1, 1, -1, 2)  # (B=1, K=1, T, 2)
    penalty = plausibility_penalty(trajs)
    assert penalty.item() < 1e-6


def _jump_velocity_traj(v_before: float, v_after: float, steps: int = 10, dt: float = 0.1):
    """A straight-line trajectory whose implied velocity is `v_before` for the
    first half of the window, then jumps to `v_after` -- the jump is what
    produces a large (v_after - v_before) / dt acceleration spike."""
    half = steps // 2
    velocities = torch.cat([torch.full((half,), v_before), torch.full((steps - half - 1, ), v_after)])
    dx = velocities * dt
    x = torch.cat([torch.zeros(1), torch.cumsum(dx, dim=0)])
    y = torch.zeros(steps)
    return torch.stack([x, y], dim=-1)  # (T, 2)


def test_penalty_triggers_on_excessive_longitudinal_acceleration():
    # velocity jumps from 0 to 100 m/s partway through -- absurd acceleration
    traj = _jump_velocity_traj(v_before=0.0, v_after=100.0).view(1, 1, -1, 2)
    penalty = plausibility_penalty(traj)
    assert penalty.item() > 0


def test_penalty_triggers_on_excessive_lateral_acceleration():
    """A sharp 90-degree turn taken at high speed within one timestep implies
    a huge centripetal (lateral) acceleration."""
    steps, dt = 5, 0.1
    speed = 20.0  # m/s -- fast
    pts = [[0.0, 0.0], [speed * dt, 0.0], [speed * dt, speed * dt]]  # sharp corner
    pts += [[speed * dt, speed * dt * (i + 2)] for i in range(steps - len(pts))]
    traj = torch.tensor(pts[:steps], dtype=torch.float32).view(1, 1, steps, 2)

    penalty = plausibility_penalty(traj)
    assert penalty.item() > 0


def test_penalty_reflects_every_mode_not_just_one():
    """A batch with one compliant mode and one wildly-violating mode should
    have nonzero penalty -- the function doesn't know or care which mode
    would be selected as any kind of 'winner'."""
    compliant = _straight_constant_speed_traj(steps=10)
    violating = _jump_velocity_traj(v_before=0.0, v_after=200.0, steps=10)

    trajs = torch.stack([compliant, violating], dim=0).unsqueeze(0)  # (B=1, K=2, T, 2)
    penalty = plausibility_penalty(trajs)
    assert penalty.item() > 0


def test_bounds_are_named_and_symmetric_reasonable_values():
    # sanity-check the constants themselves haven't drifted to something silly
    assert MAX_ACCEL > 0
    assert MAX_LATERAL_ACCEL > 0


def test_road_adherence_zero_when_on_the_lane():
    pred_pos = torch.tensor([[5.0, 0.0]])  # sits exactly on a map point
    map_polylines = torch.zeros(1, 1, 10, 2)
    map_polylines[0, 0, 3] = torch.tensor([5.0, 0.0])
    map_point_mask = torch.zeros(1, 1, 10, dtype=torch.bool)
    map_point_mask[0, 0, :5] = True

    penalty = road_adherence_penalty(pred_pos, map_polylines, map_point_mask)
    assert penalty.item() == 0.0


def test_road_adherence_penalizes_distance_beyond_tolerance():
    pred_pos = torch.tensor([[0.0, 0.0]])
    map_polylines = torch.zeros(1, 1, 10, 2)
    map_polylines[0, 0, 0] = torch.tensor([20.0, 0.0])  # nearest lane point is 20m away
    map_point_mask = torch.zeros(1, 1, 10, dtype=torch.bool)
    map_point_mask[0, 0, 0] = True

    penalty = road_adherence_penalty(pred_pos, map_polylines, map_point_mask)
    expected = min(20.0 - ROAD_ADHERENCE_TOLERANCE, ROAD_ADHERENCE_CAP)
    assert penalty.item() == pytest.approx(expected, abs=1e-4)


def test_road_adherence_caps_at_extreme_distance():
    pred_pos = torch.tensor([[0.0, 0.0]])
    map_polylines = torch.zeros(1, 1, 10, 2)
    map_polylines[0, 0, 0] = torch.tensor([500.0, 0.0])  # way off the map
    map_point_mask = torch.zeros(1, 1, 10, dtype=torch.bool)
    map_point_mask[0, 0, 0] = True

    penalty = road_adherence_penalty(pred_pos, map_polylines, map_point_mask)
    assert penalty.item() == pytest.approx(ROAD_ADHERENCE_CAP, abs=1e-4)


def test_road_adherence_handles_zero_map_segments():
    pred_pos = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    map_polylines = torch.zeros(2, 0, 10, 2)
    map_point_mask = torch.zeros(2, 0, 10, dtype=torch.bool)

    penalty = road_adherence_penalty(pred_pos, map_polylines, map_point_mask)
    assert penalty.item() == 0.0


def test_road_adherence_handles_all_masked_points():
    pred_pos = torch.tensor([[0.0, 0.0]])
    map_polylines = torch.randn(1, 1, 10, 2)
    map_point_mask = torch.zeros(1, 1, 10, dtype=torch.bool)  # no valid points at all

    penalty = road_adherence_penalty(pred_pos, map_polylines, map_point_mask)
    assert penalty.item() == 0.0


@pytest.mark.skipif(not DATA_DIR.exists(), reason="requires downloaded scenarios in data/val")
def test_ground_truth_trajectories_penalized_far_less_than_a_broken_trajectory():
    """The bounds should reflect real driving, not be arbitrarily strict.

    Real *tracked* (not smoothed) positions have measurement noise that gets
    amplified by double-differencing into occasional nonzero penalty even
    for legitimate driving -- so this doesn't assert near-zero, it asserts
    real data scores orders of magnitude better than a trajectory that's
    actually kinematically broken (the comparison that actually matters for
    training: the penalty should clearly separate real from broken).
    """
    ds = TrajectoryDataset(DATA_DIR)
    futures = torch.stack([ds[i].future_full[:, :2] for i in range(min(50, len(ds)))])
    real_penalty = plausibility_penalty(futures.unsqueeze(1)).item()  # (B, K=1, T, 2)

    broken = _jump_velocity_traj(v_before=0.0, v_after=200.0, steps=60)
    broken_penalty = plausibility_penalty(broken.view(1, 1, -1, 2)).item()

    assert real_penalty < broken_penalty / 100


def _dummy_batch(future: torch.Tensor) -> Batch:
    b = future.shape[0]
    return Batch(
        scenario_ids=[str(i) for i in range(b)],
        past=torch.zeros(b, NUM_OBS, 5),
        future=future,
        neighbor_past=torch.zeros(b, 0, NUM_OBS, 5),
        neighbor_mask=torch.zeros(b, 0, NUM_OBS, dtype=torch.bool),
        origin=torch.zeros(b, 2),
        theta=torch.zeros(b),
        future_full=torch.zeros(b, NUM_FUTURE, 5),
        neighbor_future=torch.zeros(b, 0, NUM_FUTURE, 5),
        neighbor_future_mask=torch.zeros(b, 0, NUM_FUTURE, dtype=torch.bool),
        map_polylines=torch.zeros(b, 0, 10, 2),
        map_point_mask=torch.zeros(b, 0, 10, dtype=torch.bool),
        lane_centerlines=[[] for _ in range(b)],
    )


class _StubModel(torch.nn.Module):
    def __init__(self, trajs: torch.Tensor, logits: torch.Tensor):
        super().__init__()
        self.trajs, self.logits = trajs, logits

    def forward(self, *args, **kwargs):
        return self.trajs, self.logits


def test_plausibility_penalty_excludes_the_winning_mode():
    """A kinematically-broken trajectory should be exempt from the
    plausibility penalty when it's the winner (exact match to ground truth),
    but penalized when the identical trajectory is a non-winner instead --
    demonstrating only non-winning modes are constrained.
    """
    broken = _jump_velocity_traj(v_before=0.0, v_after=200.0, steps=NUM_FUTURE)
    compliant = _straight_constant_speed_traj(steps=NUM_FUTURE)
    logits = torch.zeros(1, 2)

    # Case A: broken is the WINNER (ground truth == broken, exact match).
    trajs_a = torch.stack([broken, compliant], dim=0).unsqueeze(0)
    batch_a = _dummy_batch(broken.unsqueeze(0))
    loss_a = multimodal_loss(_StubModel(trajs_a, logits), batch_a, cls_weight=0.0, plausibility_weight=1.0)

    # Case B: broken is a NON-winner (ground truth == compliant instead).
    trajs_b = torch.stack([compliant, broken], dim=0).unsqueeze(0)
    batch_b = _dummy_batch(compliant.unsqueeze(0))
    loss_b = multimodal_loss(_StubModel(trajs_b, logits), batch_b, cls_weight=0.0, plausibility_weight=1.0)

    assert loss_a.item() < 1e-4  # winner regresses exactly + is exempt from the penalty
    assert loss_b.item() > loss_a.item()  # same broken trajectory, now penalized as a non-winner


def test_plausibility_weight_zero_is_a_no_op():
    broken = _jump_velocity_traj(v_before=0.0, v_after=200.0, steps=NUM_FUTURE)
    compliant = _straight_constant_speed_traj(steps=NUM_FUTURE)
    logits = torch.zeros(1, 2)
    trajs = torch.stack([compliant, broken], dim=0).unsqueeze(0)
    batch = _dummy_batch(compliant.unsqueeze(0))

    loss_off = multimodal_loss(_StubModel(trajs, logits), batch, cls_weight=0.0, plausibility_weight=0.0)
    assert loss_off.item() < 1e-4  # winner matches exactly, no plausibility term applied at all


def test_multimodal_loss_handles_single_mode_without_crashing():
    """K=1: there are no non-winning modes to penalize. Should be a no-op,
    not a crash or NaN from an empty tensor reduction."""
    traj = _straight_constant_speed_traj(steps=NUM_FUTURE)
    trajs = traj.view(1, 1, NUM_FUTURE, 2)
    logits = torch.zeros(1, 1)
    batch = _dummy_batch(traj.unsqueeze(0))

    loss = multimodal_loss(_StubModel(trajs, logits), batch, cls_weight=1.0, plausibility_weight=1.0)
    assert torch.isfinite(loss)
