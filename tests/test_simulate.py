import json
from pathlib import Path

import numpy as np
import pytest
import torch

from trajectory_planner.data.dataset import NUM_OBS
from trajectory_planner.simulate import (
    build_agent_input,
    export_simulation_json,
    load_map,
    rollout,
    select_cast,
    vehicle_corners,
)

DATA_DIR = Path(__file__).parent.parent / "data" / "val"


def _straight_line_track(start_xy, velocity_xy, heading, num_steps=NUM_OBS):
    """A track moving at constant velocity for `num_steps`, ending at `start_xy`
    (i.e. positions run backwards from start_xy over num_steps*dt seconds)."""
    dt = 0.1
    vx, vy = velocity_xy
    steps = np.arange(num_steps)[::-1]
    xs = start_xy[0] - steps * vx * dt
    ys = start_xy[1] - steps * vy * dt
    return np.stack(
        [xs, ys, np.full(num_steps, vx), np.full(num_steps, vy), np.full(num_steps, heading)],
        axis=1,
    ).astype(np.float32)


def test_select_cast_orders_by_distance_and_includes_focal():
    past_by_agent = {
        "focal": _straight_line_track((0, 0), (1, 0), 0.0),
        "near": _straight_line_track((5, 0), (0, 0), 0.0),
        "far": _straight_line_track((50, 0), (0, 0), 0.0),
    }
    cast = select_cast("focal", past_by_agent, num_agents=2)
    assert cast[0] == "focal"
    assert cast[1] == "near"  # nearer than "far", so picked first when capped at 2


def test_build_agent_input_local_frame_places_agent_at_origin_facing_x():
    window_by_agent = {
        "a": _straight_line_track((10, 20), (3, 4), heading=float(np.arctan2(4, 3))),
    }
    past, neighbor_past, neighbor_mask, origin, theta, rot = build_agent_input(
        "a", window_by_agent, cast=["a"]
    )
    # Last observed step should land at local-frame origin, heading ~0.
    assert torch.allclose(past[0, -1, :2], torch.zeros(2), atol=1e-4)
    assert abs(past[0, -1, 4].item()) < 1e-4
    assert neighbor_past.shape == (1, 0, NUM_OBS, 5)
    assert neighbor_mask.shape == (1, 0, NUM_OBS)
    assert np.allclose(origin, [10, 20], atol=1e-4)


class _ConstantForwardModel(torch.nn.Module):
    """Always predicts a fixed forward displacement in the agent's local frame
    -- equivalent to continuing in a straight line at whatever speed produced
    that displacement over one 0.1s timestep."""

    def __init__(self, step_size: float, future_steps: int = 60):
        super().__init__()
        self.step_size = step_size
        self.future_steps = future_steps

    def forward(self, past, neighbor_past, neighbor_mask):
        b = past.shape[0]
        out = torch.zeros(b, self.future_steps, 2)
        out[:, :, 0] = self.step_size
        return out


def test_rollout_continues_straight_line_motion():
    """A model that always predicts 'move forward by step_size' should, in a
    world frame, produce constant-velocity straight-line motion regardless of
    the agent's initial heading -- this exercises the local<->world round trip.
    """
    heading = np.pi / 4  # 45 degrees, to make sure rotation isn't accidentally a no-op
    speed = 10.0  # m/s
    step_size = speed * 0.1  # displacement per 0.1s timestep
    velocity = (speed * np.cos(heading), speed * np.sin(heading))
    past_by_agent = {"a": _straight_line_track((0, 0), velocity, heading)}

    model = _ConstantForwardModel(step_size=step_size)
    history = rollout(model, torch.device("cpu"), cast=["a"], past_by_agent=past_by_agent, num_steps=10)

    arr = history["a"]
    assert arr.shape == (NUM_OBS + 10, 5)

    # last observed position was (0,0); after 10 steps at this velocity we
    # expect straight-line displacement of 10 * step_size along `heading`.
    expected_final = np.array(
        [10 * step_size * np.cos(heading), 10 * step_size * np.sin(heading)]
    )
    assert np.allclose(arr[-1, :2], expected_final, atol=1e-3)


def test_vehicle_corners_centered_and_oriented():
    center = np.array([10.0, -5.0])
    corners = vehicle_corners(center, heading=0.0, length=4.0, width=2.0)
    assert corners.shape == (4, 2)
    # centroid of the rectangle should be back at `center`
    assert np.allclose(corners.mean(axis=0), center, atol=1e-5)
    # facing +x (heading=0): the two "front" corners should be at x = center.x + length/2
    front_x = corners[:, 0].max()
    assert np.isclose(front_x, center[0] + 2.0, atol=1e-5)


def test_vehicle_corners_rotates_with_heading():
    center = np.array([0.0, 0.0])
    corners_0 = vehicle_corners(center, heading=0.0, length=4.0, width=2.0)
    corners_90 = vehicle_corners(center, heading=np.pi / 2, length=4.0, width=2.0)
    # rotating heading by 90 degrees should rotate the footprint by 90 degrees too:
    # what was the "front" (max x) should now be the "top" (max y).
    assert np.isclose(corners_90[:, 1].max(), corners_0[:, 0].max(), atol=1e-5)


@pytest.mark.skipif(not DATA_DIR.exists(), reason="requires downloaded scenarios in data/val")
def test_load_map_returns_nonempty_polylines_for_real_scenario():
    scenario_dir = sorted(p for p in DATA_DIR.iterdir() if p.is_dir())[0]
    map_data = load_map(scenario_dir)
    assert len(map_data["lane_centerlines"]) > 0
    assert all(cl.shape[1] == 2 for cl in map_data["lane_centerlines"])
    assert len(map_data["drivable_areas"]) > 0
    assert all(area.shape[1] == 2 for area in map_data["drivable_areas"])


def _make_world_history_and_gt():
    world_history = {
        "focal": _straight_line_track((0, 0), (1, 0), 0.0, num_steps=NUM_OBS + 5),
        "other": _straight_line_track((5, 5), (0, 1), np.pi / 2, num_steps=NUM_OBS + 5),
    }
    future_by_agent = {
        "focal": np.array([[1.0, 0.0], [2.0, 0.0]], dtype=np.float32),
        "unrelated_agent_not_in_cast": np.array([[9.0, 9.0]], dtype=np.float32),
    }
    return world_history, future_by_agent


def test_export_simulation_json_writes_valid_json_with_expected_structure(tmp_path):
    world_history, future_by_agent = _make_world_history_and_gt()
    map_data = {
        "drivable_areas": [np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float32)],
        "lane_centerlines": [np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)],
    }
    out_path = tmp_path / "sim.json"

    export_simulation_json(
        world_history, future_by_agent, focal_id="focal", map_data=map_data,
        scenario_id="test-scenario", out_path=out_path,
    )

    with open(out_path) as f:
        data = json.load(f)  # raises if not valid JSON

    assert data["meta"]["scenario_id"] == "test-scenario"
    assert data["meta"]["focal_id"] == "focal"
    assert set(data["agents"].keys()) == {"focal", "other"}
    assert data["agents"]["focal"]["is_focal"] is True
    assert data["agents"]["other"]["is_focal"] is False
    assert len(data["agents"]["focal"]["frames"]) == NUM_OBS + 5
    assert len(data["agents"]["focal"]["frames"][0]) == 3  # x, y, heading

    # only agents present in world_history (the simulated cast) should appear,
    # even though future_by_agent has an entry for an agent outside the cast
    assert set(data["ground_truth"].keys()) == {"focal"}
    assert data["ground_truth"]["focal"] == [[1.0, 0.0], [2.0, 0.0]]

    assert len(data["map"]["drivable_areas"]) == 1
    assert len(data["map"]["lane_centerlines"]) == 1


def test_export_simulation_json_handles_missing_map(tmp_path):
    world_history, future_by_agent = _make_world_history_and_gt()
    out_path = tmp_path / "sim_no_map.json"

    export_simulation_json(
        world_history, future_by_agent, focal_id="focal", map_data=None,
        scenario_id="test-scenario", out_path=out_path,
    )

    with open(out_path) as f:
        data = json.load(f)
    assert data["map"]["drivable_areas"] == []
    assert data["map"]["lane_centerlines"] == []
