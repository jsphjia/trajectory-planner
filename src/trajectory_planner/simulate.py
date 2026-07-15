"""Closed-loop multi-agent rollout: starting from a real scenario's observed
window, repeatedly predict one step ahead for every simulated agent, feed
each prediction back as that agent's newest "observed" position, and repeat.
Because every agent's neighbor context is rebuilt from the others' *simulated*
(not ground-truth) positions each step, agents actually react to each other's
predicted moves as the rollout unfolds.

Unlike the rest of the pipeline -- which works entirely in one focal agent's
ego-centric local frame -- this module works in a shared WORLD frame across
all simulated agents, building each agent's local frame fresh at every step
(same rotation/translation convention as data/dataset.py).

Two kinds of models can drive the rollout:
  - The one-shot forecasting models (GRU/Transformer/MultiModalTransformer):
    unchanged, still predict a full future in one shot. Only the first
    predicted step is kept each iteration, and velocity/heading for that new
    step are derived by finite-differencing consecutive world positions,
    since these models don't predict them directly -- a known source of
    instability over long rollouts (see README).
  - DynamicsModel: a single-step predictor trained specifically for this
    rollout (see train_dynamics.py), which predicts position, velocity, and
    heading directly for the next step. No finite-differencing needed.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Polygon as MplPolygon

from trajectory_planner.data.dataset import (
    DYNAMIC_OBJECT_TYPES,
    NUM_OBS,
    _rotation_matrix,
    _wrap_angle,
    select_nearby_polylines,
)
from trajectory_planner.data.map import load_lane_centerlines
from trajectory_planner.models.dynamics import DynamicsModel, decode_heading
from trajectory_planner.train import MODEL_REGISTRY, get_device

TIMESTEP_SECONDS = 0.1  # Argoverse 2 is sampled at 10Hz


def load_world_frame_tracks(
    scenario_dir: Path,
) -> tuple[str, dict[str, np.ndarray], dict[str, np.ndarray], str]:
    """Extracts raw WORLD-frame (no transform) tracks for every dynamic agent
    with a full NUM_OBS-step observed history.

    Returns (focal_id, past_by_agent, future_by_agent, scenario_id):
      past_by_agent[track_id]: (NUM_OBS, 5) [x, y, vx, vy, heading]
      future_by_agent[track_id]: (n_future, 2) [x, y] ground truth, for
        whichever agents happen to have future rows (only the focal agent is
        guaranteed a full future; others may have none/partial).
    """
    parquet_path = next(scenario_dir.glob("scenario_*.parquet"))
    df = pd.read_parquet(parquet_path)
    focal_id = df["focal_track_id"].iloc[0]

    past_by_agent: dict[str, np.ndarray] = {}
    future_by_agent: dict[str, np.ndarray] = {}
    for track_id, group in df.groupby("track_id"):
        obj_type = group["object_type"].iloc[0]
        if obj_type not in DYNAMIC_OBJECT_TYPES and track_id != focal_id:
            continue

        past_rows = group[group["observed"]].sort_values("timestep")
        if len(past_rows) != NUM_OBS:
            continue
        past_by_agent[track_id] = past_rows[
            ["position_x", "position_y", "velocity_x", "velocity_y", "heading"]
        ].to_numpy(dtype=np.float32)

        future_rows = group[~group["observed"]].sort_values("timestep")
        if len(future_rows) > 0:
            future_by_agent[track_id] = future_rows[["position_x", "position_y"]].to_numpy(
                dtype=np.float32
            )

    return focal_id, past_by_agent, future_by_agent, scenario_dir.name


def load_map(scenario_dir: Path) -> dict[str, list[np.ndarray]]:
    """Parses the scenario's log_map_archive JSON for background rendering:
    drivable-area polygons and lane centerlines, in the same world frame as
    load_world_frame_tracks (no transform needed).
    """
    map_path = next(scenario_dir.glob("log_map_archive_*.json"))
    with open(map_path) as f:
        data = json.load(f)

    drivable_areas = [
        np.array([[p["x"], p["y"]] for p in a["area_boundary"]], dtype=np.float32)
        for a in data["drivable_areas"].values()
    ]
    return {
        "drivable_areas": drivable_areas,
        "lane_centerlines": load_lane_centerlines(scenario_dir),
    }


def vehicle_corners(
    center: np.ndarray, heading: float, length: float = 4.5, width: float = 2.0
) -> np.ndarray:
    """Returns the (4, 2) world-frame corners of a vehicle footprint centered
    at `center` and oriented along `heading` (standard angle from +x axis)."""
    c, s = np.cos(heading), np.sin(heading)
    rot = np.array([[c, -s], [s, c]])  # body frame (+x = forward) -> world frame
    local_corners = np.array(
        [
            [length / 2, width / 2],
            [length / 2, -width / 2],
            [-length / 2, -width / 2],
            [-length / 2, width / 2],
        ]
    )
    return local_corners @ rot.T + center


def select_cast(focal_id: str, past_by_agent: dict[str, np.ndarray], num_agents: int = 6) -> list[str]:
    """Focal agent + the `num_agents - 1` nearest other agents (by last
    observed distance) that have a full observed history -- the set of
    vehicles actually simulated and animated together.
    """
    if focal_id not in past_by_agent:
        raise ValueError(f"focal agent {focal_id} lacks a full observed history")
    focal_pos = past_by_agent[focal_id][-1, :2]
    others = [tid for tid in past_by_agent if tid != focal_id]
    others.sort(key=lambda tid: float(np.linalg.norm(past_by_agent[tid][-1, :2] - focal_pos)))
    return [focal_id] + others[: num_agents - 1]


def build_agent_input(
    agent_id: str,
    window_by_agent: dict[str, np.ndarray],
    cast: list[str],
    max_neighbors: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, float, np.ndarray]:
    """Builds `agent_id`'s local-frame model input from the current world-frame
    sliding windows of every agent in `cast`. Returns
    (past, neighbor_past, neighbor_mask, origin, theta, rot) -- origin/theta/rot
    are needed to transform the prediction back to world coordinates.
    """
    window = window_by_agent[agent_id]
    origin = window[-1, :2].copy()
    theta = float(window[-1, 4])
    rot = _rotation_matrix(theta)

    def to_local(w: np.ndarray) -> np.ndarray:
        pos_local = (rot @ (w[:, :2] - origin).T).T
        vel_local = (rot @ w[:, 2:4].T).T
        heading_local = _wrap_angle(w[:, 4] - theta)
        return np.concatenate([pos_local, vel_local, heading_local[:, None]], axis=1).astype(
            np.float32
        )

    past_local = to_local(window)

    neighbor_ids = [tid for tid in cast if tid != agent_id]
    neighbor_ids.sort(key=lambda tid: float(np.linalg.norm(window_by_agent[tid][-1, :2] - origin)))
    neighbor_ids = neighbor_ids[:max_neighbors]

    neighbor_past = np.zeros((len(neighbor_ids), NUM_OBS, 5), dtype=np.float32)
    for i, tid in enumerate(neighbor_ids):
        neighbor_past[i] = to_local(window_by_agent[tid])
    # every cast member always has a full NUM_OBS window (rollout maintains it), so no padding
    neighbor_mask = np.ones((len(neighbor_ids), NUM_OBS), dtype=bool)

    return (
        torch.from_numpy(past_local).unsqueeze(0),
        torch.from_numpy(neighbor_past).unsqueeze(0),
        torch.from_numpy(neighbor_mask).unsqueeze(0),
        origin,
        theta,
        rot,
    )


@torch.no_grad()
def rollout(
    model: torch.nn.Module,
    device: torch.device,
    cast: list[str],
    past_by_agent: dict[str, np.ndarray],
    num_steps: int = 60,
    max_neighbors: int = 20,
    lane_centerlines: list[np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Runs the closed-loop simulation for `num_steps`, returning each cast
    agent's full world-frame history: (NUM_OBS + num_steps, 5).

    `lane_centerlines` (world frame) is only used when `model.use_map` is
    True -- each agent's nearby subset is recomputed fresh at every step from
    its current (moving) position/heading, same idea as train_dynamics.py's
    per-unroll-step map context, just already in world frame here since this
    module doesn't use the dataset's ego-local-frame convention.
    """
    window_by_agent = {tid: past_by_agent[tid].copy() for tid in cast}
    full_history = {tid: [row.copy() for row in past_by_agent[tid]] for tid in cast}
    use_map = getattr(model, "use_map", False) and lane_centerlines is not None

    for _ in range(num_steps):
        new_steps = {}
        for agent_id in cast:
            past, neighbor_past, neighbor_mask, origin, theta, rot = build_agent_input(
                agent_id, window_by_agent, cast, max_neighbors
            )
            if use_map:
                map_polylines_np, map_mask_np = select_nearby_polylines(lane_centerlines, origin, rot)
                map_polylines = torch.from_numpy(map_polylines_np).unsqueeze(0).to(device)
                map_mask = torch.from_numpy(map_mask_np).unsqueeze(0).to(device)
                pred = model(
                    past.to(device), neighbor_past.to(device), neighbor_mask.to(device), map_polylines, map_mask
                )
            else:
                pred = model(past.to(device), neighbor_past.to(device), neighbor_mask.to(device))

            if isinstance(model, DynamicsModel):
                # Predicts position, velocity, and heading directly -- no
                # finite-differencing, so no noise amplification/looping.
                out = pred[0].cpu().numpy()
                next_local_pos = out[:2]
                next_local_vel = out[2:4]
                heading_local = float(decode_heading(pred[0]).item())

                next_world_pos = rot.T @ next_local_pos + origin
                vel = rot.T @ next_local_vel  # vector: rotate only, no translation
                heading = float(_wrap_angle(np.array(heading_local + theta)))
            else:
                if isinstance(pred, tuple):  # multi-modal model: (trajs, logits)
                    trajs, logits = pred
                    top = int(logits[0].argmax())
                    next_local = trajs[0, top, 0].cpu().numpy()
                else:
                    next_local = pred[0, 0].cpu().numpy()

                next_world_pos = rot.T @ next_local + origin
                last_pos = window_by_agent[agent_id][-1, :2]
                vel = (next_world_pos - last_pos) / TIMESTEP_SECONDS
                heading = (
                    float(np.arctan2(vel[1], vel[0]))
                    if np.linalg.norm(vel) > 1e-3
                    else float(window_by_agent[agent_id][-1, 4])
                )

            new_steps[agent_id] = np.array(
                [next_world_pos[0], next_world_pos[1], vel[0], vel[1], heading], dtype=np.float32
            )

        for agent_id in cast:
            window_by_agent[agent_id] = np.concatenate(
                [window_by_agent[agent_id][1:], new_steps[agent_id][None, :]], axis=0
            )
            full_history[agent_id].append(new_steps[agent_id])

    return {tid: np.stack(full_history[tid]) for tid in cast}


def animate_simulation(
    world_history: dict[str, np.ndarray],
    future_by_agent: dict[str, np.ndarray],
    focal_id: str,
    out_path: Path,
    fps: int = 10,
    map_data: dict[str, list[np.ndarray]] | None = None,
    trail_frames: int = 20,
) -> None:
    agent_ids = list(world_history.keys())
    total_frames = next(iter(world_history.values())).shape[0]
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(agent_ids), 2)))

    all_xy = np.concatenate([arr[:, :2] for arr in world_history.values()], axis=0)
    xmin, ymin = all_xy.min(axis=0) - 10
    xmax, ymax = all_xy.max(axis=0) + 10

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_facecolor("#dfe3e8")
    ax.set_title("Closed-loop simulation (solid = simulated, dashed = ground truth)")

    if map_data is not None:
        for area in map_data["drivable_areas"]:
            ax.add_patch(MplPolygon(area, closed=True, facecolor="#eef1f4", edgecolor="none", zorder=0))
        for centerline in map_data["lane_centerlines"]:
            ax.plot(
                centerline[:, 0], centerline[:, 1], "--", color="white", linewidth=1, zorder=1
            )

    trails, cars, gt_lines = {}, {}, {}
    for i, tid in enumerate(agent_ids):
        color = colors[i]
        label = "focal (simulated)" if tid == focal_id else None
        (trail,) = ax.plot([], [], "-", color=color, linewidth=1.5, alpha=0.6, zorder=2, label=label)
        car = MplPolygon(np.zeros((4, 2)), closed=True, facecolor=color, edgecolor="black", linewidth=0.5, zorder=3)
        ax.add_patch(car)
        trails[tid], cars[tid] = trail, car
        if tid in future_by_agent:
            gt_label = "focal (ground truth)" if tid == focal_id else None
            (gt_line,) = ax.plot(
                [], [], "--", color=color, alpha=0.5, linewidth=1.5, zorder=2, label=gt_label
            )
            gt_lines[tid] = gt_line

    ax.legend(loc="best", fontsize=8)
    num_obs = NUM_OBS

    def update(frame):
        artists = []
        for tid in agent_ids:
            arr = world_history[tid]
            trail_start = max(0, frame - trail_frames)
            trails[tid].set_data(arr[trail_start : frame + 1, 0], arr[trail_start : frame + 1, 1])
            cars[tid].set_xy(vehicle_corners(arr[frame, :2], float(arr[frame, 4])))
            artists += [trails[tid], cars[tid]]
            if frame >= num_obs and tid in gt_lines:
                k = min(frame - num_obs, len(future_by_agent[tid]) - 1)
                gt = future_by_agent[tid]
                gt_lines[tid].set_data(gt[: k + 1, 0], gt[: k + 1, 1])
                artists.append(gt_lines[tid])
        return artists

    ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=1000 / fps, blit=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ani.save(out_path, writer="pillow", fps=fps)
    plt.close(fig)


def export_simulation_json(
    world_history: dict[str, np.ndarray],
    future_by_agent: dict[str, np.ndarray],
    focal_id: str,
    map_data: dict[str, list[np.ndarray]] | None,
    scenario_id: str,
    out_path: Path,
    dt: float = TIMESTEP_SECONDS,
    num_obs: int = NUM_OBS,
) -> None:
    """Serializes a rollout to JSON for the interactive viewer
    (scripts/build_simulation_viewer.py) -- frame-by-frame [x, y, heading]
    per agent, ground truth where available, and the map background, all in
    the same shared world frame so nothing needs transforming client-side.
    """
    data = {
        "meta": {
            "scenario_id": scenario_id,
            "focal_id": focal_id,
            "num_obs": num_obs,
            "dt": dt,
        },
        "agents": {
            tid: {
                "frames": arr[:, [0, 1, 4]].round(3).tolist(),  # x, y, heading
                "is_focal": tid == focal_id,
            }
            for tid, arr in world_history.items()
        },
        "ground_truth": {
            tid: gt.round(3).tolist() for tid, gt in future_by_agent.items() if tid in world_history
        },
        "map": {
            "drivable_areas": [a.round(3).tolist() for a in map_data["drivable_areas"]]
            if map_data
            else [],
            "lane_centerlines": [c.round(3).tolist() for c in map_data["lane_centerlines"]]
            if map_data
            else [],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(data, f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/transformer/model.pt"))
    parser.add_argument("--val-dir", type=Path, default=Path("data/val"))
    parser.add_argument("--scenario-idx", type=int, default=0)
    parser.add_argument("--num-agents", type=int, default=6)
    parser.add_argument("--num-steps", type=int, default=60)
    parser.add_argument("--max-neighbors", type=int, default=20)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--out-path", type=Path, default=None, help="GIF output path")
    parser.add_argument("--export-json", type=Path, default=None, help="JSON export path for the interactive viewer")
    parser.add_argument("--no-map", action="store_true", help="skip rendering the road/lane background")
    args = parser.parse_args()

    if args.out_path is None and args.export_json is None:
        args.out_path = Path("outputs/simulation.gif")

    device = get_device()
    scenario_dirs = sorted(p for p in args.val_dir.iterdir() if p.is_dir())
    scenario_dir = scenario_dirs[args.scenario_idx]

    focal_id, past_by_agent, future_by_agent, scenario_id = load_world_frame_tracks(scenario_dir)
    cast = select_cast(focal_id, past_by_agent, num_agents=args.num_agents)
    print(f"scenario {scenario_id}: simulating {len(cast)} agents ({cast})")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    m = dict(cfg["model"])
    name = m.pop("name")
    model = MODEL_REGISTRY[name](**m).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    map_data = load_map(scenario_dir)
    world_history = rollout(
        model,
        device,
        cast,
        past_by_agent,
        num_steps=args.num_steps,
        max_neighbors=args.max_neighbors,
        lane_centerlines=map_data["lane_centerlines"],
    )
    gt_for_cast = {tid: future_by_agent[tid] for tid in cast if tid in future_by_agent}
    if args.no_map:
        map_data = None

    if args.out_path is not None:
        animate_simulation(world_history, gt_for_cast, focal_id, args.out_path, fps=args.fps, map_data=map_data)
        print(f"saved {args.out_path}")

    if args.export_json is not None:
        export_simulation_json(world_history, gt_for_cast, focal_id, map_data, scenario_id, args.export_json)
        print(f"saved {args.export_json}")


if __name__ == "__main__":
    main()
