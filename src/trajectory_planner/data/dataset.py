"""PyTorch Dataset for Argoverse 2 Motion Forecasting scenarios.

Each scenario directory (as produced by scripts/download_data.py) contains a
`scenario_<uuid>.parquet` with one row per (track, timestep). Per the AV2
spec: 50 observed timesteps (5s @ 10Hz) followed by 60 future timesteps (6s).
The `focal_track_id` column identifies the agent to predict.

Coordinates are normalized into the focal agent's local frame: origin at its
last observed position, x-axis aligned with its last observed heading. This
makes examples translation/rotation invariant, which is standard practice.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from trajectory_planner.data.map import load_lane_centerlines

NUM_OBS = 50
NUM_FUTURE = 60
PAST_FEATURE_COLS = ["position_x", "position_y", "velocity_x", "velocity_y", "heading"]
DYNAMIC_OBJECT_TYPES = {"vehicle", "pedestrian", "cyclist", "motorcyclist", "bus"}

MAP_RADIUS = 50.0  # meters from the focal agent's last observed position
MAX_MAP_SEGMENTS = 16
MAP_SEGMENT_POINTS = 10


@dataclass
class Scenario:
    """A single parsed scenario, in the focal agent's local frame."""

    scenario_id: str
    past: torch.Tensor  # (NUM_OBS, 5): x, y, vx, vy, heading
    future: torch.Tensor  # (NUM_FUTURE, 2): x, y
    neighbor_past: torch.Tensor  # (N, NUM_OBS, 5)
    neighbor_mask: torch.Tensor  # (N, NUM_OBS) bool, True where neighbor has data
    origin: torch.Tensor  # (2,) focal's last observed position in world coords
    theta: torch.Tensor  # () focal's last observed heading in world coords
    future_full: torch.Tensor  # (NUM_FUTURE, 5): x, y, vx, vy, heading -- for closed-loop training
    neighbor_future: torch.Tensor  # (N, NUM_FUTURE, 5)
    neighbor_future_mask: torch.Tensor  # (N, NUM_FUTURE) bool
    map_polylines: torch.Tensor  # (M, MAP_SEGMENT_POINTS, 2): nearby lane centerlines
    map_point_mask: torch.Tensor  # (M, MAP_SEGMENT_POINTS) bool, True where a point is valid
    lane_centerlines: list[np.ndarray]  # full scenario map, world frame -- for re-querying at a new origin/rot


def _rotation_matrix(theta: float) -> np.ndarray:
    """Rotation that maps world-frame vectors into the local frame where
    heading `theta` becomes 0 (i.e. rotate by -theta)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [-s, c]])


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _track_array(sub_df: pd.DataFrame, timesteps: range, rot: np.ndarray, origin: np.ndarray, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Build a fixed-length (len(timesteps), 5) array of [x, y, vx, vy, heading]
    for a single track in the focal agent's local frame, plus a validity mask.
    """
    n = len(timesteps)
    arr = np.zeros((n, 5), dtype=np.float32)
    mask = np.zeros((n,), dtype=bool)

    ts_to_row = {int(t): i for i, t in enumerate(timesteps)}
    for _, row in sub_df.iterrows():
        t = int(row["timestep"])
        if t not in ts_to_row:
            continue
        i = ts_to_row[t]
        pos = rot @ (np.array([row["position_x"], row["position_y"]]) - origin)
        vel = rot @ np.array([row["velocity_x"], row["velocity_y"]])
        heading = _wrap_angle(np.array(row["heading"] - theta))
        arr[i] = [pos[0], pos[1], vel[0], vel[1], heading]
        mask[i] = True
    return arr, mask


def select_nearby_polylines(
    centerlines: list[np.ndarray], origin: np.ndarray, rot: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Selects lane centerlines (world frame) with any point within
    MAP_RADIUS of `origin` (world frame), keeps the closest
    MAX_MAP_SEGMENTS, and transforms each into the frame defined by
    (origin, rot), truncated/padded to MAP_SEGMENT_POINTS with a per-point
    validity mask.

    Split out from `_nearby_map_polylines` so the same selection logic can
    run repeatedly against a fixed, already-loaded centerline list -- needed
    both for train_dynamics.py's unrolled training (recomputing map context
    at a new origin/rot every virtual step) and for synthetic tracks (which
    have no scenario directory to load from at all).
    """
    candidates = []
    for centerline in centerlines:
        min_dist = float(np.linalg.norm(centerline - origin, axis=1).min())
        if min_dist <= MAP_RADIUS:
            candidates.append((min_dist, centerline))
    candidates.sort(key=lambda c: c[0])
    candidates = candidates[:MAX_MAP_SEGMENTS]

    map_polylines = np.zeros((len(candidates), MAP_SEGMENT_POINTS, 2), dtype=np.float32)
    map_point_mask = np.zeros((len(candidates), MAP_SEGMENT_POINTS), dtype=bool)
    for i, (_, centerline) in enumerate(candidates):
        local = (rot @ (centerline - origin).T).T
        n = min(len(local), MAP_SEGMENT_POINTS)
        map_polylines[i, :n] = local[:n]
        map_point_mask[i, :n] = True
    return map_polylines, map_point_mask


def _nearby_map_polylines(
    scenario_dir: Path, origin: np.ndarray, rot: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return select_nearby_polylines(load_lane_centerlines(scenario_dir), origin, rot)


class TrajectoryDataset(Dataset):
    """Loads Argoverse 2 Motion Forecasting scenarios from a directory of
    per-scenario subdirectories (e.g. `data/train/`)."""

    def __init__(self, root: str | Path, max_neighbors: int = 20, cache: bool = True):
        self.root = Path(root)
        self.scenario_dirs = sorted(p for p in self.root.iterdir() if p.is_dir())
        self.max_neighbors = max_neighbors
        self.cache = cache
        self._cache: dict[int, Scenario] = {}

    def __len__(self) -> int:
        return len(self.scenario_dirs)

    def _load_parquet(self, idx: int) -> tuple[str, pd.DataFrame]:
        scenario_dir = self.scenario_dirs[idx]
        parquet_path = next(scenario_dir.glob("scenario_*.parquet"))
        df = pd.read_parquet(parquet_path)
        return scenario_dir.name, df

    def __getitem__(self, idx: int) -> Scenario:
        if self.cache and idx in self._cache:
            return self._cache[idx]
        scenario = self._parse(idx)
        if self.cache:
            self._cache[idx] = scenario
        return scenario

    def _parse(self, idx: int) -> Scenario:
        scenario_dir = self.scenario_dirs[idx]
        scenario_id, df = self._load_parquet(idx)

        focal_id = df["focal_track_id"].iloc[0]
        focal_df = df[df["track_id"] == focal_id].sort_values("timestep")
        past_rows = focal_df[focal_df["observed"]]
        future_rows = focal_df[~focal_df["observed"]]
        if len(past_rows) != NUM_OBS or len(future_rows) != NUM_FUTURE:
            raise ValueError(
                f"Scenario {scenario_id}: expected {NUM_OBS} obs / {NUM_FUTURE} future "
                f"for focal track, got {len(past_rows)} / {len(future_rows)}"
            )

        last_obs = past_rows.iloc[-1]
        origin = np.array([last_obs["position_x"], last_obs["position_y"]], dtype=np.float32)
        theta = float(last_obs["heading"])
        rot = _rotation_matrix(theta)

        past_arr, _ = _track_array(past_rows, range(NUM_OBS), rot, origin, theta)
        future_full_arr, _ = _track_array(
            future_rows, range(NUM_OBS, NUM_OBS + NUM_FUTURE), rot, origin, theta
        )
        future_arr = future_full_arr[:, :2]

        neighbor_ids = (
            df[
                (df["track_id"] != focal_id)
                & (df["object_type"].isin(DYNAMIC_OBJECT_TYPES))
                & df["observed"]
            ]["track_id"]
            .unique()
            .tolist()
        )

        # Rank neighbors by distance to the focal agent's last observed position
        # (in world coords) and keep the closest `max_neighbors`.
        def last_dist(track_id: str) -> float:
            rows = df[(df["track_id"] == track_id) & df["observed"]]
            p = rows.iloc[-1]
            return float(np.hypot(p["position_x"] - origin[0], p["position_y"] - origin[1]))

        neighbor_ids = sorted(neighbor_ids, key=last_dist)[: self.max_neighbors]

        neighbor_past = np.zeros((len(neighbor_ids), NUM_OBS, 5), dtype=np.float32)
        neighbor_mask = np.zeros((len(neighbor_ids), NUM_OBS), dtype=bool)
        neighbor_future = np.zeros((len(neighbor_ids), NUM_FUTURE, 5), dtype=np.float32)
        neighbor_future_mask = np.zeros((len(neighbor_ids), NUM_FUTURE), dtype=bool)
        for i, track_id in enumerate(neighbor_ids):
            sub_past = df[(df["track_id"] == track_id) & df["observed"]]
            neighbor_past[i], neighbor_mask[i] = _track_array(sub_past, range(NUM_OBS), rot, origin, theta)
            sub_future = df[(df["track_id"] == track_id) & ~df["observed"]]
            neighbor_future[i], neighbor_future_mask[i] = _track_array(
                sub_future, range(NUM_OBS, NUM_OBS + NUM_FUTURE), rot, origin, theta
            )

        lane_centerlines = load_lane_centerlines(scenario_dir)
        map_polylines, map_point_mask = select_nearby_polylines(lane_centerlines, origin, rot)

        return Scenario(
            scenario_id=scenario_id,
            past=torch.from_numpy(past_arr),
            future=torch.from_numpy(future_arr),
            neighbor_past=torch.from_numpy(neighbor_past),
            neighbor_mask=torch.from_numpy(neighbor_mask),
            origin=torch.from_numpy(origin),
            theta=torch.tensor(theta),
            future_full=torch.from_numpy(future_full_arr),
            neighbor_future=torch.from_numpy(neighbor_future),
            neighbor_future_mask=torch.from_numpy(neighbor_future_mask),
            map_polylines=torch.from_numpy(map_polylines),
            map_point_mask=torch.from_numpy(map_point_mask),
            lane_centerlines=lane_centerlines,
        )
