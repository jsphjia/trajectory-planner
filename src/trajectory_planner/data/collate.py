"""Batches a list of `Scenario` samples, padding the variable-sized neighbor
and map-segment dimensions to the batch max.
"""

from dataclasses import dataclass

import numpy as np
import torch

from trajectory_planner.data.dataset import Scenario


@dataclass
class Batch:
    scenario_ids: list[str]
    past: torch.Tensor  # (B, NUM_OBS, 5)
    future: torch.Tensor  # (B, NUM_FUTURE, 2)
    neighbor_past: torch.Tensor  # (B, max_N, NUM_OBS, 5)
    neighbor_mask: torch.Tensor  # (B, max_N, NUM_OBS) bool
    origin: torch.Tensor  # (B, 2)
    theta: torch.Tensor  # (B,)
    future_full: torch.Tensor  # (B, NUM_FUTURE, 5)
    neighbor_future: torch.Tensor  # (B, max_N, NUM_FUTURE, 5)
    neighbor_future_mask: torch.Tensor  # (B, max_N, NUM_FUTURE) bool
    map_polylines: torch.Tensor  # (B, max_M, MAP_SEGMENT_POINTS, 2)
    map_point_mask: torch.Tensor  # (B, max_M, MAP_SEGMENT_POINTS) bool
    lane_centerlines: list[list[np.ndarray]]  # per-sample full scenario map, world frame -- not a tensor, never moved to device

    def to(self, device: torch.device) -> "Batch":
        return Batch(
            scenario_ids=self.scenario_ids,
            past=self.past.to(device),
            future=self.future.to(device),
            neighbor_past=self.neighbor_past.to(device),
            neighbor_mask=self.neighbor_mask.to(device),
            origin=self.origin.to(device),
            theta=self.theta.to(device),
            future_full=self.future_full.to(device),
            neighbor_future=self.neighbor_future.to(device),
            neighbor_future_mask=self.neighbor_future_mask.to(device),
            map_polylines=self.map_polylines.to(device),
            map_point_mask=self.map_point_mask.to(device),
            lane_centerlines=self.lane_centerlines,
        )


def collate_scenarios(samples: list[Scenario]) -> Batch:
    max_n = max((s.neighbor_past.shape[0] for s in samples), default=0)
    max_m = max((s.map_polylines.shape[0] for s in samples), default=0)
    num_obs = samples[0].past.shape[0]
    num_future = samples[0].future_full.shape[0]
    map_points = samples[0].map_polylines.shape[1]

    neighbor_past = torch.zeros(len(samples), max_n, num_obs, 5)
    neighbor_mask = torch.zeros(len(samples), max_n, num_obs, dtype=torch.bool)
    neighbor_future = torch.zeros(len(samples), max_n, num_future, 5)
    neighbor_future_mask = torch.zeros(len(samples), max_n, num_future, dtype=torch.bool)
    for i, s in enumerate(samples):
        n = s.neighbor_past.shape[0]
        if n > 0:
            neighbor_past[i, :n] = s.neighbor_past
            neighbor_mask[i, :n] = s.neighbor_mask
            neighbor_future[i, :n] = s.neighbor_future
            neighbor_future_mask[i, :n] = s.neighbor_future_mask

    map_polylines = torch.zeros(len(samples), max_m, map_points, 2)
    map_point_mask = torch.zeros(len(samples), max_m, map_points, dtype=torch.bool)
    for i, s in enumerate(samples):
        m = s.map_polylines.shape[0]
        if m > 0:
            map_polylines[i, :m] = s.map_polylines
            map_point_mask[i, :m] = s.map_point_mask

    return Batch(
        scenario_ids=[s.scenario_id for s in samples],
        past=torch.stack([s.past for s in samples]),
        future=torch.stack([s.future for s in samples]),
        neighbor_past=neighbor_past,
        neighbor_mask=neighbor_mask,
        origin=torch.stack([s.origin for s in samples]),
        theta=torch.stack([s.theta for s in samples]),
        future_full=torch.stack([s.future_full for s in samples]),
        neighbor_future=neighbor_future,
        neighbor_future_mask=neighbor_future_mask,
        map_polylines=map_polylines,
        map_point_mask=map_point_mask,
        lane_centerlines=[s.lane_centerlines for s in samples],
    )
