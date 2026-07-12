import math
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from trajectory_planner.data.collate import collate_scenarios
from trajectory_planner.data.dataset import (
    MAP_SEGMENT_POINTS,
    NUM_FUTURE,
    NUM_OBS,
    TrajectoryDataset,
)

DATA_DIR = Path(__file__).parent.parent / "data" / "train"

pytestmark = pytest.mark.skipif(
    not DATA_DIR.exists(), reason="requires downloaded scenarios in data/train"
)


def test_loads_scenario_with_expected_shapes():
    ds = TrajectoryDataset(DATA_DIR)
    assert len(ds) > 0

    sample = ds[0]
    assert sample.past.shape == (NUM_OBS, 5)
    assert sample.future.shape == (NUM_FUTURE, 2)
    assert sample.neighbor_past.shape[1:] == (NUM_OBS, 5)
    assert sample.neighbor_mask.shape == sample.neighbor_past.shape[:2]
    assert not torch.isnan(sample.past).any()
    assert not torch.isnan(sample.future).any()


def test_focal_agent_starts_near_origin_at_last_observed_step():
    ds = TrajectoryDataset(DATA_DIR)
    sample = ds[0]
    # Last observed position should be (0, 0) in the local frame by construction.
    assert torch.allclose(sample.past[-1, :2], torch.zeros(2), atol=1e-3)
    # Last observed heading should be ~0 in the local frame.
    assert math.isclose(sample.past[-1, 4].item(), 0.0, abs_tol=1e-3)


def test_collate_pads_variable_neighbor_counts():
    ds = TrajectoryDataset(DATA_DIR)
    samples = [ds[i] for i in range(min(3, len(ds)))]
    batch = collate_scenarios(samples)

    max_n = max(s.neighbor_past.shape[0] for s in samples)
    assert batch.neighbor_past.shape == (len(samples), max_n, NUM_OBS, 5)
    assert batch.past.shape == (len(samples), NUM_OBS, 5)
    assert batch.future.shape == (len(samples), NUM_FUTURE, 2)


def test_dataloader_batches_end_to_end():
    ds = TrajectoryDataset(DATA_DIR)
    loader = DataLoader(ds, batch_size=2, collate_fn=collate_scenarios)
    batch = next(iter(loader))
    assert batch.past.shape[0] == 2


def test_cache_returns_identical_scenario_without_reparsing():
    ds = TrajectoryDataset(DATA_DIR, cache=True)
    first = ds[0]
    assert 0 in ds._cache
    second = ds[0]
    assert torch.equal(first.past, second.past)
    assert torch.equal(first.future, second.future)


def test_cache_disabled_still_returns_correct_data():
    ds = TrajectoryDataset(DATA_DIR, cache=False)
    sample = ds[0]
    assert ds._cache == {}
    assert sample.past.shape == (NUM_OBS, 5)


def test_future_full_matches_future_positions_and_continues_smoothly():
    ds = TrajectoryDataset(DATA_DIR)
    sample = ds[0]

    assert sample.future_full.shape == (NUM_FUTURE, 5)
    assert not torch.isnan(sample.future_full).any()
    # future_full's x,y columns must match the position-only `future` field exactly.
    assert torch.equal(sample.future_full[:, :2], sample.future)
    # The first future step should be a small, physically plausible displacement
    # from the last observed step (a few meters at most at 10Hz), not a jump.
    step_dist = torch.linalg.norm(sample.future_full[0, :2] - sample.past[-1, :2])
    assert step_dist < 10.0


def test_neighbor_future_shapes_and_no_nans():
    ds = TrajectoryDataset(DATA_DIR)
    sample = ds[0]

    n = sample.neighbor_past.shape[0]
    assert sample.neighbor_future.shape == (n, NUM_FUTURE, 5)
    assert sample.neighbor_future_mask.shape == (n, NUM_FUTURE)
    assert not torch.isnan(sample.neighbor_future).any()


def test_collate_pads_future_fields_consistently():
    ds = TrajectoryDataset(DATA_DIR)
    samples = [ds[i] for i in range(min(3, len(ds)))]
    batch = collate_scenarios(samples)

    max_n = max(s.neighbor_past.shape[0] for s in samples)
    assert batch.future_full.shape == (len(samples), NUM_FUTURE, 5)
    assert batch.neighbor_future.shape == (len(samples), max_n, NUM_FUTURE, 5)
    assert batch.neighbor_future_mask.shape == (len(samples), max_n, NUM_FUTURE)


def test_map_polylines_shapes_and_no_nans():
    ds = TrajectoryDataset(DATA_DIR)
    sample = ds[0]

    m = sample.map_polylines.shape[0]
    assert sample.map_polylines.shape == (m, MAP_SEGMENT_POINTS, 2)
    assert sample.map_point_mask.shape == (m, MAP_SEGMENT_POINTS)
    assert not torch.isnan(sample.map_polylines).any()
    assert m > 0  # this scenario should have at least one nearby lane segment


def test_collate_pads_map_polylines():
    ds = TrajectoryDataset(DATA_DIR)
    samples = [ds[i] for i in range(min(3, len(ds)))]
    batch = collate_scenarios(samples)

    max_m = max(s.map_polylines.shape[0] for s in samples)
    assert batch.map_polylines.shape == (len(samples), max_m, MAP_SEGMENT_POINTS, 2)
    assert batch.map_point_mask.shape == (len(samples), max_m, MAP_SEGMENT_POINTS)
