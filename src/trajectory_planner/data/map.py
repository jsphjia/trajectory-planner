"""Parses Argoverse 2's per-scenario map archive for lane centerline
geometry, in world-frame coordinates (no transform -- callers normalize
into whatever local frame they need, same convention as dataset.py).
"""

import json
from pathlib import Path

import numpy as np


def load_lane_centerlines(scenario_dir: Path) -> list[np.ndarray]:
    """Returns one (N, 2) array of [x, y] points per lane segment's
    centerline, parsed from log_map_archive_*.json's `lane_segments`.
    """
    map_path = next(scenario_dir.glob("log_map_archive_*.json"))
    with open(map_path) as f:
        data = json.load(f)

    return [
        np.array([[p["x"], p["y"]] for p in seg["centerline"]], dtype=np.float32)
        for seg in data["lane_segments"].values()
    ]
