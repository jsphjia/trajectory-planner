"""Diagnoses how often a multi-modal model's predicted trajectories violate
kinematic plausibility bounds (excessive longitudinal or lateral
acceleration), across every one of the K modes -- a complement to
maxADE/maxFDE that shows *why* the worst mode is far off (implausible motion)
rather than just *how far*.

Usage:
    uv run python scripts/check_plausibility.py --checkpoint checkpoints/multimodal_transformer/model.pt
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from trajectory_planner.data.collate import Batch, collate_scenarios
from trajectory_planner.data.dataset import TrajectoryDataset
from trajectory_planner.losses import MAX_ACCEL, MAX_LATERAL_ACCEL, trajectory_kinematics
from trajectory_planner.train import MODEL_REGISTRY, get_device


@torch.no_grad()
def check_plausibility(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> tuple[float, float, float]:
    """Returns (violation_rate, mean_abs_accel, mean_abs_lateral_accel) over
    every (scene, mode, timestep) triple across the val set."""
    violating, total = 0, 0
    sum_abs_accel, sum_abs_lateral = 0.0, 0.0

    for batch in loader:
        batch: Batch = batch.to(device)
        trajs, _ = model(
            batch.past, batch.neighbor_past, batch.neighbor_mask, batch.map_polylines, batch.map_point_mask
        )
        accel, lateral_accel = trajectory_kinematics(trajs)
        violates = (accel.abs() > MAX_ACCEL) | (lateral_accel.abs() > MAX_LATERAL_ACCEL)

        violating += violates.sum().item()
        total += violates.numel()
        sum_abs_accel += accel.abs().sum().item()
        sum_abs_lateral += lateral_accel.abs().sum().item()

    return violating / total, sum_abs_accel / total, sum_abs_lateral / total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/multimodal_transformer/model.pt")
    )
    parser.add_argument("--val-dir", type=Path, default=Path("data/val"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = get_device()
    val_ds = TrajectoryDataset(args.val_dir)
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_scenarios
    )

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    m = dict(cfg["model"])
    name = m.pop("name")
    k = m.get("num_modes")
    model = MODEL_REGISTRY[name](**m).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    violation_rate, mean_accel, mean_lateral = check_plausibility(model, val_loader, device)

    print(f"{name} (K={k}), bounds: accel/lateral_accel <= {MAX_ACCEL} m/s^2")
    print(f"plausibility violation rate (any mode/timestep exceeding bounds): {violation_rate:.1%}")
    print(f"mean |longitudinal accel|: {mean_accel:.2f} m/s^2")
    print(f"mean |lateral accel|: {mean_lateral:.2f} m/s^2")


if __name__ == "__main__":
    main()
