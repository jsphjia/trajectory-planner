"""Diagnoses whether a multi-modal model's K predicted modes are actually
diverse (varied candidate trajectories) or have collapsed toward a few
near-duplicate paths. Two models can have identical minADE/minFDE while one
usefully covers several plausible futures and the other just got lucky that
one of many near-identical modes happened to land close to ground truth --
this is a distinct failure mode that minADE/minFDE alone can't reveal.

Usage:
    uv run python scripts/check_mode_diversity.py --checkpoint checkpoints/multimodal_transformer/model.pt
"""

import argparse
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from trajectory_planner.data.collate import Batch, collate_scenarios
from trajectory_planner.data.dataset import TrajectoryDataset
from trajectory_planner.train import MODEL_REGISTRY, get_device


@torch.no_grad()
def check_mode_diversity(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> tuple[float, Counter, Counter, int]:
    """Returns (mean_pairwise_spread_meters, argmax_prob_mode_counts,
    best_matching_ground_truth_mode_counts, num_scenes)."""
    total_spread, n_scenes = 0.0, 0
    argmax_counts: Counter = Counter()
    argmin_counts: Counter = Counter()

    for batch in loader:
        batch: Batch = batch.to(device)
        trajs, logits = model(
            batch.past, batch.neighbor_past, batch.neighbor_mask, batch.map_polylines, batch.map_point_mask
        )
        b, k = trajs.shape[0], trajs.shape[1]

        endpoints = trajs[:, :, -1, :]  # (B, K, 2)
        diffs = endpoints.unsqueeze(2) - endpoints.unsqueeze(1)  # (B, K, K, 2)
        dists = torch.linalg.norm(diffs, dim=-1)  # (B, K, K)
        iu = torch.triu_indices(k, k, offset=1)
        pairwise = dists[:, iu[0], iu[1]]  # (B, K*(K-1)/2)
        total_spread += pairwise.mean(dim=1).sum().item()
        n_scenes += b

        argmax_counts.update(logits.argmax(dim=1).tolist())
        gt_dist = torch.linalg.norm(endpoints - batch.future[:, -1:, :], dim=-1)  # (B, K)
        argmin_counts.update(gt_dist.argmin(dim=1).tolist())

    return total_spread / n_scenes, argmax_counts, argmin_counts, n_scenes


def _max_share(counts: Counter, n_scenes: int) -> float:
    return (max(counts.values()) / n_scenes) if counts else 0.0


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
    k = m["num_modes"]
    model = MODEL_REGISTRY[name](**m).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    mean_spread, argmax_counts, argmin_counts, n = check_mode_diversity(model, val_loader, device)

    print(f"{name} (K={k}), {n} val scenes")
    print(f"mean pairwise endpoint spread across modes: {mean_spread:.2f}m")
    print("  (near 0m would mean all K modes predict almost the same trajectory -- mode collapse)")
    print(
        f"most-confident mode index (argmax probability) is the same index in "
        f"{_max_share(argmax_counts, n):.1%} of scenes (uniform would be {1 / k:.1%})"
    )
    print(
        f"best-matching-ground-truth mode index is the same index in "
        f"{_max_share(argmin_counts, n):.1%} of scenes"
    )


if __name__ == "__main__":
    main()
