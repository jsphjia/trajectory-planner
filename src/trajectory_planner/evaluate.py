"""Evaluate a trained model on a val split, reporting ADE/FDE. Also reports a
constant-velocity extrapolation baseline as a sanity check — any trained
model should comfortably beat it.
"""

import argparse
from pathlib import Path
from typing import NamedTuple

import torch
from torch.utils.data import DataLoader

from trajectory_planner.data.collate import Batch, collate_scenarios
from trajectory_planner.data.dataset import NUM_FUTURE, TrajectoryDataset
from trajectory_planner.metrics import ade, fde, max_ade, max_fde, min_ade, min_fde, miss_rate
from trajectory_planner.train import MODEL_REGISTRY, get_device

MULTIMODAL_MODELS = {"multimodal_transformer"}


TIMESTEP_SECONDS = 0.1  # Argoverse 2 is sampled at 10Hz


def constant_velocity_predict(past: torch.Tensor, future_steps: int = NUM_FUTURE) -> torch.Tensor:
    """past: (B, num_obs, 5) with [x, y, vx, vy, heading] -> (B, future_steps, 2)
    extrapolated at the last observed position/velocity. Velocity is in m/s,
    so elapsed time per future step must be in seconds, not raw step counts.
    """
    last_pos = past[:, -1, :2]  # (B, 2)
    last_vel = past[:, -1, 2:4]  # (B, 2)
    dt = torch.arange(1, future_steps + 1, device=past.device, dtype=past.dtype) * TIMESTEP_SECONDS
    return last_pos[:, None, :] + last_vel[:, None, :] * dt[None, :, None]


@torch.no_grad()
def evaluate_model(
    predict_fn, loader: DataLoader, device: torch.device
) -> tuple[float, float]:
    """predict_fn: Batch -> (B, future_steps, 2) predicted future positions."""
    total_ade, total_fde, n = 0.0, 0.0, 0
    for batch in loader:
        batch: Batch = batch.to(device)
        pred = predict_fn(batch)
        bs = batch.past.shape[0]
        total_ade += ade(pred, batch.future).item() * bs
        total_fde += fde(pred, batch.future).item() * bs
        n += bs
    return total_ade / n, total_fde / n


class MultiModalMetrics(NamedTuple):
    min_ade: float
    min_fde: float
    max_ade: float
    max_fde: float
    miss_rate: float


@torch.no_grad()
def evaluate_multimodal_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    top_k: int | None = None,
) -> MultiModalMetrics:
    """model(batch) -> (trajs, logits) where trajs: (B, K, future_steps, 2).

    If `top_k` is given, only the `top_k` highest-probability modes per scene
    are scored (e.g. to compare against Argoverse's standard K=6 setting
    using a model trained with more modes than that) instead of the full K.

    max_ade/max_fde (worst-of-K) are reported alongside min_ade/min_fde
    (best-of-K) since minADE alone can look good purely from one lucky mode
    while the rest of the set is poor -- maxADE/maxFDE show how bad the
    worst candidate in the set actually is.
    """
    totals = {"min_ade": 0.0, "min_fde": 0.0, "max_ade": 0.0, "max_fde": 0.0, "miss_rate": 0.0}
    n = 0
    for batch in loader:
        batch: Batch = batch.to(device)
        trajs, logits = model(
            batch.past, batch.neighbor_past, batch.neighbor_mask, batch.map_polylines, batch.map_point_mask
        )
        if top_k is not None:
            top_idx = logits.topk(top_k, dim=1).indices  # (B, top_k)
            idx = top_idx[..., None, None].expand(-1, -1, trajs.shape[2], trajs.shape[3])
            trajs = torch.gather(trajs, 1, idx)
        bs = batch.past.shape[0]
        totals["min_ade"] += min_ade(trajs, batch.future).item() * bs
        totals["min_fde"] += min_fde(trajs, batch.future).item() * bs
        totals["max_ade"] += max_ade(trajs, batch.future).item() * bs
        totals["max_fde"] += max_fde(trajs, batch.future).item() * bs
        totals["miss_rate"] += miss_rate(trajs, batch.future).item() * bs
        n += bs
    return MultiModalMetrics(**{k: v / n for k, v in totals.items()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/baseline_gru/model.pt"))
    parser.add_argument("--val-dir", type=Path, default=Path("data/val"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = get_device()
    val_ds = TrajectoryDataset(args.val_dir)
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_scenarios
    )

    cv_ade, cv_fde = evaluate_model(
        lambda b: constant_velocity_predict(b.past), val_loader, device
    )
    print(f"constant-velocity baseline: ADE={cv_ade:.3f}  FDE={cv_fde:.3f}")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    m = dict(cfg["model"])
    name = m.pop("name")
    model = MODEL_REGISTRY[name](**m).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    if name in MULTIMODAL_MODELS:
        num_modes = m.get("num_modes")
        metrics = evaluate_multimodal_model(model, val_loader, device)
        print(
            f"{name} model (K={num_modes}): minADE={metrics.min_ade:.3f}  minFDE={metrics.min_fde:.3f}  "
            f"maxADE={metrics.max_ade:.3f}  maxFDE={metrics.max_fde:.3f}  MissRate={metrics.miss_rate:.3f}"
        )
        if num_modes and num_modes > 6:
            k6 = evaluate_multimodal_model(model, val_loader, device, top_k=6)
            print(
                f"{name} model (top-6 of {num_modes}, for K=6 comparability): "
                f"minADE_6={k6.min_ade:.3f}  minFDE_6={k6.min_fde:.3f}  "
                f"maxADE_6={k6.max_ade:.3f}  maxFDE_6={k6.max_fde:.3f}  MissRate_6={k6.miss_rate:.3f}"
            )
    else:
        model_ade, model_fde = evaluate_model(
            lambda b: model(b.past, b.neighbor_past, b.neighbor_mask), val_loader, device
        )
        print(f"{name} model: ADE={model_ade:.3f}  FDE={model_fde:.3f}")


if __name__ == "__main__":
    main()
