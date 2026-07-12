"""Trains DynamicsModel via unrolled multi-step rollout: starting from the
real observed window, autoregressively predict `horizon` steps ahead using
the model's OWN predictions as input for subsequent steps (re-centering the
local frame each step exactly as simulate.py does at inference), and backprop
through the loss at every one of those steps.

This is what the one-shot forecasting models never do: they're trained only
on clean, real 50-step histories, so they've never seen the kind of window
their own compounding predictions produce at rollout time. Unrolling H steps
during training exposes the model to that distribution directly.

Simplification: only the focal agent's own trajectory is unrolled
autoregressively. Neighbor context at each virtual step uses their
ground-truth future positions (available in training data, unlike at
simulate.py's actual multi-agent rollout time) -- so this trains a
single-agent dynamics model, not a joint multi-agent one.
"""

import argparse
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from trajectory_planner.data.collate import Batch, collate_scenarios
from trajectory_planner.data.dataset import TrajectoryDataset
from trajectory_planner.geometry import recenter_window, uncenter_point
from trajectory_planner.models.dynamics import DynamicsModel, decode_heading
from trajectory_planner.train import get_device, load_config


def build_dataloaders(cfg: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    d = cfg["data"]
    t = cfg["train"]
    train_ds = TrajectoryDataset(d["train_dir"], max_neighbors=d.get("max_neighbors", 20))
    val_ds = TrajectoryDataset(d["val_dir"], max_neighbors=d.get("max_neighbors", 20))
    train_loader = DataLoader(
        train_ds, batch_size=t["batch_size"], shuffle=True, collate_fn=collate_scenarios
    )
    val_loader = DataLoader(
        val_ds, batch_size=t["batch_size"], shuffle=False, collate_fn=collate_scenarios
    )
    return train_loader, val_loader


def unrolled_rollout_loss(model: DynamicsModel, batch: Batch, horizon: int) -> torch.Tensor:
    window = batch.past  # (B, NUM_OBS, 5), focal's original local frame
    neighbor_past = batch.neighbor_past  # (B, N, NUM_OBS, 5)
    neighbor_future = batch.neighbor_future  # (B, N, NUM_FUTURE, 5)
    neighbor_mask = batch.neighbor_mask  # (B, N, NUM_OBS)
    neighbor_future_mask = batch.neighbor_future_mask  # (B, N, NUM_FUTURE)
    future_full = batch.future_full  # (B, NUM_FUTURE, 5), original frame

    b, n = neighbor_past.shape[0], neighbor_past.shape[1]
    num_obs = window.shape[1]

    total_loss = window.new_zeros(())
    for h in range(horizon):
        origin_h = window[:, -1, :2]
        theta_h = window[:, -1, 4]
        window_current = recenter_window(window, origin_h, theta_h)

        if h == 0:
            nb_window, nb_mask = neighbor_past, neighbor_mask
        else:
            nb_window = torch.cat([neighbor_past[:, :, h:, :], neighbor_future[:, :, :h, :]], dim=2)
            nb_mask = torch.cat([neighbor_mask[:, :, h:], neighbor_future_mask[:, :, :h]], dim=2)

        if n > 0:
            flat_nb = nb_window.reshape(b * n, num_obs, 5)
            flat_origin = origin_h.unsqueeze(1).expand(b, n, 2).reshape(b * n, 2)
            flat_theta = theta_h.unsqueeze(1).expand(b, n).reshape(b * n)
            nb_current = recenter_window(flat_nb, flat_origin, flat_theta).reshape(b, n, num_obs, 5)
        else:
            nb_current = nb_window

        pred = model(window_current, nb_current, nb_mask)  # (B, 6)

        target_current = recenter_window(
            future_full[:, h : h + 1, :], origin_h, theta_h
        ).squeeze(1)  # (B, 5)

        pos_vel_loss = F.smooth_l1_loss(pred[:, :4].contiguous(), target_current[:, :4].contiguous())
        heading_loss = F.mse_loss(pred[:, 4], torch.sin(target_current[:, 4])) + F.mse_loss(
            pred[:, 5], torch.cos(target_current[:, 4])
        )
        total_loss = total_loss + pos_vel_loss + heading_loss

        pred_heading_current = decode_heading(pred)
        pred_point_current = torch.cat([pred[:, :4], pred_heading_current.unsqueeze(-1)], dim=-1)
        pred_point_original = uncenter_point(pred_point_current, origin_h, theta_h)
        window = torch.cat([window[:, 1:, :], pred_point_original.unsqueeze(1)], dim=1)

    return total_loss / horizon


def run_epoch(
    model: DynamicsModel,
    loader: DataLoader,
    device: torch.device,
    horizon: int,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    grad_clip: float | None = None,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss, n_samples = 0.0, 0
    for batch in loader:
        batch: Batch = batch.to(device)
        with torch.set_grad_enabled(is_train):
            loss = unrolled_rollout_loss(model, batch, horizon)
        if is_train:
            optimizer.zero_grad()
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        bs = batch.past.shape[0]
        total_loss += loss.item() * bs
        n_samples += bs
    return total_loss / n_samples


def build_model(cfg: dict[str, Any]) -> DynamicsModel:
    m = dict(cfg["model"])
    m.pop("name", None)
    return DynamicsModel(**m)


def train(cfg: dict[str, Any]) -> DynamicsModel:
    torch.manual_seed(cfg["train"]["seed"])
    device = get_device()
    t = cfg["train"]

    model = build_model(cfg).to(device)
    train_loader, val_loader = build_dataloaders(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"])
    grad_clip = t.get("grad_clip")
    horizon = t["horizon"]

    scheduler = None
    if t.get("lr_schedule") == "one_cycle":
        total_steps = t["epochs"] * len(train_loader)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=t["lr"], total_steps=total_steps, pct_start=0.1
        )

    for epoch in range(t["epochs"]):
        train_loss = run_epoch(
            model, train_loader, device, horizon, optimizer, scheduler, grad_clip
        )
        val_loss = run_epoch(model, val_loader, device, horizon)
        print(f"epoch {epoch + 1}/{t['epochs']} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

    ckpt_dir = Path(t["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": cfg}, ckpt_dir / "model.pt")
    print(f"saved checkpoint to {ckpt_dir / 'model.pt'}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/dynamics.yaml"))
    args = parser.parse_args()
    train(load_config(args.config))


if __name__ == "__main__":
    main()
