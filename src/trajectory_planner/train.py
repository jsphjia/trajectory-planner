"""Training loop for trajectory prediction models. Model/data construction is
config-driven so the same script works for the GRU baseline and, later, the
Transformer model — swap `--config`.
"""

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from trajectory_planner.data.collate import Batch, collate_scenarios
from trajectory_planner.data.dataset import TrajectoryDataset
from trajectory_planner.losses import multimodal_loss, single_mode_loss
from trajectory_planner.models.baseline_gru import GRUEncoderDecoder
from trajectory_planner.models.dynamics import DynamicsModel
from trajectory_planner.models.multimodal import MultiModalTransformer
from trajectory_planner.models.transformer import TransformerPredictor

MODEL_REGISTRY = {
    "gru": GRUEncoderDecoder,
    "transformer": TransformerPredictor,
    "multimodal_transformer": MultiModalTransformer,
    "dynamics": DynamicsModel,
}

LOSS_REGISTRY = {
    "gru": single_mode_loss,
    "transformer": single_mode_loss,
    "multimodal_transformer": multimodal_loss,
}


def build_loss_fn(cfg: dict[str, Any]):
    name = cfg["model"]["name"]
    if name == "multimodal_transformer":
        cls_weight = cfg["train"].get("cls_weight", 1.0)
        plausibility_weight = cfg["train"].get("plausibility_weight", 0.0)
        return lambda model, batch: multimodal_loss(
            model, batch, cls_weight=cls_weight, plausibility_weight=plausibility_weight
        )
    return LOSS_REGISTRY[name]


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def build_model(cfg: dict[str, Any]) -> torch.nn.Module:
    m = dict(cfg["model"])
    name = m.pop("name")
    return MODEL_REGISTRY[name](**m)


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


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    compute_loss,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    grad_clip: float | None = None,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss, n = 0.0, 0
    for batch in loader:
        batch: Batch = batch.to(device)
        with torch.set_grad_enabled(is_train):
            loss = compute_loss(model, batch)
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
        n += bs
    return total_loss / n


def train(cfg: dict[str, Any]) -> torch.nn.Module:
    torch.manual_seed(cfg["train"]["seed"])
    device = get_device()
    t = cfg["train"]

    model = build_model(cfg).to(device)
    train_loader, val_loader = build_dataloaders(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"])
    compute_loss = build_loss_fn(cfg)
    grad_clip = t.get("grad_clip")

    scheduler = None
    if t.get("lr_schedule") == "one_cycle":
        total_steps = t["epochs"] * len(train_loader)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=t["lr"], total_steps=total_steps, pct_start=0.1
        )

    for epoch in range(t["epochs"]):
        train_loss = run_epoch(
            model, train_loader, device, compute_loss, optimizer, scheduler, grad_clip
        )
        val_loss = run_epoch(model, val_loader, device, compute_loss)
        print(f"epoch {epoch + 1}/{t['epochs']} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

    ckpt_dir = Path(cfg["train"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": cfg}, ckpt_dir / "model.pt")
    print(f"saved checkpoint to {ckpt_dir / 'model.pt'}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_gru.yaml"))
    args = parser.parse_args()
    train(load_config(args.config))


if __name__ == "__main__":
    main()
