"""Plot predicted vs. ground-truth trajectories for a scenario, in the focal
agent's local frame (see data/dataset.py). Saves PNGs for portfolio use.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import torch

from trajectory_planner.data.dataset import Scenario, TrajectoryDataset
from trajectory_planner.evaluate import MULTIMODAL_MODELS
from trajectory_planner.train import MODEL_REGISTRY, get_device


def plot_scenario(
    scenario: Scenario,
    pred: torch.Tensor | None,
    out_path: Path,
    title: str | None = None,
) -> None:
    past = scenario.past.numpy()
    future = scenario.future.numpy()

    fig, ax = plt.subplots(figsize=(6, 6))

    for i in range(scenario.neighbor_past.shape[0]):
        mask = scenario.neighbor_mask[i].numpy()
        if mask.any():
            npy = scenario.neighbor_past[i].numpy()
            ax.plot(npy[mask, 0], npy[mask, 1], "-", color="gray", alpha=0.3, linewidth=1)

    ax.plot(past[:, 0], past[:, 1], "-o", color="tab:blue", markersize=3, label="past")
    ax.plot(
        future[:, 0], future[:, 1], "-o", color="tab:green", markersize=3, label="ground truth"
    )
    if pred is not None:
        pred_np = pred.numpy() if torch.is_tensor(pred) else pred
        ax.plot(
            pred_np[:, 0], pred_np[:, 1], "-o", color="tab:red", markersize=3, label="predicted"
        )
    ax.scatter([0], [0], marker="*", color="black", zorder=5, s=80)

    ax.set_aspect("equal")
    ax.legend(loc="best", fontsize=8)
    ax.set_title(title or scenario.scenario_id[:8])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_multimodal_scenario(
    scenario: Scenario,
    trajs: torch.Tensor,
    probs: torch.Tensor,
    out_path: Path,
    title: str | None = None,
) -> None:
    """trajs: (K, T, 2), probs: (K,) mode probabilities (sum to 1)."""
    past = scenario.past.numpy()
    future = scenario.future.numpy()
    trajs_np = trajs.numpy()
    probs_np = probs.numpy()

    fig, ax = plt.subplots(figsize=(6, 6))

    for i in range(scenario.neighbor_past.shape[0]):
        mask = scenario.neighbor_mask[i].numpy()
        if mask.any():
            npy = scenario.neighbor_past[i].numpy()
            ax.plot(npy[mask, 0], npy[mask, 1], "-", color="gray", alpha=0.3, linewidth=1)

    ax.plot(past[:, 0], past[:, 1], "-o", color="tab:blue", markersize=3, label="past")
    ax.plot(
        future[:, 0], future[:, 1], "-o", color="tab:green", markersize=3, label="ground truth"
    )

    # Draw the most likely mode boldest/labeled; fade the rest by probability.
    order = probs_np.argsort()[::-1]
    for rank, k in enumerate(order):
        alpha = max(0.15, float(probs_np[k] / probs_np.max()))
        label = f"predicted (mode {k}, p={probs_np[k]:.2f})" if rank == 0 else None
        ax.plot(
            trajs_np[k, :, 0],
            trajs_np[k, :, 1],
            "-o",
            color="tab:red",
            markersize=2,
            linewidth=2 if rank == 0 else 1,
            alpha=alpha,
            label=label,
        )
    ax.scatter([0], [0], marker="*", color="black", zorder=5, s=80)

    ax.set_aspect("equal")
    ax.legend(loc="best", fontsize=8)
    ax.set_title(title or scenario.scenario_id[:8])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def animate_scenario(
    scenario: Scenario,
    pred: torch.Tensor,
    out_path: Path,
    fps: int = 10,
) -> None:
    """Animate the scene playing out: neighbors + focal agent move through the
    observed window, then ground truth and prediction play out simultaneously
    so divergence is visible frame by frame. Saved as a GIF.
    """
    past = scenario.past.numpy()
    future = scenario.future.numpy()
    pred_np = pred.numpy() if torch.is_tensor(pred) else pred
    neighbor_past = scenario.neighbor_past.numpy()
    neighbor_mask = scenario.neighbor_mask.numpy()

    num_obs = past.shape[0]
    num_future = future.shape[0]
    total_frames = num_obs + num_future

    all_xy = [past[:, :2], future, pred_np]
    for i in range(neighbor_past.shape[0]):
        m = neighbor_mask[i]
        if m.any():
            all_xy.append(neighbor_past[i][m][:, :2])
    all_xy = np.concatenate(all_xy, axis=0)
    xmin, ymin = all_xy.min(axis=0) - 5
    xmax, ymax = all_xy.max(axis=0) + 5

    # Neighbors have no future track; freeze each at its last observed
    # position once the scene moves past the observed window.
    neighbor_last_pos = []
    for i in range(neighbor_past.shape[0]):
        m = neighbor_mask[i]
        if m.any():
            last_idx = np.where(m)[0][-1]
            neighbor_last_pos.append(neighbor_past[i, last_idx, :2])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.scatter([0], [0], marker="*", color="black", zorder=5, s=80)
    ax.set_title(scenario.scenario_id[:8])

    (past_line,) = ax.plot([], [], "-", color="tab:blue", linewidth=2)
    (past_dot,) = ax.plot([], [], "o", color="tab:blue", markersize=6)
    (gt_line,) = ax.plot([], [], "-", color="tab:green", linewidth=2)
    (gt_dot,) = ax.plot([], [], "o", color="tab:green", markersize=6)
    (pred_line,) = ax.plot([], [], "-", color="tab:red", linewidth=2)
    (pred_dot,) = ax.plot([], [], "o", color="tab:red", markersize=6)
    (neighbor_dots,) = ax.plot([], [], "o", color="gray", markersize=4, alpha=0.5)

    ax.legend(
        [past_line, gt_line, pred_line],
        ["past", "ground truth", "predicted"],
        loc="best",
        fontsize=8,
    )

    def update(frame):
        if frame < num_obs:
            past_line.set_data(past[: frame + 1, 0], past[: frame + 1, 1])
            past_dot.set_data([past[frame, 0]], [past[frame, 1]])
            gt_line.set_data([], [])
            gt_dot.set_data([], [])
            pred_line.set_data([], [])
            pred_dot.set_data([], [])
            xs = [
                neighbor_past[i, frame, 0]
                for i in range(neighbor_past.shape[0])
                if neighbor_mask[i, frame]
            ]
            ys = [
                neighbor_past[i, frame, 1]
                for i in range(neighbor_past.shape[0])
                if neighbor_mask[i, frame]
            ]
            neighbor_dots.set_data(xs, ys)
        else:
            k = frame - num_obs
            past_line.set_data(past[:, 0], past[:, 1])
            past_dot.set_data([past[-1, 0]], [past[-1, 1]])
            gt_line.set_data(future[: k + 1, 0], future[: k + 1, 1])
            gt_dot.set_data([future[k, 0]], [future[k, 1]])
            pred_line.set_data(pred_np[: k + 1, 0], pred_np[: k + 1, 1])
            pred_dot.set_data([pred_np[k, 0]], [pred_np[k, 1]])
            xs = [p[0] for p in neighbor_last_pos]
            ys = [p[1] for p in neighbor_last_pos]
            neighbor_dots.set_data(xs, ys)
        return past_line, past_dot, gt_line, gt_dot, pred_line, pred_dot, neighbor_dots

    ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=1000 / fps, blit=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ani.save(out_path, writer="pillow", fps=fps)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/baseline_gru/model.pt"))
    parser.add_argument("--val-dir", type=Path, default=Path("data/val"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/viz"))
    parser.add_argument("--num-scenarios", type=int, default=6)
    parser.add_argument("--animate", action="store_true", help="also save an animated GIF")
    parser.add_argument("--num-animations", type=int, default=1)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()

    device = get_device()
    ds = TrajectoryDataset(args.val_dir)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    m = dict(cfg["model"])
    name = m.pop("name")
    model = MODEL_REGISTRY[name](**m).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    for i in range(min(args.num_scenarios, len(ds))):
        scenario = ds[i]
        out_path = args.out_dir / f"{scenario.scenario_id[:8]}.png"
        with torch.no_grad():
            past = scenario.past.unsqueeze(0).to(device)
            neighbor_past = scenario.neighbor_past.unsqueeze(0).to(device)
            neighbor_mask = scenario.neighbor_mask.unsqueeze(0).to(device)
            if name in MULTIMODAL_MODELS:
                trajs, logits = model(past, neighbor_past, neighbor_mask)
                probs = torch.softmax(logits[0], dim=-1).cpu()
                plot_multimodal_scenario(scenario, trajs[0].cpu(), probs, out_path)
                pred = trajs[0, probs.argmax()].cpu()  # top-probability mode, for animation
            else:
                pred = model(past, neighbor_past, neighbor_mask)[0].cpu()
                plot_scenario(scenario, pred, out_path)
        print(f"saved {out_path}")

        if args.animate and i < args.num_animations:
            gif_path = args.out_dir / f"{scenario.scenario_id[:8]}.gif"
            animate_scenario(scenario, pred, gif_path, fps=args.fps)
            print(f"saved {gif_path}")


if __name__ == "__main__":
    main()
