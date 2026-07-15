"""Quick reduced-epoch sweep over road_adherence_weight for the map-aware
DynamicsModel: trains each candidate for a fraction of the full epoch budget
(fast comparative signal, not a final checkpoint), then runs the synthetic
multi-lane track rollout and reports max drift from origin (road departure)
and worst acceleration/lateral-acceleration (kinematic plausibility) so the
two can be weighed against each other before committing to a full training
run with the chosen weight.

Usage:
    uv run python scripts/sweep_road_adherence.py
"""

import copy
from pathlib import Path

import numpy as np
import torch

from trajectory_planner.data.dataset import NUM_OBS
from trajectory_planner.losses import trajectory_kinematics
from trajectory_planner.simulate import rollout
from trajectory_planner.synthetic import simulate_traffic
from trajectory_planner.train import get_device, load_config
from trajectory_planner.train_dynamics import build_model, train

WEIGHTS = [0.02, 0.1, 0.5]
SWEEP_EPOCHS = 10


def evaluate_on_synthetic_track(model: torch.nn.Module, device: torch.device) -> tuple[float, float, float]:
    past_by_agent, map_data = simulate_traffic(
        num_agents=10, num_steps=NUM_OBS, num_forward_lanes=2, num_reverse_lanes=1, seed=0
    )
    cast = list(past_by_agent.keys())
    world_history = rollout(
        model,
        device,
        cast,
        past_by_agent,
        num_steps=550,
        max_neighbors=20,
        lane_centerlines=map_data["lane_centerlines"],
    )

    worst_accel, worst_lat, max_xy = 0.0, 0.0, 0.0
    for arr in world_history.values():
        xy = arr[NUM_OBS:, :2]
        max_xy = max(max_xy, float(np.abs(xy).max()))
        trajs = torch.tensor(xy, dtype=torch.float32).view(1, 1, -1, 2)
        accel, lat = trajectory_kinematics(trajs, dt=0.1)
        worst_accel = max(worst_accel, accel.abs().max().item())
        worst_lat = max(worst_lat, lat.abs().max().item())
    return worst_accel, worst_lat, max_xy


def main() -> None:
    base_cfg = load_config(Path("configs/dynamics_map.yaml"))
    device = get_device()

    results = []
    for w in WEIGHTS:
        print(f"\n=== road_adherence_weight={w} ({SWEEP_EPOCHS} epochs) ===")
        cfg = copy.deepcopy(base_cfg)
        cfg["train"]["epochs"] = SWEEP_EPOCHS
        cfg["train"]["road_adherence_weight"] = w
        ckpt_path = Path(f"checkpoints/dynamics_map_sweep_{w}/model.pt")
        cfg["train"]["checkpoint_dir"] = str(ckpt_path.parent)

        if ckpt_path.exists():
            print(f"found existing checkpoint at {ckpt_path}, skipping training")
            model = build_model(cfg)
            model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state"])
            model.to(device)
        else:
            model = train(cfg)
        model.eval()
        worst_accel, worst_lat, max_xy = evaluate_on_synthetic_track(model, device)
        results.append((w, worst_accel, worst_lat, max_xy))
        print(f"synthetic-track eval: worst_accel={worst_accel:.1f} worst_lat_accel={worst_lat:.1f} max_xy={max_xy:.1f}")

    print(f"\n{'weight':>8} {'worst_accel':>12} {'worst_lat':>10} {'max_xy':>8}")
    for w, a, l, xy in results:
        print(f"{w:8.2f} {a:12.1f} {l:10.1f} {xy:8.1f}")


if __name__ == "__main__":
    main()
