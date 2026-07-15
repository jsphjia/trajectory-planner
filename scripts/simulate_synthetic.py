"""Warms up a synthetic multi-lane traffic scenario (trajectory_planner.
synthetic) for NUM_OBS steps via the IDM/lane-change engine, then hands off
to a trained model for the closed-loop continuation -- reusing the exact
same rollout() machinery as the real AV2-driven simulation
(trajectory_planner.simulate). Useful for seeing how a model trained only
on real driving logs behaves on lane geometry/interactions (multiple
same-direction lanes, lane changes) it never saw during training.

Usage:
    uv run python scripts/simulate_synthetic.py \\
        --checkpoint checkpoints/dynamics/model.pt \\
        --export-json outputs/synthetic_model.json
    uv run python scripts/build_simulation_viewer.py outputs/synthetic_model.json outputs/synthetic_model.html
"""

import argparse
from pathlib import Path

import torch

from trajectory_planner.data.dataset import NUM_OBS
from trajectory_planner.simulate import export_simulation_json, rollout
from trajectory_planner.synthetic import simulate_traffic
from trajectory_planner.train import MODEL_REGISTRY, get_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/dynamics/model.pt"))
    parser.add_argument("--num-agents", type=int, default=10)
    parser.add_argument("--duration", type=float, default=60.0, help="seconds, including the NUM_OBS warm-up")
    parser.add_argument("--forward-lanes", type=int, default=2)
    parser.add_argument("--reverse-lanes", type=int, default=1)
    parser.add_argument("--straight-length", type=float, default=150.0, help="meters")
    parser.add_argument("--corner-radius", type=float, default=45.0, help="meters")
    parser.add_argument("--max-neighbors", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--export-json", type=Path, default=Path("outputs/synthetic_model.json"))
    args = parser.parse_args()

    device = get_device()
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    m = dict(cfg["model"])
    name = m.pop("name")
    model = MODEL_REGISTRY[name](**m).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    past_by_agent, map_data = simulate_traffic(
        num_agents=args.num_agents,
        num_steps=NUM_OBS,
        straight_length=args.straight_length,
        corner_radius=args.corner_radius,
        num_forward_lanes=args.forward_lanes,
        num_reverse_lanes=args.reverse_lanes,
        seed=args.seed,
    )
    cast = list(past_by_agent.keys())
    focal_id = cast[0]

    num_steps = max(int(round(args.duration / 0.1)) - NUM_OBS, 0)
    print(
        f"warmed up {len(cast)} synthetic agents on a {args.forward_lanes}-forward/"
        f"{args.reverse_lanes}-reverse-lane track, handing off to {args.checkpoint} "
        f"for {num_steps} rollout steps"
    )

    world_history = rollout(
        model,
        device,
        cast,
        past_by_agent,
        num_steps=num_steps,
        max_neighbors=args.max_neighbors,
        lane_centerlines=map_data["lane_centerlines"],
    )

    args.export_json.parent.mkdir(parents=True, exist_ok=True)
    export_simulation_json(world_history, {}, focal_id, map_data, "synthetic", args.export_json)
    print(f"saved {args.export_json}")


if __name__ == "__main__":
    main()
