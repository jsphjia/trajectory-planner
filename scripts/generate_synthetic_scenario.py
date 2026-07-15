"""Generates a fully synthetic, procedurally-driven road scenario -- no
Argoverse 2 data or trained model involved -- and writes it straight to the
interactive viewer's JSON schema (scripts/build_simulation_viewer.py).

Usage:
    uv run python scripts/generate_synthetic_scenario.py outputs/synthetic.json
    uv run python scripts/build_simulation_viewer.py outputs/synthetic.json outputs/synthetic.html
"""

import argparse
import json
from pathlib import Path

from trajectory_planner.synthetic import generate_synthetic_scenario


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_path", type=Path)
    parser.add_argument("--num-agents", type=int, default=10)
    parser.add_argument("--duration", type=float, default=60.0, help="seconds")
    parser.add_argument("--straight-length", type=float, default=150.0, help="meters")
    parser.add_argument("--corner-radius", type=float, default=45.0, help="meters")
    parser.add_argument("--forward-lanes", type=int, default=2, help="lanes going the same direction")
    parser.add_argument("--reverse-lanes", type=int, default=1, help="lanes going the opposite direction")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = generate_synthetic_scenario(
        num_agents=args.num_agents,
        duration_s=args.duration,
        straight_length=args.straight_length,
        corner_radius=args.corner_radius,
        num_forward_lanes=args.forward_lanes,
        num_reverse_lanes=args.reverse_lanes,
        seed=args.seed,
    )
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_path, "w") as f:
        json.dump(data, f)
    print(f"saved {args.out_path}")


if __name__ == "__main__":
    main()
