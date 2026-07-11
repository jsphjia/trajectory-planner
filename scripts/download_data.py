"""Download a subset of the Argoverse 2 Motion Forecasting dataset.

Argoverse 2 is hosted on a public (unsigned) S3 bucket. Each scenario lives in
its own UUID-named directory containing a scenario parquet (agent tracks) and
a map archive JSON. This script lists the scenario directories for a split
and downloads the first N of them via s5cmd.

Usage:
    uv run python scripts/download_data.py --train-n 1000 --val-n 200
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

BUCKET_PREFIX = "s3://argoverse/datasets/av2/motion-forecasting"


def list_scenario_ids(split: str, limit: int) -> list[str]:
    result = subprocess.run(
        ["s5cmd", "--no-sign-request", "ls", f"{BUCKET_PREFIX}/{split}/"],
        capture_output=True,
        text=True,
        check=True,
    )
    ids = []
    for line in result.stdout.splitlines():
        # lines look like: "                                  DIR  <uuid>/"
        name = line.strip().split()[-1]
        if name.endswith("/"):
            ids.append(name.rstrip("/"))
        if len(ids) >= limit:
            break
    return ids


def download_scenarios(split: str, scenario_ids: list[str], data_dir: Path) -> None:
    out_dir = data_dir / split
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        for sid in scenario_ids:
            f.write(f'cp "{BUCKET_PREFIX}/{split}/{sid}/*" "{out_dir}/{sid}/"\n')
        run_file = f.name

    print(f"Downloading {len(scenario_ids)} {split} scenarios -> {out_dir}")
    subprocess.run(
        ["s5cmd", "--no-sign-request", "run", run_file],
        check=True,
    )
    Path(run_file).unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-n", type=int, default=1000)
    parser.add_argument("--val-n", type=int, default=200)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    for split, n in (("train", args.train_n), ("val", args.val_n)):
        if n <= 0:
            continue
        ids = list_scenario_ids(split, n)
        download_scenarios(split, ids, args.data_dir)


if __name__ == "__main__":
    main()
