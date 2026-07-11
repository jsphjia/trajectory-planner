# trajectory-planner

Vehicle trajectory prediction: given 5s of an agent's recent motion (position, velocity, heading), predict its position over the next 6s — the core task behind AV "prediction" teams (Waymo, Cruise, Zoox).

Built on [Argoverse 2 Motion Forecasting](https://www.argoverse.org/av2.html).

## Status

- [x] Project scaffolding
- [x] Data pipeline
- [x] GRU encoder-decoder baseline
- [x] ADE / FDE evaluation
- [x] Visualization
- [ ] Transformer upgrade
- [ ] Multi-modal prediction (stretch)

## Results

GRU baseline, trained 30 epochs on 1,000 train / evaluated on 200 val scenarios:

| Model                        | ADE (m) | FDE (m) |
|-------------------------------|---------|---------|
| Constant-velocity (sanity baseline) | 4.60 | 11.69 |
| GRU encoder-decoder           | 4.04    | 9.98    |

Example prediction (blue = past, green = ground truth, red = predicted, gray = neighboring agents):

![example prediction](assets/example_prediction.png)

## Setup

```bash
uv sync
brew install s5cmd  # only needed to (re-)download data
uv run python scripts/download_data.py --train-n 1000 --val-n 200
```

Requires [uv](https://docs.astral.sh/uv/). Runs on CPU or Apple Silicon (MPS).

## Usage

```bash
uv run python -m trajectory_planner.train --config configs/baseline_gru.yaml
uv run python -m trajectory_planner.evaluate
uv run python -m trajectory_planner.viz
```

## Project layout

```
src/trajectory_planner/
  data/       # dataset loading + batching (Argoverse 2 scenario parsing)
  models/     # GRU baseline, Transformer
  metrics.py  # ADE / FDE
  viz.py      # predicted vs. ground-truth trajectory plots
  train.py
  evaluate.py
scripts/
  download_data.py  # fetches a subset of Argoverse 2 Motion Forecasting
configs/      # training configs per model
```
