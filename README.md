# trajectory-planner

Vehicle trajectory prediction: given 5s of an agent's recent motion (position, velocity, heading), predict its position over the next 6s — the core task behind AV "prediction" teams (Waymo, Cruise, Zoox).

Built on [Argoverse 2 Motion Forecasting](https://www.argoverse.org/av2.html).

## Status

- [x] Project scaffolding
- [x] Data pipeline
- [x] GRU encoder-decoder baseline
- [x] ADE / FDE evaluation
- [x] Visualization
- [x] Transformer upgrade
- [ ] Multi-modal prediction (stretch)

## Results

Both models trained 30 epochs on 1,000 train / evaluated on 200 val scenarios:

| Model                        | ADE (m) | FDE (m) |
|-------------------------------|---------|---------|
| Constant-velocity (sanity baseline) | 4.60 | 11.69 |
| GRU encoder-decoder           | 4.04    | 9.98    |
| Transformer (self-attn + neighbor cross-attn) | 4.22 | 10.14 |

Both learned models comfortably beat the constant-velocity sanity baseline. The
Transformer doesn't yet beat the simpler GRU here — attention-based models
typically need more data to show their advantage over RNNs, and this is only
1,000 training scenarios (vs. ~200k in the full dataset). Worth revisiting once
trained at full scale.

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
uv run python -m trajectory_planner.train --config configs/transformer.yaml
uv run python -m trajectory_planner.evaluate --checkpoint checkpoints/baseline_gru/model.pt
uv run python -m trajectory_planner.evaluate --checkpoint checkpoints/transformer/model.pt
uv run python -m trajectory_planner.viz --checkpoint checkpoints/baseline_gru/model.pt
uv run python -m trajectory_planner.viz --checkpoint checkpoints/transformer/model.pt --out-dir outputs/viz_transformer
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
