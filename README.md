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
- [x] Multi-modal prediction (stretch)
- [x] Closed-loop multi-agent simulation (stretch)
- [x] Closed-loop stability fix (DynamicsModel + unrolled training)

## Results

All models trained on 1,000 train / evaluated on 200 val scenarios. The
multi-modal model predicts K candidate trajectories with probabilities, so it's
scored with minADE/minFDE (best-of-K) rather than single-path ADE/FDE:

| Model                        | ADE (m) | FDE (m) |
|-------------------------------|---------|---------|
| Constant-velocity (sanity baseline) | 4.60 | 11.69 |
| GRU encoder-decoder           | 4.04    | 9.98    |
| Transformer (self-attn + neighbor cross-attn) | 4.22 | 10.14 |
| Multi-modal Transformer (minADE/minFDE, K=15) | 1.73 | 3.35 |

All learned models comfortably beat the constant-velocity sanity baseline. The
single-path Transformer doesn't yet beat the simpler GRU here — attention-based
models typically need more data to show their advantage over RNNs, and this is
only 1,000 training scenarios (vs. ~200k in the full dataset). Worth revisiting
once trained at full scale.

The multi-modal model went through a small hyperparameter sweep (see below) on
top of two infrastructure fixes: in-memory dataset caching (parquet is parsed
once instead of every epoch, ~30x faster training) and a OneCycle LR schedule +
gradient clipping (the Transformer's training loss was visibly noisier than the
GRU's without these). The sweep found that more modes (K=15 vs. the initial 6)
and a higher classification-loss weight (2.0 vs. 1.0) both substantially help,
while a bigger model and >150 epochs both hurt on this small dataset (overfitting).
Checked across 3 random seeds — minADE stayed in the 1.6-1.7 range, so this is a
real, repeatable improvement rather than a lucky run.

Example single-path prediction (blue = past, green = ground truth, red = predicted, gray = neighboring agents):

![example prediction](assets/example_prediction.png)

Example multi-modal prediction (red = candidate trajectories, faded by probability, boldest = most likely mode):

![example multimodal prediction](assets/example_multimodal_prediction.png)

Animated version of a single-path prediction (neighbors + agent move through the observed window, then ground truth and prediction play out together so divergence is visible over time):

![example animation](assets/example_animation.gif)

### Closed-loop multi-agent simulation

Everything above is *open-loop*: the model predicts a full future from real
recorded history, once. `simulate.py` instead runs a *closed-loop* rollout —
starting from a real scenario's observed window, it predicts one step ahead
for every simulated vehicle, feeds each prediction back as that vehicle's
newest position, and repeats. Because each vehicle's neighbor context is
rebuilt from the *others' simulated* (not ground-truth) positions every step,
vehicles actually react to each other's simulated moves as the rollout unfolds
— unlike the rest of the pipeline, which works in one focal agent's ego-centric
frame, this works in a shared world frame across all simulated vehicles.

Using the one-shot forecasting models here (only the first predicted step is
kept each iteration; velocity/heading are derived by finite-differencing
consecutive positions, since those models don't predict them directly) works
for short rollouts, but extending to 25 seconds exposed a real failure mode:
several vehicles spiral into unrealistic full circles by the second half of
the rollout. Root cause: finite-differenced heading amplifies noise, and that
heading error rotates the *entire coordinate frame* used for the next
prediction — a small, consistently-biased rotation applied over and over is
exactly what produces a circle.

![example simulation](assets/example_simulation.gif)

```bash
uv run python -m trajectory_planner.simulate --checkpoint checkpoints/transformer/model.pt --scenario-idx 0
```

### Fixing closed-loop stability: DynamicsModel

`models/dynamics.py` + `train_dynamics.py` address this directly with two
changes: the model predicts position, velocity, **and** heading each step
(no finite-differencing), and it's trained by *unrolling 20 steps of its own
predictions* during training (re-centering the local frame each step exactly
as the rollout does at inference) rather than only ever seeing clean
ground-truth windows — so it's exposed to the same compounding-error
distribution it'll face at rollout time.

Result: the same 6-vehicle, 25-second rollout that spiraled into circles now
holds smooth, physically plausible paths for the entire clip — no loops, no
jitter on the previously-unstable near-stationary vehicle. This isn't a
subtler version of the old failure; qualitatively, it doesn't happen anymore.

![example stable simulation](assets/example_simulation_stable.gif)

```bash
uv run python -m trajectory_planner.train_dynamics --config configs/dynamics.yaml
uv run python -m trajectory_planner.simulate --checkpoint checkpoints/dynamics/model.pt --scenario-idx 0 --num-steps 250
```

Caveat: this model is trained/evaluated on the same 1,000/200-scenario slice
as everything else here, and hasn't been tested on scenario types outside
that sample (dense intersections, highway merges, etc.).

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
uv run python -m trajectory_planner.train --config configs/multimodal_transformer.yaml

uv run python -m trajectory_planner.evaluate --checkpoint checkpoints/baseline_gru/model.pt
uv run python -m trajectory_planner.evaluate --checkpoint checkpoints/transformer/model.pt
uv run python -m trajectory_planner.evaluate --checkpoint checkpoints/multimodal_transformer/model.pt

uv run python -m trajectory_planner.viz --checkpoint checkpoints/baseline_gru/model.pt
uv run python -m trajectory_planner.viz --checkpoint checkpoints/transformer/model.pt --out-dir outputs/viz_transformer
uv run python -m trajectory_planner.viz --checkpoint checkpoints/multimodal_transformer/model.pt --out-dir outputs/viz_multimodal

# add --animate to also save a GIF of the scene playing out (past -> predicted vs. ground truth)
uv run python -m trajectory_planner.viz --checkpoint checkpoints/multimodal_transformer/model.pt --out-dir outputs/viz_multimodal --animate
```

## Project layout

```
src/trajectory_planner/
  data/       # dataset loading + batching (Argoverse 2 scenario parsing)
  models/     # GRU baseline, Transformer, multi-modal Transformer, DynamicsModel
  geometry.py # torch-batched rotation/re-centering (used by unrolled training)
  metrics.py  # ADE / FDE / minADE / minFDE
  losses.py   # single-mode + winner-takes-all multi-modal loss
  viz.py      # predicted vs. ground-truth trajectory plots, incl. animated GIFs
  simulate.py # closed-loop multi-agent rollout simulation
  train.py
  train_dynamics.py  # unrolled multi-step training for DynamicsModel
  evaluate.py
scripts/
  download_data.py  # fetches a subset of Argoverse 2 Motion Forecasting
configs/      # training configs per model
```
