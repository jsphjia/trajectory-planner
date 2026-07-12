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
- [x] Scaled up to a larger (5,000/1,000-scenario) dataset
- [x] Map/lane context (Milestone 2)
- [x] Ablation study (Milestone 3)

## Results

All models trained on 1,000 train / evaluated on 200 val scenarios. The
multi-modal model predicts K candidate trajectories with probabilities, so it's
scored with minADE/minFDE (best-of-K) rather than single-path ADE/FDE:

| Model                        | ADE / minADE (m) | FDE / minFDE (m) | maxADE (m) | maxFDE (m) | Miss Rate |
|-------------------------------|---------|---------|---------|---------|-----------|
| Constant-velocity (sanity baseline) | 4.60 | 11.69 | — | — | — |
| GRU encoder-decoder           | 4.04    | 9.98    | — | — | — |
| Transformer (self-attn + neighbor cross-attn) | 4.22 | 10.14 | — | — | — |
| Multi-modal Transformer (K=15) | 1.73 | 3.35 | 56.70 | 110.88 | 0.545 |
| Multi-modal Transformer (top-6 of 15, for K=6 comparability) | 2.14 | 4.57 | 10.63 | 26.11 | 0.570 |
| Multi-modal Transformer + map context (K=15) | 1.71 | 3.31 | 63.22 | 121.94 | 0.565 |

Miss Rate uses Argoverse's standard definition: a scene "misses" if the
best-of-K mode's FDE exceeds 2.0m. The K=6 row takes the 6 highest-probability
modes out of the K=15 model rather than a separately-trained K=6 model (worse
on every metric than the full K=15, as expected — fewer candidates means less
chance of covering the true future; noted as a caveat, not swapped in as the
headline number). ~50% Miss Rate is in line with a small-dataset model — the
published leaderboard's best K=6 entries (trained on the full ~200k scenarios)
get well under 20%.

maxADE/maxFDE (worst-of-K, complementing minADE/minFDE) look alarming at
first glance — 56-63m at K=15 — but this is the expected flip side of the
verified mode diversity (see Milestone 1 below): with 15 genuinely
spread-out candidate futures, some of them will be very wrong for any given
actual outcome, especially wide-fanning modes covering unlikely maneuvers.
The top-6-by-probability subset's maxADE/maxFDE (10.6m/26.1m) are far more
reasonable, since it drops the long-tail exploratory modes and keeps only
the ones the model is actually confident in.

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

### Milestone 1 validation: is this actually multi-modal?

minADE/minFDE alone can't tell you whether the K modes are genuinely diverse
or have collapsed toward near-duplicate paths that just happened to have one
land close to ground truth. `scripts/check_mode_diversity.py` checks this
directly: mean pairwise distance between the K modes' endpoints (near 0m
would mean collapse), and how concentrated mode usage is across the K
indices. Result on both dataset sizes: mean pairwise spread of 34-45m (modes
are genuinely spatially diverse) and the best-matching-ground-truth mode
index is fairly evenly spread across all 15 (16% max-share on the small
dataset, uniform would be 6.7%) rather than dominated by 1-2 indices — no
mode collapse. Visually confirmed too: 20 sample scenes generated via
`uv run python -m trajectory_planner.viz --checkpoint checkpoints/multimodal_transformer/model.pt --num-scenarios 20`,
spot-checked by eye (fanning, spatially distinct candidate paths, not
near-duplicates bunched together).

See [ARCHITECTURE.md](ARCHITECTURE.md) for how the encoder, neighbor
cross-attention, multi-modal head, and winner-takes-all loss fit together.

### Milestone 2: map/lane context

`data/map.py` parses Argoverse 2's per-scenario map archive for lane
centerlines; `data/dataset.py` keeps the segments within 50m of the focal
agent's last observed position (capped at 16, closest-first) and transforms
them into its local frame. `MultiModalTransformer` optionally (`use_map=true`)
encodes each lane segment with the same `TemporalEncoder` already used for
agent tracks, then cross-attends it in exactly like neighbor context
(`configs/multimodal_transformer_map.yaml`).

Result: a small, mixed improvement, not a clean win. minADE 1.73→1.71,
minFDE 3.35→3.31 (~1% better), but Miss Rate 0.545→0.565 (slightly worse).
Mode diversity stayed healthy (46.8m mean pairwise spread vs. 45.1m without
map — no collapse from adding it). See [ABLATIONS.md](ABLATIONS.md) for the
full writeup of why this signal is weaker than published map-context results
typically show (same small 1,000-scenario training set as everything else,
a deliberately simple segment-independent fusion vs. full VectorNet-style
lane-graph propagation, and a mild overfitting signal in the loss curve from
reusing the no-map model's epoch count on a larger model) — this is a
first-pass result, not evidence the idea doesn't work.

### Milestone 3: ablation study

[ABLATIONS.md](ABLATIONS.md) consolidates three comparisons into one table
with rationale per row: GRU vs. Transformer, single-mode vs. multi-modal,
and with vs. without map context.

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

The animation itself renders each vehicle's actual footprint as an oriented
rectangle (not a dot) on top of the scenario's real road geometry -- lane
centerlines and drivable-area polygons pulled directly from Argoverse 2's
per-scenario map archive, which lines up exactly since everything here
already lives in the same world frame:

![example stable simulation](assets/example_simulation_stable.gif)

Note the divergence visible late in the clip: the focal vehicle's real path
(dashed) turns onto a different road at the intersection while the simulated
path continues straight. That's the model's prediction *accuracy* limit, not
a stability bug -- distinct from the looping failure above, and expected
given this model's ADE/FDE is only measured over a 6s horizon; nothing
constrains it to stay near ground truth for 19 additional seconds with no
supervision. It's directly explained by the model's own accuracy: per-vehicle
error at the 6s mark ranges from under 1m up to ~9m across this cast,
consistent with this project's measured single-path FDE (~10m on the small
dataset). More/longer training would tighten this, not architecture changes.

```bash
uv run python -m trajectory_planner.train_dynamics --config configs/dynamics.yaml
uv run python -m trajectory_planner.simulate --checkpoint checkpoints/dynamics/model.pt --scenario-idx 0 --num-steps 250
# --no-map to skip the road background if you just want the raw trajectories
```

Caveat: this model is trained/evaluated on the same 1,000/200-scenario slice
as everything else here, and hasn't been tested on scenario types outside
that sample (dense intersections, highway merges, etc.).

### Interactive viewer (longer rollouts, pan/zoom)

The GIF above is fixed at render time: a single camera frame sized to fit the
whole clip. That stops working past a few seconds -- in this scenario,
vehicles travel 100-290m over a 60s rollout, but the scenario's own map data
only spans ~240m x 120m (Argoverse's per-scenario map is scoped to the
original 11s window, not a minute of driving). Fit the frame to the full
trip and vehicles shrink to unreadable dots; fit it to the map and vehicles
run off-screen. A static image can't do both.

`simulate.py --export-json` dumps a rollout (frame-by-frame position/heading
per vehicle, ground truth, map polylines) as JSON, and
`scripts/build_simulation_viewer.py` turns that into a single self-contained
HTML page with a canvas-based viewer: play/pause, a scrub slider, mouse-drag
pan, scroll-to-zoom, and a "follow focal vehicle" toggle (on by default) that
recenters the camera each frame so vehicles stay a legible size regardless of
how far they've traveled. Beyond the mapped area the background is simply
blank -- there's no road data to show there, so nothing is fabricated.

```bash
uv run python -m trajectory_planner.simulate --checkpoint checkpoints/dynamics/model.pt --scenario-idx 0 --num-steps 600 --export-json outputs/sim_60s.json
uv run python scripts/build_simulation_viewer.py outputs/sim_60s.json outputs/sim_60s.html
```

Ground truth is still only available for the first ~6s of rollout regardless
of how long the simulation runs -- that's Argoverse's own recording limit
(5s history + 6s future per scenario), not something the viewer can extend.

## Scaling up: 5,000/1,000 scenarios

Argoverse 2 can't give longer *scenarios* (every one is a fixed 5s history +
6s future -- a hard constraint of the dataset, not a setting), but it can give
*more* of them. Retrained all four models on a 5x larger slice
(`configs/*_big.yaml`, data in a separate `data_big/` so the original
1,000/200 results above stay reproducible):

| Model | Small data (1k/200) | Big data (5k/1k) |
|---|---|---|
| GRU: ADE / FDE | 4.04 / 9.98 | 3.47 / 8.93 |
| Transformer: ADE / FDE | 4.22 / 10.14 | 3.81 / 9.62 |
| Multi-modal (minADE/minFDE, K=15) | 1.73 / 3.35 | 1.47 / 2.97 |
| Multi-modal (maxADE/maxFDE, K=15) | 56.70 / 110.88 | 49.55 / 101.32 |

Every model improved in absolute terms with more data, as expected. One
honest result that didn't go the way the hypothesis predicted: the
single-path Transformer still doesn't beat the GRU, and the *relative* gap
between them didn't close (4.5% worse at 1k scenarios vs. ~10% worse at 5k).
5x more data wasn't enough to flip that story here -- either it needs the
full ~200k-scenario dataset to show attention's advantage, or the GRU is
just a better fit for single-agent-only prediction at this problem scale.
Reporting it as-is rather than the tidier story. maxADE/maxFDE improved
with more data too (56.70/110.88 -> 49.55/101.32), so the worst mode in the
set also got a bit less wrong, not just the best one.

The DynamicsModel was retrained with fewer epochs (15 vs. 50) to keep total
time reasonable given its 20-step-unroll cost scales with dataset size; its
loss was still decreasing at the end and hadn't fully converged. Re-ran the
same 25s, 6-vehicle simulation anyway to check whether that mattered for the
actual goal (closed-loop stability, not raw loss) -- it still holds smooth,
physically plausible paths for the entire rollout with no looping, so the
stability fix generalizes even with a less-converged model. It is, however,
noticeably *less accurate* right now (per-vehicle error at the 6s mark of
6-30m, vs. 1-9m for the fully-trained small-data checkpoint) purely because
it was cut short at 15 epochs -- `checkpoints/dynamics/model.pt` (small
dataset) is the better checkpoint to use today; `dynamics_big` would need
more epochs before it's actually an upgrade rather than just more data.

## Setup

```bash
uv sync
brew install s5cmd  # only needed to (re-)download data
uv run python scripts/download_data.py --train-n 1000 --val-n 200

# optional: a 5x larger slice for the *_big.yaml configs (kept separate so the
# original 1,000/200 results above stay reproducible)
uv run python scripts/download_data.py --train-n 5000 --val-n 1000 --data-dir data_big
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

# same commands work against the *_big.yaml configs / data_big/ scenario slice, e.g.:
uv run python -m trajectory_planner.train --config configs/baseline_gru_big.yaml
uv run python -m trajectory_planner.evaluate --checkpoint checkpoints/baseline_gru_big/model.pt --val-dir data_big/val
```

## Project layout

```
src/trajectory_planner/
  data/       # dataset loading + batching (Argoverse 2 scenario parsing), map.py (lane centerlines)
  models/     # GRU baseline, Transformer, multi-modal Transformer, DynamicsModel
  geometry.py # torch-batched rotation/re-centering (used by unrolled training)
  metrics.py  # ADE / FDE / minADE / minFDE / Miss Rate
  losses.py   # single-mode + winner-takes-all multi-modal loss
  viz.py      # predicted vs. ground-truth trajectory plots, incl. animated GIFs
  simulate.py # closed-loop multi-agent rollout simulation
  train.py
  train_dynamics.py  # unrolled multi-step training for DynamicsModel
  evaluate.py
scripts/
  download_data.py           # fetches a subset of Argoverse 2 Motion Forecasting
  build_simulation_viewer.py # turns a simulate.py --export-json dump into an interactive HTML viewer
  check_mode_diversity.py    # diagnoses whether a multi-modal model's K modes have collapsed
configs/      # training configs per model
```
