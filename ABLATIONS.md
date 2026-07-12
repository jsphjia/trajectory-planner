# Ablation Study (Milestone 3)

All rows trained/evaluated on the same 1,000 train / 200 val scenario slice
unless noted, so the comparisons below isolate one variable at a time. Full
training details and additional (5,000/1,000-scenario) results are in
`README.md`; this is the consolidated "what actually moved the numbers"
table.

Note: the original milestone plan calls for "LSTM baseline vs. Transformer."
This project built a GRU instead of an LSTM (same role -- a simple recurrent
baseline vs. the Transformer) -- table says GRU explicitly rather than
relabeling it.

## 1. Recurrent baseline vs. Transformer (single-path)

| Model | ADE (m) | FDE (m) |
|---|---|---|
| GRU encoder-decoder | 4.04 | 9.98 |
| Transformer (self-attn + neighbor cross-attn) | 4.22 | 10.14 |

**Why**: the Transformer doesn't beat the simpler GRU here. Attention-based
models typically need more data to show their advantage over RNNs, and
1,000 scenarios is small (the full Argoverse 2 Motion Forecasting dataset is
~200k). Scaling to 5,000 scenarios improved both (GRU: 3.47/8.93,
Transformer: 3.81/9.62 -- see README) but didn't close the relative gap
between them, so this isn't fully explained by data scale alone; it may
also just be that single-agent-only prediction at this scale doesn't
benefit from the extra attention capacity the way scene-level reasoning
would.

## 2. Single-mode vs. multi-modal

| Model | ADE / minADE (m) | FDE / minFDE (m) |
|---|---|---|
| Transformer (single-path) | 4.22 | 10.14 |
| Multi-modal Transformer (K=15) | 1.73 | 3.35 |

**Why**: this is the single biggest number improvement in the whole project,
but it isn't a fair apples-to-apples comparison -- minADE/minFDE score the
*best* of 15 candidate futures against ground truth, so a model that's
merely no-worse-per-mode than the single-path Transformer will still show a
much lower minADE almost by construction (more guesses, more chances to be
close). The real signal isn't "multi-modal is 2.5x more accurate," it's that
the K modes are genuinely diverse rather than collapsed near-duplicates
(verified in Milestone 1: 34-45m mean pairwise spread between mode
endpoints, best-matching mode fairly evenly distributed across all 15) --
so the model is usefully hedging over plausible futures, not just gaming
the metric.

## 3. With vs. without map/lane context

| Model | minADE (m) | minFDE (m) | maxADE (m) | maxFDE (m) | Miss Rate |
|---|---|---|---|---|---|
| Multi-modal Transformer (no map) | 1.73 | 3.35 | 56.70 | 110.88 | 0.545 |
| Multi-modal Transformer + map (VectorNet-style lane centerlines, cross-attended in) | 1.71 | 3.31 | 63.22 | 121.94 | 0.565 |

**Why**: a small, mixed result, not a clean win -- reporting it as such rather
than reaching for a tidier story. minADE/minFDE improved marginally (~1%),
but Miss Rate got slightly *worse* (0.545 → 0.565), and maxADE/maxFDE got
worse too (worst-of-15 mode is ~6-11m further off with map context than
without). Mode diversity stayed healthy either way (46.8m mean pairwise
spread with map vs. 45.1m without -- map context didn't cause collapse), so
the worse maxADE/maxFDE reads as the map variant's long-tail exploratory
modes being a bit wilder, not as instability. Plausible reasons the map signal is this
weak: (1) same 1,000-scenario training set as every other row here -- the
GRU/Transformer ablation above already shows this project's models need more
data before an architecture addition shows its full benefit; (2) the fusion
is deliberately simple (each lane segment encoded independently, no
lane-graph connectivity/successor information the way full VectorNet
propagates across a lane graph); (3) same hyperparameters and epoch count
(150) as the no-map model, despite the map variant having more parameters --
train loss kept falling late in training while val loss plateaued/ticked up
slightly, a mild overfitting signal that a shorter run or lower LR might
address. None of these were tuned for the map variant specifically; this is
a first-pass result, not a ceiling.
