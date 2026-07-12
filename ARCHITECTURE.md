# Architecture: Multi-Modal Transformer

This walks through `models/multimodal.py` (the `MultiModalTransformer` class)
end to end: encoder → neighbor fusion → multi-modal head → loss. Written as
a comprehension aid, not a spec — the actual numbers (ADE/FDE/Miss Rate) live
in `README.md`'s results table; this file is about *why* the pieces are
shaped the way they are.

## 1. Encoder — `TemporalEncoder` (`models/transformer.py`)

Both the focal agent's own 50-step past *and* each neighbor's past are
encoded by the same `TemporalEncoder` (shared weights — one temporal encoder,
reused, not a separate encoder per agent):

1. Each timestep's 5 features (`x, y, vx, vy, heading`, already normalized
   into the focal agent's local frame by `data/dataset.py`) are linearly
   projected to `d_model` and a learned positional embedding is added.
2. A standard `nn.TransformerEncoder` (self-attention across the 50
   timesteps) runs over that sequence.
3. The output is mean-pooled over valid timesteps into a single `(B,
   d_model)` summary vector per track. Neighbors that don't have a full
   50-step history use a mask so padded/missing timesteps don't pollute the
   pooled mean.

This is why the focal agent and every neighbor end up as one summary vector
each, regardless of how many neighbors a scene has.

## 2. Neighbor fusion — cross-attention

The focal agent's summary attends over all of its neighbors' summaries via
one `nn.MultiheadAttention` call: focal summary as the query, neighbor
summaries as keys/values. A learnable "empty neighbor" embedding is always
concatenated into the key/value set (never masked out), so a scene with zero
neighbors still has a valid attention target — without it, an all-masked
attention row produces NaNs (this was a real bug caught by
`tests/test_multimodal.py::test_handles_zero_neighbors`, not a hypothetical).

The attended-neighbor vector and the focal summary are concatenated and
projected back down to `d_model` — this combined `context` vector is what the
rest of the model conditions on. Everything upstream of this point is
identical to the single-path `TransformerPredictor`; multi-modality is
entirely a head + loss difference, described next.

## 3. Multi-modal head

Two small heads read the same `context` vector:

- `traj_head`: outputs `K × future_steps × 2` numbers, reshaped to `(B, K,
  future_steps, 2)` — K full candidate trajectories (position only; this
  model doesn't predict velocity/heading per step, unlike `DynamicsModel`,
  which does, because that one is trained specifically for closed-loop
  simulation rollout — see `simulate.py`/`train_dynamics.py`).
- `prob_head`: outputs `K` unnormalized logits — softmax these to get a
  probability per mode.

This is an *anchor-free* mixture (MTP/MultiPath-style): the K modes aren't
tied to predefined maneuver classes or spatial anchors, they're whatever K
distinct futures the training process finds useful to differentiate.

## 4. Loss — winner-takes-all (`losses.py::multimodal_loss`)

The naive approach — regress *all* K modes toward the single ground-truth
trajectory — doesn't produce multiple modes at all: since every mode gets
the same target, gradient descent collapses them all toward the mean
trajectory (the loss-minimizing single point for a symmetric loss). Instead:

1. Compute each mode's mean displacement from ground truth: `(B, K)`.
2. Pick the *closest* mode per scene (`winner = argmin`) — only that mode's
   trajectory gets a regression loss (Smooth L1).
3. A classification loss (cross-entropy) trains `prob_head` to predict
   *which* mode will win, using the same `winner` index as the label.

Only the winning mode gets gradient signal from the regression term each
step, which is what lets different modes specialize toward different
futures instead of averaging together. `cls_weight` balances the two terms
(found via sweep: 2.0 outperforms the default 1.0 — see README).

## Verifying this isn't just "K modes on paper"

`scripts/check_mode_diversity.py` checks two things minADE/minFDE alone
can't: whether the K modes are actually spatially diverse (mean pairwise
distance between mode endpoints — near 0m would mean collapse), and whether
mode usage is concentrated on a couple of indices or spread across all K.
Results are in the README's Milestone 1 section — summary: no collapse,
modes spread tens of meters apart, and the best-matching mode is
reasonably distributed across all K indices rather than dominated by one.
