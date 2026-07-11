"""Multi-modal trajectory predictor: same self-attention + neighbor
cross-attention backbone as `TransformerPredictor`, but the head outputs K
candidate future trajectories plus a probability over which mode is most
likely (anchor-free mixture, MTP/Multipath-style).

Real agents have multiple plausible futures (turn left vs. continue
straight); predicting several candidates with probabilities is what
separates this from the single-path baselines.
"""

import torch
import torch.nn as nn

from trajectory_planner.data.dataset import NUM_FUTURE
from trajectory_planner.models.transformer import TemporalEncoder


class MultiModalTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int = 5,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        future_steps: int = NUM_FUTURE,
        output_dim: int = 2,
        max_len: int = 50,
        dropout: float = 0.1,
        num_modes: int = 6,
    ):
        super().__init__()
        self.future_steps = future_steps
        self.output_dim = output_dim
        self.num_modes = num_modes

        self.temporal_encoder = TemporalEncoder(
            input_dim, d_model, nhead, num_layers, max_len, dropout=dropout
        )
        self.neighbor_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.empty_neighbor_embedding = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.combine = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.ReLU())

        self.traj_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, num_modes * future_steps * output_dim),
        )
        self.prob_head = nn.Linear(d_model, num_modes)

    def forward(
        self,
        past: torch.Tensor,
        neighbor_past: torch.Tensor,
        neighbor_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        past: (B, T, input_dim). neighbor_past: (B, N, T, input_dim).
        neighbor_mask: (B, N, T) bool, True = valid timestep.

        Returns (trajectories, mode_logits):
          trajectories: (B, num_modes, future_steps, output_dim)
          mode_logits: (B, num_modes) — unnormalized, apply softmax for probabilities.
        """
        b, n = neighbor_past.shape[0], neighbor_past.shape[1]

        focal_summary = self.temporal_encoder(past)  # (B, d_model)

        neighbor_exists = neighbor_mask.any(dim=-1)  # (B, N)
        if n > 0:
            flat_past = neighbor_past.reshape(b * n, *neighbor_past.shape[2:])
            flat_mask = neighbor_mask.reshape(b * n, neighbor_mask.shape[-1])
            neighbor_summaries = self.temporal_encoder(flat_past, flat_mask)
            neighbor_summaries = neighbor_summaries.reshape(b, n, -1)
        else:
            neighbor_summaries = focal_summary.new_zeros(b, 0, focal_summary.shape[-1])

        empty_tok = self.empty_neighbor_embedding.expand(b, 1, -1)
        keys = torch.cat([empty_tok, neighbor_summaries], dim=1)
        empty_mask = torch.zeros(b, 1, dtype=torch.bool, device=past.device)
        key_padding_mask = torch.cat([empty_mask, ~neighbor_exists], dim=1)

        query = focal_summary.unsqueeze(1)
        attn_out, _ = self.neighbor_attn(query, keys, keys, key_padding_mask=key_padding_mask)
        attn_out = attn_out.squeeze(1)

        context = self.combine(torch.cat([focal_summary, attn_out], dim=-1))  # (B, d_model)

        trajs = self.traj_head(context).view(
            -1, self.num_modes, self.future_steps, self.output_dim
        )
        logits = self.prob_head(context)  # (B, num_modes)
        return trajs, logits
