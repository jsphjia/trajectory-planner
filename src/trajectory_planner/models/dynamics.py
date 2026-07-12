"""Single-step dynamics model for closed-loop simulation: given the past
window (focal + neighbors), predicts the focal agent's *next* state directly
-- position, velocity, and heading -- rather than a full multi-step future.

This is the piece the one-shot forecasting models (GRU/Transformer/
MultiModalTransformer) don't provide: they only predict position, so
simulate.py had to derive velocity/heading by finite-differencing consecutive
predicted positions, which is noisy and (per the extended rollout demo) can
compound into unrealistic looping paths. This model predicts velocity/heading
directly, and is trained via unrolled multi-step rollout (see train_dynamics.py)
so it's exposed to its own compounding error during training, not just clean
ground-truth windows.

Heading is regressed as (sin, cos) rather than a raw angle to avoid the
wraparound discontinuity at +-pi; recover the angle with atan2(sin, cos).
"""

import torch
import torch.nn as nn

from trajectory_planner.models.transformer import TemporalEncoder


class DynamicsModel(nn.Module):
    def __init__(
        self,
        input_dim: int = 5,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        max_len: int = 50,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.temporal_encoder = TemporalEncoder(
            input_dim, d_model, nhead, num_layers, max_len, dropout=dropout
        )
        self.neighbor_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.empty_neighbor_embedding = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.combine = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.ReLU())

        # output: x, y, vx, vy, sin(heading), cos(heading)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 6),
        )

    def forward(
        self,
        past: torch.Tensor,
        neighbor_past: torch.Tensor,
        neighbor_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        past: (B, T, input_dim) -- focal agent's window, always fully valid.
        neighbor_past: (B, N, T, input_dim)
        neighbor_mask: (B, N, T) bool, True = valid timestep.

        Returns (B, 6): x, y, vx, vy, sin(heading), cos(heading) for the next step.
        """
        b, n = neighbor_past.shape[0], neighbor_past.shape[1]

        focal_summary = self.temporal_encoder(past)

        neighbor_exists = neighbor_mask.any(dim=-1)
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

        context = self.combine(torch.cat([focal_summary, attn_out], dim=-1))
        return self.head(context)


def decode_heading(out: torch.Tensor) -> torch.Tensor:
    """out: (..., 6) model output -> (...,) heading angle in radians."""
    return torch.atan2(out[..., 4], out[..., 5])
