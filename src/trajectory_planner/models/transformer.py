"""Transformer trajectory predictor: self-attention over the focal agent's
past timesteps (shared `TemporalEncoder` also embeds each neighbor's past),
then cross-attention pools neighbor context into the focal agent's
representation before regressing the future trajectory. This multi-agent
attention pattern is the modern standard in 2024-2026 prediction papers
(simplified relative to full scene-transformer architectures — no map/lane
context yet).
"""

import torch
import torch.nn as nn

from trajectory_planner.data.dataset import NUM_FUTURE


class TemporalEncoder(nn.Module):
    """Embeds a (B, T, input_dim) sequence with a Transformer encoder, then
    mean-pools over valid timesteps (per `mask`) into a single (B, d_model)
    summary vector.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        max_len: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=4 * d_model, dropout=dropout, batch_first=True
        )
        # enable_nested_tensor=False: the nested-tensor fast path (used in eval
        # mode with a padding mask) isn't implemented on MPS.
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, T, input_dim), mask: (B, T) bool, True = valid timestep."""
        t = x.shape[1]
        h = self.input_proj(x) + self.pos_embedding[:, :t]
        key_padding_mask = ~mask if mask is not None else None
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)

        if mask is None:
            return h.mean(dim=1)
        mask_f = mask.unsqueeze(-1).to(h.dtype)
        return (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)


class TransformerPredictor(nn.Module):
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
    ):
        super().__init__()
        self.future_steps = future_steps
        self.output_dim = output_dim

        # Shared temporal encoder embeds both the focal agent's and each
        # neighbor's past trajectory into a summary vector.
        self.temporal_encoder = TemporalEncoder(
            input_dim, d_model, nhead, num_layers, max_len, dropout=dropout
        )

        self.neighbor_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        # Learnable fallback key/value so cross-attention always has at least
        # one unmasked slot to attend to, even for scenarios with 0 neighbors.
        self.empty_neighbor_embedding = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.combine = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, future_steps * output_dim),
        )

    def forward(
        self,
        past: torch.Tensor,
        neighbor_past: torch.Tensor,
        neighbor_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        past: (B, T, input_dim) — always fully valid (focal agent track).
        neighbor_past: (B, N, T, input_dim)
        neighbor_mask: (B, N, T) bool, True = valid timestep for that neighbor.
        """
        b, n = neighbor_past.shape[0], neighbor_past.shape[1]

        focal_summary = self.temporal_encoder(past)  # (B, d_model)

        neighbor_exists = neighbor_mask.any(dim=-1)  # (B, N)
        if n > 0:
            flat_past = neighbor_past.reshape(b * n, *neighbor_past.shape[2:])
            flat_mask = neighbor_mask.reshape(b * n, neighbor_mask.shape[-1])
            # Avoid all-invalid rows (fully-padded neighbor slots) hitting the
            # div-by-zero guard path with garbage input; mean-pool falls back
            # to zeros for those via the mask sum clamp, which is fine since
            # neighbor_exists masks them out of the cross-attention anyway.
            neighbor_summaries = self.temporal_encoder(flat_past, flat_mask)
            neighbor_summaries = neighbor_summaries.reshape(b, n, -1)
        else:
            neighbor_summaries = focal_summary.new_zeros(b, 0, focal_summary.shape[-1])

        empty_tok = self.empty_neighbor_embedding.expand(b, 1, -1)
        keys = torch.cat([empty_tok, neighbor_summaries], dim=1)  # (B, N+1, d_model)
        empty_mask = torch.zeros(b, 1, dtype=torch.bool, device=past.device)
        key_padding_mask = torch.cat([empty_mask, ~neighbor_exists], dim=1)  # True = ignore

        query = focal_summary.unsqueeze(1)  # (B, 1, d_model)
        attn_out, _ = self.neighbor_attn(query, keys, keys, key_padding_mask=key_padding_mask)
        attn_out = attn_out.squeeze(1)  # (B, d_model)

        context = self.combine(torch.cat([focal_summary, attn_out], dim=-1))
        out = self.head(context)
        return out.view(-1, self.future_steps, self.output_dim)
