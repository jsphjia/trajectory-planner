"""Multi-modal trajectory predictor: same self-attention + neighbor
cross-attention backbone as `TransformerPredictor`, but the head outputs K
candidate future trajectories plus a probability over which mode is most
likely (anchor-free mixture, MTP/Multipath-style).

Real agents have multiple plausible futures (turn left vs. continue
straight); predicting several candidates with probabilities is what
separates this from the single-path baselines.

Optionally (`use_map=True`) also fuses nearby lane centerline context
(VectorNet-style: each lane segment is a polyline, encoded by the same
`TemporalEncoder` architecture used for agent tracks, then cross-attended
into the focal agent's representation exactly like neighbor tracks are).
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
        use_map: bool = False,
        map_input_dim: int = 2,
        map_segment_points: int = 10,
    ):
        super().__init__()
        self.future_steps = future_steps
        self.output_dim = output_dim
        self.num_modes = num_modes
        self.use_map = use_map

        self.temporal_encoder = TemporalEncoder(
            input_dim, d_model, nhead, num_layers, max_len, dropout=dropout
        )
        self.neighbor_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.empty_neighbor_embedding = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        num_context_parts = 2
        if use_map:
            self.map_encoder = TemporalEncoder(
                map_input_dim, d_model, nhead, num_layers, map_segment_points, dropout=dropout
            )
            self.map_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
            self.empty_map_embedding = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            num_context_parts = 3

        self.combine = nn.Sequential(nn.Linear(num_context_parts * d_model, d_model), nn.ReLU())

        self.traj_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, num_modes * future_steps * output_dim),
        )
        self.prob_head = nn.Linear(d_model, num_modes)

    @staticmethod
    def _cross_attend(
        query: torch.Tensor,
        summaries: torch.Tensor,
        exists_mask: torch.Tensor,
        empty_embedding: torch.Tensor,
        attn: nn.MultiheadAttention,
    ) -> torch.Tensor:
        """query: (B,1,d_model), summaries: (B,N,d_model), exists_mask: (B,N)
        bool. `empty_embedding` is a learnable fallback key/value so a scene
        with zero valid entries (neighbors or map segments) still has a
        valid attention target -- otherwise an all-masked row produces NaNs.
        """
        b = query.shape[0]
        empty_tok = empty_embedding.expand(b, 1, -1)
        keys = torch.cat([empty_tok, summaries], dim=1)
        empty_mask = torch.zeros(b, 1, dtype=torch.bool, device=query.device)
        key_padding_mask = torch.cat([empty_mask, ~exists_mask], dim=1)
        attn_out, _ = attn(query, keys, keys, key_padding_mask=key_padding_mask)
        return attn_out.squeeze(1)

    def forward(
        self,
        past: torch.Tensor,
        neighbor_past: torch.Tensor,
        neighbor_mask: torch.Tensor,
        map_polylines: torch.Tensor | None = None,
        map_point_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        past: (B, T, input_dim). neighbor_past: (B, N, T, input_dim).
        neighbor_mask: (B, N, T) bool, True = valid timestep.
        map_polylines: (B, M, P, 2), map_point_mask: (B, M, P) bool -- only
        used when `use_map=True`; ignored (may be None) otherwise.

        Returns (trajectories, mode_logits):
          trajectories: (B, num_modes, future_steps, output_dim)
          mode_logits: (B, num_modes) — unnormalized, apply softmax for probabilities.
        """
        b, n = neighbor_past.shape[0], neighbor_past.shape[1]

        focal_summary = self.temporal_encoder(past)  # (B, d_model)
        query = focal_summary.unsqueeze(1)

        neighbor_exists = neighbor_mask.any(dim=-1)  # (B, N)
        if n > 0:
            flat_past = neighbor_past.reshape(b * n, *neighbor_past.shape[2:])
            flat_mask = neighbor_mask.reshape(b * n, neighbor_mask.shape[-1])
            neighbor_summaries = self.temporal_encoder(flat_past, flat_mask)
            neighbor_summaries = neighbor_summaries.reshape(b, n, -1)
        else:
            neighbor_summaries = focal_summary.new_zeros(b, 0, focal_summary.shape[-1])

        neighbor_ctx = self._cross_attend(
            query, neighbor_summaries, neighbor_exists, self.empty_neighbor_embedding, self.neighbor_attn
        )

        parts = [focal_summary, neighbor_ctx]

        if self.use_map:
            m = map_polylines.shape[1]
            map_exists = map_point_mask.any(dim=-1)  # (B, M)
            if m > 0:
                flat_map = map_polylines.reshape(b * m, *map_polylines.shape[2:])
                flat_map_mask = map_point_mask.reshape(b * m, map_point_mask.shape[-1])
                map_summaries = self.map_encoder(flat_map, flat_map_mask)
                map_summaries = map_summaries.reshape(b, m, -1)
            else:
                map_summaries = focal_summary.new_zeros(b, 0, focal_summary.shape[-1])

            map_ctx = self._cross_attend(
                query, map_summaries, map_exists, self.empty_map_embedding, self.map_attn
            )
            parts.append(map_ctx)

        context = self.combine(torch.cat(parts, dim=-1))  # (B, d_model)

        trajs = self.traj_head(context).view(
            -1, self.num_modes, self.future_steps, self.output_dim
        )
        logits = self.prob_head(context)  # (B, num_modes)
        return trajs, logits
