"""GRU encoder-decoder baseline: encodes the focal agent's past trajectory
into a context vector, then regresses the full future trajectory in one shot
(avoids autoregressive exposure bias, simpler to train correctly first).

Ignores neighboring agents for now — this is the "simple" starting point;
neighbor/map context is added via attention in the Transformer model.
"""

import torch
import torch.nn as nn

from trajectory_planner.data.dataset import NUM_FUTURE


class GRUEncoderDecoder(nn.Module):
    def __init__(
        self,
        input_dim: int = 5,
        hidden_dim: int = 128,
        num_layers: int = 1,
        future_steps: int = NUM_FUTURE,
        output_dim: int = 2,
    ):
        super().__init__()
        self.future_steps = future_steps
        self.output_dim = output_dim
        self.encoder = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, future_steps * output_dim),
        )

    def forward(
        self,
        past: torch.Tensor,
        neighbor_past: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """past: (B, num_obs, input_dim) -> (B, future_steps, output_dim).

        neighbor_past/neighbor_mask are accepted (and ignored) so this model
        shares a call signature with the Transformer model in train/evaluate/viz.
        """
        _, h_n = self.encoder(past)
        h_last = h_n[-1]  # (B, hidden_dim), final layer's hidden state
        out = self.head(h_last)
        return out.view(-1, self.future_steps, self.output_dim)
