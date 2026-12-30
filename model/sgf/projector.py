"""Sequence projector mapping CLIP visual features to Infinity conditioning tokens."""
import math

from torch import nn
import torch.nn.functional as F


class SequenceProjector(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, target_tokens=77):
        super().__init__()
        self.target_tokens = target_tokens
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, out_dim), nn.LayerNorm(out_dim),
        )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, tokens):
        if tokens.shape[1] != self.target_tokens:
            tokens = F.interpolate(
                tokens.transpose(1, 2), size=self.target_tokens,
                mode="linear", align_corners=False,
            ).transpose(1, 2)
        return self.net(tokens)
