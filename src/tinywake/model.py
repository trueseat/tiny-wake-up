"""The network: depthwise-separable convolutions over time."""

import torch
from torch import nn

from .config import N_MELS


class Block(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(width, width, 9, padding=4 * dilation, dilation=dilation,
                      groups=width, bias=False),
            nn.Conv1d(width, width, 1, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
        )

    def forward(self, x):
        return x + self.layers(x)


class WakeNet(nn.Module):
    """(batch, frames, mels) to one logit per window."""

    def __init__(self, width: int = 64, dilations=(1, 1, 2, 2, 4)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(N_MELS, width, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*[Block(width, d) for d in dilations])
        self.head = nn.Linear(width, 1)

    def forward(self, mel):
        # Loudness is a constant offset in log-mel, so this removes it.
        x = (mel - mel.mean(dim=(1, 2), keepdim=True)) * 0.25
        x = self.blocks(self.stem(x.transpose(1, 2)))
        return self.head(x.mean(dim=2))[:, 0]


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
