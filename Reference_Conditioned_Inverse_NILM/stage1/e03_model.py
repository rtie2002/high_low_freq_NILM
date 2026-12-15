"""E03 appliance encoder with a 131-sample receptive field."""

import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.conv = nn.Conv1d(64, 64, 3, padding=dilation, dilation=dilation)
        self.mix = nn.Conv1d(64, 64, 1)

    def forward(self, x):
        return F.relu(x + self.mix(F.relu(self.conv(x))))


class E03ReferenceEncoder(nn.Module):
    """Input one normalized event [L]; return a 128-D vector and class scores."""

    def __init__(self, physical=False, masked=False):
        super().__init__()
        self.masked = masked
        self.features = nn.Sequential(
            nn.Conv1d(3 if masked else 2, 64, 5, padding=2),
            nn.ReLU(),
            *(ResidualBlock(d) for d in (1, 2, 4, 8, 16, 32)),
        )
        self.classifier = nn.Linear(128, 5)
        if physical:
            self.physical_head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 6))
        if masked:
            self.reconstruction_head = nn.Linear(64, 1)

    def local_features(self, power, mask=None):
        delta = torch.diff(power, prepend=power[:1])
        channels = [power, delta]
        if self.masked:
            channels.append(torch.zeros_like(power) if mask is None else mask.float())
        return self.features(torch.stack(channels, dim=0)[None]).squeeze(0)

    def encode(self, power):
        local = self.local_features(power)
        return torch.cat((local.mean(dim=-1), local.amax(dim=-1)), dim=0)

    def forward(self, events):
        vectors = torch.stack([self.encode(power) for power in events])
        return vectors, self.classifier(vectors)
