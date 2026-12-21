"""Regional activity logits from one 24-month sequence per eligible target year."""

import math

import torch
from torch import nn


class ActivityModel(nn.Module):
    """Share two encoder layers across four histories, then learn their mixing weights.

    The checkpoint parameter names and creation order match the production network.
    The historical model identifier applies to every month and region.
    """

    name = "REGION03_ACTIVITY_MULTISCALE_BETABINOMIAL_V1"
    windows = (3, 6, 12, 24)
    width = 48

    def __init__(self, features, static_width, bias):
        super().__init__()
        d = self.width
        self.project = nn.Linear(features, d)
        self.static = nn.Linear(static_width, d)
        self.target = nn.Embedding(12, d)
        self.calendar = nn.Embedding(12, d)
        self.lag = nn.Embedding(24, d)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=192,
                                       dropout=0.15, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(2)
        ])
        self.readout = nn.Parameter(torch.randn(len(self.windows), d) * 0.02)
        self.fusion = nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Linear(32, 1))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 32), nn.GELU(), nn.Linear(32, 1))
        self.kraw = nn.Parameter(torch.tensor(99.999))
        nn.init.constant_(self.head[-1].bias, bias)

    def forward(self, x, cm, target, static):
        """Return one logit per example. Calendar and target month indices start at zero.

        x has shape [batch, 24, features], cm [batch, 24], target [batch].
        The region's fixed static context is one vector shared by every example.
        """
        if (x.ndim != 3 or x.shape[1:] != (24, self.project.in_features)
                or cm.shape != x.shape[:2] or target.shape != (x.shape[0],)
                or static.shape != (self.static.in_features,)):
            raise ValueError("Expected 24 monthly feature rows per example and one static vector per region")

        pooled = []
        for branch, length in enumerate(self.windows):
            # Keep the same lag index for an observation in every history that contains it.
            lags = torch.arange(24 - length, 24, device=x.device)
            h = (self.project(x[:, -length:]) + self.calendar(cm[:, -length:])
                 + self.lag(lags)[None] + self.target(target)[:, None] + self.static(static)[None, None])
            for layer in self.layers:
                h = layer(h)
            scores = (h * self.readout[branch]).sum(dim=-1) / math.sqrt(self.width)
            pooled.append((h * scores.softmax(dim=1).unsqueeze(-1)).sum(dim=1))

        histories = torch.stack(pooled, dim=1)
        weights = self.fusion(histories).squeeze(-1).softmax(dim=1)
        combined = (histories * weights.unsqueeze(-1)).sum(dim=1)
        return self.head(combined).squeeze(-1)
