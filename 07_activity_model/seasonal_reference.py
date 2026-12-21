"""Seasonal baseline fitted to the same eligible counts as the activity Transformer."""

import torch
from torch import nn


class Seasonal(nn.Module):
    """One calendar intercept per month and one shared dispersion parameter."""

    def __init__(self, bias):
        super().__init__()
        initial = torch.tensor(bias, dtype=torch.float32)
        if initial.shape != (12,) or not torch.isfinite(initial).all():
            raise ValueError("The seasonal reference requires twelve finite monthly intercepts")
        self.intercepts = nn.Parameter(initial)
        self.kraw = nn.Parameter(torch.tensor(99.999))

    def forward(self, month):
        """Look up zero-based target months with no environmental predictors."""
        return self.intercepts[month]
