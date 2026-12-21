"""Beta-binomial training likelihood and exact finite-support prediction intervals."""

from numbers import Integral

import numpy as np
from scipy.stats import betabinom
import torch
from torch.nn import functional as F


def _population(N):
    if isinstance(N, bool) or not isinstance(N, Integral) or N < 1:
        raise ValueError("N must be a positive integer number of supported blocks")
    return int(N)


def _parameters(eta, kraw):
    """Use the same bounded probability and positive concentration at fit and prediction."""
    p = eta.double().sigmoid().clamp(1e-10, 1 - 1e-10)
    kappa = F.softplus(kraw.double()) + 0.001
    return p, kappa


def bb_logp(count, N, eta, kraw):
    """Return the differentiable log probability of each observed count in float64."""
    N = _population(N)
    with torch.autocast(device_type=eta.device.type, enabled=False):
        c = torch.as_tensor(count, device=eta.device, dtype=torch.float64)
        if not ((c >= 0) & (c <= N) & (c == c.floor())).all():
            raise ValueError("Every observed count must be an integer between zero and N")
        n = torch.as_tensor(N, dtype=torch.float64, device=eta.device)
        p, kappa = _parameters(eta, kraw)
        a = p * kappa
        b = (1 - p) * kappa
        # Retain the original order of the log-gamma terms for reproducible gradients.
        return (torch.lgamma(n + 1) - torch.lgamma(c + 1) - torch.lgamma(n - c + 1)
                + torch.lgamma(c + a) + torch.lgamma(n - c + b) - torch.lgamma(n + a + b)
                + torch.lgamma(a + b) - torch.lgamma(a) - torch.lgamma(b))


@torch.no_grad()
def distribution(eta, kraw, N):
    """Summarise one regional forecast by enumerating every count from zero to N."""
    N = _population(N)
    logit = torch.as_tensor(eta, dtype=torch.float64)
    raw = torch.as_tensor(kraw, dtype=torch.float64)
    if (logit.numel() != 1 or raw.numel() != 1
            or not torch.isfinite(logit).all() or not torch.isfinite(raw).all()):
        raise ValueError("A single finite logit and dispersion parameter are required")
    p, kappa = (value.item() for value in _parameters(logit, raw))
    a, b = p * kappa, (1 - p) * kappa
    pmf = betabinom.pmf(np.arange(N + 1), N, a, b)
    mass = float(pmf.sum())
    if not np.isfinite(mass) or mass <= 0:
        raise FloatingPointError("Invalid beta-binomial forecast probability mass")
    cdf = np.cumsum(pmf / mass)

    def quantile(probability):
        return int(np.searchsorted(cdf, probability))

    return dict(N=N, p=p, kappa=kappa, a=a, b=b, mean=N * p, median=quantile(0.5),
                interval50=[quantile(0.25), quantile(0.75)],
                interval80=[quantile(0.1), quantile(0.9)],
                interval95=[quantile(0.025), quantile(0.975)], pmf_sum=mass)
