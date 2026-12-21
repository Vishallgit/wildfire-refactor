"""Select training tiles and correct the loss for unequal sampling probabilities."""

import numpy as np
from torch.nn import functional as F


def probabilities(n, p, alpha=0.25):
    """Mix tile shares of supervised and positive blocks, independently for each year."""
    n, p = np.asarray(n), np.asarray(p)
    if (n.shape != p.shape or n.ndim < 1 or not 0 <= alpha < 1
            or not np.isfinite(n).all() or not np.isfinite(p).all()
            or np.any(n < 0) or np.any(p < 0) or np.any(p > n)):
        raise ValueError("Invalid tile counts or mixture")
    population = n.sum(-1, keepdims=True)
    fires = p.sum(-1, keepdims=True)
    if (population <= 0).any():
        raise ValueError("No supervised population in month")
    uniform = n / population
    positive = np.divide(p, fires, out=np.zeros_like(uniform), where=fires > 0)
    return np.where(fires > 0, (1 - alpha) * uniform + alpha * positive, uniform)


def corrected_loss(logits, labels, mask, N, q):
    """Estimate the mean monthly BCE from a core tile drawn with probability q."""
    if not (0 < q <= 1 and N > 0):
        raise ValueError("Invalid sampled-tile probability or population")
    known = labels[mask]
    if ((known != 0) & (known != 1)).any():
        raise ValueError("Supervised labels must be zero or one")
    total = F.binary_cross_entropy_with_logits(logits[mask].float(), known.float(), reduction="sum")
    return total / (float(N) * float(q))
