"""Estimate relative April fire risk from earlier Aprils for the Region 1 alert policy."""

import numpy as np


def _log_odds(positive, known, prior, strength):
    return np.log(
        (positive + strength * prior) / (known - positive + strength * (1 - prior))
    )


def _probability(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -35, 35)))


def _fit_logistic(features, target):
    """Ridge logistic regression on past, known outcomes. The intercept is unpenalized."""
    x = features.astype(np.float64)
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.05)
    x = (x - mean) / scale
    x = np.column_stack((np.ones(len(x)), x))
    prior = (target.sum() + 0.5) / (len(target) + 1)
    beta = np.zeros(x.shape[1])
    beta[0] = np.log(prior / (1 - prior))
    penalty = np.full(len(beta), 20.0)
    penalty[0] = 0

    def objective(coef):
        logits = x @ coef
        return (
            np.sum(np.logaddexp(0, logits) - target * logits)
            + 0.5 * (penalty * coef) @ coef
        )

    value = objective(beta)
    for _ in range(18):
        fitted = _probability(x @ beta)
        gradient = x.T @ (fitted - target) + penalty * beta
        weights = np.maximum(fitted * (1 - fitted), 1e-8)
        hessian = (x.T * weights) @ x + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        rate = 1.0
        while rate >= 1 / 128:
            trial = beta - rate * step
            updated = objective(trial)
            if updated <= value + 1e-7:
                beta, value = trial, updated
                break
            rate /= 2
        if rate < 1 / 128 or np.max(np.abs(rate * step)) < 1e-5:
            break
    return beta, mean, scale


def historical_risk(history, cover5, cover12):
    """Return scores on every canonical block. History excludes the April being scored.

    A training row for a past April uses only Aprils preceding that past April.
    Coverage matrices are inclusive WGS84 neighbourhoods with self edges.
    """
    labels = np.asarray(history)
    t_count, n = labels.shape
    if t_count < 6 or n == 0 or not np.isin(labels, (-1, 0, 1)).all():
        raise ValueError(
            "Expected at least six earlier Aprils with known or unknown block outcomes"
        )
    if any(g.shape != (n, n) for g in (cover5, cover12)):
        raise ValueError(
            "Historical arrays and geographic neighbourhoods must use the same block order"
        )
    positive = (labels == 1).astype(np.float32)
    known = (labels >= 0).astype(np.float32)

    def cumulative(matrix):
        return np.vstack(
            (np.zeros(n, np.float32), np.cumsum(matrix, axis=0, dtype=np.float32))
        )

    pos, obs = cumulative(positive), cumulative(known)
    # Multiply by all historical Aprils at once to reuse the sparse geography.
    near = [
        (cumulative((g @ positive.T).T), cumulative((g @ known.T).T))
        for g in (cover5, cover12)
    ]
    last = np.full(n, -1, dtype=np.int16)
    samples, targets = [], []
    for t in range(t_count + 1):
        if t >= 4:
            prior = (pos[t].sum(dtype=np.float64) + 0.5) / (
                obs[t].sum(dtype=np.float64) + 1
            )
            odds = _log_odds(pos[t], obs[t], prior, 4)
            features = [
                odds,
                _log_odds(pos[t] - pos[t - 3], obs[t] - obs[t - 3], prior, 4),
            ]
            for local_pos, local_known in near:
                features.extend(
                    (
                        _log_odds(local_pos[t], local_known[t], prior, 20),
                        _log_odds(
                            local_pos[t] - local_pos[t - 3],
                            local_known[t] - local_known[t - 3],
                            prior,
                            20,
                        ),
                        _log_odds(
                            local_pos[t] - local_pos[t - 1],
                            local_known[t] - local_known[t - 1],
                            prior,
                            20,
                        ),
                    )
                )
            age = t - last
            features.extend(
                (
                    last < 0,
                    (last >= 0) & (age == 1),
                    (last >= 0) & (age == 2),
                    (last >= 0) & (age == 3),
                    (last >= 0) & (age >= 4) & (age <= 6),
                    (last >= 0) & (age >= 7) & (age <= 10),
                    obs[t] / t,
                )
            )
            # Allow the effect of a local burn last year to vary with long-term regional fire activity.
            features.append(
                (features[2] - np.log(prior / (1 - prior)))
                * (features[4] - features[2])
            )
            matrix = np.column_stack(features).astype(np.float32)
            if t == t_count:
                break
            rng = np.random.default_rng(20261117 + t)
            sampled = rng.choice(n, min(n, 12000), replace=False)
            sampled = sampled[labels[t, sampled] >= 0]
            if len(sampled):
                samples.append(matrix[sampled])
                targets.append(positive[t, sampled])
        last[positive[t] != 0] = t
    if not samples:
        return np.full(n, 0.5)
    beta, mean, scale = _fit_logistic(np.concatenate(samples), np.concatenate(targets))
    return _probability(beta[0] + ((matrix - mean) / scale) @ beta[1:])
