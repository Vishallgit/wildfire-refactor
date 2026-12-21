"""Select alert IDs in original May model order, using issue-time inputs only."""

import math

import numpy as np


def select(block_ids, logits, activity_mean, policy):
    ids = np.asarray(block_ids, dtype="<i8")
    scores = np.asarray(logits)
    assert ids.ndim == 1 and ids.shape == scores.shape
    assert len(np.unique(ids)) == len(ids) and np.isfinite(scores).all()
    assert math.isfinite(activity_mean) and activity_mean >= 0
    count = min(len(ids), math.ceil(policy["activity_multiplier"] * activity_mean))
    numerator, denominator = policy["alert_budget"]["default_fraction"]
    limit = count * numerator // denominator
    return ids[np.lexsort((ids, -scores))[:limit]]
