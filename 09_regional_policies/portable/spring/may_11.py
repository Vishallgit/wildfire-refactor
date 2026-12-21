"""Apply the accepted May Region 11 policy to one year's issue-time feature arrays."""

import math

import numpy as np
from scipy.special import expit


def annual_cap(year, original_count, policy):
    budget = policy["alert_budget"]
    numerator, denominator = budget["year_overrides"].get(
        str(year), budget["default_fraction"]
    )
    return original_count * numerator // denominator


def select(year, block_ids, spatial_logits, activity_mean, basis, policy):
    count = min(
        len(block_ids),
        math.ceil(policy["candidate_activity_multiplier"] * activity_mean),
    )
    pool = np.lexsort((block_ids, -spatial_logits))[:count]
    score = np.zeros(len(block_ids), dtype=np.float64)
    for feature, weight in policy["selection_rule"]["terms"]:
        score += weight * basis[feature]
    risk = expit(score) ** policy["selection_rule"]["power"]
    assert np.isfinite(risk).all()
    order = np.lexsort((block_ids[pool], -risk[pool]))
    chosen = pool[np.sort(order[: annual_cap(year, count, policy)])]
    return block_ids[chosen].astype("<i8")
