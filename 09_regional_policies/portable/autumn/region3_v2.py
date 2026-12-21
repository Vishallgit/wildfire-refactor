"""October region 3 replacement policy and its historical issue limits."""

import numpy as np

CAPS = {2021: 20, 2022: 15, 2023: 100, 2024: 15, 2025: 100}
RECIPE = ("wetloss+hot@45", "regular", 90)


def apply(d, baseline_recipe, baseline_pct, historical_context):
    """Reuse the same feature scores for the historical context and the final R03 IDs."""
    from . import oct_blend
    from .oct_shared import col, rank

    p = d["pool"]
    scores, coverage = oct_blend.base_features(d)
    if historical_context is not None:
        # The retrospective revision changed only R03. Later regions had already
        # been selected using the earlier R03 neighbourhood.
        count = len(p) * baseline_pct // 100
        baseline = oct_blend.order(d, (scores, coverage), baseline_recipe)
        historical_context[3] = d["ids"][p[np.sort(baseline[:count])]]
    if d["limit"] == len(p):
        return np.arange(len(p))

    def percentile(name):
        return rank(col(d, name)[p])

    base = scores["joint_soft_contrast"]
    loss = 1 - percentile("awra_s0_quarter_change")
    heat = (
        percentile("tmax_quarter_change")
        + percentile("tmax_jul")
        + 1
        - percentile("awra_s0_may_jul")
    ) / 3
    scores[RECIPE[0]] = (
        45 * rank(55 * base + 45 * rank(loss)) + 55 * rank(55 * base + 45 * rank(heat))
    ) / 100
    order = oct_blend.order(d, (scores, coverage), RECIPE)
    return np.sort(order[: d["limit"]])
