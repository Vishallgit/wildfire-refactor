"""Region 1 uses the approved exact and coverage models."""

import numpy as np

from .common import booster
from .oct_shared import peel


def order(d, exact, cover, scale):
    g = d["g"]
    result = peel(g.indptr, g.indices, g.shape[1], exact, cover, scale)
    assert len(np.unique(result)) == len(d["pool"])
    return result


def apply(d, rule):
    exact = booster(10, 1, "exact_2025").predict(
        d["X"][d["pool"]], num_iteration=rule["trees"], num_threads=2
    )
    cover = booster(10, 1, "cover_2025").predict(d["X"], num_iteration=rule["trees"], num_threads=2)
    e = np.rint(10_000_000 * exact).astype("i8")
    c = np.where(d["fixed"], 0, np.rint(100_000 * cover)).astype("i8")
    o = order(d, e, c, rule["scale"])
    assert rule["mode"] == "cap" and rule["ticks"] == 10000
    return np.sort(o[: d["limit"]])
