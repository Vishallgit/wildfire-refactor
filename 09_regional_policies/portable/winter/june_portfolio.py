import numpy as np

from . import june_branches as b


def score(d, spec):
    if spec["family"] == "joint_rank":
        return b.masks(d, spec["parameters"])
    x = d["x"]
    z = (x[:, spec["field"]] - spec["centre"]) / spec["width"]
    if spec["family"] == "paired_conditions":
        z2 = (x[:, spec["other"]] - spec["other_centre"]) / spec["width"]
        return np.round(
            x[:, spec["risk"]] ** spec["risk_weight"]
            * np.exp(-0.5 * (z * z + z2 * z2)),
            10,
        )
    val = x[:, spec["risk"]] * np.exp(-0.5 * z * z)
    if spec["family"] == "context":
        other = x[:, spec["other"]]
        val *= other if spec["direction"] == 1 else 1 - other
    return np.round(val, 10)


def select(d, parts):
    blocks = []
    for part in parts:
        val = score(d, part["spec"])
        order = np.argsort(-val, kind="stable")
        k = d["cap"] * part["share"] // 100
        blocks.append(b.band_from_order(val, order, k))
    selected = np.unique(np.concatenate(blocks))
    assert len(selected) <= d["cap"]
    return d["ids"][selected]
