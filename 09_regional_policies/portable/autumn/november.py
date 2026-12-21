"""Apply the approved November filter sequence to the surviving candidates."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from selection import read

from .common import ROOT, need
from .features import november


def wrapped_mask(wrapper: str, condition_masks: Sequence[np.ndarray]) -> np.ndarray:
    """Apply original guard placement; a guard abstains instead of truncating.

    EACH_PARENT_CAP_30 guards each condition *before* the pair intersection.
    JOINT_CAP_30 guards the intersection. Exceed means strictly greater than
    ceil(0.30*N); equality to that integer cap is allowed.
    """
    if wrapper not in {"SINGLE_NO_CAP", "SINGLE_CAP_30", "JOINT_CAP_30", "EACH_PARENT_CAP_30"}:
        raise ValueError(f"Unsupported wrapper: {wrapper}")
    masks = [np.asarray(m) for m in condition_masks]
    if not masks or any(m.ndim != 1 or m.dtype != np.bool_ for m in masks):
        raise ValueError("Condition masks must be nonempty sequences of boolean vectors")
    n = len(masks[0])
    if any(len(m) != n for m in masks):
        raise ValueError("Conditions must use the same stage-entry pool")
    if wrapper.startswith("SINGLE_") and len(masks) != 1:
        raise ValueError("A single-rule wrapper requires one condition")
    if wrapper in {"EACH_PARENT_CAP_30", "JOINT_CAP_30"} and len(masks) != 2:
        raise ValueError("A pair wrapper requires two conditions")
    cap = math.ceil(0.3 * n)
    if wrapper == "EACH_PARENT_CAP_30" and any(int(m.sum()) > cap for m in masks):
        return np.zeros(n, dtype=bool)
    result = np.logical_and.reduce(masks)
    if wrapper in {"SINGLE_CAP_30", "JOINT_CAP_30"} and int(result.sum()) > cap:
        return np.zeros(n, dtype=bool)
    return result


def condition_mask(
    condition: Mapping[str, Any], values: Sequence[float]
) -> tuple[np.ndarray, float | None]:
    """Inclusive removal predicate over finite current-stage values.

    Missing and infinite values are retained. All-missing and finite-constant
    conditions abstain, including categorical equality. This mirrors the pinned
    ``raw_condition`` implementation, not the separate legacy G07 fixed gate.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("A feature must be a one-dimensional current-stage vector")
    quantile = condition.get("quantile")
    operator = condition.get("operator")
    if quantile is not None:
        if quantile not in {0.25, 0.5, 0.75} or operator not in {"<=", ">="}:
            raise ValueError("Unsupported quantile predicate")
    else:
        category = condition.get("category_value")
        if operator != "==" or not isinstance(category, (int, float)) or (not math.isfinite(category)):
            raise ValueError("Only explicit finite categorical equality is supported without a quantile")
    finite = np.isfinite(x)
    samples = x[finite]
    if len(samples) == 0 or np.unique(samples).size < 2:
        return (np.zeros(len(x), dtype=bool), None)
    cutoff = (
        float(np.quantile(samples, quantile, method="linear"))
        if quantile is not None
        else float(category)
    )
    predicate = x <= cutoff if operator == "<=" else x >= cutoff if operator == ">=" else x == cutoff
    return (finite & predicate, cutoff)


def rule_mask(rule: Mapping[str, Any], features: Mapping[str, Sequence[float]]) -> np.ndarray:
    """Evaluate one complete scientific rule on a caller-supplied stage pool."""
    if rule.get("kind") == "COUNT_GATED_RANK_ONLY":
        name = rule["feature"]
        values = np.asarray(features[name])
        if len(values) <= rule["stage_entry_count_must_exceed"]:
            return np.zeros(len(values), dtype=bool)
        condition = {"feature": name, "operator": rule["operator"], "quantile": rule["quantile"]}
        mask, _ = condition_mask(condition, values)
        return wrapped_mask("SINGLE_CAP_30", [mask])
    if rule.get("fixed_cutoff") is not None:
        raise NotImplementedError("Fixed legacy gates need their explicitly archived implementation")
    conditions = rule.get("conditions", [])
    if not conditions:
        raise ValueError("A scientific rule requires typed conditions")
    masks = [condition_mask(c, features[c["feature"]])[0] for c in conditions]
    return wrapped_mask(rule["wrapper"], masks)


def combine_rule_masks(
    masks: Sequence[np.ndarray], combination: str, minimum_remaining: int = 0
) -> np.ndarray:
    """Combine COMPLETE rule masks, then apply the explicit whole-stage floor."""
    if combination not in {"AND", "OR"}:
        raise ValueError("Specify AND or OR explicitly; regional contracts differ")
    items = [np.asarray(m) for m in masks]
    if not items or any(m.ndim != 1 or m.dtype != np.bool_ or m.shape != items[0].shape for m in items):
        raise ValueError("Complete rule masks must be equal-length boolean vectors")
    if not isinstance(minimum_remaining, int) or minimum_remaining < 0:
        raise ValueError("minimum_remaining must be a nonnegative integer")
    removed = np.logical_and.reduce(items) if combination == "AND" else np.logical_or.reduce(items)
    if len(removed) - int(removed.sum()) < minimum_remaining:
        return np.zeros(len(removed), dtype=bool)
    return removed


def apply(doc, ordered, features, pct):
    r = doc["region"]
    n = len(ordered)
    if n < doc["keep_all_under"]:
        return ordered
    cap = n * pct // 100
    steps = read(ROOT / f"filters/R{r:02}.json")
    need(steps and len(steps) == doc["steps"], f"Missing approved November sequence for region {r}")
    keep = np.arange(n)
    for step in steps:
        if len(keep) <= cap:
            break
        keys = {c["feature"] for rule in step["rules"] for c in rule["conditions"]}
        values = {k: features[k][keep] for k in keys}
        masks = [rule_mask(rule, values) for rule in step["rules"]]
        remove = combine_rule_masks(masks, step["combination"], minimum_remaining=cap)
        keep = keep[~remove]
    if not cap:
        keep = keep[:0]
    need(len(keep) == cap, f"November region {r} cannot meet the cap with its released filters")
    return ordered[keep]


def choose(doc, year, ranking, master, pct):
    if len(ranking.candidates) == 0 or len(ranking.candidates) < doc["keep_all_under"]:
        return ranking.candidates
    need(doc["steps"], f"No approved removal sequence for November region {doc['region']}")
    values = november(doc["region"], year, ranking, master)
    return apply(doc, ranking.candidates, values, pct)
