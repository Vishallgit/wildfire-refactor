"""Apply the forty frozen December policies to forecast-time candidate features."""

from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np


DIRECTORY = Path(__file__).resolve().parent / "policies" / "december"
LABELS = tuple("10.0" if i == 10 else str(i) for i in range(1, 40)) + ("10.1",)
RANK = "model_C__full_G_percentile_rank"


@lru_cache(maxsize=1)
def _plans():
    plans = {label: json.loads((DIRECTORY / f"{label}.json").read_text(encoding="utf-8"))
             for label in LABELS}
    canonical = json.dumps(plans, separators=(",", ":"), sort_keys=True, allow_nan=False)
    expected = "1fe20f50bfc51bd3eec4a39084adc16ff03992718ded9ce87a2455e573fdd063"
    if sha256(canonical.encode()).hexdigest() != expected:
        raise ValueError("December rules differ from the verified regional release")
    return plans


def _plan(label):
    if label not in LABELS:
        raise ValueError("Use the exact December label, including 10.0 or 10.1")
    plan = _plans()[label]
    if plan["label"] != label:
        raise ValueError("December policy and region disagree")
    return plan


def archive_directory(root, label):
    """Find the appropriate policy folder below the original December 2026 run."""
    _plan(label)
    directory = Path(root) / "policy_runs"
    if label == "1":
        return directory / "region1" / "20261101T060842Z"
    key = "10" if label == "10.0" else label
    return directory / "all_regions_20261101T070000Z" / "regions" / key


def required_features(label):
    """Return feature names to supply externally. The score rank is derived internally."""
    return [name for name in _plan(label)["required_features"] if name != RANK]


def _ids(values):
    a = np.asarray(values)
    if (a.ndim != 1 or a.dtype.kind not in "iu" or np.any(a < 0)
            or np.any(a > np.iinfo(np.int64).max) or len(np.unique(a)) != len(a)):
        raise ValueError("Expected distinct, nonnegative, one-dimensional block IDs")
    return a.astype(np.int64, copy=False)


def load_features(path, pool_ids):
    """Align a December POLICY_FEATURES.npz by block ID, without using row order."""
    candidates = _ids(pool_ids)
    with np.load(path, allow_pickle=False) as z:
        ids = _ids(z["block_ids"])
        names = z["feature_names"]
        values = z["values"]
    if (names.ndim != 1 or names.dtype.kind != "U" or len(np.unique(names)) != len(names)
            or values.shape != (len(ids), len(names)) or values.dtype.kind not in "biuf"):
        raise ValueError("Invalid December feature columns or matrix")
    order = np.argsort(ids)
    idx = np.searchsorted(ids[order], candidates)
    if np.any(idx >= len(ids)) or not np.array_equal(ids[order[idx]], candidates):
        raise ValueError("December feature rows do not cover every candidate")
    values = values[order[idx]]
    return {name: values[:, j] for j, name in enumerate(names.tolist()) if name != RANK}


def _rank(scores):
    """Ascending empirical mid-rank on the entire forecast, including tied scores."""
    order = np.argsort(scores, kind="stable")
    ordered = scores[order]
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
    ends = np.r_[starts[1:], len(order)]
    ranks = np.empty(len(order), dtype=np.float64)
    ranks[order] = np.repeat((starts + ends) / (2. * len(order)), ends - starts)
    return ranks


def _condition(c, x):
    # Missing and infinite entries never match. Constant columns abstain, even for equality.
    finite = np.isfinite(x)
    sample = x[finite]
    if not sample.size or sample.min() == sample.max():
        return np.zeros(len(x), dtype=bool)
    op = c["operator"]
    if op == "==":
        return finite & (x == c["category_value"])
    if op not in ("<=", ">=") or c["quantile"] not in (0.25, 0.5, 0.75):
        raise ValueError("Unexpected December predicate")
    q = np.quantile(sample, c["quantile"], method="linear")
    return finite & (x <= q if op == "<=" else x >= q)


def _rule(rule, current, columns):
    n = len(current)
    if n <= rule.get("above", 0):
        return np.zeros(n, dtype=bool)
    masks = [_condition(c, columns[c["feature"]][current]) for c in rule["conditions"]]
    wrapper = rule["wrapper"]
    arity = {"SINGLE_NO_CAP": 1, "SINGLE_CAP_30": 1, "JOINT_CAP_30": 2, "EACH_PARENT_CAP_30": 2}
    if arity.get(wrapper) != len(masks):
        raise ValueError("Invalid December wrapper or predicate count")
    cap = math.ceil(0.30 * n)
    if wrapper == "EACH_PARENT_CAP_30" and any(m.sum() > cap for m in masks):
        return np.zeros(n, dtype=bool)
    removal = np.logical_and.reduce(masks)
    if wrapper in ("SINGLE_CAP_30", "JOINT_CAP_30") and removal.sum() > cap:
        return np.zeros(n, dtype=bool)
    return removal


def _apply(plan, year, ids, columns, approved_stop=None):
    current = np.arange(len(ids))
    for stage in plan["stages"]:
        n = len(current)
        maximum = stage.get("stop_at_most")
        annual = stage.get("stop_at_most_by_year")
        if annual is not None:
            maximum = annual.get(str(year), approved_stop)
            if maximum is None:
                raise ValueError(f"December region 24 needs an approved stop count for {year}")
        if "stop_fraction_of_initial" in stage:
            maximum = math.floor(stage["stop_fraction_of_initial"] * len(ids))
        if not n or (maximum is not None and n <= maximum):
            continue
        minimum = stage.get("minimum_remaining", 0)
        if "minimum_fraction_of_initial" in stage:
            minimum = math.ceil(stage["minimum_fraction_of_initial"] * len(ids))
        # All predicates in a stage use the same surviving pool and its current quantiles.
        masks = [_rule(rule, current, columns) for rule in stage["rules"]]
        op = {"AND": np.logical_and, "OR": np.logical_or}.get(stage["combination"])
        if op is None or not masks:
            raise ValueError("Invalid December stage")
        removal = op.reduce(masks)
        if n - removal.sum() >= minimum:
            current = current[~removal]
    return ids[current[:plan["terminal_score_cap"]]]


def select(label, year, pool_ids, features, *, full_ids, logits, approved_stop=None):
    """Return retained IDs in candidate order. Supply all regional scores for rank rules."""
    plan = _plan(label)
    if type(year) is not int or not 2004 <= year <= 9999:
        raise ValueError("Invalid December forecast year")
    if approved_stop is not None:
        if (type(approved_stop) is not int or approved_stop < 0 or label != "24"
                or any(str(year) in s.get("stop_at_most_by_year", {}) for s in plan["stages"])):
            raise ValueError("Only a missing annual December 24 stop may be supplied")
    ids = _ids(full_ids)
    scores = np.asarray(logits, dtype=np.float64)
    candidates = _ids(pool_ids)
    if (len(ids) != plan["geographic_blocks"] or scores.shape != ids.shape
            or not np.isfinite(scores).all()):
        raise ValueError("Incomplete December geographic support or invalid spatial scores")
    order = np.lexsort((ids, -scores))[:len(candidates)]
    if not np.array_equal(ids[order], candidates):
        raise ValueError("December candidate IDs do not match the spatial ranking")
    columns = {}
    for name in plan["required_features"]:
        if name == RANK:
            columns[name] = _rank(scores)[order]
            continue
        x = np.asarray(features.get(name))
        if x.shape != candidates.shape or x.dtype.kind not in "biuf":
            raise ValueError(f"Missing or misaligned December feature {name}")
        columns[name] = x.astype(np.float64, copy=False)
    return _apply(plan, year, candidates, columns, approved_stop)
