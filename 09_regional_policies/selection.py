"""Shared original ranking, policy candidate budgets and final regional union."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import random

import numpy as np


def _unique(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f"Repeated JSON key {key}")
        obj[key] = value
    return obj


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)


def digest(path):
    checksum = sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            checksum.update(chunk)
    return checksum.hexdigest()


def check_file(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected file contents for {path}")
    return path


@lru_cache(maxsize=1)
def registry():
    data = read(Path(__file__).resolve().parent / "policies" / "registry.json")
    canonical = json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False)
    if sha256(canonical.encode()).hexdigest() != "ae103fd897085e4a338a672b741cc311e1b18b440a4d5b0b0a4250b54ea8de4b":
        raise ValueError("Regional registry differs from the verified monthly releases")
    return data


def block_ids(values):
    a = np.asarray(values)
    if (a.ndim != 1 or (a.size and a.dtype.kind not in "iu")
            or np.any(a < 0) or np.any(a >= 1700 * 2250)
            or np.unique(a).size != len(a)):
        raise ValueError("Expected distinct national integer block IDs")
    return a.astype(np.int64, copy=False)


def august_setting(year, settings):
    value = settings.get("august_r14", {})
    if ((value.get("year"), value.get("month"), value.get("region")) != (year, 8, 14)
            or not str(value.get("approval_reference") or "").strip()
            or type(value.get("multiplier")) is not int or type(value.get("keep_percent")) is not int
            or (value["multiplier"], value["keep_percent"]) not in
               {(30, 100), (1, 10), (1, 100), (20, 20)}):
        raise ValueError("August region 14 needs reviewed annual settings and an approval reference")
    return value["multiplier"]


def february_count(rule, label, year):
    """Advance the original deterministic annual count sequences."""
    if label == "1":
        if year < 2021:
            raise ValueError("February region 1 has no count sequence before 2021")
        rng = random.Random(int(rule["count_seed_hex"], 16))
        for _ in range(2021, year + 1):
            count = rng.randint(51, 80)
        return count
    return random.Random(f"{rule['count_seed']}:February:R{label}:{year}").randint(10, 30)


@dataclass
class Ranking:
    ids: np.ndarray
    logits: np.ndarray
    order: np.ndarray
    mean: float
    original: np.ndarray
    candidates: np.ndarray
    multiplier: int | None


def rank(month, label, year, mean, ids, scores, settings=None):
    """Return two prefixes of the same deterministic ordering, before policy filters."""
    rule = registry()[str(month)]["entries"][label]
    ids = block_ids(ids)
    scores = np.asarray(scores)
    n = len(ids)
    if (not n or scores.shape != ids.shape or scores.dtype.kind != "f"
            or not np.isfinite(scores).all() or not 0 <= mean <= n):
        raise ValueError("Invalid activity mean, spatial scores or geography")
    order = np.lexsort((ids, -scores))
    original = ids[order[:math.ceil(mean) if month == 12 else math.floor(mean + 0.5)]]
    multiplier = rule.get("multiplier")
    if "annual_count" in rule:
        if n < 30:
            raise ValueError("Annual rank draw requires at least 30 geographic blocks")
        count = random.Random(f"January Region {label}|{year}").randint(*rule["annual_count"])
    elif "geographic_share" in rule:
        count = math.ceil(rule["geographic_share"] * n)
    elif "annual_multipliers" in rule:
        multiplier = rule["annual_multipliers"].get(str(year)) or august_setting(year, settings or {})
        count = len(original) if multiplier == 1 else math.ceil(mean * multiplier)
    else:
        count = math.ceil(multiplier * max(mean, rule.get("activity_floor", 0)))
        if month == 2 and label == "1":
            count = max(count, february_count(rule, label, year))
    return Ranking(ids, scores, order, mean, original, ids[order[:min(n, count)]], multiplier)


def direct(month, label, year, ranking):
    """Exact final rules that can be applied from raw rankings alone.

    Return None only when the original feature-dependent selector is required.
    """
    pool = ranking.candidates
    n = len(pool)
    if month == 1 and label in ("18", "33", "37"):
        return pool
    if month == 2:
        if label in ("18", "30"):
            count = february_count(registry()["2"]["entries"][label], label, year)
            if label == "30":
                if year == 2027:
                    # Approved one-issue exception for the 503-block candidate pool.
                    if n != 503 or len(ranking.original) != 17:
                        raise ValueError("February 2027 Region 30 needs the reviewed 503-block pool")
                    return pool[:90]
                if n >= 50:
                    raise ValueError("February 30 has no released rule for pools of 50 or more")
                return ranking.ids[ranking.order[:count]]
            return pool[:count]
        if label in ("31", "38"):
            return pool if n < 50 else pool[:n // 100]
        if int(label) >= 14 and n < 50:
            return pool
    if month == 4 and n < 50:
        return pool
    if month == 5 and label == "5":
        return pool
    if month == 6:
        if label in ("18", "19", "20", "24", "25"):
            return pool
        if label == "21":
            return pool[:n // 100]
    if month == 7:
        if label in ("4", "5") or (label == "2" and n < 50):
            return pool
        if label in ("15", "17", "21", "22", "23", "24", "25", "26"):
            return pool if n <= 50 else pool[:n // 100]
    if month == 8 and label in ("23", "25", "26", "30"):
        if n >= 50:
            raise ValueError(f"August {label} has no released rule for pools of 50 or more")
        return pool
    if month == 8 and (n == 0 or (int(label) >= 4 and n < 50)):
        return pool
    return None


def combine(ranking, original, policy, month, label):
    """Validate both branches before combining. Preserve every contributing ID."""
    model = block_ids(original)
    chosen = block_ids(policy)
    if not np.array_equal(model, ranking.original):
        raise ValueError("Native model IDs disagree with the verified 1x selection")
    # February 30 explicitly draws from the full ranking after its small-pool check.
    eligible = ranking.ids if month == 2 and label == "30" else ranking.candidates
    if not np.isin(chosen, eligible).all():
        raise ValueError("Policy selected IDs outside the permitted candidate pool")
    return np.union1d(model, chosen)
