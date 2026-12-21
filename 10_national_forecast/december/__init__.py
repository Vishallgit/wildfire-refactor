"""December national selection from the 40 regional model and policy branches."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp
from scipy.stats import rankdata

from december_policy import LABELS
from geodesic import geodesic_distance_m
from selection import block_ids, read


def _load_rule():
    """Load the same rule used by the national runner and reject a changed release."""
    rule = read(Path(__file__).resolve().parents[1] / "policies" / "12.json")
    canonical = json.dumps(rule, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if (
        sha256(canonical.encode()).hexdigest()
        != "83c62b7bc87de644c217ea8a3e618cc3394b518bc43f613390265fd172f69674"
    ):
        raise ValueError("December national policy differs from the verified release")
    return rule


_RULE = _load_rule()
_GEOGRAPHY = _RULE["geographic_thinning"]
RULE_ID = _RULE["id"]
BLOCK_COLUMNS = 2250
REMOVED_GROUPS = tuple(_RULE["cohort_filter"]["removed"])
REDUCTIONS = tuple(row["removed_permille"] for row in _RULE["residual_filters"])
SPATIAL_MASS_CUTOFF = _GEOGRAPHY["removal_threshold_strictly_below"]
MAX_NEWLY_UNCOVERED = _GEOGRAPHY["allowed_newly_uncovered_grid_locations_per_removal"]
RADIUS_METRES = _GEOGRAPHY["geographic_radius_m"]


def _regional(ranking, original, policy):
    """Reduce a complete regional forecast to scores on its combined alerts."""
    grid = block_ids(ranking.ids)
    scores = np.asarray(ranking.logits, dtype=np.float64)
    if not len(grid) or scores.shape != grid.shape or not np.isfinite(scores).all():
        raise ValueError("December requires finite logits for every regional block")
    original, policy = np.sort(block_ids(original)), np.sort(block_ids(policy))
    expected = grid[np.lexsort((grid, -scores))[: len(original)]]
    if not np.array_equal(original, np.sort(expected)):
        raise ValueError("Original December IDs differ from the regional score ranking")

    ids = np.union1d(original, policy)
    by_id = np.argsort(grid)
    positions = np.searchsorted(grid, ids, sorter=by_id)
    if np.any(positions >= len(grid)) or not np.array_equal(
        grid[by_id[positions]], ids
    ):
        raise ValueError("December policy selected a block outside its regional grid")
    raw = scores[by_id[positions]]
    k = len(original)
    rate = np.log((k + 0.5) / len(grid))
    mass = np.log(k + 0.5) + 0.5 * raw - logsumexp(0.5 * scores)
    return ids, original, policy, raw, rate, mass


def _merge(branches, forecasts):
    """Combine source membership and take each score's maximum over contributors."""
    if set(branches) != set(LABELS) or set(forecasts) != set(LABELS):
        raise ValueError("Expected all 40 December labels, including 10.0 and 10.1")
    regions = [_regional(forecasts[key].ranking, *branches[key]) for key in LABELS]
    ids = np.unique(np.concatenate([r[0] for r in regions]))
    model = np.zeros(len(ids), dtype=bool)
    policy = np.zeros(len(ids), dtype=bool)
    raw, rate, mass = [np.full(len(ids), -np.inf) for _ in range(3)]
    for union, before, after, score, activity, intensity in regions:
        model[np.searchsorted(ids, before)] = True
        policy[np.searchsorted(ids, after)] = True
        positions = np.searchsorted(ids, union)
        np.maximum.at(raw, positions, score)
        np.maximum.at(rate, positions, activity)
        np.maximum.at(mass, positions, intensity)
    return ids, model, policy, raw, rate, mass


def _percentile(values):
    return (rankdata(values, method="average") - 0.5) / len(values)


def _opposite_support(ids, model, policy):
    """Count opposite-branch centres at WGS84 chord distances up to 10 km."""
    rows, cols = np.divmod(ids, BLOCK_COLUMNS)
    lat = np.radians(-44 + 0.005 * (4 * rows + 1.5))
    lon = np.radians(110 + 0.005 * (4 * cols + 1.5))
    e2 = 6.6943799901413165e-3
    normal = 6378137.0 / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    xyz = np.column_stack(
        (
            normal * np.cos(lat) * np.cos(lon),
            normal * np.cos(lat) * np.sin(lon),
            normal * (1 - e2) * np.sin(lat),
        )
    )

    def neighbours(mask):
        if not mask.any():
            return np.zeros(len(ids), dtype=np.int64)
        return cKDTree(xyz[mask]).query_ball_point(xyz, 10000.0, return_length=True)

    # Shared alerts count policy neighbours, including themselves.
    return np.where(model, neighbours(policy), neighbours(model))


def _cohort_filter(model, policy, rate, support):
    level = np.digitize(support, (1, 2, 6))
    branch = np.where(model & policy, 2, np.where(policy, 1, 0))
    group = (4 * branch + level) * 5 + np.minimum(4, (5 * rate).astype(int))
    return ~np.isin(group, REMOVED_GROUPS)


def _residual(ids, keep, model_only, raw, rate, mass):
    """Two sequential reductions on the remaining model-only alerts."""
    for risk, permille in zip(
        (_percentile(raw), 0.65 * rate + 0.35 * mass), REDUCTIONS, strict=True
    ):
        pool = np.flatnonzero(keep & model_only)
        order = pool[np.lexsort((ids[pool], -risk[pool]))]
        remove = len(pool) * permille // 1000
        keep[order[len(order) - remove :]] = False


def _grid_footprints(ids):
    """Return all block-grid centres within 5 km, including off-mask locations."""
    rows, cols = np.divmod(ids, BLOCK_COLUMNS)
    unique_rows, inverse = np.unique(rows, return_inverse=True)
    lat = -44 + (4 * unique_rows + 1.5) * 0.005
    offsets = []
    for dr in range(-3, 4):
        for dc in range(-4, 5):
            metres = geodesic_distance_m(lat, 130.0, lat + dr * 0.02, 130.0 + dc * 0.02)
            # The production footprint bounds the lower row and both columns only.
            inside = (
                (metres[inverse] <= RADIUS_METRES + 1e-6)
                & (rows + dr >= 0)
                & (cols + dc >= 0)
                & (cols + dc < BLOCK_COLUMNS)
            )
            offsets.append(np.where(inside, ids + dr * BLOCK_COLUMNS + dc, -1))
    return np.stack(offsets, axis=1)


def _thin(ids, keep, risk):
    eligible = np.flatnonzero(keep & (risk < SPATIAL_MASS_CUTOFF))
    if not len(eligible):
        return
    start = np.flatnonzero(keep)
    footprints = _grid_footprints(ids[start])
    counts = np.bincount(footprints[footprints >= 0])
    order = eligible[np.argsort(risk[eligible], kind="stable")]
    for i, local in zip(order, np.searchsorted(start, order)):
        targets = footprints[local]
        targets = targets[targets >= 0]
        if np.count_nonzero(counts[targets] == 1) <= MAX_NEWLY_UNCOVERED:
            keep[i] = False
            counts[targets] -= 1


def _digest(ids):
    return sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def select(branches, forecasts):
    """Return sorted national IDs and the stage counts for a complete December issue.

    Keys are external December labels. Each branch pair contains original and
    regional-policy IDs. The matching Step 9 forecast provides its full ranking.
    """
    ids, model, policy, raw, rate, mass = _merge(branches, forecasts)
    counts = dict(
        original_union=len(ids), after_group_filter=0, before_coverage_filter=0
    )
    keep = np.ones(len(ids), dtype=bool)
    if len(ids):
        rate, mass = _percentile(rate), _percentile(mass)
        keep = _cohort_filter(
            model, policy, rate, _opposite_support(ids, model, policy)
        )
        counts["after_group_filter"] = int(keep.sum())
        _residual(ids, keep, model & ~policy, raw, rate, mass)
        counts["before_coverage_filter"] = int(keep.sum())
        priority = mass + (0.40 * policy + 0.2 * (policy & model))
        priority += ((ids * 2654435761) % 4294967291) / 4294967291 * 1e-9
        _thin(ids, keep, priority)
    final = ids[keep]
    counts["final"] = len(final)
    return final, dict(
        rule=RULE_ID,
        stage_counts=counts,
        outcomes_used=False,
        union_ids_sha256=_digest(ids),
        final_ids_sha256=_digest(final),
    )
