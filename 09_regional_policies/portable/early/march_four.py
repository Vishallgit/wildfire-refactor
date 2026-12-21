"""March region 4. Fixed prefix and budget-dependent tail."""

import math
import numpy as np
from .march_inputs import extended_inputs

LEVELS = (
    "precipitation",
    "tmax",
    "awra_s0",
    "awra_ss",
    "kndvi",
    "awra_etot",
    "cape_dmax",
    "tsf",
    "time_since_peak",
    "vp3pm",
    "era5_u10",
)
CHANGES = ("kndvi_change", "awra_s0_change", "precipitation_change", "tsf_change")
HISTORY = ("march_history", "season_history")
LEVELS = (
    *LEVELS,
    *(
        "precipitation_jul_sep",
        "precipitation_december",
        "precipitation_dec_minus_oct",
        "tmax_jul_sep",
        "tmax_december",
        "tmax_dec_minus_oct",
        "awra_s0_jul_sep",
        "awra_s0_december",
        "awra_s0_dec_minus_oct",
        "awra_ss_jul_sep",
        "awra_ss_december",
        "awra_ss_dec_minus_oct",
        "kndvi_jul_sep",
        "kndvi_december",
        "kndvi_dec_minus_oct",
        "awra_etot_jul_sep",
        "awra_etot_december",
        "awra_etot_dec_minus_oct",
        "cape_dmax_jul_sep",
        "cape_dmax_december",
        "cape_dmax_dec_minus_oct",
        "tsf_jul_sep",
        "tsf_december",
        "tsf_dec_minus_oct",
        "time_since_peak_jul_sep",
        "time_since_peak_december",
        "time_since_peak_dec_minus_oct",
        "vp3pm_jul_sep",
        "vp3pm_december",
        "vp3pm_dec_minus_oct",
        "era5_u10_jul_sep",
        "era5_u10_december",
        "era5_u10_dec_minus_oct",
    ),
)
CONTEXT = (
    "density_3x3",
    "density_7x7",
    "mean_spatial_3x3",
    "mean_spatial_7x7",
    "spatial_contrast_7x7",
)
FEATURE_NAMES = frozenset(("spatial", *LEVELS, *CHANGES, *HISTORY, *CONTEXT))


def build_features(year, npz_inputs):
    ids = np.asarray(npz_inputs["ids"])
    pool = np.asarray(npz_inputs[f"pool_{year}"])
    logits = np.asarray(npz_inputs[f"logits_{year}"], dtype=np.float64)
    if (
        ids.ndim != 1
        or pool.ndim != 1
        or ids.dtype.kind not in "iu"
        or (pool.dtype.kind not in "iu")
    ):
        raise ValueError("Expected integer full-region and candidate ID vectors")
    if (
        len(ids) != len(np.unique(ids))
        or logits.shape != ids.shape
        or (not np.isfinite(logits).all())
    ):
        raise ValueError("Invalid frozen regional scores or IDs")
    ranked = np.lexsort((ids, -logits))[: len(pool)]
    if not np.array_equal(ids[ranked], pool):
        raise ValueError("Candidate IDs disagree with the frozen spatial ranking")
    out = {"spatial": logits[ranked]}
    for name in (*LEVELS, *CHANGES, *HISTORY):
        values = np.asarray(npz_inputs[f"env_{year}_{name}"], dtype=np.float64)
        if values.shape != pool.shape:
            raise ValueError(f"Forecast feature {name} is misaligned")
        out[name] = values
    row, col = np.divmod(ids.astype(np.int64), 2250)
    row -= row.min()
    col -= col.min()
    height, width = (int(row.max()) + 1, int(col.max()) + 1)

    def integral(values):
        grid = np.zeros((height, width), dtype=np.float64)
        grid[row, col] = values
        return np.pad(grid.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))

    support = integral(1.0)
    candidate = np.zeros(len(ids))
    candidate[ranked] = 1
    occupancy = integral(candidate)
    score_sum = integral(logits)
    r, c = (row[ranked], col[ranked])
    for radius, side in ((1, "3x3"), (3, "7x7")):
        top, left = (np.maximum(0, r - radius), np.maximum(0, c - radius))
        bottom, right = (
            np.minimum(height, r + radius + 1),
            np.minimum(width, c + radius + 1),
        )

        def total(ii):
            return ii[bottom, right] - ii[top, right] - ii[bottom, left] + ii[top, left]

        n = total(support)
        out[f"density_{side}"] = total(occupancy) / n
        out[f"mean_spatial_{side}"] = total(score_sum) / n
    out["spatial_contrast_7x7"] = out["spatial"] - out["mean_spatial_7x7"]
    return out


def condition_mask(condition, values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("A stage feature must be a vector")
    q, op = (condition.get("quantile"), condition["operator"])
    if q is None:
        category = condition.get("category_value")
        if (
            op != "=="
            or not isinstance(category, (int, float))
            or (not math.isfinite(category))
        ):
            raise ValueError(
                "Only finite categorical equality supports an absent quantile"
            )
    elif q not in (0.25, 0.5, 0.75) or op not in ("<=", ">="):
        raise ValueError(
            "Expected one of the three December quantiles and an inclusive comparison"
        )
    finite = np.isfinite(x)
    sample = x[finite]
    if not len(sample) or sample.min() == sample.max():
        return (np.zeros(x.shape, dtype=bool), None)
    cutoff = (
        float(np.quantile(sample, q, method="linear"))
        if q is not None
        else float(category)
    )
    mask = x <= cutoff if op == "<=" else x >= cutoff if op == ">=" else x == cutoff
    return (mask & finite, cutoff)


def wrapped_mask(wrapper, masks):
    if wrapper not in {
        "SINGLE_NO_CAP",
        "SINGLE_CAP_30",
        "EACH_PARENT_CAP_30",
        "JOINT_CAP_30",
        "ALL_NO_CAP",
    }:
        raise ValueError(f"Unknown removal wrapper {wrapper}")
    masks = [np.asarray(m) for m in masks]
    if not masks or any(
        (m.ndim != 1 or m.dtype != np.bool_ or m.shape != masks[0].shape for m in masks)
    ):
        raise ValueError("Expected stage-aligned boolean condition masks")
    if wrapper.startswith("SINGLE") and len(masks) != 1:
        raise ValueError("A single wrapper expects one predicate")
    if wrapper in {"EACH_PARENT_CAP_30", "JOINT_CAP_30"} and len(masks) != 2:
        raise ValueError("December pair guards require exactly two predicates")
    if wrapper == "ALL_NO_CAP" and len(masks) not in (2, 3):
        raise ValueError("Unguarded compound removal expects a pair or triple")
    cap = math.ceil(0.3 * len(masks[0]))
    if wrapper == "EACH_PARENT_CAP_30" and any(
        (np.count_nonzero(m) > cap for m in masks)
    ):
        return np.zeros_like(masks[0])
    removed = np.logical_and.reduce(masks)
    if wrapper in ("SINGLE_CAP_30", "JOINT_CAP_30") and np.count_nonzero(removed) > cap:
        return np.zeros_like(removed)
    return removed


def remove_mask(stage, features, idx):
    conditions = stage["conditions"]
    if any((c["feature"] not in FEATURE_NAMES for c in conditions)):
        raise ValueError("Policy requested an unknown forecast feature")
    masks = [condition_mask(c, features[c["feature"]][idx])[0] for c in conditions]
    return wrapped_mask(stage["wrapper"], masks)


def execute_plan(plan, panel):
    ids = np.asarray(panel["ids"])
    current = np.arange(len(ids), dtype=np.int64)
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids):
        raise ValueError("Expected unique ordered candidate IDs")
    columns = panel["features"]
    required = {c["feature"] for s in plan["stages"] for c in s["conditions"]}
    if not required.issubset(FEATURE_NAMES) or any(
        (np.asarray(columns[f]).shape != ids.shape for f in required)
    ):
        raise ValueError(
            "Required forecast columns must be on original candidate order"
        )
    trace = [current]
    for stage in plan["stages"]:
        if len(ids) >= 50:
            removed = remove_mask(stage, columns, current)
            current = current[~removed]
        trace.append(current)
    return trace


def annual_cap(n, year, plan):
    if n < plan["keep_all_below"]:
        return n
    percent = plan["historical_cap_exceptions"].get(
        str(year), plan["future_cap_percent"]
    )
    return n * percent // 100


def apply(panel, plan):
    year = panel["year"]
    pool = panel["ids"][panel["pool"]]
    cap = annual_cap(len(pool), year, plan)
    if len(pool) <= cap:
        return pool
    features = {
        f"env_{year}_{k}": v.astype(np.float32)
        for k, v in extended_inputs(panel).items()
    }
    features.update(
        {"ids": panel["ids"], f"pool_{year}": pool, f"logits_{year}": panel["raw"]}
    )
    columns = build_features(year, features)
    current = execute_plan(
        {"stages": plan["prefix"]}, {"ids": pool, "features": columns}
    )[-1]
    for stage in plan["tail"]:
        if len(current) <= cap:
            break
        current = current[~remove_mask(stage, columns, current)]
    if len(current) > cap:
        raise ValueError(
            f"The filters left {len(current)} alerts above the cap of {cap}. Review before issuing alerts."
        )
    return pool[current]
