"""Regional feature summaries over eligible native cells, before any model fitting."""

import numpy as np


def _mask(name, array, shape):
    mask = np.asarray(array)
    if mask.shape != shape or mask.dtype != np.bool_ or np.ma.is_masked(array):
        raise ValueError(f"{name} must be an unmasked boolean vector aligned to the values")
    return mask


def _numeric(row, values, weights):
    """Population moments weighted by the area of observed native cells."""
    total = row["valid_area_km2"]
    mean = std = None
    if values.size:
        x = values.astype(np.float64, copy=False)
        mean = float(np.sum(weights * x, dtype=np.float64) / total)
        variance = np.sum(weights * (x - mean) ** 2, dtype=np.float64) / total
        std = float(np.sqrt(variance))
        if not (np.isfinite(mean) and np.isfinite(std)):
            raise ValueError("Numeric overflow while summarising observed values")
    row.update(mean=mean, std=std)

    if row["field"] == "aspect_degrees":
        angle = length = None
        if values.size:
            radians = np.deg2rad(x)
            sine = np.sum(weights * np.sin(radians), dtype=np.float64) / total
            cosine = np.sum(weights * np.cos(radians), dtype=np.float64) / total
            length = min(1.0, float(np.hypot(sine, cosine)))
            # Opposing directions can cancel. In that case there is no mean bearing.
            if length <= 16 * np.finfo(np.float64).eps:
                length = 0.0
            else:
                angle = float(np.rad2deg(np.arctan2(sine, cosine))) % 360.0
                if angle == 360.0:
                    angle = 0.0
        row.update(circular_mean_degrees=angle, circular_resultant_length=length,
                   linear_angle_mean_not_recommended=True)


def _categories(row, values, weights):
    if values.dtype.kind == "f" and np.any(values != np.rint(values)):
        raise ValueError("Observed category codes must be integers")
    codes, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    areas = np.bincount(inverse.ravel(), weights=weights, minlength=codes.size)
    row.update(codes=[int(c) for c in codes], counts=counts.tolist(), area_km2=areas.tolist())


def summarize(field, month, values, valid, areas, initial, *, categorical=False):
    """Summarise one field on the full region and optionally its initial support.

    Every input position represents one eligible native cell. Only the supplied
    validity mask determines whether that cell contributes an observed value.
    Static fields use a null month. An empty initial mask and an absent mask
    describe different cases and produce different numbers of rows.
    """
    if not isinstance(field, str) or not field.strip():
        raise ValueError("Expected a nonempty field name")
    if month is not None:
        if isinstance(month, bool) or not isinstance(month, (int, np.integer)):
            raise ValueError("Month must be an integer YYYYMM or None")
        month = int(month)
        if not (1000 <= month // 100 <= 9999 and 1 <= month % 100 <= 12):
            raise ValueError("Invalid YYYYMM month")

    data = np.asarray(values)
    if data.ndim != 1 or data.dtype.kind not in "iuf":
        raise ValueError("Expected numeric native-cell values in one dimension")
    valid = _mask("valid", valid, data.shape)
    if np.ma.is_masked(values) and np.any(valid & np.ma.getmaskarray(values)):
        raise ValueError("Masked native cells cannot be marked valid")
    if np.any(valid & ~np.isfinite(data)):
        raise ValueError("All values marked valid must be finite")
    weights = np.asarray(areas, dtype=np.float64)
    if (weights.shape != data.shape or np.ma.is_masked(areas)
            or not np.isfinite(weights).all() or np.any(weights <= 0)):
        raise ValueError("Each eligible native cell requires a positive finite area")

    supports = [("full_region", None)]
    if initial is not None:
        supports.append(("S_initial", _mask("initial", initial, data.shape)))

    rows = []
    for name, mask in supports:
        if mask is None:
            selected = valid
            eligible_count = data.size
            eligible_area = float(weights.sum(dtype=np.float64))
        else:
            selected = valid & mask
            eligible_count = int(np.count_nonzero(mask))
            eligible_area = float(weights.sum(where=mask, dtype=np.float64))
        if not np.isfinite(eligible_area):
            raise ValueError("Total eligible area is not finite")
        z = data[selected]
        w = weights[selected]
        observed_area = float(w.sum(dtype=np.float64))
        row = {
            "field": field,
            "month": month,
            "support": name,
            "valid_native_count": int(z.size),
            "eligible_native_count": int(eligible_count),
            "valid_area_km2": observed_area,
            "eligible_area_km2": eligible_area,
            "availability": "OBSERVED" if z.size else "UNAVAILABLE",
            "valid_area_fraction": observed_area / eligible_area if eligible_area else None,
        }
        if categorical:
            _categories(row, z, w)
        else:
            _numeric(row, z, w)
        rows.append(row)
    return rows
