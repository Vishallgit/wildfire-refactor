"""September–November final policy application without the original release tree."""

import math
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import numpy as np
from portable.autumn.common import ROOT, need
from portable.autumn.region3_v2 import CAPS as OCTOBER_R03_CAPS
from selection import block_ids, read


@lru_cache(3)
def plans(month):
    if month not in (9, 10, 11):
        raise ValueError("Only September, October and November are supported")
    rows = read(ROOT / f"month_{month:02}.json")
    if [r["region"] for r in rows] != list(range(1, 33 if month == 11 else 29)):
        raise ValueError("Missing or unordered region settings")
    return rows


def yearly(month, label, year, *, october_v2=False):
    r = int(label)
    rows = plans(month)
    if str(r) != label or not 1 <= r <= len(rows) or year not in range(2021, 2026):
        raise ValueError("Unknown historical year or region")
    if month == 10 and r == 3 and october_v2:
        return dict(cap_percent=OCTOBER_R03_CAPS[year])
    return dict(cap_percent=rows[r - 1]["caps"][str(year)])


def _caps(month, year, docs, settings):
    if year in range(2021, 2026):
        if settings:
            raise ValueError("For historical replay use saved annual settings without overrides")
        return {}
    if year < 2026 or settings.get("year") != year or settings.get("month") != month:
        raise ValueError("Supply the cap approval for this year and month")
    if (
        not isinstance(settings.get("approval_reference"), str)
        or not settings["approval_reference"].strip()
    ):
        raise ValueError("Missing annual approval reference")
    if month in (10, 11) and settings.get("as_of_reviewed") is not True:
        raise ValueError("Review source vintages for the issue date")
    if month == 10 and (
        settings.get("authorize_region28") is not True
        or settings.get("auxiliary_model_key") != 2025
    ):
        raise ValueError("October needs authorization for region 28 and the 2025 auxiliary models")
    if month == 11 and settings.get("apply_historical_rules") is not True:
        raise ValueError("November needs approval to reuse its historical rules")
    expected = {str(doc["region"]) for doc in docs if doc["future_cap_review"]}
    caps = settings.get("cap_percent")
    if not isinstance(caps, dict) or set(caps) != expected:
        raise ValueError(f"Supply annual caps only for regions {sorted(expected, key=int)}")
    for label, pct in caps.items():
        if (
            type(pct) not in ((int, float) if month == 9 else (int,))
            or not 0 <= pct <= 100
            or (month == 11 and pct == 0)
            or (month == 9 and round(pct, 2) != pct)
        ):
            raise ValueError(f"Invalid annual cap for region {label}")
    return caps


def archived(month, year, rankings, release, *, october_v2=False, october_matrices=None):
    """Optional parity check from archived forecast features. Never read alert lists."""
    if year not in range(2021, 2026):
        raise ValueError("Archived predictors are available only for 2021 to 2025")
    context = {r: {"ranking": a} for r, a in rankings.items()}
    return _select(month, year, context, {}, Path(release), october_v2, october_matrices)


def _matrix(month, year, r, a, release):
    root = release / "policies"
    if month == 11:
        folder = root / "R01_04" / f"R{r:02}" if r <= 4 else root / f"R{r:02}"
        with np.load(folder / f"pool_{year}.npz", allow_pickle=False) as src:
            np.testing.assert_array_equal(a.candidates, src["ids"])
            return dict(zip(src["names"].tolist(), src["X"], strict=True)) if "X" in src else {}
    folder = root / f"R{r:02}"
    if month == 9:
        if r in (5, 17, 25, 26, 27, 28):
            return None
        with np.load(folder / f"features_{year}.npz", allow_pickle=False) as src:
            return dict(src)
    key = {2: "inputs", 5: "pool", 6: "forecast"}.get(r, "features")
    (path,) = folder.rglob(f"{key}_{year}.npz")
    with np.load(path, allow_pickle=False) as src:
        d = {k: src[k] for k in ("ids", "pool", "area", "names", "X") if k in src}
    if "names" in d:
        d["names"] = d["names"].tolist()
    if r == 2:
        d["pool"] = np.load(folder / f"pool_{year}.npy", allow_pickle=False)
    if r == 5:
        np.testing.assert_array_equal(a.candidates, d["ids"])
        pool = a.order[: len(a.candidates)]
        values = np.full((len(a.ids), d["X"].shape[1]), np.nan, dtype=d["X"].dtype)
        values[pool] = d["X"]
        d.update(pool=pool, ids=a.ids, X=values)
    if 3 <= r <= 20 and r not in (5, 6, 18):
        (balanced,) = folder.rglob(f"balanced_{year}.npy")
        d["balanced"] = np.load(balanced, allow_pickle=False)
    return d


def select(month, year, context, settings, *, october_v2=False, october_matrices=None):
    """Use current forecasts in the approved regional order, retaining ranked IDs."""
    return _select(month, year, context, settings, None, october_v2, october_matrices)


def _select(month, year, context, settings, release, october_v2=False, october_matrices=None):
    if not __debug__:
        raise ValueError("Run with Python assertions enabled")
    rows = plans(month)
    caps = _caps(month, year, rows, settings)
    if set(context) != {row["region"] for row in rows}:
        raise ValueError("A complete monthly forecast is required")
    rankings = {r: context[r]["ranking"] for r in sorted(context)}
    for row in rows:
        r = row["region"]
        a = rankings[r]
        n = math.ceil(row["multiplier"] * a.mean)
        need(np.array_equal(a.candidates, a.ids[a.order[:n]]), "Wrong candidate order")
        need(
            np.array_equal(a.original, a.ids[a.order[: math.floor(a.mean + 0.5)]]),
            "Wrong original order",
        )

    chosen, nearby_features = {}, {}
    # For the retrospective R03 substitution, keep V1 neighbours downstream.
    # A prospective issue instead propagates each new decision in region order.
    history = month == 10 and october_v2 and year in OCTOBER_R03_CAPS
    prior = {}
    for row in rows:
        r = row["region"]
        pct = caps.get(str(r), row["caps"][str(min(year, 2025))])
        if history and r == 3:
            pct = OCTOBER_R03_CAPS[year]
        if Decimal(str(pct)) * 100 % 1:
            raise ValueError("Supply an annual percentage with at most two decimal places")
        master = None if release else Path(context[r]["master"])
        a = rankings[r]
        matrix = _matrix(month, year, r, a, release) if release else None
        if month == 11:
            from portable.autumn import november

            selected = (
                november.apply(row, a.candidates, matrix, pct)
                if release
                else november.choose(row, year, a, master, pct)
            )
        else:
            other = np.concatenate(
                [
                    prior.get(i, chosen[i]) if i < r else b.original
                    for i, b in rankings.items()
                    if i != r
                ]
            )
            if month == 9:
                from portable.autumn.september import choose

                selected = choose(
                    row, year, rankings, master, pct, other, nearby_features, matrix=matrix
                )
            else:
                from portable.autumn.october import choose

                selected = choose(
                    row,
                    year,
                    a,
                    master,
                    pct,
                    np.unique(other),
                    matrix=matrix,
                    october_v2=october_v2,
                    october_matrices=october_matrices,
                    historical_context=prior if history else None,
                )
        selected = block_ids(selected)
        need(np.isin(selected, a.candidates).all(), f"Out-of-pool decision for region {r}")
        chosen[r] = selected
    return {str(r): (a.original, chosen[r]) for r, a in rankings.items()}
