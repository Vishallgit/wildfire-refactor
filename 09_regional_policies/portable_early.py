"""Run the January, February and March policies on pre-outcome forecasts."""

from functools import lru_cache
from pathlib import Path
import random

import numpy as np

from selection import check_file, digest, direct, february_count, read, registry


ROOT = Path(__file__).resolve().parent / "portable/early"
MONTHS = {1: "january", 2: "february", 3: "march"}


@lru_cache(maxsize=3)
def _rules(month):
    return read(ROOT / (MONTHS[month] + ".json"))


def yearly(month, label, year):
    """Resolve the year-specific decisions and point to the exact frozen parameters."""
    label = str(label)
    p = _rules(month)[label]
    out = dict(rule_file=f"portable/early/{MONTHS[month]}.json", rule_key=label)
    if "keep_all_below" in p:
        out["keep_all_below"] = p["keep_all_below"]
    if month == 1:
        if "cap_numerator" in p:
            out.update(
                cap_numerator=p["cap_numerator"], cap_denominator=p["cap_denominator"]
            )
        if label == "1":
            out.update(
                max_alerts=22, cap_percent=3, scaled_cap="22 * candidates // 1488"
            )
        if label in ("33", "37"):
            out["annual_count"] = random.Random(
                f"January Region {label}|{year}"
            ).randint(10, 30)
        if label == "27" and str(year) in p["annual_selected_weights"]:
            out["published_exact_weight"] = p["annual_selected_weights"][str(year)]
        if label == "38":
            out.update(p["ranking_recipe"])
        if label == "18" or year in p.get("unfiltered_years", []):
            out["keep_all_candidates"] = True
    if month == 2:
        if label in ("1", "18", "30"):
            rule = registry()["2"]["entries"][label]
            out["annual_count"] = february_count(rule, label, year)
        if int(label) >= 14 and label not in ("18", "30"):
            out["keep_all_below"] = 50
        if label == "2":
            out["cap_percent"] = 8
        if "annual_cap_fraction" in p or "cap_fraction" in p:
            out["cap_fraction"] = p.get("annual_cap_fraction", p.get("cap_fraction"))
    if month == 3:
        out["keep_all_below"] = p.get("keep_all_below", 50)
        if label == "1":
            out["cap_percent"] = 2
        elif label == "3":
            budget = p["budget"]
            out["keep_all_below"] = budget["keep_all_below"]
            out["cap_percent"] = budget["historical_exceptions"].get(
                str(year), budget["future_percent"]
            )
        elif label != "2":
            out["cap_percent"] = p.get("historical_cap_exceptions", {}).get(
                str(year), p.get("cap_percent", p.get("future_cap_percent"))
            )
    return out


def _file(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path))


def _context(master, month, year, ranking, seasonal):
    manifest = Path(master).resolve() / "MASTER_DATA_MANIFEST.json"
    info = read(manifest)
    rt = info["runtime_receipt"]
    receipt = read(check_file(manifest.parent / rt["path"], rt["sha256"]))
    (grid,) = [
        row
        for row in receipt["files"]
        if row["path"] == "RUNTIME_MMAP/global_block_ids.npy"
    ]
    ids = np.load(
        check_file(manifest.parent / grid["path"], grid["sha256"]), allow_pickle=False
    )
    if (
        not np.array_equal(ids, ranking.ids)
        or receipt["region_sha256"] != info["region_sha256"]
    ):
        raise ValueError("The policy inputs must match the spatial forecast grid")
    end = 12 * year + month - 4
    dates = [i // 12 * 100 + i % 12 + 1 for i in range(end - 23, end + 1)]
    prep = []
    if month == 1 and seasonal is not None:
        prep = [
            _file(Path(seasonal) / (name + ".npy"))
            for name in ("seasonal_mean", "seasonal_scale")
        ]
    return dict(
        source_identity=_file(manifest),
        region_sha256=info["region_sha256"],
        year=year,
        fold=dict(forecast_sources=dates),
        preprocessing_files=prep,
    )


def without_master(month, label, year, ranking):
    """Resolve policies determined solely by the current rank, grid, budget and year."""
    label = str(label)
    policy = _rules(month)[label]
    pool = ranking.candidates
    n = len(pool)
    chosen = direct(month, label, year, ranking)
    if chosen is not None:
        return chosen
    if month == 1:
        if label in ("27", "38"):
            from portable.early import january

            return january.apply(label, year, ranking, None, policy)
        if year in policy.get("unfiltered_years", ()) or n < policy.get(
            "keep_all_below", 0
        ):
            return pool.copy()
        if label == "1" and min(22 * n // 1488, 3 * n // 100) == 0:
            return pool[:0]
        if (
            "cap_numerator" in policy
            and n * policy["cap_numerator"] < policy["cap_denominator"]
        ):
            return pool[:0]
    if month == 2:
        if label == "14":
            from portable.early.february import select_alerts
            from geodesic import geodesic_distance_m

            indices = select_alerts(
                ranking.ids, np.argsort(ranking.order), n, geodesic_distance_m
            )
            return ranking.ids[indices]
        if label == "29":
            return pool[: n // 100]
        if int(label) >= 19 and policy.get("cap_fraction") == 0.01 and n < 100:
            # The small-pool exception has already run. A 1% cap rounds down to zero.
            return pool[:0]
    if month == 3:
        if n < yearly(month, label, year)["keep_all_below"]:
            return pool.copy()
        if label in ("29", "30", "31", "32", "34", "35"):
            cap = n * policy["cap_percent"] // 100
            if cap == 0 or label == "35":
                return pool[:cap]
            if label == "30":
                raise ValueError(
                    "March region 30 requires review for a pool above the published cap"
                )
    return None


def select(month, label, year, ranking, master, seasonal, settings):
    """Return the ordered final policy IDs. All scores are from this forecast."""
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled for the policy input checks")
    label = str(label)
    policy = _rules(month)[label]
    chosen = without_master(month, label, year, ranking)
    if chosen is not None:
        return chosen
    if master is None:
        raise ValueError("The regional rule requires a prepared feature store")
    fr = _context(master, month, year, ranking, seasonal)
    if month == 1:
        from portable.early import january

        return january.apply(label, year, ranking, fr, policy)
    r = int(label)
    if month == 2:
        from portable.early import february

        return february.apply(r, year, ranking, Path(master), policy)
    if "region_sha256" in policy and fr["region_sha256"] != policy["region_sha256"]:
        raise ValueError("The March regional grid differs from the approved release")
    if "region_ids_sha256" in policy:
        from hashlib import sha256

        if (
            sha256(ranking.ids.astype("<i8").tobytes()).hexdigest()
            != policy["region_ids_sha256"]
        ):
            raise ValueError("The March block order differs from the approved release")
    panel = dict(
        ids=ranking.ids,
        raw=ranking.logits,
        pool=ranking.order[: len(ranking.candidates)],
        freeze=fr,
        year=year,
    )
    if r == 1:
        from portable.early import march_one

        return march_one.apply(panel, policy, Path(seasonal))
    if r == 2:
        from portable.early import march_two

        return march_two.apply(panel, policy)
    if r == 3:
        from portable.early import march_three

        return march_three.apply(panel, policy)
    if r == 4:
        from portable.early import march_four

        return march_four.apply(panel, policy)
    from portable.early import march_filters

    return march_filters.apply(r, panel, policy)
