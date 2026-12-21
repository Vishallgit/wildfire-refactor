"""National recall for confirmed positive locations, by month and pooled."""

import csv
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from distance_matching import RADII, match

REFERENCE_SHA = "680927f522eab003513a4e622057b1d27fdc6342f136c46270295e8c091a93df"
SCALES = ("blocks", "cells")
HIT_FIELDS = (
    "hits_exact",
    "hits_5km",
    "hits_8km",
    "hits_10km",
    "hits_12km",
    "hits_15km",
)


def references():
    """Load counts and hashes only for an explicit historical comparison."""
    path = Path(__file__).with_name("reference.csv")
    if sha256(path.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise ValueError("Step 11 comparison record changed")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    records = {(int(r["year"]) * 100 + int(r["month"]), r["scale"]): r for r in rows}
    expected = {
        (y * 100 + m, scale)
        for y in range(2021, 2026)
        for m in range(1, 13)
        for scale in SCALES
    }
    if len(rows) != len(expected) or set(records) != expected:
        raise ValueError("Incomplete Step 11 comparison record")
    return records


def parent_blocks(native_ids):
    """Multiple burned cells, including regional fragments, count once per block."""
    return np.unique((native_ids // 36000) * 2250 + native_ids % 9000 // 4)


def counts(predicted, observed, matched):
    if not 0 <= matched <= observed or predicted < 0:
        raise ValueError("Inconsistent recall counts")
    return {
        "predicted": predicted,
        "observed": observed,
        "matched": matched,
        "missed": observed - matched,
        "recall_pct": 100 * matched / observed if observed else None,
    }


def score(date, scale, predicted, observed):
    """Each observation has one bit per radius, regardless of overlapping alerts."""
    flags = match(predicted, observed, scale)
    rows = []
    previous = 0
    for bit, radius in enumerate(RADII):
        matched = int(np.count_nonzero(flags & (1 << bit)))
        if matched < previous:
            raise ValueError("Match counts decrease with increasing distance")
        previous = matched
        rows.append(
            {
                "year": date // 100,
                "month": date % 100,
                "scale": scale,
                "distance_km": radius,
                **counts(len(predicted), len(observed), matched),
            }
        )
    return rows, flags


def fingerprints(predicted, observed, flags):
    return {
        "predicted_sha256": sha256(
            predicted.astype("<i8", copy=False).tobytes()
        ).hexdigest(),
        "observed_sha256": sha256(
            observed.astype("<i8", copy=False).tobytes()
        ).hexdigest(),
        "match_bits_sha256": sha256(flags.tobytes()).hexdigest(),
    }


def compare(reference, date, scale, rows, hashes):
    label = f"{date} {scale}"
    rec = reference.get((date, scale))
    if rec is None:
        raise ValueError(f"No historical comparison for {label}")
    for field in ("predicted", "observed"):
        if (
            rows[0][field] != int(rec[field])
            or hashes[field + "_sha256"] != rec[field + "_sha256"]
        ):
            raise ValueError(f"Different {field} locations for {label}")
    for field, row in zip(HIT_FIELDS, rows, strict=True):
        if row["matched"] != int(rec[field]):
            raise ValueError(f"Different {row['distance_km']} km hit count for {label}")
    # December's final atlas retained the aggregate scores and both sets of
    # locations. The other eleven releases additionally retained per-ID flags.
    if (
        rec["match_bits_sha256"]
        and rec["match_bits_sha256"] != hashes["match_bits_sha256"]
    ):
        raise ValueError(f"Different per-observation matches for {label}")


def pool(rows):
    """Weight by observed locations. Skip no-burn months only in the denominator."""
    groups = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        for y, m in [(0, 0), (r["year"], 0), (0, r["month"])]:
            bucket = groups[y, m, r["scale"], r["distance_km"]]
            bucket[0] += r["predicted"]
            bucket[1] += r["observed"]
            bucket[2] += r["matched"]
    return [
        {
            "year": y or "all",
            "month": m or "all",
            "scale": scale,
            "distance_km": radius,
            **counts(*totals),
        }
        for (y, m, scale, radius), totals in sorted(groups.items())
    ]


def export_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            pct = row["recall_pct"]
            writer.writerow({**row, "recall_pct": "" if pct is None else f"{pct:.12f}"})
