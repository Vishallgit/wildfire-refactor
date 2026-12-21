"""Portable downloads and data scripts for the offline viewer."""

import csv
import json
from pathlib import Path

import numpy as np
import static_maps
from prepare_map_data import RADII, SCALES


def script(path, variable, data):
    """Use local script files so the atlas needs neither a web server nor fetch."""
    raw = json.dumps(data, allow_nan=False, separators=(",", ":"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as f:
        f.write(f"{variable}={raw};\n")


def coordinates(ids, scale):
    block = scale == "blocks"
    stride = 4 if block else 1
    row, col = np.divmod(ids, 9000 // stride)
    offset = (stride - 1) / 2
    return -44 + (row * stride + offset) * 0.005, 110 + (col * stride + offset) * 0.005


def csv_rows(date, scale, ids, bits, blocks):
    """Sparse alerts. Zero or excluded locations are never supplied as positives."""
    if scale == "blocks":
        yield [
            "year",
            "month",
            "global_block_id",
            "latitude",
            "longitude",
            "fire",
            "modeled_land_slot_bits",
        ]
        extra = bits
    else:
        yield [
            "year",
            "month",
            "native_id",
            "latitude",
            "longitude",
            "fire",
            "global_block_id",
            "gap_helper",
        ]
        parents = ids // 36000 * 2250 + ids % 9000 // 4
        extra = ~np.isin(parents, blocks)
    lat, lon = coordinates(ids, scale)
    year, month = divmod(date, 100)
    for i, native in enumerate(ids):
        row = [year, month, int(native), f"{lat[i]:.4f}", f"{lon[i]:.4f}", 1]
        if scale == "cells":
            row.append(int(parents[i]))
        yield [*row, int(extra[i])]


def export_date(root, date, payload, geography):
    folder = root / "exports" / str(date)
    folder.mkdir(parents=True)
    js = {}
    for scale in SCALES:
        data = payload[scale]
        ids = data["predicted"]
        bits = data.get("predicted_bits")
        with (folder / (scale + ".csv")).open("x", encoding="utf8", newline="") as f:
            csv.writer(f).writerows(
                csv_rows(date, scale, ids, bits, payload["blocks"]["predicted"])
            )
        static_maps.render(folder / (scale + ".png"), date, scale, ids, bits, geography)
        js[scale] = {key: None if v is None else v.tolist() for key, v in data.items()}
    script(root / "data" / f"{date}.js", f"window.ATLAS_DATA[{date}]", js)


def results(issues):
    yield [
        "year",
        "month",
        "scale",
        "predicted",
        "observed",
        "distance_km",
        "matched",
        "missed",
        "recall_pct",
        "status",
    ]
    for issue in issues:
        year, m = divmod(issue["date"], 100)
        for scale in SCALES:
            row = issue[scale]
            n = row["observed"]
            for i, km in enumerate(RADII):
                h = row["hits"][i] if n is not None else None
                yield [
                    year,
                    m,
                    scale,
                    row["predicted"],
                    n,
                    km,
                    h,
                    None if n is None else n - h,
                    f"{100 * h / n:.12f}" if n else None,
                    "forecast" if n is None else "evaluated",
                ]


def finish(root, issues, history):
    for month in sorted({row["date"] % 100 for row in issues}):
        script(
            root / "history" / f"{month:02}.js",
            f"window.ATLAS_HISTORY[{month}]",
            history.months[str(month)],
        )
    with (root / "results.csv").open("x", encoding="utf8", newline="") as f:
        csv.writer(f).writerows(results(issues))
    script(root / "geography.js", "window.GEOGRAPHY", history.geography)
    script(
        root / "catalog.js",
        "window.ATLAS_DATA={};window.ATLAS_HISTORY={};window.CATALOG",
        {"issues": issues, "radii": RADII},
    )
    assets = Path(__file__).resolve().parent / "website"
    for name in ("index.html", "map.js", "atlas.js", "style.css"):
        (root / name).write_bytes((assets / name).read_bytes())
