"""Write one run's detailed JSON, file summary and per-layer diagnostics."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path


FILE_COLUMNS = (
    "name", "role", "path", "status", "values_checked", "variable", "dimensions",
    "shape", "dtype", "units", "bytes", "first", "last", "available_months",
    "missing_months", "reverse_lat", "reverse_lon", "errors", "warnings",
)
LAYER_COLUMNS = (
    "name", "month", "valid", "cells", "missing_pct", "unmasked_nonfinite",
    "valid_area_km2", "valid_area_pct", "minimum", "maximum", "area_weighted_mean",
    "area_weighted_std", "counts", "temperature_overlap", "temperature_violations",
    "errors", "warnings",
)


def _csv_value(value):
    if isinstance(value, list):
        value = " | ".join(map(str, value))
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _write_csv(path, columns, records):
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row in records:
            writer.writerow([_csv_value(row.get(column)) for column in columns])


def save_report(report, directory):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    months = report["months"]
    label = "all" if len(months) == 12 else "-".join(f"{m:02d}" for m in months)
    period = f"_{report['year']}_{label}" if months else ""
    path = Path(directory) / f"{report['mode']}{period}_{stamp}"
    path.mkdir(parents=True, exist_ok=False)
    with (path / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    _write_csv(path / "summary.csv", FILE_COLUMNS, report["files"])
    layers = (dict(layer, name=row["name"]) for row in report["files"] for layer in row["layers"])
    _write_csv(path / "layers.csv", LAYER_COLUMNS, layers)
    return path.resolve()


def show_report(report, directory):
    rows = report["files"]
    complete = sum(row["values_checked"] for row in rows)
    label = "template" if report["mode"] == "template" else f"{report['mode']} ({report['scan']})"
    print(f"{report['status']}  {label}  {len(rows)} files required, {complete} value scans completed")
    for role, spans in report["windows"].items():
        print(f"  {role} coverage from {min(v[0] for v in spans.values())} "
              f"to {max(v[1] for v in spans.values())}")
    if report["scan"] == "template":
        print("Placeholder layout only. Real model inputs are still required.")
    elif report["scan"] == "headers":
        print("Header check only. Run without --headers-only to check values.")
    for level in ("errors", "warnings"):
        prefix = "ERROR" if level == "errors" else "WARNING"
        for message in report[level]:
            print(f"{prefix}  {message}")
        for row in rows:
            for message in row[level][:5]:
                month = next((r["month"] for r in row["layers"] if message in r[level]), None)
                when = f" ({month})" if month else ""
                print(f"{prefix}  {row['path']}{when}  {message}")
            if len(row[level]) > 5:
                print(f"  See report.json for all {level} for {row['name']}")
    print(f"Reports saved in {directory}")
