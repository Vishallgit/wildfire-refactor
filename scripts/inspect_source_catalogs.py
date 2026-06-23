#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.dynamic_catalog import build_dynamic_source_catalog, validate_dynamic_source_catalog  # noqa: E402
from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir  # noqa: E402
from wildfire_pipeline.static_catalog import build_static_source_catalog, validate_static_source_catalog  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports" / "stage2"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect static and dynamic source catalogs without reading rasters.")
    parser.add_argument("--write-reports", action="store_true", help="Write CSV/JSON reports under reports/stage2.")
    parser.add_argument("--fail-on-missing", action="store_true", help="Exit nonzero if catalog validation fails.")
    parser.add_argument("--print-summary", action="store_true", help="Print source catalog validation summary.")
    args = parser.parse_args(argv)

    cfg = load_pipeline_config()
    static_df = build_static_source_catalog(cfg)
    dynamic_df = build_dynamic_source_catalog(cfg)
    static_validation = validate_static_source_catalog(static_df, cfg)
    dynamic_validation = validate_dynamic_source_catalog(dynamic_df, cfg)
    combined = {
        "static": static_validation,
        "dynamic": dynamic_validation,
        "ok": bool(static_validation["ok"] and dynamic_validation["ok"]),
    }

    if args.write_reports:
        ensure_dir(REPORT_DIR)
        atomic_write_csv(static_df, REPORT_DIR / "static_source_catalog.csv")
        atomic_write_csv(dynamic_df, REPORT_DIR / "dynamic_source_catalog.csv")
        atomic_write_json(REPORT_DIR / "source_catalog_validation.json", combined)

    if args.print_summary:
        print("Source Catalog Inspection")
        print("-------------------------")
        print(f"Static rows: {len(static_df)}")
        print(f"Static files missing: {len(static_validation['missing_files'])}")
        print(f"Static feature count: {static_validation['feature_count']}")
        print(f"Static categorical count: {static_validation['categorical_count']}")
        print(f"Exact slope filename ok: {static_validation['slope_filename_exact_ok']}")
        print(f"Dynamic rows: {len(dynamic_df)}")
        print(f"Dynamic files missing: {len(dynamic_validation['missing_files'])}")
        print(f"Dynamic feature count: {dynamic_validation['feature_count']}")
        print(f"Dynamic calendar coverage ok: {dynamic_validation['calendar_coverage']['ok']}")
        print(
            "Dynamic required anchors: "
            f"{dynamic_validation['calendar_coverage']['earliest_required_anchor']} "
            f"to {dynamic_validation['calendar_coverage']['latest_required_anchor']}"
        )
        print(f"Overall ok: {combined['ok']}")
        if static_validation["missing_files"]:
            print("Missing static files:")
            for item in static_validation["missing_files"]:
                print(f"  {item}")
        if dynamic_validation["missing_files"]:
            print("Missing dynamic files:")
            for item in dynamic_validation["missing_files"]:
                print(f"  {item}")
        if dynamic_validation["calendar_coverage"]["failures"]:
            print("Calendar coverage failures:")
            for item in dynamic_validation["calendar_coverage"]["failures"]:
                print(f"  {item}")

    if args.fail_on_missing and not combined["ok"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
