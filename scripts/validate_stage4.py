#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.dynamic_catalog import build_dynamic_source_catalog, validate_dynamic_source_catalog  # noqa: E402
from wildfire_pipeline.dynamic_features import dynamic_anchor_matrix_path, resolve_anchor_specs  # noqa: E402
from wildfire_pipeline.feature_engineering import (  # noqa: E402
    expected_dynamic_feature_names,
    expected_static_history_feature_names,
    validate_dynamic_feature_names,
    validate_static_history_feature_names,
)
from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir  # noqa: E402
from wildfire_pipeline.raw_feature_store import validate_raw_feature_stores  # noqa: E402
from wildfire_pipeline.static_catalog import build_static_source_catalog, validate_static_source_catalog  # noqa: E402
from wildfire_pipeline.static_features import static_history_matrix_path  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports" / "stage4"
FIRESEASON_MONTH_IDS = ["aug", "sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr", "may", "jun", "jul"]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Stage 4 raw feature stores.")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--require-built", action="store_true")
    month_group = parser.add_mutually_exclusive_group()
    month_group.add_argument("--months", nargs="+")
    month_group.add_argument("--all-months", action="store_true")
    parser.add_argument("--season-years", nargs=2, type=int, default=[2010, 2022])
    return parser.parse_args(argv)


def _requested_months(args: argparse.Namespace, cfg) -> list[str]:
    if args.months:
        return [cfg.get_month_spec(m).month_id for m in args.months]
    return FIRESEASON_MONTH_IDS


def _years(args: argparse.Namespace) -> list[int]:
    start, end = [int(x) for x in args.season_years]
    return list(range(start, end + 1))


def _write_expected_schemas() -> tuple[dict[str, object], dict[str, object]]:
    static_names = expected_static_history_feature_names()
    dynamic_names = expected_dynamic_feature_names()
    static_schema = {
        "n_features": len(static_names),
        "feature_names": static_names,
        "validation": validate_static_history_feature_names(static_names),
    }
    dynamic_schema = {
        "n_dynamic_features": len(dynamic_names),
        "dynamic_feature_names": dynamic_names,
        "validation": validate_dynamic_feature_names(dynamic_names),
    }
    atomic_write_json(REPORT_DIR / "static_history_expected_schema.json", static_schema)
    atomic_write_json(REPORT_DIR / "dynamic_expected_schema.json", dynamic_schema)
    return static_schema, dynamic_schema


def _inventory(cfg, months: list[str], years: list[int], require_exists: bool) -> pd.DataFrame:
    rows = []
    anchors = resolve_anchor_specs(cfg, requested_months=months)
    for year in years:
        path = static_history_matrix_path(cfg, year)
        rows.append(
            {
                "artifact_group": "static_history",
                "season_year": year,
                "anchor_month": "",
                "path": str(path),
                "exists": path.exists(),
                "ok": path.exists() or not require_exists,
            }
        )
        for spec in anchors:
            dyn_path = dynamic_anchor_matrix_path(cfg, year, int(spec["anchor_month"]))
            rows.append(
                {
                    "artifact_group": "dynamic_anchor",
                    "season_year": year,
                    "anchor_month": int(spec["anchor_month"]),
                    "path": str(dyn_path),
                    "exists": dyn_path.exists(),
                    "ok": dyn_path.exists() or not require_exists,
                }
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_pipeline_config()
    months = _requested_months(args, cfg)
    years = _years(args)
    require_exists = bool(args.require_built)
    ensure_dir(REPORT_DIR)
    static_schema, dynamic_schema = _write_expected_schemas()
    static_catalog = build_static_source_catalog(cfg)
    dynamic_catalog = build_dynamic_source_catalog(cfg)
    static_catalog_validation = validate_static_source_catalog(static_catalog, cfg)
    dynamic_catalog_validation = validate_dynamic_source_catalog(dynamic_catalog, cfg)
    validation = validate_raw_feature_stores(cfg, requested_months=months, season_years=args.season_years, require_exists=require_exists)
    inventory = _inventory(cfg, months, years, require_exists)
    atomic_write_csv(inventory, REPORT_DIR / "raw_feature_artifact_inventory.csv")
    atomic_write_csv(pd.DataFrame([]), REPORT_DIR / "dynamic_source_shard_inventory.csv")
    summary = {
        "ok": bool(validation["ok"] and static_catalog_validation["ok"] and dynamic_catalog_validation["ok"]),
        "metadata_only": True,
        "require_built": require_exists,
        "months": months,
        "season_years": years,
        "static_schema": static_schema,
        "dynamic_schema": dynamic_schema,
        "static_source_catalog_validation": static_catalog_validation,
        "dynamic_source_catalog_validation": dynamic_catalog_validation,
        "raw_feature_store_validation": validation,
        "expected_missing_before_execute": not require_exists,
    }
    atomic_write_json(REPORT_DIR / "stage4_validation_summary.json", summary)

    print("Stage 4 Validation")
    print("------------------")
    print(f"Metadata only: True")
    print(f"Require built: {require_exists}")
    print(f"Requested months: {', '.join(months)}")
    print(f"Season years: {args.season_years[0]}..{args.season_years[1]}")
    print(f"Static/history feature count: {static_schema['n_features']} ok={static_schema['validation']['ok']}")
    print(f"Dynamic feature count: {dynamic_schema['n_dynamic_features']} ok={dynamic_schema['validation']['ok']}")
    print(f"Exact slope feature present: {'Slope_nc_Aus_005_slope' in static_schema['feature_names']}")
    print(f"Static source catalog ok: {static_catalog_validation['ok']}")
    print(f"Dynamic source catalog ok: {dynamic_catalog_validation['ok']}")
    print(f"Static store ok: {validation['static']['ok']} warnings={len(validation['static'].get('warnings', []))}")
    print(f"Dynamic store ok: {validation['dynamic']['ok']} warnings={len(validation['dynamic'].get('warnings', []))}")
    print(f"Summary written: {REPORT_DIR / 'stage4_validation_summary.json'}")
    print(f"Inventory written: {REPORT_DIR / 'raw_feature_artifact_inventory.csv'}")
    if not summary["ok"]:
        print("Errors:")
        for error in validation.get("errors", []):
            print(f"  {error}")
        if not static_catalog_validation["ok"]:
            print(f"  static catalog failure: {static_catalog_validation}")
        if not dynamic_catalog_validation["ok"]:
            print(f"  dynamic catalog failure: {dynamic_catalog_validation}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
