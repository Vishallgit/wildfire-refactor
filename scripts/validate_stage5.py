#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.block_feature_store import PAIR_ORDER, _pair_root, build_block4_feature_plan, validate_block4_feature_store  # noqa: E402
from wildfire_pipeline.block_features import dynamic_block4_anchor_path, expected_block_feature_schema, static_block4_path  # noqa: E402
from wildfire_pipeline.block_grouping import candidate_block_col_path, candidate_block_id_path, candidate_block_row_path  # noqa: E402
from wildfire_pipeline.block_labels import block4_month_label_path  # noqa: E402
from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.dynamic_features import resolve_anchor_specs  # noqa: E402
from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports" / "stage5"
FIRESEASON_MONTH_IDS = ["aug", "sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr", "may", "jun", "jul"]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Stage 5 block4 feature-store metadata.")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--require-built", action="store_true")
    parser.add_argument("--pairs", nargs="+")
    parser.add_argument("--months", nargs="+")
    parser.add_argument("--all-pairs", action="store_true")
    parser.add_argument("--all-months", action="store_true")
    parser.add_argument("--season-years", nargs=2, type=int, default=[2010, 2022])
    parser.add_argument(
        "--require-pair-views",
        action="store_true",
        help="Also require legacy pair-compatibility views. Canonical monthly feature stores do not need these.",
    )
    return parser.parse_args(argv)


def _pairs(args: argparse.Namespace) -> list[str]:
    return [p.lower() for p in args.pairs] if args.pairs else PAIR_ORDER


def _months(args: argparse.Namespace) -> list[str] | None:
    if args.months:
        return [m.lower() for m in args.months]
    if args.all_months and not args.all_pairs and not args.pairs:
        return FIRESEASON_MONTH_IDS
    return None


def _years(args: argparse.Namespace) -> list[int]:
    start, end = [int(x) for x in args.season_years]
    return list(range(start, end + 1))


def _shared_inventory(cfg, pairs: list[str], months: list[str], years: list[int], require_exists: bool) -> pd.DataFrame:
    rows = []
    anchors = resolve_anchor_specs(cfg, requested_months=months)
    month_specs = [cfg.get_month_spec(month) for month in months]
    for year in years:
        for name, path in [
            ("candidate_block_id", candidate_block_id_path(cfg, year)),
            ("candidate_block_row", candidate_block_row_path(cfg, year)),
            ("candidate_block_col", candidate_block_col_path(cfg, year)),
            ("x_static_block4", static_block4_path(cfg, year)),
        ]:
            rows.append({"artifact_group": "shared", "season_year": year, "anchor_month": "", "month_id": "", "name": name, "path": str(path), "exists": path.exists(), "ok": path.exists() or not require_exists})
        for anchor in anchors:
            path = dynamic_block4_anchor_path(cfg, year, int(anchor["anchor_month"]))
            rows.append({"artifact_group": "dynamic", "season_year": year, "anchor_month": int(anchor["anchor_month"]), "month_id": ",".join(anchor["target_months_that_use_this_anchor"]), "name": "x_dynamic_block4_anchor", "path": str(path), "exists": path.exists(), "ok": path.exists() or not require_exists})
        for month in month_specs:
            path = block4_month_label_path(cfg, year, month)
            rows.append({"artifact_group": "labels", "season_year": year, "anchor_month": "", "month_id": month.month_id, "name": "target_month_label", "path": str(path), "exists": path.exists(), "ok": path.exists() or not require_exists})
    return pd.DataFrame(rows)


def _pair_inventory(cfg, pairs: list[str], years: list[int], require_exists: bool) -> pd.DataFrame:
    rows = []
    for pair in pairs:
        pair_spec = cfg.get_pair_spec(pair)
        root = _pair_root(cfg, pair)
        for year in years:
            year_dir = root / "feature_store" / f"target_year_{year}"
            expected = [
                year_dir / "candidate_block_id_int32.npy",
                year_dir / "candidate_block_row_uint16.npy",
                year_dir / "candidate_block_col_uint16.npy",
                year_dir / "x_static_block4_float32.npy",
            ]
            expected.extend(year_dir / f"y_{cfg.get_month_spec(m).month_name}_uint8.npy" for m in pair_spec.months)
            for path in expected:
                rows.append({"pair_id": pair, "season_year": year, "name": path.name, "path": str(path), "exists": path.exists(), "ok": path.exists() or not require_exists})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_pipeline_config()
    pairs = _pairs(args)
    months_arg = _months(args)
    plan = build_block4_feature_plan(cfg, requested_pairs=pairs, requested_months=months_arg, season_years=args.season_years)
    months = plan["requested_months"]
    years = _years(args)
    require_exists = bool(args.require_built)
    ensure_dir(REPORT_DIR)
    schema = expected_block_feature_schema(cfg)
    atomic_write_json(REPORT_DIR / "block4_expected_schema.json", schema)
    validation = validate_block4_feature_store(
        cfg,
        requested_pairs=pairs,
        requested_months=months,
        season_years=args.season_years,
        require_exists=require_exists,
        require_pair_views=bool(args.require_pair_views),
    )
    shared_inventory = _shared_inventory(cfg, pairs, months, years, require_exists)
    pair_inventory = _pair_inventory(cfg, pairs, years, require_exists)
    atomic_write_csv(shared_inventory, REPORT_DIR / "block4_shared_artifact_inventory.csv")
    atomic_write_csv(pair_inventory, REPORT_DIR / "block4_pair_artifact_inventory.csv")
    summary = {
        "ok": validation["ok"],
        "metadata_only": True,
        "require_built": require_exists,
        "require_pair_views": bool(args.require_pair_views),
        "pairs": pairs,
        "months": months,
        "season_years": years,
        "schema": schema,
        "validation": validation,
        "expected_missing_before_execute": not require_exists,
    }
    atomic_write_json(REPORT_DIR / "stage5_validation_summary.json", summary)

    print("Stage 5 Validation")
    print("------------------")
    print("Metadata only: True")
    print(f"Require built: {require_exists}")
    print(f"Require legacy pair views: {bool(args.require_pair_views)}")
    print(f"Requested pairs: {', '.join(pairs)}")
    print(f"Requested months: {', '.join(months)}")
    print(f"Season years: {args.season_years[0]}..{args.season_years[1]}")
    print(f"Static block feature count: {schema['n_static_block_features']}")
    print(f"Dynamic block feature count: {schema['n_dynamic_block_features']}")
    print(f"Final model features with month category: {schema['n_model_features_with_month_category']}")
    print("Block-label validation source: full burned cube aggregated to block4")
    print(f"Grouping ok: {validation['grouping']['ok']} warnings={len(validation['grouping'].get('warnings', []))}")
    print(f"Shared features ok: {validation['features']['ok']} warnings={len(validation['features'].get('warnings', []))}")
    print(f"Block labels ok: {validation['labels']['ok']} warnings={len(validation['labels'].get('warnings', []))}")
    print(f"Pair views checked: {len(validation['pair_views'])}")
    print(f"Summary written: {REPORT_DIR / 'stage5_validation_summary.json'}")
    print(f"Shared inventory written: {REPORT_DIR / 'block4_shared_artifact_inventory.csv'}")
    print(f"Pair inventory written: {REPORT_DIR / 'block4_pair_artifact_inventory.csv'}")
    if validation["errors"]:
        print("Errors:")
        for error in validation["errors"]:
            print(f"  {error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
