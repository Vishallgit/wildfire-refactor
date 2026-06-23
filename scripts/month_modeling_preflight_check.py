#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MONTHS = {
    "jan": (1, "Jan"),
    "feb": (2, "Feb"),
    "mar": (3, "Mar"),
    "apr": (4, "Apr"),
    "may": (5, "May"),
    "jun": (6, "Jun"),
    "jul": (7, "Jul"),
    "aug": (8, "Aug"),
    "sep": (9, "Sep"),
    "oct": (10, "Oct"),
    "nov": (11, "Nov"),
    "dec": (12, "Dec"),
}

ANCHOR_BY_TARGET = {
    8: 5,
    9: 6,
    10: 7,
    11: 8,
    12: 9,
    1: 10,
    2: 11,
    3: 12,
    4: 1,
    5: 2,
    6: 3,
    7: 4,
}

TRAIN_YEARS = list(range(2010, 2019))
CALIBRATION_YEARS = [2019, 2020]
TEST_YEARS = [2021, 2022]
HISTORY_START_YEAR = 2005
MAX_DYNAMIC_LOOKBACK_MONTHS_FROM_ANCHOR = 11


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Hard preflight gate for monthly regional modelling. This script is "
            "read-only: it validates cutoff logic, parent feature availability, "
            "split contract, and heavy-rebuild safety before training starts."
        )
    )
    parser.add_argument("--month", required=False, help="Target month id or number, e.g. jan or 1.")
    parser.add_argument("--season-years", nargs=2, type=int, default=[2010, 2022])
    parser.add_argument("--global-config", type=Path, default=Path("configs/global.yaml"))
    parser.add_argument("--rules-path", "--rules", dest="rules_path", type=Path, default=Path("configs/pipeline_rules.yaml"))
    parser.add_argument(
        "--stage1-root",
        type=Path,
        default=None,
        help="Validate Stage 1 inventory outputs instead of a single month modelling preflight.",
    )
    parser.add_argument("--check-calendar", action="store_true", help="In Stage 1 mode, validate target_calendar.csv.")
    parser.add_argument("--check-schema", action="store_true", help="In Stage 1 mode, validate schema_resolution_audit.csv.")
    parser.add_argument("--check-missingness", action="store_true", help="In Stage 1 mode, validate feature_date_inventory.csv.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs")),
    )
    parser.add_argument("--canonical-root", type=Path, default=None)
    parser.add_argument("--stage5-root", type=Path, default=None)
    parser.add_argument("--region-mask-path", type=Path, default=None)
    parser.add_argument(
        "--calendar-convention",
        choices=["fireseason", "calendar"],
        default="fireseason",
        help=(
            "fireseason: Jan-Jul targets belong to the next calendar year relative "
            "to season_year. calendar: target calendar year equals season_year."
        ),
    )
    parser.add_argument(
        "--require-heavy-arrays",
        action="store_true",
        help="Fail if actual Stage5 dynamic/static/label arrays are missing.",
    )
    parser.add_argument("--write-audit", action="store_true")
    parser.add_argument("--audit-path", type=Path, default=None)
    return parser.parse_args()


def month_id(value: str) -> str:
    s = str(value).strip().lower()
    if s.isdigit():
        n = int(s)
        for mid, (num, _) in MONTHS.items():
            if num == n:
                return mid
    if s[:3] in MONTHS:
        return s[:3]
    raise SystemExit(f"Unknown month: {value}")


def target_calendar_year(season_year: int, target_month: int, convention: str) -> int:
    if convention == "fireseason" and target_month <= 7:
        return int(season_year) + 1
    return int(season_year)


def anchor_calendar_year(season_year: int, target_month: int, anchor_month: int, convention: str) -> int:
    # Under fire-season convention, Jan-Jul targets are in season_year + 1,
    # but their anchor months Oct-Dec or Jan-Apr are in the preceding season calendar.
    if convention == "fireseason":
        if target_month <= 7 and anchor_month >= 8:
            return int(season_year)
        if target_month <= 7 and anchor_month <= 7:
            return int(season_year) + 1
    return int(season_year)


def shift_year_month(year: int, month: int, delta_months: int) -> tuple[int, int]:
    idx = int(year) * 12 + (int(month) - 1) + int(delta_months)
    return idx // 12, idx % 12 + 1


def ym(year: int, month: int) -> str:
    return f"{int(year):04d}-{int(month):02d}"


def yyyymm_key(value: str | None) -> tuple[int, int] | None:
    if not value:
        return None
    year, month = str(value).split("-")
    return int(year), int(month)


def yyyymm_ge(left: str, right: str) -> bool:
    return yyyymm_key(left) >= yyyymm_key(right)  # type: ignore[operator]


def yyyymm_le(left: str, right: str) -> bool:
    return yyyymm_key(left) <= yyyymm_key(right)  # type: ignore[operator]


def shift_yyyymm(value: str, delta_months: int) -> str:
    key = yyyymm_key(value)
    if key is None:
        raise ValueError(f"Invalid yyyymm: {value!r}")
    year, month = key
    shifted_year, shifted_month = shift_year_month(year, month, delta_months)
    return ym(shifted_year, shifted_month)


def resolve_repo_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return Path.cwd() / path


_YAML_LOAD_ERRORS: dict[str, str] = {}


def load_yaml_if_available(path: Path) -> dict[str, Any] | None:
    p = resolve_repo_path(path)
    if not p.exists():
        _YAML_LOAD_ERRORS[str(p)] = "path does not exist"
        return None
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:  # noqa: BLE001
        _YAML_LOAD_ERRORS[str(p)] = repr(exc)
        return None


def ensure_repo_import_path() -> None:
    repo_root = str(Path.cwd())
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def list_from_range(bounds: list[int] | tuple[int, int], fallback: list[int]) -> list[int]:
    if len(bounds) == 2:
        return list(range(int(bounds[0]), int(bounds[1]) + 1))
    return list(fallback)


def year_contract_from_global_config(config_path: Path) -> tuple[int, list[int], list[int], list[int], list[int]]:
    cfg = load_yaml_if_available(config_path) or {}
    years_cfg = cfg.get("years", {}) if isinstance(cfg.get("years"), dict) else {}
    history_start = int(years_cfg.get("history_start_year", HISTORY_START_YEAR))
    build_years = list_from_range(years_cfg.get("build_years", [2010, 2022]), list(range(2010, 2023)))
    train_years = list_from_range(years_cfg.get("train_years", [2010, 2018]), TRAIN_YEARS)
    calibration_years = list_from_range(years_cfg.get("calibration_years", [2019, 2020]), CALIBRATION_YEARS)
    test_years = list_from_range(years_cfg.get("test_years", [2021, 2022]), TEST_YEARS)
    return history_start, build_years, train_years, calibration_years, test_years


def target_label_calendar_years_from_configs(
    global_config_path: Path,
    rules_config: dict[str, Any] | None,
    history_start_year: int,
    build_years: list[int],
) -> tuple[int, int, str]:
    try:
        ensure_repo_import_path()
        from wildfire_pipeline.config import load_pipeline_config
        from wildfire_pipeline.target_cube import read_target_calendar

        cfg = load_pipeline_config(resolve_repo_path(global_config_path).parent)
        calendar = read_target_calendar(cfg)
        if len(calendar):
            return (
                int(calendar["calendar_year"].min()),
                int(calendar["calendar_year"].max()),
                "raw target NetCDF band calendar",
            )
    except Exception:
        pass

    rules_years = (rules_config or {}).get("global_year_contract", {})
    if isinstance(rules_years, dict) and "fallback_target_label_calendar_years_available" in rules_years:
        bounds = rules_years["fallback_target_label_calendar_years_available"]
        if isinstance(bounds, list) and len(bounds) == 2:
            return int(bounds[0]), int(bounds[1]), "configs/pipeline_rules.yaml:global_year_contract fallback"
    if isinstance(rules_years, dict) and "target_label_calendar_years_available" in rules_years:
        bounds = rules_years["target_label_calendar_years_available"]
        if isinstance(bounds, list) and len(bounds) == 2:
            return int(bounds[0]), int(bounds[1]), "configs/pipeline_rules.yaml:global_year_contract"

    cfg = load_yaml_if_available(global_config_path) or {}
    paths_cfg = cfg.get("paths", {}) if isinstance(cfg.get("paths"), dict) else {}
    shared_target_root = str(paths_cfg.get("shared_target_root", ""))
    match = re.search(r"_(\d{4})_(\d{4})(?:_|$)", shared_target_root)
    if match:
        return int(match.group(1)), int(match.group(2)), "configs/global.yaml:paths.shared_target_root"

    return int(history_start_year), int(max(build_years)), "fallback history_start_year/build_years"


def calendar_range_for_target(
    season_years: list[int],
    target_month: int,
    convention: str,
) -> dict[str, Any]:
    if not season_years:
        return {"season_years": [], "first_target_month": None, "last_target_month": None}
    first = season_years[0]
    last = season_years[-1]
    first_target_year = target_calendar_year(first, target_month, convention)
    last_target_year = target_calendar_year(last, target_month, convention)
    return {
        "season_years": [first, last],
        "first_target_month": ym(first_target_year, target_month),
        "last_target_month": ym(last_target_year, target_month),
    }


def target_label_calendar_availability(
    season_years: list[int],
    target_month: int,
    convention: str,
    available_start_year: int,
    available_end_year: int,
) -> tuple[bool, dict[str, Any]]:
    target_years = [target_calendar_year(year, target_month, convention) for year in season_years]
    if not target_years:
        return True, {
            "available_target_label_calendar_years": [available_start_year, available_end_year],
            "required_target_label_calendar_years": [],
            "missing_target_label_calendar_years": [],
        }
    required = list(range(min(target_years), max(target_years) + 1))
    missing = [year for year in required if year < available_start_year or year > available_end_year]
    return not missing, {
        "available_target_label_calendar_years": [available_start_year, available_end_year],
        "required_target_label_calendar_years": required,
        "missing_target_label_calendar_years": missing,
    }


def calendar_range_for_anchor(
    season_years: list[int],
    target_month: int,
    anchor_month: int,
    convention: str,
) -> dict[str, Any]:
    if not season_years:
        return {"season_years": [], "first_anchor_month": None, "last_anchor_month": None}
    first = season_years[0]
    last = season_years[-1]
    first_anchor_year = anchor_calendar_year(first, target_month, anchor_month, convention)
    last_anchor_year = anchor_calendar_year(last, target_month, anchor_month, convention)
    return {
        "season_years": [first, last],
        "first_latest_allowed_feature_month": ym(first_anchor_year, anchor_month),
        "last_latest_allowed_feature_month": ym(last_anchor_year, anchor_month),
    }


def dynamic_source_range_for_anchors(
    season_years: list[int],
    target_month: int,
    anchor_month: int,
    convention: str,
    lookback_months: int,
) -> dict[str, Any]:
    if not season_years:
        return {
            "season_years": [],
            "earliest_dynamic_source_month": None,
            "latest_dynamic_source_month": None,
            "max_lookback_months_from_anchor": lookback_months,
        }
    first = season_years[0]
    last = season_years[-1]
    first_anchor_year = anchor_calendar_year(first, target_month, anchor_month, convention)
    last_anchor_year = anchor_calendar_year(last, target_month, anchor_month, convention)
    earliest_year, earliest_month = shift_year_month(first_anchor_year, anchor_month, -lookback_months)
    return {
        "season_years": [first, last],
        "earliest_dynamic_source_month": ym(earliest_year, earliest_month),
        "latest_dynamic_source_month": ym(last_anchor_year, anchor_month),
        "max_lookback_months_from_anchor": lookback_months,
        "meaning": "dynamic feature rows may read monthly inputs from anchor-11 through anchor inclusive",
    }


def static_history_source_range(season_years: list[int], history_start_year: int) -> dict[str, Any]:
    if not season_years:
        return {
            "history_start_year": history_start_year,
            "latest_static_history_source_year": None,
            "per_row_rule": "uses prior history before the row season year",
        }
    return {
        "history_start_year": int(history_start_year),
        "latest_static_history_source_year": int(max(season_years) - 1),
        "per_row_rule": "season_year Y uses static fire-history years from history_start_year through Y-1",
    }


def row_contract_example(
    season_year: int,
    target_month: int,
    anchor_month: int,
    convention: str,
    history_start_year: int,
    lookback_months: int,
) -> dict[str, Any]:
    target_year = target_calendar_year(season_year, target_month, convention)
    anchor_year = anchor_calendar_year(season_year, target_month, anchor_month, convention)
    earliest_year, earliest_month = shift_year_month(anchor_year, anchor_month, -lookback_months)
    return {
        "season_year": int(season_year),
        "target_label_month": ym(target_year, target_month),
        "latest_allowed_feature_anchor_month": ym(anchor_year, anchor_month),
        "earliest_dynamic_source_month": ym(earliest_year, earliest_month),
        "latest_dynamic_source_month": ym(anchor_year, anchor_month),
        "static_history_source_years": [int(history_start_year), int(season_year) - 1],
    }


def complete_feature_source_coverage(
    *,
    config_dir: Path,
    season_years: list[int],
    target_month: int,
    anchor_month: int,
    convention: str,
    lookback_months: int,
) -> dict[str, Any]:
    detail: dict[str, Any] = {
        "ok": False,
        "inspection_available": False,
        "dynamic_sources": {},
        "static_sources": {},
        "invalid_requested_season_years_due_to_feature_source_coverage": [],
    }
    try:
        ensure_repo_import_path()
        from wildfire_pipeline.config import load_pipeline_config
        from wildfire_pipeline.dynamic_catalog import build_dynamic_source_catalog
        from wildfire_pipeline.static_catalog import build_static_source_catalog, validate_static_source_catalog

        cfg = load_pipeline_config(config_dir)
        dynamic_catalog = build_dynamic_source_catalog(cfg)
        static_catalog = build_static_source_catalog(cfg)
        static_validation = validate_static_source_catalog(static_catalog, cfg)
    except Exception as exc:  # noqa: BLE001
        detail["error"] = repr(exc)
        return detail

    rows = dynamic_catalog.to_dict("records")
    starts = [
        str(row.get("start_yyyymm"))
        for row in rows
        if row.get("file_exists") and row.get("variable_exists") and row.get("shape_compatible") and row.get("start_yyyymm")
    ]
    ends = [
        str(row.get("end_yyyymm"))
        for row in rows
        if row.get("file_exists") and row.get("variable_exists") and row.get("shape_compatible") and row.get("end_yyyymm")
    ]
    invalid_dynamic_sources = [
        {
            "source_name": row.get("source_name"),
            "file_exists": bool(row.get("file_exists")),
            "variable_exists": bool(row.get("variable_exists")),
            "shape_compatible": bool(row.get("shape_compatible")),
            "start_yyyymm": row.get("start_yyyymm"),
            "end_yyyymm": row.get("end_yyyymm"),
            "relative_file": row.get("relative_file"),
        }
        for row in rows
        if not (
            row.get("file_exists")
            and row.get("variable_exists")
            and row.get("shape_compatible")
            and row.get("start_yyyymm")
            and row.get("end_yyyymm")
        )
    ]
    dynamic_source_count = int(len(rows))
    valid_dynamic_source_count = int(len(starts))
    complete_dynamic_start = max(starts, key=lambda value: yyyymm_key(value) or (0, 0)) if starts else None
    complete_dynamic_end = min(ends, key=lambda value: yyyymm_key(value) or (9999, 99)) if ends else None
    first_valid_anchor = shift_yyyymm(complete_dynamic_start, lookback_months) if complete_dynamic_start else None
    latest_valid_anchor = complete_dynamic_end

    invalid_years: list[dict[str, Any]] = []
    for season_year in season_years:
        anchor_year = anchor_calendar_year(season_year, target_month, anchor_month, convention)
        anchor = ym(anchor_year, anchor_month)
        earliest_source = shift_yyyymm(anchor, -lookback_months)
        missing_reasons = []
        if complete_dynamic_start is None or complete_dynamic_end is None:
            missing_reasons.append("dynamic_source_calendar_unavailable")
        else:
            if not yyyymm_ge(earliest_source, complete_dynamic_start):
                missing_reasons.append(
                    f"needs_dynamic_source_from_{earliest_source}_before_complete_start_{complete_dynamic_start}"
                )
            if not yyyymm_le(anchor, complete_dynamic_end):
                missing_reasons.append(f"anchor_{anchor}_after_complete_end_{complete_dynamic_end}")
        if missing_reasons:
            invalid_years.append(
                {
                    "season_year": int(season_year),
                    "anchor_month": anchor,
                    "earliest_required_dynamic_source_month": earliest_source,
                    "reasons": missing_reasons,
                }
            )

    dynamic_ok = (
        dynamic_source_count > 0
        and valid_dynamic_source_count == dynamic_source_count
        and complete_dynamic_start is not None
        and complete_dynamic_end is not None
        and not invalid_years
    )
    static_ok = bool(static_validation.get("ok"))
    detail.update(
        {
            "ok": bool(dynamic_ok and static_ok),
            "inspection_available": True,
            "dynamic_sources": {
                "source_count": dynamic_source_count,
                "valid_source_count": valid_dynamic_source_count,
                "invalid_sources": invalid_dynamic_sources,
                "complete_dynamic_source_calendar_start_month": complete_dynamic_start,
                "complete_dynamic_source_calendar_end_month": complete_dynamic_end,
                "max_lookback_months_from_anchor": int(lookback_months),
                "first_valid_anchor_month_after_all_dynamic_sources": first_valid_anchor,
                "latest_valid_anchor_month_after_all_dynamic_sources": latest_valid_anchor,
            },
            "static_sources": {
                "ok": static_ok,
                "validation": static_validation,
            },
            "invalid_requested_season_years_due_to_feature_source_coverage": invalid_years,
            "rule": "A row is valid only when all static sources exist and every dynamic month from anchor-11 through anchor is covered by every dynamic source.",
        }
    )
    return detail


def exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def count_region_pixels(region_mask_path: Path) -> dict[int, int]:
    import numpy as np

    arr = np.load(region_mask_path, mmap_mode="r", allow_pickle=False)
    out: dict[int, int] = {}
    for rid in range(1, 8):
        out[rid] = int((arr == rid).sum())
    return out


def _read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _json_load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_stage1_output_preflight(args: argparse.Namespace) -> int:
    root = resolve_repo_path(args.stage1_root) if not args.stage1_root.is_absolute() else args.stage1_root
    report_path = root / "stage1_validation_report.json"
    feature_path = root / "feature_date_inventory.csv"
    schema_path = root / "schema_resolution_audit.csv"
    calendar_path = root / "target_calendar.csv"

    checks: list[Check] = []
    missing_files = [
        str(path)
        for path in [report_path, feature_path, schema_path, calendar_path]
        if not path.exists()
    ]
    checks.append(
        Check(
            "stage1_output_files_exist",
            not missing_files,
            "all expected Stage 1 output files exist"
            if not missing_files
            else f"missing files: {missing_files}",
        )
    )
    if missing_files:
        print("Stage 1 Inventory Preflight")
        print("---------------------------")
        print("OK: False")
        for check in checks:
            print(f"  [{'OK' if check.ok else 'FAIL'}] {check.name}: {check.detail}")
        return 2

    report = _json_load(report_path)
    checks.append(
        Check(
            "stage1_validation_report_ok",
            bool(report.get("ok")),
            f"report ok={bool(report.get('ok'))}; failure_counts={report.get('failure_counts')}",
        )
    )

    if args.check_missingness:
        feature_rows = _read_csv_dicts(feature_path)
        bad = [row for row in feature_rows if not str(row.get("coverage_status", "")).startswith("ok")]
        detail = "no missing required source months or internal gaps"
        if bad:
            first = bad[0]
            detail = (
                f"{len(bad)} feature rows failed missingness. First: "
                f"{first.get('feature_name')} status={first.get('coverage_status')} "
                f"missing_count={first.get('missing_required_month_count')} "
                f"internal_gap_count={first.get('internal_gap_month_count')} "
                f"missing_months={first.get('missing_required_months')}"
            )
        checks.append(Check("stage1_missingness", not bad, detail))

    if args.check_schema:
        schema_rows = _read_csv_dicts(schema_path)
        fatal = [row for row in schema_rows if str(row.get("fatal", "")).lower() == "true"]
        warnings = [row for row in schema_rows if str(row.get("warning", "")).lower() == "true"]
        detail = f"fatal=0; warnings={len(warnings)}"
        if fatal:
            first = fatal[0]
            detail = (
                f"{len(fatal)} fatal schema rows. First: "
                f"{first.get('source_name')} variable={first.get('variable')} "
                f"shape_status={first.get('shape_status')} "
                f"expected={first.get('expected_raw_shape')} observed={first.get('raw_shape')} "
                f"dtype={first.get('dtype')} dtype_policy={first.get('dtype_policy')}"
            )
        checks.append(Check("stage1_schema", not fatal, detail))

    if args.check_calendar:
        calendar_rows = _read_csv_dicts(calendar_path)
        invalid = [row for row in calendar_rows if str(row.get("valid", "")).lower() != "true"]
        detail = f"all {len(calendar_rows)} target months valid"
        if invalid:
            first = invalid[0]
            detail = first.get("halt_message") or (
                f"{len(invalid)} invalid target months. First target={first.get('target_yyyymm')} "
                f"reason={first.get('first_invalid_reason')}"
            )
        checks.append(Check("stage1_target_calendar", not invalid, detail))

    ok = all(check.ok for check in checks)
    print("Stage 1 Inventory Preflight")
    print("---------------------------")
    print(f"OK: {ok}")
    print(f"Stage 1 root: {root}")
    for check in checks:
        print(f"  [{'OK' if check.ok else 'FAIL'}] {check.name}: {check.detail}")
    if not ok:
        print()
        print("DO NOT START STAGE 2.")
        print("Fix the Stage 1 contract first. Do not run heavy rebuilds unless the user explicitly approves.")
    return 0 if ok else 2


def main() -> int:
    args = parse_args()
    if args.stage1_root is not None:
        return run_stage1_output_preflight(args)
    if args.month is None:
        raise SystemExit("--month is required unless --stage1-root is provided")
    mid = month_id(args.month)
    target_month, month_name = MONTHS[mid]
    anchor_month = ANCHOR_BY_TARGET[target_month]
    history_start_year, build_years_cfg, train_years, calibration_years, test_years = year_contract_from_global_config(
        args.global_config
    )
    rules_cfg = load_yaml_if_available(args.rules_path)
    target_label_start_year, target_label_end_year, target_label_year_source = target_label_calendar_years_from_configs(
        args.global_config,
        rules_cfg,
        history_start_year,
        build_years_cfg,
    )
    output_root = args.output_root
    config_dir = resolve_repo_path(args.global_config).parent
    canonical_root = args.canonical_root or output_root / "canonical_monthly_feature_store_v1"
    stage5_root = args.stage5_root or output_root / "block4_shared_feature_store_fireseason_v1"
    region_mask_path = args.region_mask_path or (
        output_root
        / "model_rd/augsep/F8D_R5_R6_R7_split_strict_region_experiment/maps"
        / "f8d_aug_region_id_r5_r6_r7_split_block4_uint8.npy"
    )
    years = list(range(int(args.season_years[0]), int(args.season_years[1]) + 1))
    checks: list[Check] = []

    checks.append(
        Check(
            "pipeline_rules_loaded",
            rules_cfg is not None,
            f"loaded {resolve_repo_path(args.rules_path)}"
            if rules_cfg is not None
            else (
                f"missing or unreadable {resolve_repo_path(args.rules_path)}; "
                f"error={_YAML_LOAD_ERRORS.get(str(resolve_repo_path(args.rules_path)))}"
            ),
        )
    )
    checks.append(Check("target_month_declared", True, f"{mid} target_month={target_month} ({month_name})"))
    checks.append(Check("latest_allowed_feature_month_declared", True, f"anchor_month={anchor_month:02d}"))
    split_ok = years[0] <= min(train_years) and years[-1] >= max(test_years)
    checks.append(
        Check(
            "split_contract",
            split_ok,
            f"train={min(train_years)}-{max(train_years)} "
            f"calibration={min(calibration_years)}-{max(calibration_years)} "
            f"test={min(test_years)}-{max(test_years)}",
        )
    )
    checks.append(Check("test_selection_rule", True, "test years are reporting-only; do not use 2021-2022 labels for model/feature/policy selection"))

    train_target_range = calendar_range_for_target(train_years, target_month, args.calendar_convention)
    train_anchor_range = calendar_range_for_anchor(train_years, target_month, anchor_month, args.calendar_convention)
    train_dynamic_source_range = dynamic_source_range_for_anchors(
        train_years,
        target_month,
        anchor_month,
        args.calendar_convention,
        MAX_DYNAMIC_LOOKBACK_MONTHS_FROM_ANCHOR,
    )
    train_static_source_range = static_history_source_range(train_years, history_start_year)
    calibration_target_range = calendar_range_for_target(calibration_years, target_month, args.calendar_convention)
    calibration_anchor_range = calendar_range_for_anchor(calibration_years, target_month, anchor_month, args.calendar_convention)
    calibration_dynamic_source_range = dynamic_source_range_for_anchors(
        calibration_years,
        target_month,
        anchor_month,
        args.calendar_convention,
        MAX_DYNAMIC_LOOKBACK_MONTHS_FROM_ANCHOR,
    )
    test_target_range = calendar_range_for_target(test_years, target_month, args.calendar_convention)
    test_anchor_range = calendar_range_for_anchor(test_years, target_month, anchor_month, args.calendar_convention)
    test_dynamic_source_range = dynamic_source_range_for_anchors(
        test_years,
        target_month,
        anchor_month,
        args.calendar_convention,
        MAX_DYNAMIC_LOOKBACK_MONTHS_FROM_ANCHOR,
    )
    training_examples = [
        row_contract_example(
            train_years[0],
            target_month,
            anchor_month,
            args.calendar_convention,
            history_start_year,
            MAX_DYNAMIC_LOOKBACK_MONTHS_FROM_ANCHOR,
        ),
        row_contract_example(
            train_years[-1],
            target_month,
            anchor_month,
            args.calendar_convention,
            history_start_year,
            MAX_DYNAMIC_LOOKBACK_MONTHS_FROM_ANCHOR,
        ),
    ]
    checks.append(
        Check(
            "training_data_years_declared",
            True,
            (
                f"train season_years {min(train_years)}-{max(train_years)}; "
                f"target labels {train_target_range['first_target_month']}..{train_target_range['last_target_month']}; "
                f"dynamic sources {train_dynamic_source_range['earliest_dynamic_source_month']}.."
                f"{train_dynamic_source_range['latest_dynamic_source_month']}; "
                f"static history {history_start_year}..{max(train_years) - 1}"
            ),
        )
    )
    feature_source_coverage = complete_feature_source_coverage(
        config_dir=config_dir,
        season_years=years,
        target_month=target_month,
        anchor_month=anchor_month,
        convention=args.calendar_convention,
        lookback_months=MAX_DYNAMIC_LOOKBACK_MONTHS_FROM_ANCHOR,
    )
    dynamic_sources = feature_source_coverage.get("dynamic_sources", {})
    checks.append(
        Check(
            "complete_feature_source_coverage",
            bool(feature_source_coverage.get("ok")),
            (
                (
                    "all requested season years have complete static/dynamic feature-source coverage; "
                    if feature_source_coverage.get("ok")
                    else (
                        "feature-source coverage is incomplete for at least one requested season year; "
                    )
                )
                + f"complete dynamic source months "
                + f"{dynamic_sources.get('complete_dynamic_source_calendar_start_month')}.."
                + f"{dynamic_sources.get('complete_dynamic_source_calendar_end_month')}; "
                + f"first valid anchor {dynamic_sources.get('first_valid_anchor_month_after_all_dynamic_sources')}; "
                + "invalid_year_count="
                + str(
                    len(
                        feature_source_coverage.get(
                            "invalid_requested_season_years_due_to_feature_source_coverage", []
                        )
                    )
                )
            )
            if feature_source_coverage.get("inspection_available")
            else f"could not inspect feature source coverage: {feature_source_coverage.get('error')}",
        )
    )
    target_label_ok, target_label_availability_detail = target_label_calendar_availability(
        years,
        target_month,
        args.calendar_convention,
        target_label_start_year,
        target_label_end_year,
    )
    checks.append(
        Check(
            "target_label_calendar_year_availability",
            target_label_ok,
            (
                f"available target label calendar years {target_label_start_year}-{target_label_end_year}; "
                f"required {target_label_availability_detail['required_target_label_calendar_years'][0]}-"
                f"{target_label_availability_detail['required_target_label_calendar_years'][-1]}"
                if target_label_availability_detail["required_target_label_calendar_years"]
                else f"available target label calendar years {target_label_start_year}-{target_label_end_year}; no requested years"
            )
            + (
                ""
                if target_label_ok
                else f"; missing {target_label_availability_detail['missing_target_label_calendar_years']}"
            ),
        )
    )

    example_years = [2019, 2021]
    examples = []
    for season_year in example_years:
        examples.append(
            {
                "season_year": season_year,
                "target": f"{target_calendar_year(season_year, target_month, args.calendar_convention):04d}-{target_month:02d}",
                "latest_allowed_feature": f"{anchor_calendar_year(season_year, target_month, anchor_month, args.calendar_convention):04d}-{anchor_month:02d}",
            }
        )

    manifest_missing = []
    for year in years:
        manifest = canonical_root / f"month_views/target_month_{target_month:02d}/season_year_{year}/month_view_manifest.json"
        if not exists(manifest):
            manifest_missing.append(str(manifest))
    checks.append(
        Check(
            "canonical_month_view_manifests",
            not manifest_missing,
            "all requested month-view manifests exist" if not manifest_missing else f"missing {len(manifest_missing)} month-view manifests",
        )
    )

    heavy_missing = []
    for year in years:
        for rel in [
            f"anchor_month_{anchor_month:02d}/x_dynamic_block4_anchor_float32.npy",
            "x_static_block4_float32.npy",
            f"labels/target_month_{target_month:02d}_y_block4_uint8.npy",
        ]:
            p = stage5_root / f"season_year_{year}" / rel
            if not exists(p):
                heavy_missing.append(str(p))
    heavy_ok = not heavy_missing
    checks.append(
        Check(
            "actual_parent_heavy_arrays",
            heavy_ok or not args.require_heavy_arrays,
            "all required Stage5 arrays exist"
            if heavy_ok
            else f"missing {len(heavy_missing)} required Stage5 arrays; stop and ask before rebuild",
        )
    )

    region_counts: dict[int, int] | None = None
    if exists(region_mask_path):
        try:
            region_counts = count_region_pixels(region_mask_path)
            empty = [rid for rid, count in region_counts.items() if count <= 0]
            checks.append(
                Check(
                    "seven_region_mask",
                    not empty,
                    f"region mask exists; counts={region_counts}" if not empty else f"empty regions: {empty}",
                )
            )
        except Exception as exc:  # noqa: BLE001
            checks.append(Check("seven_region_mask", False, f"could not read region mask: {exc}"))
    else:
        checks.append(Check("seven_region_mask", False, f"missing region mask: {region_mask_path}"))

    ok = all(check.ok for check in checks)
    audit = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "ok": ok,
        "month_id": mid,
        "target_month": target_month,
        "month_name": month_name,
        "latest_allowed_feature_anchor_month": anchor_month,
        "calendar_convention": args.calendar_convention,
        "season_years": years,
        "training_data_year_contract": {
            "history_start_year": history_start_year,
            "complete_feature_source_coverage": feature_source_coverage,
            "target_label_calendar_years_available": [target_label_start_year, target_label_end_year],
            "target_label_calendar_years_source": target_label_year_source,
            "target_label_calendar_year_availability": target_label_availability_detail,
            "build_season_years_from_config": build_years_cfg,
            "requested_preflight_season_years": years,
            "train_season_years_used_for_model_training": train_years,
            "calibration_season_years_used_for_model_and_policy_selection": calibration_years,
            "test_season_years_reporting_only": test_years,
            "train_target_calendar_range": train_target_range,
            "train_latest_allowed_feature_anchor_range": train_anchor_range,
            "train_dynamic_source_calendar_range": train_dynamic_source_range,
            "train_static_history_source_year_range": train_static_source_range,
            "calibration_target_calendar_range": calibration_target_range,
            "calibration_latest_allowed_feature_anchor_range": calibration_anchor_range,
            "calibration_dynamic_source_calendar_range": calibration_dynamic_source_range,
            "test_target_calendar_range": test_target_range,
            "test_latest_allowed_feature_anchor_range": test_anchor_range,
            "test_dynamic_source_calendar_range_reporting_only": test_dynamic_source_range,
            "train_row_examples": training_examples,
            "selection_rule": "train/calibration only; test years are final reporting only",
        },
        "split_contract": {
            "train_years": train_years,
            "calibration_years": calibration_years,
            "test_years_reporting_only": test_years,
        },
        "examples": examples,
        "paths": {
            "output_root": str(output_root),
            "config_dir": str(config_dir),
            "canonical_root": str(canonical_root),
            "stage5_root": str(stage5_root),
            "region_mask_path": str(region_mask_path),
        },
        "checks": [asdict(check) for check in checks],
        "missing_heavy_array_count": len(heavy_missing),
        "missing_heavy_arrays_first_50": heavy_missing[:50],
        "missing_month_view_manifest_count": len(manifest_missing),
        "missing_month_view_manifests_first_50": manifest_missing[:50],
        "region_pixel_counts": region_counts,
        "hard_rule": "Do not start modelling if this preflight fails. Do not rebuild Stage3/Stage4/Stage5 unless user explicitly approves.",
    }

    print("Month Modelling Preflight")
    print("-------------------------")
    print(f"OK: {ok}")
    print(f"Target month: {month_name} ({target_month:02d})")
    print(f"Latest allowed feature anchor: {anchor_month:02d}")
    print(
        "Training rows: "
        f"season_years {min(train_years)}-{max(train_years)}; "
        f"target labels {train_target_range['first_target_month']}..{train_target_range['last_target_month']}"
    )
    print(
        "Training feature sources: "
        f"dynamic {train_dynamic_source_range['earliest_dynamic_source_month']}.."
        f"{train_dynamic_source_range['latest_dynamic_source_month']}; "
        f"static history {history_start_year}..{max(train_years) - 1}"
    )
    if feature_source_coverage.get("inspection_available"):
        dyn = feature_source_coverage.get("dynamic_sources", {})
        print(
            "Complete feature-source coverage: "
            f"dynamic sources complete from {dyn.get('complete_dynamic_source_calendar_start_month')} "
            f"to {dyn.get('complete_dynamic_source_calendar_end_month')}; "
            f"first valid anchor after lookback = {dyn.get('first_valid_anchor_month_after_all_dynamic_sources')}"
        )
        invalid_years = feature_source_coverage.get(
            "invalid_requested_season_years_due_to_feature_source_coverage", []
        )
        if invalid_years:
            print(f"Invalid season years from feature-source coverage: {[row['season_year'] for row in invalid_years]}")
    print(
        "Calibration rows: "
        f"season_years {min(calibration_years)}-{max(calibration_years)}; "
        f"target labels {calibration_target_range['first_target_month']}.."
        f"{calibration_target_range['last_target_month']}"
    )
    print(
        "Test rows: "
        f"season_years {min(test_years)}-{max(test_years)}; "
        f"target labels {test_target_range['first_target_month']}..{test_target_range['last_target_month']} "
        "(reporting only)"
    )
    print(
        "Target labels available: "
        f"calendar years {target_label_start_year}-{target_label_end_year} "
        f"({target_label_year_source})"
    )
    for ex in examples:
        print(
            f"Example season_year {ex['season_year']}: target={ex['target']} "
            f"latest_allowed_feature={ex['latest_allowed_feature']}"
        )
    print("Checks:")
    for check in checks:
        print(f"  [{'OK' if check.ok else 'FAIL'}] {check.name}: {check.detail}")
    if not ok:
        print()
        print("DO NOT START MODELLING.")
        print("If missing Stage3/Stage4/Stage5 arrays are required, ask the user before rebuilding.")

    if args.write_audit:
        audit_path = args.audit_path or (
            output_root / "model_rd" / mid / "preflight" / f"{mid}_month_modeling_preflight_audit.json"
        )
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        csv_path = audit_path.with_suffix(".checks.csv")
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["name", "ok", "detail"])
            writer.writeheader()
            for check in checks:
                writer.writerow(asdict(check))
        print(f"Audit written: {audit_path}")
        print(f"Checks CSV written: {csv_path}")

    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
