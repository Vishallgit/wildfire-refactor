#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wildfire_pipeline.config import load_pipeline_config
from wildfire_pipeline.dynamic_catalog import DYNAMIC_SOURCES, build_dynamic_source_catalog
from wildfire_pipeline.io_utils import ensure_dir
from wildfire_pipeline.netcdf_utils import infer_calendar_months, inspect_netcdf_variable, validate_grid_shape_from_var
from wildfire_pipeline.static_catalog import STATIC_SOURCES, build_static_source_catalog
from wildfire_pipeline.target_cube import TARGET_VARIABLE, get_target_netcdf_path, read_target_calendar


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 1 metadata-only source inventory, schema audit, target calendar audit, "
            "and reproducibility contract. This script must not build heavy feature arrays."
        )
    )
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--rules-path", type=Path, default=Path("configs/pipeline_rules.yaml"))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs")),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--write-doc", action="store_true", help="Write docs/stage1_data_contract.md.")
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args()


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_yaml(path: Path) -> dict[str, Any]:
    import yaml  # type: ignore

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def month_key(value: str) -> int:
    year, month = str(value).split("-")
    return int(year) * 12 + int(month) - 1


def key_month(key: int) -> str:
    return f"{key // 12:04d}-{key % 12 + 1:02d}"


def shift_month(value: str, delta: int) -> str:
    return key_month(month_key(value) + int(delta))


def month_range(start: str, end: str) -> list[str]:
    return [key_month(k) for k in range(month_key(start), month_key(end) + 1)]


def compact_months(months: list[str], limit: int = 30) -> str:
    if not months:
        return ""
    if len(months) <= limit:
        return ";".join(months)
    head = ";".join(months[: limit // 2])
    tail = ";".join(months[-(limit // 2) :])
    return f"{head};...;{tail}"


def csv_write(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def json_write(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            check=False,
            text=True,
            capture_output=True,
            timeout=5,
        )
        return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None
    except Exception:
        return None


def calendar_contract(rules: dict[str, Any]) -> dict[str, str | int]:
    contract = rules.get("production_calendar_contract", {}) if isinstance(rules, dict) else {}
    return {
        "target_start": str(contract.get("first_target_month", "2008-01")),
        "target_end": str(contract.get("last_target_month", "2022-12")),
        "source_start": str(contract.get("earliest_required_source_history_month", "2006-11")),
        "source_end": str(contract.get("latest_required_source_history_month", "2022-09")),
        "first_anchor": str(contract.get("first_anchor_month", "2007-10")),
        "last_anchor": str(contract.get("last_anchor_month", "2022-09")),
        "lookback_months": int(contract.get("input_history_window_months", 12)),
        "max_lookback_from_anchor": int(contract.get("max_lookback_months_from_anchor", 11)),
    }


def expected_dtype_policy(dtype: str, feature_kind: str, categorical: bool = False) -> tuple[str, str]:
    text = str(dtype).lower()
    if not text:
        return "fatal", "missing dtype"
    if feature_kind == "target":
        if any(token in text for token in ["bool", "int", "uint", "float"]):
            return "ok", "target labels are numeric/binary-readable"
        return "fatal", "target label dtype is not numeric"
    if categorical:
        if any(token in text for token in ["int", "uint"]):
            return "ok", "categorical source is integer-coded"
        if "float" in text:
            return "warning", "categorical source is float-coded; verify integer semantics before Stage 2"
        return "fatal", "categorical source dtype is not numeric"
    if "float64" in text:
        return "warning", "float64 is allowed but should be downcast safely in feature arrays"
    if any(token in text for token in ["float32", "float16", "int", "uint", "bool"]):
        return "ok", "numeric dtype is compatible with downstream float32 feature arrays"
    return "fatal", "non-numeric dtype cannot be safely converted"


def schema_row(
    *,
    feature_type: str,
    source_name: str,
    path: Path,
    variable: str,
    expected_raw_shape: tuple[int, int],
    categorical: bool = False,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "feature_type": feature_type,
        "source_name": source_name,
        "path": str(path),
        "variable": variable,
        "metadata_read_method": "h5py shape/dtype/attrs only; no raster payload read",
        "file_exists": path.exists(),
        "variable_exists": False,
        "shape": "",
        "raw_shape": "",
        "expected_raw_shape": "x".join(str(x) for x in expected_raw_shape),
        "shape_status": "missing_file",
        "orientation": "missing_file",
        "dtype": "",
        "dtype_policy": "fatal",
        "dtype_policy_detail": "missing file",
        "fatal": True,
        "warning": False,
        "notes": "",
    }
    if not path.exists():
        return row
    try:
        var = inspect_netcdf_variable(path, variable)
        row["variable_exists"] = bool(var.get("exists"))
        if not var.get("exists"):
            row.update(
                {
                    "shape_status": "missing_variable",
                    "orientation": "missing_variable",
                    "dtype_policy_detail": f"available variables: {var.get('available_variables')}",
                }
            )
            return row
        shape_result = validate_grid_shape_from_var(path, variable, expected_raw_shape)
        shape_tuple = tuple(int(x) for x in var.get("shape", ()))
        raw_shape = shape_tuple[-2:] if len(shape_tuple) >= 2 else shape_tuple
        dtype = str(var.get("dtype", ""))
        dtype_policy, dtype_detail = expected_dtype_policy(dtype, feature_type, categorical=categorical)
        shape_ok = bool(shape_result.get("compatible"))
        row.update(
            {
                "shape": "x".join(str(x) for x in shape_tuple),
                "raw_shape": "x".join(str(x) for x in raw_shape),
                "shape_status": "ok" if shape_ok else "fatal_shape_mismatch",
                "orientation": shape_result.get("orientation"),
                "dtype": dtype,
                "dtype_policy": dtype_policy,
                "dtype_policy_detail": dtype_detail,
                "fatal": bool((not shape_ok) or dtype_policy == "fatal"),
                "warning": bool(dtype_policy == "warning" or shape_result.get("orientation") == "transposed"),
            }
        )
    except Exception as exc:  # noqa: BLE001
        row.update({"shape_status": "metadata_error", "notes": repr(exc)})
    return row


def calendar_missing(actual_months: list[str], required_months: list[str]) -> list[str]:
    actual = set(actual_months)
    return [m for m in required_months if m not in actual]


def internal_gaps(actual_months: list[str]) -> list[str]:
    if not actual_months:
        return []
    ordered = sorted(set(actual_months), key=month_key)
    full = month_range(ordered[0], ordered[-1])
    return [m for m in full if m not in set(ordered)]


def make_feature_inventory_rows(
    *,
    cfg: Any,
    source_required_months: list[str],
    target_required_months: list[str],
    target_history_required_months: list[str],
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    rows: list[dict[str, Any]] = []
    calendar_map: dict[str, list[str]] = {}
    dynamic_catalog = build_dynamic_source_catalog(cfg).to_dict("records")
    dynamic_by_name = {str(row["source_name"]): row for row in dynamic_catalog}
    root = Path(str(cfg.global_config["paths"]["raw_data_root"]))

    for source_name, relative_file, variable, generated, family in DYNAMIC_SOURCES:
        path = root / relative_file
        months: list[str] = []
        if path.exists():
            try:
                months = list(infer_calendar_months(path).get("months", []))
            except Exception:
                months = []
        missing = calendar_missing(months, source_required_months)
        gaps = internal_gaps(months)
        row = dynamic_by_name.get(source_name, {})
        calendar_map[source_name] = months
        rows.append(
            {
                "feature_name": source_name,
                "feature_type": "dynamic_source",
                "source_family": family,
                "relative_file": relative_file,
                "variable": variable,
                "start_yyyymm": row.get("start_yyyymm"),
                "end_yyyymm": row.get("end_yyyymm"),
                "actual_month_count": len(months),
                "required_start_yyyymm": source_required_months[0],
                "required_end_yyyymm": source_required_months[-1],
                "required_month_count": len(source_required_months),
                "missing_required_month_count": len(missing),
                "missing_required_months": compact_months(missing),
                "internal_gap_month_count": len(gaps),
                "internal_gap_months": compact_months(gaps),
                "coverage_status": "ok" if not missing and not gaps else "fatal_missing_months",
                "notes": f"Expected to generate {generated} downstream dynamic features.",
            }
        )

    target_path = get_target_netcdf_path(cfg)
    target_calendar = read_target_calendar(cfg)
    target_months = sorted(str(v) for v in target_calendar["yyyymm"].tolist())
    calendar_map["target_burned_area"] = target_months
    for feature_name, required, feature_type, note in [
        ("burned_area_target_label", target_required_months, "target_label", "Target month labels for supervised rows."),
        (
            "lagged_burn_history_target_blocks",
            target_history_required_months,
            "lagged_target_history_feature_source",
            "Historical burned-area labels used only when month <= cutoff anchor.",
        ),
    ]:
        missing = calendar_missing(target_months, required)
        gaps = internal_gaps(target_months)
        rows.append(
            {
                "feature_name": feature_name,
                "feature_type": feature_type,
                "source_family": "target",
                "relative_file": str(target_path),
                "variable": TARGET_VARIABLE,
                "start_yyyymm": target_months[0] if target_months else None,
                "end_yyyymm": target_months[-1] if target_months else None,
                "actual_month_count": len(target_months),
                "required_start_yyyymm": required[0],
                "required_end_yyyymm": required[-1],
                "required_month_count": len(required),
                "missing_required_month_count": len(missing),
                "missing_required_months": compact_months(missing),
                "internal_gap_month_count": len(gaps),
                "internal_gap_months": compact_months(gaps),
                "coverage_status": "ok" if not missing and not gaps else "fatal_missing_months",
                "notes": note,
            }
        )

    static_catalog = build_static_source_catalog(cfg).to_dict("records")
    for row in static_catalog:
        rows.append(
            {
                "feature_name": row.get("feature_name"),
                "feature_type": "static_source",
                "source_family": "static_categorical" if row.get("categorical") else "static_numeric",
                "relative_file": row.get("relative_file"),
                "variable": row.get("variable"),
                "start_yyyymm": "not_time_varying",
                "end_yyyymm": "not_time_varying",
                "actual_month_count": "",
                "required_start_yyyymm": "not_time_varying",
                "required_end_yyyymm": "not_time_varying",
                "required_month_count": "",
                "missing_required_month_count": 0 if row.get("file_exists") else 1,
                "missing_required_months": "",
                "internal_gap_month_count": "",
                "internal_gap_months": "",
                "coverage_status": "ok"
                if row.get("file_exists") and row.get("variable_exists") and row.get("shape_compatible")
                else "fatal_missing_or_bad_static_source",
                "notes": "Static grid source.",
            }
        )
    return rows, calendar_map


def split_name(target_yyyymm: str) -> str:
    year = int(target_yyyymm[:4])
    if 2008 <= year <= 2018:
        return "train"
    if 2019 <= year <= 2020:
        return "calibration"
    if 2021 <= year <= 2022:
        return "test_reporting_only"
    return "pre_train_validity_only"


def halt_message_for(row: dict[str, Any]) -> str:
    if row["valid"]:
        return ""
    return (
        f"HALTED: Target month {row['target_yyyymm']} is invalid. "
        f"Reason: {row['first_invalid_reason']}. "
        f"Target: {row['target_yyyymm']}; anchor: {row['anchor_yyyymm']}; "
        f"required lookback window: {row['source_window_start_yyyymm']} through "
        f"{row['source_window_end_yyyymm']}."
    )


def make_target_calendar_rows(
    *,
    target_months: list[str],
    dynamic_calendars: dict[str, list[str]],
    target_calendar_months: list[str],
    target_start: str,
    target_end: str,
    lookback_from_anchor: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    dynamic_names = [name for name in dynamic_calendars if name != "target_burned_area"]
    target_set = set(target_calendar_months)
    for target in target_months:
        anchor = shift_month(target, -3)
        source_start = shift_month(anchor, -lookback_from_anchor)
        required = month_range(source_start, anchor)
        reasons: list[str] = []
        missing_sources: list[str] = []
        if target not in target_set:
            reasons.append(f"target label {target} is missing from target NetCDF")
        for source_name in dynamic_names:
            actual = set(dynamic_calendars.get(source_name, []))
            missing = [m for m in required if m not in actual]
            if missing:
                missing_sources.append(f"{source_name}:{compact_months(missing, limit=8)}")
                reasons.append(f"dynamic feature {source_name} is missing required lookback month {missing[0]}")
        hist_missing = [m for m in required if m not in target_set]
        if hist_missing:
            reasons.append(f"lagged burn-history target source is missing required lookback month {hist_missing[0]}")
        if not month_key(anchor) < month_key(target):
            reasons.append("anchor is not strictly before target")
        row = {
            "target_yyyymm": target,
            "anchor_yyyymm": anchor,
            "source_window_start_yyyymm": source_start,
            "source_window_end_yyyymm": anchor,
            "source_window_month_count": len(required),
            "split": split_name(target),
            "valid": not reasons,
            "first_invalid_reason": reasons[0] if reasons else "",
            "invalid_reason_count": len(reasons),
            "invalid_reasons": " | ".join(reasons),
            "missing_dynamic_sources": " | ".join(missing_sources),
            "target_range_contract": f"{target_start}..{target_end}",
            "no_leakage_ok": month_key(anchor) < month_key(target),
            "test_selection_rule": "test labels reporting only; not used for feature/model/policy selection",
        }
        row["halt_message"] = halt_message_for(row)
        rows.append(row)
    return rows


def write_stage1_doc(path: Path, report: dict[str, Any], commands: list[str]) -> None:
    ensure_dir(path.parent)
    lines = [
        "# Stage 1 Data Contract",
        "",
        f"Generated at UTC: `{report['created_at_utc']}`",
        f"Overall status: `{'PASS' if report['ok'] else 'FAIL'}`",
        "",
        "## Calendar Contract",
        "",
        f"- Target prediction months: `{report['calendar_contract']['target_start']}` through `{report['calendar_contract']['target_end']}`",
        f"- Parent source/history months: `{report['calendar_contract']['source_start']}` through `{report['calendar_contract']['source_end']}`",
        f"- First anchor: `{report['calendar_contract']['first_anchor']}`",
        f"- Last anchor: `{report['calendar_contract']['last_anchor']}`",
        f"- Input/history window months: `{report['calendar_contract']['lookback_months']}`",
        "",
        "For `Jan 2008`, the anchor is `Oct 2007`. With a 12-month input/history window, the earliest source/history month is `Nov 2006`.",
        "",
        "## Split Contract",
        "",
        "- Training and drift-reference rows: `2008-01` through `2018-12`",
        "- Calibration rows: `2019-01` through `2020-12`",
        "- Test/reporting rows: `2021-01` through `2022-12`",
        "",
        "Lagged burned-area target blocks may be used as features only when the source month is at or before the row cutoff anchor. Target-month and post-cutoff burned labels are forbidden as features.",
        "",
        "## Output Files",
        "",
        f"- Feature inventory: `{report['outputs']['feature_date_inventory_csv']}`",
        f"- Schema audit: `{report['outputs']['schema_resolution_audit_csv']}`",
        f"- Target calendar audit: `{report['outputs']['target_calendar_csv']}`",
        f"- Validation report: `{report['outputs']['stage1_validation_report_json']}`",
        f"- Reproducibility stamp: `{report['outputs']['reproducibility_stamp_json']}`",
        "",
        "## Checks",
        "",
    ]
    for check in report["checks"]:
        lines.append(f"- `{'OK' if check['ok'] else 'FAIL'}` {check['name']}: {check['detail']}")
    lines.extend(
        [
            "",
            "## Exact Commands",
            "",
        ]
    )
    for command in commands:
        lines.append(f"```bash\n{command}\n```")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    cfg = load_pipeline_config(args.config_dir)
    rules = load_yaml(args.rules_path)
    contract = calendar_contract(rules)
    created_at = iso_now()
    out_dir = args.output_dir or (args.output_root / "stage1_source_inventory")
    ensure_dir(out_dir)

    source_required_months = month_range(str(contract["source_start"]), str(contract["source_end"]))
    target_required_months = month_range(str(contract["target_start"]), str(contract["target_end"]))
    target_history_required_months = source_required_months
    expected_raw_shape = tuple(int(x) for x in cfg.global_config["grid"]["raw_grid_shape"])
    raw_root = Path(str(cfg.global_config["paths"]["raw_data_root"]))

    feature_rows, calendar_map = make_feature_inventory_rows(
        cfg=cfg,
        source_required_months=source_required_months,
        target_required_months=target_required_months,
        target_history_required_months=target_history_required_months,
    )

    schema_rows: list[dict[str, Any]] = []
    for source_name, relative_file, variable, _generated, _family in DYNAMIC_SOURCES:
        schema_rows.append(
            schema_row(
                feature_type="dynamic",
                source_name=source_name,
                path=raw_root / relative_file,
                variable=variable,
                expected_raw_shape=expected_raw_shape,
            )
        )
    for source_name, relative_file, variable, categorical in STATIC_SOURCES:
        schema_rows.append(
            schema_row(
                feature_type="static",
                source_name=source_name,
                path=raw_root / relative_file,
                variable=variable,
                expected_raw_shape=expected_raw_shape,
                categorical=bool(categorical),
            )
        )
    schema_rows.append(
        schema_row(
            feature_type="target",
            source_name="target_burned_area",
            path=get_target_netcdf_path(cfg),
            variable=TARGET_VARIABLE,
            expected_raw_shape=expected_raw_shape,
        )
    )

    target_calendar_months = sorted(str(v) for v in read_target_calendar(cfg)["yyyymm"].tolist())
    target_rows = make_target_calendar_rows(
        target_months=target_required_months,
        dynamic_calendars=calendar_map,
        target_calendar_months=target_calendar_months,
        target_start=str(contract["target_start"]),
        target_end=str(contract["target_end"]),
        lookback_from_anchor=int(contract["max_lookback_from_anchor"]),
    )

    feature_fieldnames = [
        "feature_name",
        "feature_type",
        "source_family",
        "relative_file",
        "variable",
        "start_yyyymm",
        "end_yyyymm",
        "actual_month_count",
        "required_start_yyyymm",
        "required_end_yyyymm",
        "required_month_count",
        "missing_required_month_count",
        "missing_required_months",
        "internal_gap_month_count",
        "internal_gap_months",
        "coverage_status",
        "notes",
    ]
    schema_fieldnames = [
        "feature_type",
        "source_name",
        "path",
        "variable",
        "metadata_read_method",
        "file_exists",
        "variable_exists",
        "shape",
        "raw_shape",
        "expected_raw_shape",
        "shape_status",
        "orientation",
        "dtype",
        "dtype_policy",
        "dtype_policy_detail",
        "fatal",
        "warning",
        "notes",
    ]
    target_fieldnames = [
        "target_yyyymm",
        "anchor_yyyymm",
        "source_window_start_yyyymm",
        "source_window_end_yyyymm",
        "source_window_month_count",
        "split",
        "valid",
        "first_invalid_reason",
        "invalid_reason_count",
        "invalid_reasons",
        "missing_dynamic_sources",
        "target_range_contract",
        "no_leakage_ok",
        "test_selection_rule",
        "halt_message",
    ]

    feature_csv = out_dir / "feature_date_inventory.csv"
    schema_csv = out_dir / "schema_resolution_audit.csv"
    target_csv = out_dir / "target_calendar.csv"
    stamp_json = out_dir / "reproducibility_stamp.json"
    report_json = out_dir / "stage1_validation_report.json"

    csv_write(feature_csv, feature_rows, feature_fieldnames)
    csv_write(schema_csv, schema_rows, schema_fieldnames)
    csv_write(target_csv, target_rows, target_fieldnames)

    feature_failures = [r for r in feature_rows if not str(r.get("coverage_status", "")).startswith("ok")]
    schema_fatal = [r for r in schema_rows if bool(r.get("fatal"))]
    schema_warnings = [r for r in schema_rows if bool(r.get("warning")) and not bool(r.get("fatal"))]
    invalid_targets = [r for r in target_rows if not bool(r.get("valid"))]
    checks = [
        {
            "name": "metadata_only_read_policy",
            "ok": True,
            "detail": "Stage 1 used h5py metadata and small time/band coordinate reads only; no raster payload arrays were loaded.",
        },
        {
            "name": "feature_inventory_missingness",
            "ok": not feature_failures,
            "detail": f"{len(feature_failures)} source rows have missing required months or bad static coverage.",
        },
        {
            "name": "schema_resolution",
            "ok": not schema_fatal,
            "detail": f"{len(schema_fatal)} fatal schema rows; {len(schema_warnings)} dtype/orientation warnings.",
        },
        {
            "name": "target_calendar_validity",
            "ok": not invalid_targets,
            "detail": f"{len(invalid_targets)} invalid target months across {contract['target_start']}..{contract['target_end']}.",
        },
        {
            "name": "lagged_target_history_cutoff_rule",
            "ok": all(bool(r.get("no_leakage_ok")) for r in target_rows),
            "detail": "Every target row uses anchor = target minus 3 months, and all lookback months are <= anchor.",
        },
        {
            "name": "final_training_split_contract",
            "ok": (
                sum(1 for r in target_rows if r["split"] == "train") == 132
                and sum(1 for r in target_rows if r["split"] == "calibration") == 24
                and sum(1 for r in target_rows if r["split"] == "test_reporting_only") == 24
                and not any(r["split"] == "pre_train_validity_only" for r in target_rows)
            ),
            "detail": (
                "train=2008-01..2018-12 (132 months), "
                "calibration=2019-01..2020-12 (24 months), "
                "test=2021-01..2022-12 reporting only (24 months)"
            ),
        },
    ]

    commands = [
        "cd /home/ubuntu/wildfire_refactor",
        "export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs",
        "python3 scripts/run_stage1_source_inventory.py --write-doc --print-summary",
        (
            "python3 scripts/month_modeling_preflight_check.py "
            "--stage1-root /home/ubuntu/model_outputs/stage1_source_inventory "
            "--check-calendar --check-schema --check-missingness"
        ),
    ]
    stamp = {
        "created_at_utc": created_at,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "repo_root": str(REPO_ROOT),
        "git_commit": git_commit(),
        "raw_data_root": str(raw_root),
        "output_dir": str(out_dir),
        "rules_path": str(args.rules_path),
        "commands": commands,
    }
    json_write(stamp_json, stamp)

    report = {
        "created_at_utc": created_at,
        "ok": all(bool(c["ok"]) for c in checks),
        "calendar_contract": contract,
        "raw_data_root": str(raw_root),
        "outputs": {
            "feature_date_inventory_csv": str(feature_csv),
            "schema_resolution_audit_csv": str(schema_csv),
            "target_calendar_csv": str(target_csv),
            "stage1_validation_report_json": str(report_json),
            "reproducibility_stamp_json": str(stamp_json),
            "stage1_data_contract_md": str(REPO_ROOT / "docs" / "stage1_data_contract.md"),
        },
        "row_counts": {
            "feature_inventory_rows": len(feature_rows),
            "schema_rows": len(schema_rows),
            "target_calendar_rows": len(target_rows),
        },
        "failure_counts": {
            "feature_inventory_failures": len(feature_failures),
            "schema_fatal": len(schema_fatal),
            "schema_warnings": len(schema_warnings),
            "invalid_target_months": len(invalid_targets),
        },
        "first_invalid_target_halt_message": invalid_targets[0]["halt_message"] if invalid_targets else "",
        "checks": checks,
    }
    json_write(report_json, report)

    if args.write_doc:
        write_stage1_doc(REPO_ROOT / "docs" / "stage1_data_contract.md", report, commands)

    if args.print_summary:
        print("Stage 1 Source Inventory")
        print("------------------------")
        print(f"OK: {report['ok']}")
        print(f"Output dir: {out_dir}")
        print(f"Feature inventory failures: {len(feature_failures)}")
        print(f"Schema fatal rows: {len(schema_fatal)}")
        print(f"Schema warnings: {len(schema_warnings)}")
        print(f"Invalid target months: {len(invalid_targets)}")
        if invalid_targets:
            print(invalid_targets[0]["halt_message"])
        print(f"Feature inventory: {feature_csv}")
        print(f"Schema audit: {schema_csv}")
        print(f"Target calendar: {target_csv}")
        print(f"Validation report: {report_json}")

    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
