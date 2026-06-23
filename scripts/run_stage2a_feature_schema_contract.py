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

from wildfire_pipeline.dynamic_catalog import DYNAMIC_SOURCES
from wildfire_pipeline.io_utils import ensure_dir
from wildfire_pipeline.static_catalog import STATIC_SOURCES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 2A feature/schema contract writer. This is metadata/config only: "
            "it must not build Stage3/Stage4/Stage5 arrays or train models."
        )
    )
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument(
        "--stage1-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "stage1_source_inventory",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs")),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--write-doc", action="store_true")
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args()


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_yaml(path: Path) -> dict[str, Any]:
    import yaml  # type: ignore

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def write_json(path: Path, payload: Any) -> Path:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> Path:
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def month_key(value: str) -> int:
    year, month = str(value).split("-")
    return int(year) * 12 + int(month) - 1


def key_month(key: int) -> str:
    return f"{key // 12:04d}-{key % 12 + 1:02d}"


def shift_month(value: str, delta: int) -> str:
    return key_month(month_key(value) + int(delta))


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


def source_range_for_lookback(first_anchor: str, last_anchor: str, lookback: int) -> dict[str, str | int]:
    return {
        "lookback_months_from_anchor": int(lookback),
        "earliest_required_month_for_first_target": shift_month(first_anchor, -int(lookback)),
        "latest_required_month_for_last_target": last_anchor,
    }


def append_feature(
    rows: list[dict[str, Any]],
    *,
    feature_id: str,
    family: str,
    source_name: str,
    variable: str,
    data_kind: str,
    lookback: int | None,
    stats: list[str],
    enabled: bool = True,
    notes: str = "",
) -> None:
    rows.append(
        {
            "feature_id": feature_id,
            "feature_family": family,
            "source_name": source_name,
            "variable": variable,
            "data_kind": data_kind,
            "enabled": bool(enabled),
            "lookback_months_from_anchor": "" if lookback is None else int(lookback),
            "stats": ";".join(str(s) for s in stats),
            "output_dtype": "float32",
            "finite_required": True,
            "notes": notes,
        }
    )


def build_feature_definitions(feature_schema: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    families = feature_schema["feature_families"]

    if families["static_spatial"]["enabled"]:
        for source_name, relative_file, variable, categorical in STATIC_SOURCES:
            stats = (
                families["static_spatial"]["aggregations"]["categorical"]
                if categorical
                else families["static_spatial"]["aggregations"]["numeric"]
            )
            for stat in stats:
                append_feature(
                    rows,
                    feature_id=f"static__{source_name}__{stat}",
                    family="static_spatial",
                    source_name=source_name,
                    variable=variable,
                    data_kind="categorical" if categorical else "numeric",
                    lookback=None,
                    stats=[stat],
                    notes=f"source={relative_file}",
                )

    if families["dynamic_monthly"]["enabled"]:
        windows = families["dynamic_monthly"]["window_features"]
        for source_name, relative_file, variable, _generated, dyn_family in DYNAMIC_SOURCES:
            for window in windows:
                for stat in window["stats"]:
                    append_feature(
                        rows,
                        feature_id=f"dynamic__{source_name}__{window['id']}__{stat}",
                        family=f"dynamic_monthly/{dyn_family}",
                        source_name=source_name,
                        variable=variable,
                        data_kind="numeric",
                        lookback=int(window["lookback_months_from_anchor"]),
                        stats=[stat],
                        notes=f"source={relative_file}",
                    )

    if families["lagged_target_block_history"]["enabled"]:
        for item in families["lagged_target_block_history"]["direct_block_features"]:
            for stat in item["stats"]:
                append_feature(
                    rows,
                    feature_id=f"lagged_target__{item['id']}__{stat}",
                    family="lagged_target_block_history",
                    source_name="target_burned_area_history",
                    variable="burned_area_block4",
                    data_kind="binary_history",
                    lookback=int(item["lookback_months_from_anchor"]),
                    stats=[stat],
                    notes=str(item.get("note", "")),
                )
        for item in families["lagged_target_block_history"].get("disabled_until_calendar_expanded", []):
            append_feature(
                rows,
                feature_id=f"disabled_lagged_target__{item['id']}",
                family="lagged_target_block_history",
                source_name="target_burned_area_history",
                variable="burned_area_block4",
                data_kind="binary_history",
                lookback=None,
                stats=[],
                enabled=False,
                notes=str(item.get("reason", "")),
            )

    if families["spatial_neighborhood"]["enabled"]:
        for nb in families["spatial_neighborhood"]["neighborhoods"]:
            for stat in families["spatial_neighborhood"]["stats"]["binary"]:
                append_feature(
                    rows,
                    feature_id=f"neighborhood__burn_history__{nb['id']}__{stat}",
                    family="spatial_neighborhood",
                    source_name="lagged_target_block_history",
                    variable="burned_area_block4",
                    data_kind="binary_history_context",
                    lookback=11,
                    stats=[stat],
                    notes=f"radius_blocks={nb['radius_blocks']}",
                )
            for stat in families["spatial_neighborhood"]["stats"]["numeric"]:
                append_feature(
                    rows,
                    feature_id=f"neighborhood__dynamic_context__{nb['id']}__{stat}",
                    family="spatial_neighborhood",
                    source_name="dynamic_parent_features",
                    variable="selected_numeric_parent_features",
                    data_kind="numeric_context",
                    lookback=11,
                    stats=[stat],
                    notes=f"radius_blocks={nb['radius_blocks']}",
                )

    if families["region_context"]["enabled"]:
        for feature_name in families["region_context"]["features"]:
            append_feature(
                rows,
                feature_id=f"region_context__{feature_name}",
                family="region_context",
                source_name="region_or_pyroregion_context",
                variable=feature_name,
                data_kind="numeric_or_categorical_context",
                lookback=int(families["region_context"]["lookback_months_from_anchor"]),
                stats=["value"],
            )

    return rows


def build_dependency_rows(feature_rows: list[dict[str, Any]], feature_schema: dict[str, Any]) -> list[dict[str, Any]]:
    cal = feature_schema["calendar_contract"]
    first_anchor = cal["first_anchor_month"]
    last_anchor = cal["last_anchor_month"]
    max_allowed = int(cal["max_lookback_months_from_anchor"])
    rows: list[dict[str, Any]] = []
    for feature in feature_rows:
        enabled = bool(feature["enabled"])
        lookback_value = feature["lookback_months_from_anchor"]
        lookback = int(lookback_value) if lookback_value != "" else None
        if not enabled:
            allowed = False
            source_start = ""
            source_end = ""
            reason = "disabled in schema"
        elif lookback is None:
            allowed = True
            source_start = "not_time_varying"
            source_end = "not_time_varying"
            reason = ""
        else:
            source_range = source_range_for_lookback(first_anchor, last_anchor, lookback)
            source_start = str(source_range["earliest_required_month_for_first_target"])
            source_end = str(source_range["latest_required_month_for_last_target"])
            allowed = lookback <= max_allowed and month_key(source_start) >= month_key(cal["source_history_months"][0])
            reason = "" if allowed else "lookback exceeds current source/history calendar"
        rows.append(
            {
                "feature_id": feature["feature_id"],
                "enabled": enabled,
                "feature_family": feature["feature_family"],
                "lookback_months_from_anchor": "" if lookback is None else lookback,
                "earliest_required_month_for_first_target": source_start,
                "latest_required_month_for_last_target": source_end,
                "allowed_with_current_calendar": allowed,
                "validation_reason": reason,
            }
        )
    return rows


def load_stage1_report(stage1_root: Path) -> dict[str, Any]:
    path = stage1_root / "stage1_validation_report.json"
    if not path.exists():
        return {"ok": False, "error": f"missing Stage 1 validation report: {path}"}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": repr(exc)}


def validation_checks(
    *,
    feature_schema: dict[str, Any],
    region_schema: dict[str, Any],
    drift_schema: dict[str, Any],
    stage1_report: dict[str, Any],
    feature_rows: list[dict[str, Any]],
    dependency_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cal = feature_schema["calendar_contract"]
    region_ids = region_schema["region_contract"]["valid_region_ids"]
    checks = [
        {
            "name": "stage1_passed",
            "ok": bool(stage1_report.get("ok")),
            "detail": "Stage 1 validation report is present and passed"
            if stage1_report.get("ok")
            else str(stage1_report.get("error", "Stage 1 validation report did not pass")),
        },
        {
            "name": "calendar_contract_matches_stage1",
            "ok": (
                stage1_report.get("calendar_contract", {}).get("target_start") == cal["target_months"][0]
                and stage1_report.get("calendar_contract", {}).get("target_end") == cal["target_months"][1]
                and stage1_report.get("calendar_contract", {}).get("source_start") == cal["source_history_months"][0]
                and stage1_report.get("calendar_contract", {}).get("source_end") == cal["source_history_months"][1]
            ),
            "detail": "Stage 2A calendar contract matches Stage 1 target/source calendar.",
        },
        {
            "name": "enabled_feature_lookbacks_fit_calendar",
            "ok": all(row["allowed_with_current_calendar"] for row in dependency_rows if row["enabled"]),
            "detail": (
                f"{sum(1 for row in dependency_rows if row['enabled'] and not row['allowed_with_current_calendar'])} "
                "enabled features exceed current source/history calendar."
            ),
        },
        {
            "name": "seven_region_schema",
            "ok": region_schema["region_contract"]["region_count"] == 7 and sorted(region_ids) == [1, 2, 3, 4, 5, 6, 7],
            "detail": "R1-R7 are defined with region-only training scope.",
        },
        {
            "name": "drift_baseline_uses_train_months",
            "ok": (
                drift_schema["drift_contract"]["baseline_reference_target_months"]
                == cal["training_target_months"]
            ),
            "detail": "Drift baseline is Jan 2008-Dec 2018 training rows only.",
        },
        {
            "name": "finite_float32_feature_contract",
            "ok": feature_schema["grid_contract"]["final_feature_dtype"] == "float32"
            and bool(feature_schema["grid_contract"]["no_nan_or_inf"]),
            "detail": "Final feature arrays must be finite float32.",
        },
        {
            "name": "feature_definitions_nonempty",
            "ok": len([row for row in feature_rows if row["enabled"]]) > 0,
            "detail": f"{len(feature_rows)} feature-definition rows generated.",
        },
    ]
    return checks


def canonical_store_layout(feature_schema: dict[str, Any]) -> dict[str, Any]:
    contract = feature_schema["store_contract"]
    root_name = contract["root_name"]
    return {
        "root_name": root_name,
        "principle": contract["principle"],
        "paths": {
            "root": f"/home/ubuntu/model_outputs/{root_name}",
            "metadata": f"/home/ubuntu/model_outputs/{root_name}/metadata",
            "parent_arrays": f"/home/ubuntu/model_outputs/{root_name}/parent_arrays",
            "targets": f"/home/ubuntu/model_outputs/{root_name}/targets",
            "masks": f"/home/ubuntu/model_outputs/{root_name}/masks",
            "drift_profiles": f"/home/ubuntu/model_outputs/{root_name}/drift_profiles",
            "month_views": f"/home/ubuntu/model_outputs/{root_name}/month_views/target_month_MM",
            "region_views": f"/home/ubuntu/model_outputs/{root_name}/month_views/target_month_MM/region_views/RN",
        },
        "heavy_build_requires_user_approval": bool(contract["heavy_build_requires_user_approval"]),
    }


def block_target_rule(feature_schema: dict[str, Any]) -> dict[str, Any]:
    grid = feature_schema["grid_contract"]
    return {
        "raw_grid_shape": grid["raw_grid_shape"],
        "block_scale": grid["block_scale"],
        "block_grid_shape": grid["block_grid_shape"],
        "block_id_order": grid["block_id_order"],
        "target_block_rule": grid["target_block_rule"],
        "plain_english": (
            "A 4x4 block is labelled positive for a target month if any raw "
            "burned-area pixel inside that block burned in that target month."
        ),
        "label_dtype": grid["final_label_dtype"],
    }


def drift_profile_plan(drift_schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "baseline_reference_target_months": drift_schema["drift_contract"]["baseline_reference_target_months"],
        "calibration_comparison_target_months": drift_schema["drift_contract"]["calibration_comparison_target_months"],
        "test_reporting_target_months": drift_schema["drift_contract"]["test_reporting_target_months"],
        "profile_levels": drift_schema["profile_levels"],
        "feature_profile_stats": drift_schema["feature_profile_stats"],
        "drift_metrics": drift_schema["drift_metrics"],
        "validation_rules": drift_schema["validation_rules"],
    }


def write_doc(path: Path, report: dict[str, Any]) -> Path:
    ensure_dir(path.parent)
    lines = [
        "# Stage 2A Feature Schema Contract",
        "",
        f"Generated at UTC: `{report['created_at_utc']}`",
        f"Overall status: `{'PASS' if report['ok'] else 'FAIL'}`",
        "",
        "## Calendar",
        "",
        "- Target rows: `2008-01` through `2022-12`",
        "- Feature/source history: `2006-11` through `2022-09`",
        "- Train and drift reference: `2008-01` through `2018-12`",
        "- Calibration: `2019-01` through `2020-12`",
        "- Test/reporting only: `2021-01` through `2022-12`",
        "",
        "## Feature Families",
        "",
        "- Static spatial features",
        "- Dynamic monthly temporal-window features",
        "- Leakage-safe lagged target/burn-history block features",
        "- Spatial neighborhood context features",
        "- Region and pyroregion context features",
        "",
        "## Edge Rules",
        "",
        "Neighborhood features treat out-of-grid and ocean/outside-domain blocks safely: count/sum/any use zero, land fractions use valid land denominators, and no NaN/inf may reach final features.",
        "",
        "## Checks",
        "",
    ]
    for check in report["checks"]:
        lines.append(f"- `{'OK' if check['ok'] else 'FAIL'}` {check['name']}: {check['detail']}")
    lines.extend(
        [
            "",
            "## Output Files",
            "",
        ]
    )
    for key, value in report["outputs"].items():
        lines.append(f"- `{key}`: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> int:
    args = parse_args()
    config_dir = args.config_dir
    output_dir = args.output_dir or (args.output_root / "stage2_feature_schema")
    ensure_dir(output_dir)

    feature_schema = load_yaml(config_dir / "feature_schema.yaml")
    region_schema = load_yaml(config_dir / "region_schema.yaml")
    drift_schema = load_yaml(config_dir / "drift_profile_schema.yaml")
    stage1_root = args.stage1_root
    stage1_report = load_stage1_report(stage1_root)

    feature_rows = build_feature_definitions(feature_schema)
    dependency_rows = build_dependency_rows(feature_rows, feature_schema)
    checks = validation_checks(
        feature_schema=feature_schema,
        region_schema=region_schema,
        drift_schema=drift_schema,
        stage1_report=stage1_report,
        feature_rows=feature_rows,
        dependency_rows=dependency_rows,
    )
    ok = all(bool(check["ok"]) for check in checks)

    feature_csv = output_dir / "feature_definitions.csv"
    dependency_csv = output_dir / "feature_dependency_calendar.csv"
    block_rule_json = output_dir / "block_target_rule.json"
    drift_plan_json = output_dir / "drift_profile_plan.json"
    layout_json = output_dir / "canonical_store_layout.json"
    report_json = output_dir / "stage2_validation_report.json"
    stamp_json = output_dir / "reproducibility_stamp.json"

    write_csv(
        feature_csv,
        feature_rows,
        [
            "feature_id",
            "feature_family",
            "source_name",
            "variable",
            "data_kind",
            "enabled",
            "lookback_months_from_anchor",
            "stats",
            "output_dtype",
            "finite_required",
            "notes",
        ],
    )
    write_csv(
        dependency_csv,
        dependency_rows,
        [
            "feature_id",
            "enabled",
            "feature_family",
            "lookback_months_from_anchor",
            "earliest_required_month_for_first_target",
            "latest_required_month_for_last_target",
            "allowed_with_current_calendar",
            "validation_reason",
        ],
    )
    write_json(block_rule_json, block_target_rule(feature_schema))
    write_json(drift_plan_json, drift_profile_plan(drift_schema))
    write_json(layout_json, canonical_store_layout(feature_schema))

    created_at = iso_now()
    report = {
        "created_at_utc": created_at,
        "ok": ok,
        "stage": "stage2a_feature_schema_contract",
        "stage1_root": str(stage1_root),
        "output_dir": str(output_dir),
        "row_counts": {
            "feature_definitions": len(feature_rows),
            "enabled_feature_definitions": len([r for r in feature_rows if r["enabled"]]),
            "feature_dependency_rows": len(dependency_rows),
        },
        "calendar_contract": feature_schema["calendar_contract"],
        "checks": checks,
        "outputs": {
            "feature_definitions_csv": str(feature_csv),
            "feature_dependency_calendar_csv": str(dependency_csv),
            "block_target_rule_json": str(block_rule_json),
            "drift_profile_plan_json": str(drift_plan_json),
            "canonical_store_layout_json": str(layout_json),
            "stage2_validation_report_json": str(report_json),
            "reproducibility_stamp_json": str(stamp_json),
            "stage2_feature_schema_contract_md": str(REPO_ROOT / "docs" / "stage2_feature_schema_contract.md"),
        },
        "hard_rule": "Stage 2A is config/metadata only. Do not build heavy arrays in this stage.",
    }
    write_json(report_json, report)
    write_json(
        stamp_json,
        {
            "created_at_utc": created_at,
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version,
            "repo_root": str(REPO_ROOT),
            "git_commit": git_commit(),
            "commands": [
                "cd /home/ubuntu/wildfire_refactor",
                "export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs",
                "python3 scripts/run_stage2a_feature_schema_contract.py --write-doc --print-summary",
            ],
        },
    )

    if args.write_doc:
        write_doc(REPO_ROOT / "docs" / "stage2_feature_schema_contract.md", report)

    if args.print_summary:
        print("Stage 2A Feature Schema Contract")
        print("--------------------------------")
        print(f"OK: {ok}")
        print(f"Output dir: {output_dir}")
        print(f"Feature definitions: {len(feature_rows)}")
        print(f"Enabled feature definitions: {len([r for r in feature_rows if r['enabled']])}")
        for check in checks:
            print(f"  [{'OK' if check['ok'] else 'FAIL'}] {check['name']}: {check['detail']}")
        print(f"Validation report: {report_json}")

    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
