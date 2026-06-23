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
            "Stage 4A canonical parent feature-store plan. This is contract and "
            "metadata only; it must not build heavy parent feature arrays."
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
        "--stage2a-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "stage2_feature_schema",
    )
    parser.add_argument(
        "--stage3-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "canonical_monthly_feature_store_v2",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs")),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--write-doc", action="store_true")
    parser.add_argument("--print-summary", action="store_true")
    parser.add_argument(
        "--execute-parent-feature-build",
        action="store_true",
        help="Refused by this Stage 4A script. Actual parent array writes belong to Stage 4C.",
    )
    parser.add_argument(
        "--allow-heavy-feature-rebuild",
        action="store_true",
        help="Accepted only for explicit refusal messaging; Stage 4A never builds heavy arrays.",
    )
    return parser.parse_args()


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_yaml(path: Path) -> dict[str, Any]:
    import yaml  # type: ignore

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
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


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def month_key(value: str) -> int:
    year, month = str(value).split("-")
    return int(year) * 12 + int(month) - 1


def key_month(key: int) -> str:
    return f"{key // 12:04d}-{key % 12 + 1:02d}"


def shift_month(value: str, delta: int) -> str:
    return key_month(month_key(value) + int(delta))


def month_range(start: str, end: str) -> list[str]:
    return [key_month(key) for key in range(month_key(start), month_key(end) + 1)]


def split_for_month(yyyymm: str, cal: dict[str, Any]) -> str:
    key = month_key(yyyymm)
    train0, train1 = cal["train_target_months"]
    cal0, cal1 = cal["calibration_target_months"]
    test0, test1 = cal["test_target_months_reporting_only"]
    if month_key(train0) <= key <= month_key(train1):
        return "train"
    if month_key(cal0) <= key <= month_key(cal1):
        return "calibration"
    if month_key(test0) <= key <= month_key(test1):
        return "test_reporting_only"
    return "outside_contract"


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


def stage4_output_dir(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    return args.output_root / str(cfg["store"]["root_name"]) / str(cfg["store"]["stage4_plan_dir"])


def count_stage2_feature_rows(stage2_root: Path) -> dict[str, Any]:
    feature_rows = read_csv_rows(stage2_root / "feature_definitions.csv")
    enabled = [row for row in feature_rows if str(row.get("enabled", "")).lower() == "true"]
    by_family: dict[str, int] = {}
    for row in enabled:
        family = str(row.get("feature_family", "unknown"))
        by_family[family] = by_family.get(family, 0) + 1
    return {
        "feature_rows": feature_rows,
        "enabled_rows": enabled,
        "enabled_count": len(enabled),
        "total_count": len(feature_rows),
        "enabled_by_family": by_family,
    }


def build_target_month_plan(root: Path, cfg: dict[str, Any], domain_blocks: int) -> list[dict[str, Any]]:
    cal = cfg["calendar"]
    rows: list[dict[str, Any]] = []
    for yyyymm in month_range(cal["target_months"][0], cal["target_months"][1]):
        anchor = shift_month(yyyymm, -3)
        source_start = shift_month(anchor, -int(cal["max_lookback_months_from_anchor"]))
        source_end = anchor
        split = split_for_month(yyyymm, cal)
        label_path = root / "targets" / "monthly" / f"burned_block4_{yyyymm}_uint8.npy"
        rows.append(
            {
                "target_month": yyyymm,
                "split": split,
                "anchor_month": anchor,
                "source_window_start": source_start,
                "source_window_end": source_end,
                "source_window_month_count": int(cal["input_history_window_months"]),
                "source_window_within_contract": (
                    month_key(cal["source_history_months"][0])
                    <= month_key(source_start)
                    <= month_key(source_end)
                    <= month_key(cal["source_history_months"][1])
                ),
                "stage3_label_path": str(label_path),
                "stage3_label_exists": label_path.exists(),
                "planned_parent_feature_path": str(
                    root / "parent_arrays" / "monthly" / f"target_month_{yyyymm}" / "x_parent_features_float32.npy"
                ),
                "planned_feature_manifest_path": str(
                    root / "parent_arrays" / "monthly" / f"target_month_{yyyymm}" / "feature_manifest.json"
                ),
                "planned_row_count": int(domain_blocks),
            }
        )
    return rows


def build_feature_group_plan(cfg: dict[str, Any], stage2_counts: dict[str, Any]) -> list[dict[str, Any]]:
    groups = cfg["feature_groups"]
    rows: list[dict[str, Any]] = []
    family_counts = stage2_counts["enabled_by_family"]
    group_family_patterns = {
        "static_spatial": ["static_spatial"],
        "dynamic_monthly_windows": ["dynamic_monthly/"],
        "lagged_target_block_history": ["lagged_target_block_history"],
        "spatial_neighborhood_context": ["spatial_neighborhood"],
        "region_context": ["region_context"],
    }
    for group_id, group_cfg in groups.items():
        patterns = group_family_patterns.get(group_id, [])
        count = 0
        for family, family_count in family_counts.items():
            if any(family == pattern or family.startswith(pattern) for pattern in patterns):
                count += int(family_count)
        rows.append(
            {
                "feature_group": group_id,
                "enabled": bool(group_cfg.get("enabled", False)),
                "estimated_feature_count_from_stage2": count,
                "build_once": bool(group_cfg.get("build_once", False)),
                "build_per_target_month": bool(group_cfg.get("build_per_target_month", False)),
                "source_schema": str(group_cfg.get("source_schema", "")),
                "output_partition": str(group_cfg.get("output_partition", "")),
                "description": str(group_cfg.get("description", "")).strip(),
            }
        )
    return rows


def build_source_dependency_plan(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    cal = cfg["calendar"]
    target_months = month_range(cal["target_months"][0], cal["target_months"][1])
    rows: list[dict[str, Any]] = []
    for target_month in target_months:
        anchor = shift_month(target_month, -3)
        source_start = shift_month(anchor, -int(cal["max_lookback_months_from_anchor"]))
        for source_name, relative_file, variable, _generated, family in DYNAMIC_SOURCES:
            rows.append(
                {
                    "target_month": target_month,
                    "split": split_for_month(target_month, cal),
                    "anchor_month": anchor,
                    "source_name": source_name,
                    "source_family": family,
                    "relative_file": relative_file,
                    "variable": variable,
                    "required_start_month": source_start,
                    "required_end_month": anchor,
                    "months_required": int(cal["input_history_window_months"]),
                    "within_source_history_contract": (
                        month_key(cal["source_history_months"][0])
                        <= month_key(source_start)
                        <= month_key(anchor)
                        <= month_key(cal["source_history_months"][1])
                    ),
                }
            )
    return rows


def storage_estimate(domain_blocks: int, target_month_count: int, enabled_feature_count: int) -> dict[str, Any]:
    dense_rows = int(domain_blocks) * int(target_month_count)
    dense_bytes = dense_rows * int(enabled_feature_count) * 4
    static_feature_count = 0
    for _source_name, _relative, _variable, categorical in STATIC_SOURCES:
        static_feature_count += 2 if categorical else 4
    static_bytes = int(domain_blocks) * int(static_feature_count) * 4
    return {
        "domain_blocks": int(domain_blocks),
        "target_month_count": int(target_month_count),
        "enabled_feature_count_stage2": int(enabled_feature_count),
        "dense_all_month_feature_rows": int(dense_rows),
        "dense_all_month_feature_bytes_float32": int(dense_bytes),
        "dense_all_month_feature_gib_float32": round(dense_bytes / (1024**3), 2),
        "static_feature_count_estimate": int(static_feature_count),
        "static_feature_bytes_float32": int(static_bytes),
        "static_feature_gib_float32": round(static_bytes / (1024**3), 2),
        "storage_note": (
            "This is an upper-bound dense estimate. Stage 4C should partition by target month, "
            "reuse static arrays, and write manifests/views separately."
        ),
    }


def validate_stage_reports(
    args: argparse.Namespace,
    cfg: dict[str, Any],
    stage2_counts: dict[str, Any],
    stage3_report: dict[str, Any],
    target_rows: list[dict[str, Any]],
    source_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    stage1_report = load_json(args.stage1_root / "stage1_validation_report.json")
    stage2_report = load_json(args.stage2a_root / "stage2_validation_report.json")
    stage3_validation_path = args.stage3_root / "audits" / "stage3_target_domain_validation_report.json"
    cal = cfg["calendar"]
    target_splits = {name: 0 for name in ["train", "calibration", "test_reporting_only", "outside_contract"]}
    for row in target_rows:
        target_splits[str(row["split"])] = target_splits.get(str(row["split"]), 0) + 1
    checks = [
        {
            "name": "stage1_passed",
            "ok": bool(stage1_report.get("ok")),
            "detail": str(args.stage1_root / "stage1_validation_report.json"),
        },
        {
            "name": "stage2a_passed",
            "ok": bool(stage2_report.get("ok")),
            "detail": str(args.stage2a_root / "stage2_validation_report.json"),
        },
        {
            "name": "stage3_passed",
            "ok": bool(stage3_report.get("ok")),
            "detail": str(stage3_validation_path),
        },
        {
            "name": "stage3_target_count_180",
            "ok": int(stage3_report.get("target_month_count", 0)) == 180,
            "detail": f"target_month_count={stage3_report.get('target_month_count')}",
        },
        {
            "name": "stage3_orientation_passed",
            "ok": bool(stage3_report.get("orientation_audit", {}).get("ok")),
            "detail": str(args.stage3_root / "audits" / "stage3_orientation_audit.json"),
        },
        {
            "name": "calendar_matches_stage2",
            "ok": (
                stage2_report.get("calendar_contract", {}).get("target_months") == cal["target_months"]
                and stage2_report.get("calendar_contract", {}).get("source_history_months")
                == cal["source_history_months"]
            ),
            "detail": "Stage 4A calendar equals Stage 2A calendar contract.",
        },
        {
            "name": "target_month_split_counts",
            "ok": target_splits.get("train") == 132
            and target_splits.get("calibration") == 24
            and target_splits.get("test_reporting_only") == 24
            and target_splits.get("outside_contract", 0) == 0,
            "detail": json.dumps(target_splits, sort_keys=True),
        },
        {
            "name": "all_source_windows_within_contract",
            "ok": all(bool(row["source_window_within_contract"]) for row in target_rows)
            and all(bool(row["within_source_history_contract"]) for row in source_rows),
            "detail": f"target_windows={len(target_rows)}, source_dependency_rows={len(source_rows)}",
        },
        {
            "name": "all_stage3_labels_exist",
            "ok": all(bool(row["stage3_label_exists"]) for row in target_rows),
            "detail": f"missing={sum(1 for row in target_rows if not row['stage3_label_exists'])}",
        },
        {
            "name": "feature_definitions_available",
            "ok": int(stage2_counts["enabled_count"]) > 0,
            "detail": f"enabled_feature_definitions={stage2_counts['enabled_count']}",
        },
        {
            "name": "stage4a_no_heavy_writes",
            "ok": True,
            "detail": "Stage 4A writes plan/docs only; parent feature arrays are not built.",
        },
    ]
    return checks


def write_doc(path: Path, report: dict[str, Any], storage: dict[str, Any]) -> Path:
    ensure_dir(path.parent)
    lines = [
        "# Stage 4A Parent Feature Store Plan",
        "",
        f"Generated at UTC: `{report['created_at_utc']}`",
        f"Status: `{'PASS' if report['ok'] else 'FAIL'}`",
        "",
        "## Scope",
        "",
        "Stage 4A defines the canonical parent feature-store build. It does not build heavy arrays.",
        "",
        "## Calendar",
        "",
        "- Target months: `2008-01` through `2022-12`",
        "- Source/history months: `2006-11` through `2022-09`",
        "- Train/drift baseline: `2008-01` through `2018-12`",
        "- Calibration: `2019-01` through `2020-12`",
        "- Test: `2021-01` through `2022-12`, reporting only",
        "",
        "## Feature Groups",
        "",
        "- Static spatial block features",
        "- Dynamic monthly window features",
        "- Lagged burn-history block features",
        "- Spatial neighborhood context features",
        "- Region and pyroregion context features",
        "",
        "## Storage Estimate",
        "",
        f"- Domain blocks: `{storage['domain_blocks']:,}`",
        f"- Target months: `{storage['target_month_count']}`",
        f"- Enabled Stage 2 features: `{storage['enabled_feature_count_stage2']}`",
        f"- Dense upper-bound size: `{storage['dense_all_month_feature_gib_float32']} GiB`",
        "",
        "## Validation Checks",
        "",
    ]
    for check in report["checks"]:
        lines.append(f"- `{'OK' if check['ok'] else 'FAIL'}` {check['name']}: {check['detail']}")
    lines.extend(["", "## Outputs", ""])
    for key, value in report["outputs"].items():
        lines.append(f"- `{key}`: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run() -> int:
    args = parse_args()
    if args.execute_parent_feature_build:
        print("REFUSING STAGE 4 PARENT FEATURE BUILD")
        print("Stage 4A is plan-only. Actual parent feature arrays belong to Stage 4C after explicit approval.")
        print("Do not rebuild Stage 4/5 heavy arrays without asking the user first.")
        return 3

    cfg = load_yaml(args.config_dir / "stage4_parent_feature_store.yaml")
    stage2_counts = count_stage2_feature_rows(args.stage2a_root)
    stage3_report = load_json(args.stage3_root / "audits" / "stage3_target_domain_validation_report.json")
    domain_blocks = int(stage3_report.get("domain_blocks", 0))
    target_rows = build_target_month_plan(args.stage3_root, cfg, domain_blocks)
    feature_group_rows = build_feature_group_plan(cfg, stage2_counts)
    source_dependency_rows = build_source_dependency_plan(cfg)
    storage = storage_estimate(domain_blocks, len(target_rows), int(stage2_counts["enabled_count"]))
    checks = validate_stage_reports(args, cfg, stage2_counts, stage3_report, target_rows, source_dependency_rows)
    ok = all(bool(check["ok"]) for check in checks)

    output_dir = stage4_output_dir(args, cfg)
    ensure_dir(output_dir)
    paths = {
        "plan_json": output_dir / "stage4a_parent_feature_store_plan.json",
        "target_month_plan_csv": output_dir / "stage4a_target_month_feature_plan.csv",
        "feature_group_plan_csv": output_dir / "stage4a_feature_group_plan.csv",
        "source_dependency_plan_csv": output_dir / "stage4a_source_dependency_plan.csv",
        "storage_estimate_json": output_dir / "stage4a_storage_estimate.json",
        "validation_report_json": output_dir / "stage4a_validation_report.json",
        "reproducibility_stamp_json": output_dir / "stage4a_reproducibility_stamp.json",
        "doc": REPO_ROOT / "docs" / "stage4_parent_feature_store_contract.md",
    }
    write_csv(
        paths["target_month_plan_csv"],
        target_rows,
        [
            "target_month",
            "split",
            "anchor_month",
            "source_window_start",
            "source_window_end",
            "source_window_month_count",
            "source_window_within_contract",
            "stage3_label_path",
            "stage3_label_exists",
            "planned_parent_feature_path",
            "planned_feature_manifest_path",
            "planned_row_count",
        ],
    )
    write_csv(
        paths["feature_group_plan_csv"],
        feature_group_rows,
        [
            "feature_group",
            "enabled",
            "estimated_feature_count_from_stage2",
            "build_once",
            "build_per_target_month",
            "source_schema",
            "output_partition",
            "description",
        ],
    )
    write_csv(
        paths["source_dependency_plan_csv"],
        source_dependency_rows,
        [
            "target_month",
            "split",
            "anchor_month",
            "source_name",
            "source_family",
            "relative_file",
            "variable",
            "required_start_month",
            "required_end_month",
            "months_required",
            "within_source_history_contract",
        ],
    )
    write_json(paths["storage_estimate_json"], storage)
    plan = {
        "stage": "stage4a_canonical_parent_feature_store_plan",
        "created_at_utc": iso_now(),
        "ok": ok,
        "config": cfg,
        "stage1_root": str(args.stage1_root),
        "stage2a_root": str(args.stage2a_root),
        "stage3_root": str(args.stage3_root),
        "target_month_count": len(target_rows),
        "source_dependency_row_count": len(source_dependency_rows),
        "feature_group_count": len(feature_group_rows),
        "storage_estimate": storage,
        "hard_rule": "Stage 4A is plan-only. Do not build parent feature arrays here.",
    }
    write_json(paths["plan_json"], plan)
    report = {
        "stage": "stage4a_canonical_parent_feature_store_plan",
        "created_at_utc": iso_now(),
        "ok": ok,
        "output_dir": str(output_dir),
        "checks": checks,
        "row_counts": {
            "target_month_plan_rows": len(target_rows),
            "feature_group_plan_rows": len(feature_group_rows),
            "source_dependency_plan_rows": len(source_dependency_rows),
            "enabled_stage2_feature_rows": int(stage2_counts["enabled_count"]),
        },
        "storage_estimate": storage,
        "outputs": {key: str(value) for key, value in paths.items()},
        "no_heavy_arrays_built": True,
    }
    write_json(paths["validation_report_json"], report)
    write_json(
        paths["reproducibility_stamp_json"],
        {
            "created_at_utc": iso_now(),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version,
            "repo_root": str(REPO_ROOT),
            "git_commit": git_commit(),
            "command": " ".join(sys.argv),
        },
    )
    if args.write_doc:
        write_doc(paths["doc"], report, storage)

    if args.print_summary:
        print("Stage 4A Parent Feature Store Plan")
        print("----------------------------------")
        print(f"OK: {ok}")
        print(f"Output dir: {output_dir}")
        print(f"Target months: {len(target_rows)}")
        print(f"Source dependency rows: {len(source_dependency_rows)}")
        print(f"Enabled Stage 2 features: {stage2_counts['enabled_count']}")
        print(f"Dense upper-bound estimate: {storage['dense_all_month_feature_gib_float32']} GiB")
        for check in checks:
            print(f"  [{'OK' if check['ok'] else 'FAIL'}] {check['name']}: {check['detail']}")
        print(f"Validation report: {paths['validation_report_json']}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(run())
