#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SCRIPT_ROOT))

from train_month_region_specialist import (  # noqa: E402
    average_precision,
    build_model,
    feature_paths,
    fixed_threshold_metrics,
    import_torch,
    resolve_view,
    roc_auc,
)
from wildfire_pipeline.io_utils import atomic_save_npz, atomic_write_csv, atomic_write_json, ensure_dir  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 7B fixed test scorer. Scores test_reporting_only rows from "
            "fixed Stage 6F checkpoints after Stage 7A policy is frozen."
        )
    )
    parser.add_argument("--stage7b-config", type=Path, default=PROJECT_ROOT / "configs" / "stage7b_august_fixed_test_reporting.yaml")
    parser.add_argument(
        "--parent-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "canonical_monthly_feature_store_v2",
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--month", default=None)
    parser.add_argument("--regions", nargs="+", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--execute-scoring", action="store_true")
    parser.add_argument("--write-doc", action="store_true")
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args()


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return payload


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_commit() -> str | None:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return None


def output_root(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    if args.output_root is not None:
        return args.output_root
    return args.parent_root / str(cfg["scoring"]["output_dir"])


def selected_month(args: argparse.Namespace, cfg: dict[str, Any]) -> str:
    return str(args.month or cfg["default_scope"]["month"]).lower()


def selected_regions(args: argparse.Namespace, cfg: dict[str, Any]) -> list[str]:
    source = args.regions if args.regions is not None else cfg["default_scope"]["regions"]
    return [str(region).upper() for region in source]


def selected_split(args: argparse.Namespace, cfg: dict[str, Any]) -> str:
    split = str(args.split or cfg["default_scope"]["scoring_split"])
    if split != "test_reporting_only":
        raise ValueError("Stage 7B scoring is fixed test reporting only. Refusing other split.")
    return split


def validate_stage7a_frozen(parent: Path, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    report_path = parent / str(cfg["parent_store"]["stage7a_policy_report"])
    policy_path = parent / str(cfg["parent_store"]["stage7a_selected_policy_yaml"])
    audit_path = parent / str(cfg["parent_store"]["stage7a_no_test_selection_audit"])
    for name, path in [
        ("stage7a_policy_report", report_path),
        ("stage7a_selected_policy_yaml", policy_path),
        ("stage7a_no_test_selection_audit", audit_path),
    ]:
        checks.append({"name": f"{name}_exists", "ok": path.exists(), "detail": str(path)})
        if not path.exists():
            errors.append(f"Missing {name}: {path}")
    if report_path.exists():
        report = read_json(report_path)
        summary = report.get("summary", {}) if isinstance(report.get("summary"), dict) else {}
        checks.extend(
            [
                {"name": "stage7a_report_ok", "ok": bool(report.get("ok")), "detail": str(report.get("ok"))},
                {
                    "name": "stage7a_test_labels_not_used_for_selection",
                    "ok": not bool(summary.get("test_labels_used_for_selection")),
                    "detail": str(summary.get("test_labels_used_for_selection")),
                },
            ]
        )
        if not report.get("ok"):
            errors.append(f"Stage 7A policy report is not ok: {report_path}")
        if summary.get("test_labels_used_for_selection"):
            errors.append("Stage 7A report indicates test labels were used for selection.")
    if audit_path.exists():
        audit = read_json(audit_path)
        checks.append({"name": "stage7a_no_test_selection_audit_passed", "ok": bool(audit.get("passed")), "detail": str(audit.get("passed"))})
        if not audit.get("passed"):
            errors.append(f"Stage 7A no-test-selection audit failed: {audit_path}")
    return checks, errors


def artifact_paths(parent: Path, cfg: dict[str, Any], month: str, region: str) -> dict[str, Path]:
    root = parent / str(cfg["parent_store"]["stage6f_artifacts_root"]) / month / region
    return {
        "root": root,
        "checkpoint": root / "checkpoints" / "model.pt",
        "standardizer": root / "checkpoints" / "standardizer.npz",
        "manifest": root / "training_manifest.json",
    }


def load_model(checkpoint_path: Path, device: Any) -> tuple[Any, dict[str, Any]]:
    torch, nn, _ = import_torch()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_cfg = checkpoint["model_config"]
    model = build_model(
        torch,
        nn,
        input_dim=int(model_cfg["input_feature_count"]),
        hidden_width=int(model_cfg["hidden_width"]),
        hidden_layers=int(model_cfg["hidden_layers"]),
        dropout=float(model_cfg["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, model_cfg


def score_region(
    *,
    cfg: dict[str, Any],
    parent_root: Path,
    output_root_path: Path,
    month: str,
    region: str,
    split: str,
) -> dict[str, Any]:
    torch, _, _ = import_torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = artifact_paths(parent_root, cfg, month, region)
    for name in ["checkpoint", "standardizer", "manifest"]:
        if not paths[name].exists():
            raise FileNotFoundError(f"Missing {name} for {month}/{region}: {paths[name]}")
    model, model_cfg = load_model(paths["checkpoint"], device)
    standardizer = np.load(paths["standardizer"], allow_pickle=False)
    mean = np.asarray(standardizer["mean"], dtype=np.float32)
    scale = np.asarray(standardizer["scale"], dtype=np.float32)
    view = resolve_view(parent_root, month, region, split)
    batch_size = int(cfg["scoring"]["batch_size"])

    row_chunks: list[np.ndarray] = []
    month_chunks: list[np.ndarray] = []
    score_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    target_month_map = {str(i): target_month for i, target_month in enumerate(view.target_months)}

    with torch.no_grad():
        for month_index, target_month in enumerate(view.target_months):
            static_path, monthly_path, label_path = feature_paths(view, target_month)
            x_static = np.load(static_path, mmap_mode="r", allow_pickle=False)
            x_monthly = np.load(monthly_path, mmap_mode="r", allow_pickle=False)
            y_all = np.load(label_path, mmap_mode="r", allow_pickle=False)
            row_ids = np.asarray(view.row_index, dtype=np.uint32)
            for start in range(0, row_ids.size, batch_size):
                ids = row_ids[start : start + batch_size].astype(np.int64, copy=False)
                xs = np.asarray(x_static[ids], dtype=np.float32)
                xm = np.asarray(x_monthly[ids], dtype=np.float32)
                x_np = np.concatenate([xs, xm], axis=1)
                x_np = (x_np - mean) / scale
                x = torch.from_numpy(np.ascontiguousarray(x_np)).to(device, non_blocking=True)
                logits = model(x)
                scores = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32)
                labels = np.asarray(y_all[ids], dtype=np.uint8)
                row_chunks.append(ids.astype(np.uint32, copy=False))
                month_chunks.append(np.full(ids.shape[0], month_index, dtype=np.uint16))
                score_chunks.append(scores)
                label_chunks.append(labels)

    row_id = np.concatenate(row_chunks) if row_chunks else np.array([], dtype=np.uint32)
    target_month_index = np.concatenate(month_chunks) if month_chunks else np.array([], dtype=np.uint16)
    score = np.concatenate(score_chunks) if score_chunks else np.array([], dtype=np.float32)
    label = np.concatenate(label_chunks) if label_chunks else np.array([], dtype=np.uint8)

    score_root = ensure_dir(output_root_path / str(cfg["scoring"]["scores_subdir"]) / month / region)
    npz_path = score_root / str(cfg["scoring"]["score_npz_name"])
    map_path = score_root / str(cfg["scoring"]["target_month_map_name"])
    atomic_save_npz(npz_path, row_id=row_id, target_month_index=target_month_index, score=score, label=label)
    atomic_write_json(map_path, target_month_map)

    metrics = fixed_threshold_metrics(label, score, threshold=0.5)
    metrics_row = {
        "month": month,
        "region": region,
        "split": split,
        "rows": int(label.size),
        "positives": int(label.sum()),
        "score_min": float(score.min()) if score.size else None,
        "score_max": float(score.max()) if score.size else None,
        "score_mean": float(score.mean()) if score.size else None,
        "auprc": average_precision(label, score) if score.size else None,
        "auroc": roc_auc(label, score) if score.size else None,
        **metrics,
    }
    return {
        "month": month,
        "region": region,
        "split": split,
        "device": str(device),
        "rows": int(label.size),
        "positives": int(label.sum()),
        "checkpoint": str(paths["checkpoint"]),
        "standardizer": str(paths["standardizer"]),
        "score_npz": str(npz_path),
        "target_month_map": str(map_path),
        "model_input_feature_count": int(model_cfg["input_feature_count"]),
        "metrics": metrics_row,
    }


def write_doc(path: Path, validation: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    lines = [
        "# Stage 7B August Fixed Test Reporting Report",
        "",
        f"Generated at UTC: `{validation['created_at_utc']}`",
        "",
        "## Test Scoring",
        "",
        "Stage 7B scoring loads fixed Stage 6F checkpoints and writes test_reporting_only score files.",
        "It does not train models, rebuild features, or select policies.",
        "",
        f"Scoring status: `{'PASS' if validation['ok'] else 'FAIL'}`",
        f"Regions scored: `{validation['summary']['regions_scored']}`",
        f"Output root: `{validation['outputs']['output_root']}`",
    ]
    if validation["errors"]:
        lines.extend(["", "## Errors", ""])
        for error in validation["errors"]:
            lines.append(f"- {error}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    cfg = read_yaml(args.stage7b_config)
    month = str(args.month or cfg["default_scope"]["month"]).lower()
    regions = [str(r).upper() for r in (args.regions if args.regions is not None else cfg["default_scope"]["regions"])]
    split = selected_split(args, cfg)
    out_root = ensure_dir(output_root(args, cfg))

    checks, errors = validate_stage7a_frozen(args.parent_root, cfg)
    checks.extend(
        [
            {"name": "no_training", "ok": True, "detail": "Scores existing checkpoints only."},
            {"name": "no_feature_rebuild", "ok": True, "detail": "Reads Stage 5C views and Stage 4C arrays only."},
            {"name": "no_policy_selection", "ok": True, "detail": "Policy application is separate and fixed."},
            {"name": "test_reporting_only", "ok": split == "test_reporting_only", "detail": split},
        ]
    )

    inventory_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    if args.execute_scoring and not errors:
        for region in regions:
            try:
                result = score_region(cfg=cfg, parent_root=args.parent_root, output_root_path=out_root, month=month, region=region, split=split)
                metric_rows.append(result.pop("metrics"))
                inventory_rows.append(result)
            except Exception as exc:
                errors.append(f"{month}/{region} test scoring failed: {exc}")
    else:
        for region in regions:
            paths = artifact_paths(args.parent_root, cfg, month, region)
            score_root = out_root / str(cfg["scoring"]["scores_subdir"]) / month / region
            inventory_rows.append(
                {
                    "month": month,
                    "region": region,
                    "split": split,
                    "checkpoint": str(paths["checkpoint"]),
                    "standardizer": str(paths["standardizer"]),
                    "score_npz": str(score_root / str(cfg["scoring"]["score_npz_name"])),
                    "target_month_map": str(score_root / str(cfg["scoring"]["target_month_map_name"])),
                    "planned_only": True,
                }
            )

    inventory_df = pd.DataFrame(inventory_rows)
    metrics_df = pd.DataFrame(metric_rows)
    outputs = {
        "output_root": str(out_root),
        "score_inventory_csv": str(out_root / cfg["scoring"]["score_inventory_csv"]),
        "score_metrics_csv": str(out_root / cfg["scoring"]["score_metrics_csv"]),
        "validation_report_json": str(out_root / cfg["scoring"]["validation_report_json"]),
        "reproducibility_stamp_json": str(out_root / cfg["scoring"]["reproducibility_stamp_json"]),
    }
    if args.write_doc:
        outputs["doc"] = str(PROJECT_ROOT / cfg["output"]["docs_file"])
    atomic_write_csv(inventory_df, out_root / cfg["scoring"]["score_inventory_csv"])
    atomic_write_csv(metrics_df, out_root / cfg["scoring"]["score_metrics_csv"])

    stamp = {
        "stage": "stage7b_august_test_scoring",
        "created_at_utc": iso_now(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "git_commit": git_commit(),
        "command": " ".join(sys.argv),
        "project_root": str(PROJECT_ROOT),
        "parent_root": str(args.parent_root),
        "output_root": str(out_root),
        "split": split,
        "no_training": True,
        "no_feature_rebuild": True,
        "no_policy_selection": True,
        "test_labels_used_only_for_fixed_reporting": True,
    }
    atomic_write_json(out_root / cfg["scoring"]["reproducibility_stamp_json"], stamp)

    validation = {
        "ok": len(errors) == 0,
        "created_at_utc": iso_now(),
        "checks": checks,
        "errors": errors,
        "summary": {
            "month": month,
            "regions": regions,
            "split": split,
            "execute_scoring": bool(args.execute_scoring),
            "regions_scored": len(metric_rows),
            "no_training": True,
            "no_feature_rebuild": True,
            "no_policy_selection": True,
            "test_labels_used_only_for_fixed_reporting": True,
        },
        "outputs": outputs,
    }
    atomic_write_json(out_root / cfg["scoring"]["validation_report_json"], validation)
    if args.write_doc:
        write_doc(PROJECT_ROOT / cfg["output"]["docs_file"], validation)

    if args.print_summary:
        print("Stage 7B Test Scoring")
        print("---------------------")
        print(f"Status: {'PASS' if validation['ok'] else 'FAIL'}")
        print(f"Mode: {'execute-scoring' if args.execute_scoring else 'dry-run'}")
        print(f"Month/split: {month}/{split}")
        print(f"Regions: {' '.join(regions)}")
        print(f"Regions scored: {len(metric_rows)}")
        print(f"Output root: {out_root}")
        if not metrics_df.empty:
            print("Score metrics:")
            for row in metrics_df.sort_values(["region"]).to_dict("records"):
                print(
                    f"  {row['region']}: rows={row['rows']} positives={row['positives']} "
                    f"auprc={row['auprc']} auroc={row['auroc']}"
                )
        if errors:
            print("Errors:")
            for error in errors:
                print(f"  - {error}")
    return 0 if validation["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
