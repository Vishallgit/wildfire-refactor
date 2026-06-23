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
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir  # noqa: E402


REGION_IDS = {"R1": 1, "R2": 2, "R3": 3, "R4": 4, "R5": 5, "R6": 6, "R7": 7}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 8A August final visual review. Renders ground truth, raw "
            "probability, frozen selected policy alerts, and R1-R7 region masks "
            "from fixed Stage 7 scores. No training, feature rebuild, or policy "
            "selection happens here."
        )
    )
    parser.add_argument("--stage8a-config", type=Path, default=PROJECT_ROOT / "configs" / "stage8a_august_final_plots.yaml")
    parser.add_argument(
        "--parent-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "canonical_monthly_feature_store_v2",
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--month", default=None)
    parser.add_argument("--years", nargs="+", type=int, default=None)
    parser.add_argument("--regions", nargs="+", default=None)
    parser.add_argument("--execute-plots", action="store_true")
    parser.add_argument("--write-doc", action="store_true")
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args()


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


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return payload


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def selected_month(args: argparse.Namespace, cfg: dict[str, Any]) -> str:
    return str(args.month or cfg["default_scope"]["month"]).lower()


def selected_years(args: argparse.Namespace, cfg: dict[str, Any]) -> list[int]:
    return [int(y) for y in (args.years if args.years is not None else cfg["default_scope"]["years"])]


def selected_regions(args: argparse.Namespace, cfg: dict[str, Any]) -> list[str]:
    source = args.regions if args.regions is not None else cfg["default_scope"]["regions"]
    regions = [str(region).upper() for region in source]
    invalid = [region for region in regions if region not in REGION_IDS]
    if invalid:
        raise ValueError(f"Unknown regions: {invalid}; expected R1-R7")
    return regions


def stage_output_root(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    if args.output_root is not None:
        return args.output_root
    return args.parent_root / str(cfg["plotting"]["output_dir"])


def npy_required(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def score_root_for_year(parent_root: Path, cfg: dict[str, Any], year: int) -> tuple[str, Path, str]:
    calibration_years = {int(y) for y in cfg["default_scope"]["calibration_years"]}
    test_years = {int(y) for y in cfg["default_scope"]["test_years"]}
    if year in calibration_years:
        return (
            "calibration",
            parent_root / str(cfg["parent_store"]["stage7a_score_root"]),
            str(cfg["score_inputs"]["calibration_score_npz_name"]),
        )
    if year in test_years:
        return (
            "test_reporting_only",
            parent_root / str(cfg["parent_store"]["stage7b_score_root"]),
            str(cfg["score_inputs"]["test_score_npz_name"]),
        )
    raise ValueError(f"Year {year} is outside configured calibration/test visual scope")


def score_paths(parent_root: Path, cfg: dict[str, Any], year: int, month: str, region: str) -> tuple[str, Path, Path]:
    split, root, npz_name = score_root_for_year(parent_root, cfg, int(year))
    score_dir = root / str(cfg["score_inputs"]["scores_subdir"]) / month / region
    return split, score_dir / npz_name, score_dir / str(cfg["score_inputs"]["target_month_map_name"])


def validate_inputs(
    parent_root: Path,
    cfg: dict[str, Any],
    month: str,
    years: list[int],
    regions: list[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    required_files = {
        "domain_mask": parent_root / str(cfg["parent_store"]["domain_mask"]),
        "region_mask": parent_root / str(cfg["parent_store"]["region_mask"]),
        "frozen_policy_yaml": parent_root / str(cfg["parent_store"]["frozen_policy_yaml"]),
        "stage7a_no_test_selection_audit": parent_root / str(cfg["parent_store"]["stage7a_no_test_selection_audit"]),
        "stage7b_no_test_selection_audit": parent_root / str(cfg["parent_store"]["stage7b_no_test_selection_audit"]),
    }
    for name, path in required_files.items():
        ok = path.exists()
        checks.append({"name": f"{name}_exists", "ok": ok, "detail": str(path)})
        if not ok:
            errors.append(f"Missing required {name}: {path}")
    for year in years:
        for region in regions:
            split, npz_path, month_map_path = score_paths(parent_root, cfg, year, month, region)
            checks.append({"name": f"{year}_{region}_{split}_score_npz_exists", "ok": npz_path.exists(), "detail": str(npz_path)})
            checks.append({"name": f"{year}_{region}_{split}_month_map_exists", "ok": month_map_path.exists(), "detail": str(month_map_path)})
            if not npz_path.exists():
                errors.append(f"Missing score file for {year}/{region}: {npz_path}")
            if not month_map_path.exists():
                errors.append(f"Missing target month map for {year}/{region}: {month_map_path}")
    checks.extend(
        [
            {"name": "no_training", "ok": True, "detail": "Stage 8A reads fixed score files only."},
            {"name": "no_feature_rebuild", "ok": True, "detail": "Stage 8A never touches Stage 3/4/5 feature builders."},
            {"name": "no_policy_selection", "ok": True, "detail": "Stage 8A applies the frozen Stage 7A policy only."},
            {"name": "test_labels_not_used_for_selection", "ok": True, "detail": "Test labels are used only for fixed visual reporting."},
        ]
    )
    return checks, errors


def load_policy(policy_path: Path) -> dict[str, Any]:
    policy = read_yaml(policy_path)
    regions = policy.get("regions", {})
    if not isinstance(regions, dict):
        raise ValueError(f"Frozen policy missing regions mapping: {policy_path}")
    return policy


def load_scores(npz_path: Path) -> dict[str, np.ndarray]:
    payload = np.load(npz_path, allow_pickle=False)
    required = {"row_id", "target_month_index", "score", "label"}
    missing = sorted(required - set(payload.files))
    if missing:
        raise ValueError(f"{npz_path} missing required score arrays: {missing}")
    return {
        "row_id": np.asarray(payload["row_id"], dtype=np.uint32),
        "target_month_index": np.asarray(payload["target_month_index"], dtype=np.uint16),
        "score": np.asarray(payload["score"], dtype=np.float32),
        "label": np.asarray(payload["label"], dtype=np.uint8),
    }


def month_index_for_target(month_map_path: Path, target_month: str) -> int:
    payload = read_json(month_map_path)
    mapping = {str(key): str(value) for key, value in dict(payload).items()}
    for key, value in mapping.items():
        if value == target_month:
            return int(key)
    raise KeyError(f"Target month {target_month} not found in {month_map_path}: {mapping}")


def select_top_k_per_month(score: np.ndarray, target_month_index: np.ndarray, top_k: int) -> np.ndarray:
    selected = np.zeros(score.shape[0], dtype=bool)
    if int(top_k) <= 0:
        return selected
    for month_index in np.unique(target_month_index):
        idx = np.flatnonzero(target_month_index == month_index)
        if idx.size == 0:
            continue
        k = min(int(top_k), int(idx.size))
        local = idx[np.argpartition(score[idx], -k)[-k:]]
        selected[local] = True
    return selected


def apply_frozen_region_policy(scores: dict[str, np.ndarray], policy: dict[str, Any]) -> np.ndarray:
    score = scores["score"]
    policy_type = str(policy["policy_type"])
    threshold = policy.get("threshold")
    top_k = policy.get("top_k_per_target_month")
    if policy_type == "no_alert":
        return np.zeros(score.shape[0], dtype=bool)
    if policy_type == "threshold":
        if threshold is None:
            raise ValueError("threshold policy requires threshold")
        return score >= float(threshold)
    if policy_type == "top_k_per_target_month":
        return select_top_k_per_month(score, scores["target_month_index"], int(top_k or 0))
    if policy_type == "threshold_or_top_k_per_target_month":
        if threshold is None:
            raise ValueError("hybrid policy requires threshold")
        return (score >= float(threshold)) | select_top_k_per_month(scores["score"], scores["target_month_index"], int(top_k or 0))
    raise ValueError(f"Unknown frozen policy_type: {policy_type}")


def compute_metric(label: np.ndarray, selected: np.ndarray) -> dict[str, Any]:
    label_bool = np.asarray(label, dtype=bool)
    selected_bool = np.asarray(selected, dtype=bool)
    tp = int(np.count_nonzero(label_bool & selected_bool))
    fp = int(np.count_nonzero(~label_bool & selected_bool))
    fn = int(np.count_nonzero(label_bool & ~selected_bool))
    alerts = int(np.count_nonzero(selected_bool))
    positives = int(np.count_nonzero(label_bool))
    precision = tp / alerts if alerts else 0.0
    recall = tp / positives if positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "positives": positives,
        "alerts": alerts,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "full_domain_recall": recall,
    }


def display_flip_required(region: np.ndarray, domain: np.ndarray) -> dict[str, Any]:
    mask_r1 = (region == 1) & (domain > 0)
    mask_r7 = (region == 7) & (domain > 0)
    if not np.any(mask_r1) or not np.any(mask_r7):
        return {
            "ok": False,
            "flipud_for_display": False,
            "reason": "R1 or R7 missing from region mask.",
            "r1_mean_row": None,
            "r7_mean_row": None,
        }
    r1_rows, _ = np.where(mask_r1)
    r7_rows, _ = np.where(mask_r7)
    r1_mean = float(r1_rows.mean())
    r7_mean = float(r7_rows.mean())
    flip = r1_mean > r7_mean
    return {
        "ok": True,
        "flipud_for_display": bool(flip),
        "reason": "R1 must display above R7 with origin='upper'.",
        "r1_mean_row": r1_mean,
        "r7_mean_row": r7_mean,
        "plot_origin": "upper",
    }


def maybe_flip(arr: np.ndarray, flip: bool) -> np.ndarray:
    return np.flipud(arr) if flip else arr


def hex_to_rgb01(color: str) -> tuple[float, float, float]:
    color = color.lstrip("#")
    return tuple(int(color[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def build_region_rgb(region: np.ndarray, domain: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    colors = cfg["plotting"]["region_colors"]
    ocean = hex_to_rgb01(cfg["plotting"]["ocean_color"])
    land = hex_to_rgb01(cfg["plotting"]["land_zero_color"])
    rgb = np.zeros(region.shape + (3,), dtype=np.float32)
    rgb[:, :] = ocean
    rgb[domain > 0] = land
    for region_name, region_id in REGION_IDS.items():
        rgb[(region == region_id) & (domain > 0)] = hex_to_rgb01(str(colors[region_name]))
    return rgb


def build_land_rgb(domain: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    ocean = hex_to_rgb01(cfg["plotting"]["ocean_color"])
    land = hex_to_rgb01(cfg["plotting"]["land_zero_color"])
    rgb = np.zeros(domain.shape + (3,), dtype=np.float32)
    rgb[:, :] = ocean
    rgb[domain > 0] = land
    return rgb


def add_fire_alert_overlays(ax: Any, label: np.ndarray | None, selected: np.ndarray | None, cfg: dict[str, Any]) -> None:
    import matplotlib.colors as mcolors

    if label is not None:
        label_mask = np.ma.masked_where(label <= 0, label)
        gt_cmap = mcolors.ListedColormap([str(cfg["plotting"]["ground_truth_color"])])
        gt_cmap.set_bad((0, 0, 0, 0))
        ax.imshow(label_mask, cmap=gt_cmap, interpolation="nearest", origin="upper", vmin=1, vmax=1)
    if selected is not None:
        selected_mask = np.ma.masked_where(selected <= 0, selected)
        alert_cmap = mcolors.ListedColormap([str(cfg["plotting"]["selected_alert_color"])])
        alert_cmap.set_bad((0, 0, 0, 0))
        ax.imshow(selected_mask, cmap=alert_cmap, interpolation="nearest", origin="upper", vmin=1, vmax=1)


def add_region_labels(ax: Any, region: np.ndarray, domain: np.ndarray, cfg: dict[str, Any]) -> None:
    for region_name, region_id in REGION_IDS.items():
        mask = (region == region_id) & (domain > 0)
        if not np.any(mask):
            continue
        ys, xs = np.where(mask)
        ax.text(
            float(np.median(xs)),
            float(np.median(ys)),
            region_name,
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            color="#222222",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#666666", "alpha": 0.86},
        )


def render_per_year_plot(
    output_path: Path,
    year: int,
    month_name: str,
    domain: np.ndarray,
    region: np.ndarray,
    label: np.ndarray,
    score: np.ndarray,
    selected: np.ndarray,
    cfg: dict[str, Any],
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    ensure_dir(output_path.parent)
    dpi = int(cfg["plotting"]["figure_dpi"])
    fig, axes = plt.subplots(1, 4, figsize=(21, 5.6), dpi=dpi)
    fig.patch.set_facecolor("white")

    region_rgb = build_region_rgb(region, domain, cfg)
    land_rgb = build_land_rgb(domain, cfg)
    score_display = np.asarray(score, dtype=np.float32)
    score_display = np.where(domain > 0, np.nan_to_num(score_display, nan=0.0, posinf=1.0, neginf=0.0), np.nan)
    score_masked = np.ma.masked_where((domain <= 0) | (score_display <= 0), score_display)

    axes[0].imshow(region_rgb, interpolation="nearest", origin="upper")
    add_fire_alert_overlays(axes[0], label=label, selected=None, cfg=cfg)
    add_region_labels(axes[0], region, domain, cfg)
    axes[0].set_title("Ground Truth", fontsize=15, fontweight="bold")

    axes[1].imshow(land_rgb, interpolation="nearest", origin="upper")
    prob = axes[1].imshow(
        score_masked,
        interpolation="nearest",
        origin="upper",
        cmap=str(cfg["plotting"]["probability_cmap"]),
        vmin=0.0,
        vmax=1.0,
    )
    axes[1].set_title("Raw Probability", fontsize=15, fontweight="bold")
    colorbar = fig.colorbar(prob, ax=axes[1], fraction=0.046, pad=0.02)
    colorbar.set_ticks([0.0, 0.5, 1.0])
    colorbar.ax.set_title("High", fontsize=9, fontweight="bold")

    axes[2].imshow(region_rgb, interpolation="nearest", origin="upper")
    add_fire_alert_overlays(axes[2], label=None, selected=selected, cfg=cfg)
    add_region_labels(axes[2], region, domain, cfg)
    axes[2].set_title("Frozen August Policy", fontsize=15, fontweight="bold")

    axes[3].imshow(region_rgb, interpolation="nearest", origin="upper")
    add_region_labels(axes[3], region, domain, cfg)
    axes[3].set_title("R1-R7 Region Mask", fontsize=15, fontweight="bold")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor(str(cfg["plotting"]["ocean_color"]))

    handles = [
        mpatches.Patch(color=str(cfg["plotting"]["region_colors"][region_name]), label=str(cfg["plotting"]["region_names"][region_name]))
        for region_name in REGION_IDS
    ]
    handles.extend(
        [
            mpatches.Patch(color=str(cfg["plotting"]["ground_truth_color"]), label="Ground-truth fire"),
            mpatches.Patch(color=str(cfg["plotting"]["selected_alert_color"]), label="Selected alert"),
        ]
    )
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=True, fontsize=8)
    fig.suptitle(f"{month_name} {year}", fontsize=20, fontweight="bold")
    fig.tight_layout(rect=[0, 0.09, 1, 0.93])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def render_contact_sheet(
    output_path: Path,
    years: list[int],
    month_name: str,
    domain: np.ndarray,
    region: np.ndarray,
    maps_by_year: dict[int, dict[str, np.ndarray]],
    cfg: dict[str, Any],
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    ensure_dir(output_path.parent)
    dpi = int(cfg["plotting"]["figure_dpi"])
    fig, axes = plt.subplots(len(years), 4, figsize=(21, 4.7 * len(years)), dpi=dpi)
    fig.patch.set_facecolor("white")
    axes_2d = np.asarray(axes).reshape(len(years), 4)
    region_rgb = build_region_rgb(region, domain, cfg)
    land_rgb = build_land_rgb(domain, cfg)

    for row_idx, year in enumerate(years):
        row = maps_by_year[year]
        label = row["label"]
        score_display = np.where(
            domain > 0,
            np.nan_to_num(row["score"].astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0),
            np.nan,
        )
        score_masked = np.ma.masked_where((domain <= 0) | (score_display <= 0), score_display)
        selected = row["selected"]

        panels = axes_2d[row_idx]
        panels[0].imshow(region_rgb, interpolation="nearest", origin="upper")
        add_fire_alert_overlays(panels[0], label=label, selected=None, cfg=cfg)
        add_region_labels(panels[0], region, domain, cfg)
        panels[0].set_title(f"{month_name} {year} Ground Truth", fontsize=12, fontweight="bold")

        panels[1].imshow(land_rgb, interpolation="nearest", origin="upper")
        panels[1].imshow(
            score_masked,
            interpolation="nearest",
            origin="upper",
            cmap=str(cfg["plotting"]["probability_cmap"]),
            vmin=0.0,
            vmax=1.0,
        )
        panels[1].set_title("Raw Probability", fontsize=12, fontweight="bold")

        panels[2].imshow(region_rgb, interpolation="nearest", origin="upper")
        add_fire_alert_overlays(panels[2], label=None, selected=selected, cfg=cfg)
        add_region_labels(panels[2], region, domain, cfg)
        panels[2].set_title("Frozen August Policy", fontsize=12, fontweight="bold")

        panels[3].imshow(region_rgb, interpolation="nearest", origin="upper")
        add_region_labels(panels[3], region, domain, cfg)
        panels[3].set_title("R1-R7 Region Mask", fontsize=12, fontweight="bold")

        for ax in panels:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor(str(cfg["plotting"]["ocean_color"]))

    handles = [
        mpatches.Patch(color=str(cfg["plotting"]["region_colors"][region_name]), label=str(cfg["plotting"]["region_names"][region_name]))
        for region_name in REGION_IDS
    ]
    handles.extend(
        [
            mpatches.Patch(color=str(cfg["plotting"]["ground_truth_color"]), label="Ground-truth fire"),
            mpatches.Patch(color=str(cfg["plotting"]["selected_alert_color"]), label="Selected alert"),
        ]
    )
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=True, fontsize=8)
    fig.suptitle(f"Stage 8A {month_name} {min(years)}-{max(years)} Final Visual Review", fontsize=20, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.975])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def build_maps_for_year(
    parent_root: Path,
    cfg: dict[str, Any],
    month: str,
    year: int,
    regions: list[str],
    policy: dict[str, Any],
    shape: tuple[int, int],
    domain: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any], list[dict[str, Any]]]:
    target_month = f"{year}-{int(cfg['default_scope']['target_month_number']):02d}"
    flat_n = int(np.prod(shape))
    domain_flat = np.asarray(domain).reshape(-1) > 0
    domain_flat_indices = np.flatnonzero(domain_flat)
    label_flat = np.zeros(flat_n, dtype=np.uint8)
    selected_flat = np.zeros(flat_n, dtype=np.uint8)
    score_flat = np.zeros(flat_n, dtype=np.float32)
    covered_flat = np.zeros(flat_n, dtype=bool)
    region_metrics: list[dict[str, Any]] = []

    for region_name in regions:
        split, npz_path, month_map_path = score_paths(parent_root, cfg, year, month, region_name)
        scores = load_scores(npz_path)
        month_idx = month_index_for_target(month_map_path, target_month)
        target_mask = scores["target_month_index"] == np.uint16(month_idx)
        if not np.any(target_mask):
            raise ValueError(f"No score rows for {target_month} in {npz_path}")
        region_policy = policy["regions"][region_name]
        selected_all = apply_frozen_region_policy(scores, region_policy)

        row_id = scores["row_id"][target_mask].astype(np.int64)
        if np.any(row_id < 0) or np.any(row_id >= domain_flat_indices.size):
            raise ValueError(
                f"row_id out of compressed-domain range for {target_month}/{region_name}: "
                f"max row_id={int(row_id.max())}, domain rows={domain_flat_indices.size}"
            )
        flat_row = domain_flat_indices[row_id]
        label_vals = scores["label"][target_mask].astype(np.uint8)
        score_vals = scores["score"][target_mask].astype(np.float32)
        selected_vals = selected_all[target_mask].astype(np.uint8)

        label_flat[flat_row] = label_vals
        score_flat[flat_row] = np.nan_to_num(score_vals, nan=0.0, posinf=1.0, neginf=0.0)
        selected_flat[flat_row] = selected_vals
        covered_flat[flat_row] = True
        region_metric = compute_metric(label_vals, selected_vals)
        region_metrics.append(
            {
                "year": year,
                "target_month": target_month,
                "split": split,
                "region": region_name,
                "policy_id": region_policy.get("policy_id"),
                "policy_type": region_policy.get("policy_type"),
                "threshold": region_policy.get("threshold"),
                "top_k_per_target_month": region_policy.get("top_k_per_target_month"),
                **region_metric,
            }
        )

    missing_in_domain = int(np.count_nonzero(domain_flat & ~covered_flat))
    extra_outside_domain = int(np.count_nonzero(~domain_flat & covered_flat))
    duplicate_or_overlap_rows = int(sum(row["positives"] for row in region_metrics)) - int(label_flat[covered_flat].sum())
    coverage = {
        "year": year,
        "target_month": target_month,
        "covered_rows": int(np.count_nonzero(covered_flat)),
        "domain_rows": int(np.count_nonzero(domain_flat)),
        "missing_in_domain_rows": missing_in_domain,
        "covered_outside_domain_rows": extra_outside_domain,
        "positive_overlap_warning_value": duplicate_or_overlap_rows,
        "ok": missing_in_domain == 0 and extra_outside_domain == 0,
    }
    maps = {
        "label": label_flat.reshape(shape),
        "score": score_flat.reshape(shape),
        "selected": selected_flat.reshape(shape),
        "covered": covered_flat.reshape(shape).astype(np.uint8),
    }
    return maps, coverage, region_metrics


def write_doc(path: Path, validation: dict[str, Any], metrics_df: pd.DataFrame) -> None:
    ensure_dir(path.parent)
    lines = [
        "# Stage 8A August Final Plots Report",
        "",
        f"Generated at UTC: `{validation['created_at_utc']}`",
        f"Status: `{'PASS' if validation['ok'] else 'FAIL'}`",
        "",
        "Stage 8A renders final August visual review plots from fixed Stage 7 scores and the frozen Stage 7A policy.",
        "It does not train models, rebuild Stage 3/4/5 data, or select/change thresholds/top-K.",
        "",
        "## Outputs",
    ]
    for key, value in validation["outputs"].items():
        lines.append(f"- `{key}`: `{value}`")
    if not metrics_df.empty:
        lines.extend(["", "## Year Metrics", ""])
        for row in metrics_df.sort_values("year").to_dict("records"):
            lines.append(
                f"- `{row['year']}`: alerts=`{row['alerts']}`, TP=`{row['tp']}`, "
                f"precision=`{row['precision']}`, recall=`{row['recall']}`, f1=`{row['f1']}`"
            )
    if validation["errors"]:
        lines.extend(["", "## Errors", ""])
        for error in validation["errors"]:
            lines.append(f"- {error}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    cfg = read_yaml(args.stage8a_config)
    month = selected_month(args, cfg)
    years = selected_years(args, cfg)
    regions = selected_regions(args, cfg)
    out_root = ensure_dir(stage_output_root(args, cfg))
    plots_dir = ensure_dir(out_root / str(cfg["plotting"]["plots_subdir"]))
    sheets_dir = ensure_dir(out_root / str(cfg["plotting"]["contact_sheets_subdir"]))
    audits_dir = ensure_dir(out_root / str(cfg["plotting"]["audits_subdir"]))
    metrics_dir = ensure_dir(out_root / str(cfg["plotting"]["metrics_subdir"]))

    checks, errors = validate_inputs(args.parent_root, cfg, month, years, regions)
    policy_path = args.parent_root / str(cfg["parent_store"]["frozen_policy_yaml"])
    policy = load_policy(policy_path) if policy_path.exists() else {}
    for region in regions:
        if policy and region not in policy.get("regions", {}):
            errors.append(f"Frozen policy is missing {region}: {policy_path}")

    domain_path = args.parent_root / str(cfg["parent_store"]["domain_mask"])
    region_path = args.parent_root / str(cfg["parent_store"]["region_mask"])
    domain = np.asarray(npy_required(domain_path), dtype=np.uint8) if domain_path.exists() else np.zeros((1, 1), dtype=np.uint8)
    region_mask = np.asarray(npy_required(region_path), dtype=np.uint8) if region_path.exists() else np.zeros_like(domain, dtype=np.uint8)
    if domain.shape != region_mask.shape:
        errors.append(f"Domain/region shape mismatch: {domain.shape} vs {region_mask.shape}")
    orientation = display_flip_required(region_mask, domain)
    flip = bool(orientation.get("flipud_for_display", False))
    domain_display = maybe_flip(domain, flip)
    region_display = maybe_flip(region_mask, flip)

    maps_by_year: dict[int, dict[str, np.ndarray]] = {}
    coverage_rows: list[dict[str, Any]] = []
    region_metric_rows: list[dict[str, Any]] = []
    year_metric_rows: list[dict[str, Any]] = []
    visual_rows: list[dict[str, Any]] = []

    if args.execute_plots and not errors:
        for year in years:
            maps, coverage, region_metrics = build_maps_for_year(
                args.parent_root,
                cfg,
                month,
                int(year),
                regions,
                policy,
                tuple(domain.shape),
                domain,
            )
            coverage_rows.append(coverage)
            region_metric_rows.extend(region_metrics)
            display_maps = {name: maybe_flip(value, flip) for name, value in maps.items()}
            maps_by_year[int(year)] = display_maps
            year_metrics = compute_metric(maps["label"][domain > 0], maps["selected"][domain > 0])
            year_metric_rows.append({"year": int(year), "target_month": coverage["target_month"], **year_metrics})
            per_year_path = plots_dir / str(cfg["plotting"]["per_year_filename_template"]).format(year=int(year))
            render_per_year_plot(
                per_year_path,
                int(year),
                "Aug",
                domain_display,
                region_display,
                display_maps["label"],
                display_maps["score"],
                display_maps["selected"],
                cfg,
            )
            visual_rows.append(
                {
                    "artifact": "per_year_plot",
                    "year": int(year),
                    "path": str(per_year_path),
                    "exists": per_year_path.exists(),
                }
            )

        contact_path = sheets_dir / str(cfg["plotting"]["contact_sheet_filename"])
        render_contact_sheet(contact_path, years, "Aug", domain_display, region_display, maps_by_year, cfg)
        visual_rows.append({"artifact": "contact_sheet", "year": "", "path": str(contact_path), "exists": contact_path.exists()})
    else:
        for year in years:
            split, _, _ = score_root_for_year(args.parent_root, cfg, int(year))
            visual_rows.append({"artifact": "planned_per_year_plot", "year": int(year), "split": split, "path": ""})

    metrics_by_year = pd.DataFrame(year_metric_rows)
    metrics_by_region = pd.DataFrame(region_metric_rows)
    visual_inventory = pd.DataFrame(visual_rows)
    coverage_audit = {
        "ok": bool(coverage_rows) and all(bool(row["ok"]) for row in coverage_rows) if args.execute_plots else len(errors) == 0,
        "rows": coverage_rows,
        "domain_shape": list(domain.shape),
        "domain_rows": int(np.count_nonzero(domain)),
    }
    no_test_audit = {
        "passed": True,
        "stage": "stage8a_august_final_plots",
        "trains_models": False,
        "rebuilds_stage3_stage4_or_stage5_features": False,
        "selects_thresholds_or_topk": False,
        "changes_frozen_policy": False,
        "calibration_scores_used_for_2019_2020_visualization": True,
        "test_scores_used_for_2021_2022_fixed_visual_reporting": True,
        "test_labels_not_used_for_selection": True,
        "test_labels_used_only_for_fixed_visual_reporting": True,
        "frozen_policy_yaml": str(policy_path),
    }

    outputs = {
        "visual_inventory_csv": str(out_root / str(cfg["outputs"]["visual_inventory_csv"])),
        "metrics_by_year_csv": str(metrics_dir / str(cfg["outputs"]["metrics_by_year_csv"])),
        "metrics_by_region_csv": str(metrics_dir / "stage8a_metrics_by_region.csv"),
        "orientation_audit_json": str(audits_dir / str(cfg["outputs"]["orientation_audit_json"])),
        "coverage_audit_json": str(audits_dir / str(cfg["outputs"]["coverage_audit_json"])),
        "no_test_selection_audit_json": str(audits_dir / str(cfg["outputs"]["no_test_selection_audit_json"])),
        "validation_report_json": str(out_root / str(cfg["outputs"]["validation_report_json"])),
        "reproducibility_stamp_json": str(out_root / str(cfg["outputs"]["reproducibility_stamp_json"])),
        "plots_dir": str(plots_dir),
        "contact_sheets_dir": str(sheets_dir),
    }
    if args.write_doc:
        outputs["doc"] = str(PROJECT_ROOT / str(cfg["outputs"]["docs_file"]))

    atomic_write_csv(visual_inventory, out_root / str(cfg["outputs"]["visual_inventory_csv"]))
    atomic_write_csv(metrics_by_year, metrics_dir / str(cfg["outputs"]["metrics_by_year_csv"]))
    atomic_write_csv(metrics_by_region, metrics_dir / "stage8a_metrics_by_region.csv")
    atomic_write_json(audits_dir / str(cfg["outputs"]["orientation_audit_json"]), orientation)
    atomic_write_json(audits_dir / str(cfg["outputs"]["coverage_audit_json"]), coverage_audit)
    atomic_write_json(audits_dir / str(cfg["outputs"]["no_test_selection_audit_json"]), no_test_audit)

    stamp = {
        "stage": "stage8a_august_final_plots",
        "created_at_utc": iso_now(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "git_commit": git_commit(),
        "command": " ".join(sys.argv),
        "project_root": str(PROJECT_ROOT),
        "parent_root": str(args.parent_root),
        "output_root": str(out_root),
        "policy_yaml": str(policy_path),
    }
    atomic_write_json(out_root / str(cfg["outputs"]["reproducibility_stamp_json"]), stamp)

    validation = {
        "ok": len(errors) == 0 and bool(orientation.get("ok")) and (coverage_audit["ok"] if args.execute_plots else True),
        "created_at_utc": iso_now(),
        "mode": "execute-plots" if args.execute_plots else "dry-run",
        "checks": checks,
        "errors": errors,
        "summary": {
            "month": month,
            "years": years,
            "regions": regions,
            "no_training": True,
            "no_feature_rebuild": True,
            "no_policy_selection": True,
            "display_flipud": bool(orientation.get("flipud_for_display", False)),
            "orientation_ok": bool(orientation.get("ok")),
            "coverage_ok": bool(coverage_audit["ok"]),
        },
        "outputs": outputs,
    }
    atomic_write_json(out_root / str(cfg["outputs"]["validation_report_json"]), validation)
    if args.write_doc:
        write_doc(PROJECT_ROOT / str(cfg["outputs"]["docs_file"]), validation, metrics_by_year)

    if args.print_summary:
        print("Stage 8A August Final Plots")
        print("---------------------------")
        print(f"Status: {'PASS' if validation['ok'] else 'FAIL'}")
        print(f"Mode: {validation['mode']}")
        print(f"Month: {month}")
        print(f"Years: {' '.join(str(y) for y in years)}")
        print(f"Regions: {' '.join(regions)}")
        print(f"Display flipud: {orientation.get('flipud_for_display')}")
        print(f"Output root: {out_root}")
        if not metrics_by_year.empty:
            print("Year metrics:")
            for row in metrics_by_year.sort_values("year").to_dict("records"):
                print(
                    f"  {row['year']}: alerts={row['alerts']} tp={row['tp']} "
                    f"precision={row['precision']} recall={row['recall']} f1={row['f1']}"
                )
        if errors:
            print("Errors:")
            for error in errors:
                print(f"  - {error}")
    return 0 if validation["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
