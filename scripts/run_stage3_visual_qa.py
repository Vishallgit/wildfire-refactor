#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STORE_ROOT = (
    Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
    / "canonical_monthly_feature_store_v2"
)

REGION_COLORS = {
    0: "#88c8dc",
    1: "#f7d56d",
    2: "#a9d99b",
    3: "#c5a3dd",
    4: "#f2a363",
    5: "#efb5cb",
    6: "#7fd0a0",
    7: "#82ace8",
}

REGION_NAMES = {
    1: "R1 north/top",
    2: "R2 east/northeast",
    3: "R3 central/south",
    4: "R4 west/southwest",
    5: "R5 lower southeast mainland",
    6: "R6 upper southeast transition",
    7: "R7 Tasmania",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 3 visual QA for canonical domain, R1-R7 mask, and target labels."
    )
    parser.add_argument("--store-root", type=Path, default=DEFAULT_STORE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--target-months",
        nargs="+",
        default=["2008-01", "2019-08", "2021-09", "2022-12"],
        help="Target months to render as label overlays.",
    )
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args()


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def write_json(path: Path, payload: Any) -> Path:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_required_npy(path: Path, mmap: bool = True) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)


def load_store_arrays(root: Path) -> dict[str, np.ndarray]:
    return {
        "domain": load_required_npy(root / "masks" / "domain_mask_block4_uint8.npy"),
        "land_fraction": load_required_npy(root / "masks" / "land_fraction_block4_float32.npy"),
        "region": load_required_npy(root / "masks" / "region_id_r1_r7_block4_uint8.npy"),
    }


def region_inventory(root: Path, region: np.ndarray, domain: np.ndarray) -> list[dict[str, Any]]:
    rows = read_csv_rows(root / "masks" / "region_mask_inventory.csv")
    if rows:
        out: list[dict[str, Any]] = []
        for row in rows:
            out.append(
                {
                    "region_id": int(row["region_id"]),
                    "region_name": row["region_name"],
                    "block_count": int(row["block_count"]),
                    "fraction_of_domain": float(row["fraction_of_domain"]),
                }
            )
        return out

    domain_count = int((domain > 0).sum(dtype=np.uint64))
    return [
        {
            "region_id": rid,
            "region_name": REGION_NAMES.get(rid, f"R{rid}"),
            "block_count": int((region == rid).sum(dtype=np.uint64)),
            "fraction_of_domain": float((region == rid).sum(dtype=np.uint64) / max(domain_count, 1)),
        }
        for rid in range(1, 8)
    ]


def build_region_rgb(region: np.ndarray, domain: np.ndarray) -> np.ndarray:
    import matplotlib.colors as mcolors

    rgb = np.zeros(region.shape + (3,), dtype=np.float32)
    for rid, color in REGION_COLORS.items():
        rgb[region == rid] = mcolors.to_rgb(color)
    rgb[(domain == 0) | (region == 0)] = mcolors.to_rgb(REGION_COLORS[0])
    return rgb


def build_domain_rgb(domain: np.ndarray) -> np.ndarray:
    import matplotlib.colors as mcolors

    rgb = np.zeros(domain.shape + (3,), dtype=np.float32)
    rgb[domain == 0] = mcolors.to_rgb(REGION_COLORS[0])
    rgb[domain > 0] = mcolors.to_rgb("#efe6d2")
    return rgb


def overlay_target_on_region(region: np.ndarray, domain: np.ndarray, target: np.ndarray) -> np.ndarray:
    rgb = build_region_rgb(region, domain)
    fire = (target > 0) & (domain > 0)
    rgb[fire] = np.array([1.0, 0.12, 0.05], dtype=np.float32)
    return rgb


def add_region_legend(fig: Any) -> None:
    import matplotlib.patches as mpatches

    handles = [
        mpatches.Patch(color=REGION_COLORS[rid], label=REGION_NAMES[rid])
        for rid in range(1, 8)
    ]
    handles.extend(
        [
            mpatches.Patch(color="#ff1f0a", label="Target fire"),
            mpatches.Patch(color=REGION_COLORS[0], label="Ocean/outside domain"),
        ]
    )
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=True, fontsize=9)


def render_visual_qa(root: Path, output_dir: Path, months: list[str]) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arrays = load_store_arrays(root)
    domain = np.asarray(arrays["domain"])
    land_fraction = np.asarray(arrays["land_fraction"])
    region = np.asarray(arrays["region"])
    orientation = read_json(root / "audits" / "stage3_orientation_audit.json")
    inventory = region_inventory(root, region, domain)

    target_paths = {
        month: root / "targets" / "monthly" / f"burned_block4_{month}_uint8.npy"
        for month in months
    }
    missing_target_paths = [str(path) for path in target_paths.values() if not path.exists()]
    if missing_target_paths:
        raise FileNotFoundError(f"Missing target label files: {missing_target_paths}")

    ensure_dir(output_dir)
    domain_region_path = output_dir / "stage3_domain_region_mask_qa.png"
    target_examples_path = output_dir / "stage3_target_label_examples_qa.png"
    report_path = output_dir / "stage3_visual_qa_report.json"

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=150)
    fig.patch.set_facecolor("white")
    axes[0].imshow(build_domain_rgb(domain), origin="upper", interpolation="nearest")
    axes[0].set_title("Domain Mask: Land vs Ocean", fontweight="bold")
    land_img = axes[1].imshow(
        np.ma.masked_where(domain == 0, land_fraction),
        origin="upper",
        interpolation="nearest",
        cmap="YlGn",
        vmin=0,
        vmax=1,
    )
    axes[1].set_facecolor(REGION_COLORS[0])
    axes[1].set_title("4x4 Land Fraction", fontweight="bold")
    plt.colorbar(land_img, ax=axes[1], fraction=0.046, pad=0.02)
    axes[2].imshow(build_region_rgb(region, domain), origin="upper", interpolation="nearest")
    axes[2].set_title("R1-R7 Region Mask", fontweight="bold")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    add_region_legend(fig)
    fig.suptitle("Stage 3 Visual QA: Domain and Region Masks", fontsize=18, fontweight="bold")
    fig.tight_layout(rect=[0, 0.10, 1, 0.94])
    fig.savefig(domain_region_path, bbox_inches="tight")
    plt.close(fig)

    cols = 2
    rows = int(np.ceil(len(months) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 6 * rows), dpi=150)
    axes_flat = np.asarray(axes).reshape(-1)
    target_summaries: list[dict[str, Any]] = []
    for ax, month in zip(axes_flat, months):
        target = np.asarray(load_required_npy(target_paths[month]))
        positive = int(((target > 0) & (domain > 0)).sum(dtype=np.uint64))
        target_summaries.append({"target_month": month, "positive_domain_blocks": positive})
        ax.imshow(overlay_target_on_region(region, domain, target), origin="upper", interpolation="nearest")
        ax.set_title(f"{month}: target labels over R1-R7 mask ({positive:,} positives)", fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes_flat[len(months) :]:
        ax.axis("off")
    add_region_legend(fig)
    fig.suptitle("Stage 3 Visual QA: Target Label Orientation Examples", fontsize=18, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(target_examples_path, bbox_inches="tight")
    plt.close(fig)

    unique_regions = sorted(int(v) for v in np.unique(region[domain > 0]))
    report = {
        "ok": True,
        "created_at_utc": iso_now(),
        "store_root": str(root),
        "output_dir": str(output_dir),
        "plot_origin": orientation.get("plot_origin", "upper"),
        "array_display_rule": orientation.get(
            "array_display_rule",
            "Use arrays as stored with matplotlib origin='upper'. Do not flip target/domain/region arrays.",
        ),
        "orientation_audit_ok": bool(orientation.get("ok")),
        "domain_shape": list(domain.shape),
        "land_fraction_shape": list(land_fraction.shape),
        "region_shape": list(region.shape),
        "domain_blocks": int((domain > 0).sum(dtype=np.uint64)),
        "outside_domain_blocks": int((domain == 0).sum(dtype=np.uint64)),
        "region_ids_inside_domain": unique_regions,
        "all_domain_blocks_assigned_region": bool(np.all(region[domain > 0] > 0)),
        "outside_domain_region_zero": bool(np.all(region[domain == 0] == 0)),
        "region_inventory": inventory,
        "target_examples": target_summaries,
        "plots": {
            "domain_region_mask": str(domain_region_path),
            "target_label_examples": str(target_examples_path),
        },
    }
    report["ok"] = bool(
        report["orientation_audit_ok"]
        and report["all_domain_blocks_assigned_region"]
        and report["outside_domain_region_zero"]
        and report["region_ids_inside_domain"] == [1, 2, 3, 4, 5, 6, 7]
    )
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def run() -> int:
    args = parse_args()
    root = args.store_root
    output_dir = args.output_dir or root / "visual_qa"
    report = render_visual_qa(root, output_dir, [str(m) for m in args.target_months])
    if args.print_summary:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(run())
