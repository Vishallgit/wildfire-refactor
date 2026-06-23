#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_f8a_august_four_region_heavy_spatiotemporal_experts as f8a  # noqa: E402
import plot_f8b_strict_combined_august_2019_2022 as base_plot  # noqa: E402


DEFAULT_F4B_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F4B_build_missing_heavy_artifacts_and_recreate_b4")
DEFAULT_F7A_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F7A_august_four_region_expert_models_and_policies")
DEFAULT_OUTPUT_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F8C_R2_R5_split_strict_region_experiment")

REGION_COLORS = {
    1: np.array([0.98, 0.86, 0.55], dtype=np.float32),
    2: np.array([0.68, 0.86, 0.64], dtype=np.float32),
    3: np.array([0.82, 0.72, 0.92], dtype=np.float32),
    4: np.array([0.95, 0.74, 0.58], dtype=np.float32),
    5: np.array([0.56, 0.82, 0.88], dtype=np.float32),
}
REGION_LABELS = {
    1: "R1 north/top",
    2: "R2 east/northeast",
    3: "R3 central/south",
    4: "R4 west/southwest",
    5: "R5 south/southeast",
}
OCEAN = np.array([0.52, 0.78, 0.86], dtype=np.float32)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split existing R2 into retained R2 and new R5 south/southeast.")
    parser.add_argument("--source-f4b-root", type=Path, default=DEFAULT_F4B_ROOT)
    parser.add_argument("--source-f7a-root", type=Path, default=DEFAULT_F7A_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--line-start-lon", type=float, default=139.2)
    parser.add_argument("--line-start-lat", type=float, default=-30.7)
    parser.add_argument("--line-end-lon", type=float, default=153.7)
    parser.add_argument("--line-end-lat", type=float, default=-35.8)
    return parser.parse_args(argv)


def block_lon_lat(target_path: Path, block_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(target_path, "r") as h5:
        lat = np.asarray(h5["lat"][:], dtype=np.float64)
        lon = np.asarray(h5["lon"][:], dtype=np.float64)
    bh, bw = block_shape
    scale_h = lat.size // bh
    scale_w = lon.size // bw
    lat_centers = lat[: bh * scale_h].reshape(bh, scale_h).mean(axis=1)
    lon_centers = lon[: bw * scale_w].reshape(bw, scale_w).mean(axis=1)
    lon_grid, lat_grid = np.meshgrid(lon_centers, lat_centers)
    return lon_grid, lat_grid


def line_lat_for_lon(lon: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    slope = (float(args.line_end_lat) - float(args.line_start_lat)) / (float(args.line_end_lon) - float(args.line_start_lon))
    return float(args.line_start_lat) + slope * (lon - float(args.line_start_lon))


def region_background(region: np.ndarray, land_mask: np.ndarray) -> np.ndarray:
    img = np.zeros((*region.shape, 3), dtype=np.float32)
    img[:, :] = OCEAN
    for rid, color in REGION_COLORS.items():
        img[(region == rid) & land_mask] = color
    return img


def add_region_labels(ax) -> None:
    labels = [
        (0.55, 0.79, "R1"),
        (0.74, 0.58, "R2"),
        (0.45, 0.41, "R3"),
        (0.22, 0.44, "R4"),
        (0.70, 0.34, "R5"),
    ]
    for x, y, text in labels:
        ax.text(
            x,
            y,
            text,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=20,
            fontweight="bold",
            color="#222222",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#555555", "alpha": 0.85},
        )


def plot_reference(region: np.ndarray, land_mask: np.ndarray, line_lons: np.ndarray, line_lats: np.ndarray, lon_grid: np.ndarray, lat_grid: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13, 8), facecolor="white")
    ax.imshow(region_background(region, land_mask), origin="lower", interpolation="nearest")
    add_region_labels(ax)
    # Convert line lon/lat to approximate pixel coordinates for a visible split trace.
    x = np.interp(line_lons, lon_grid[0, :], np.arange(lon_grid.shape[1]))
    y = np.interp(line_lats, lat_grid[:, 0], np.arange(lat_grid.shape[0]))
    ax.plot(x, y, color="#d7191c", linewidth=2.5)
    ax.set_title("F8C Region Mask: R2 Split Into R2 + R5", fontsize=22, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    handles = [Patch(facecolor=REGION_COLORS[rid], edgecolor="#666666", label=REGION_LABELS[rid]) for rid in [1, 2, 3, 4, 5]]
    ax.legend(handles=handles, loc="lower left", frameon=True, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    f8a.assert_output_isolated(args.output_root)
    maps_dir = args.output_root / "maps"
    audits_dir = args.output_root / "audits"
    contact_dir = args.output_root / "contact_sheets"
    for path in [maps_dir, audits_dir, contact_dir]:
        path.mkdir(parents=True, exist_ok=True)

    domain = f8a.safe_load_npy(
        f8a.d2h_map_dir(args.source_f4b_root, 2019, 8) / "d2h_domain_mask_block4_uint8.npy",
        np.uint8,
    )
    base_region = f8a.safe_load_npy(args.source_f7a_root / "maps" / "f7a_aug_region_id_block4_uint8.npy", np.uint8)
    if base_region.shape != domain.shape:
        raise RuntimeError(f"base region shape {base_region.shape} != domain shape {domain.shape}")

    lon_grid, lat_grid = block_lon_lat(f8a.RAW_TARGET_PATH, domain.shape)
    split_line_lat = line_lat_for_lon(lon_grid, args)
    r5 = (base_region == 2) & (lat_grid <= split_line_lat)
    split_region = base_region.copy()
    split_region[r5] = 5

    land_mask = base_plot.natural_earth_australia_land_mask(
        f8a.RAW_TARGET_PATH,
        domain.shape,
        audits_dir / "natural_earth_50m_admin_0_countries.geojson",
    )
    mask_path = maps_dir / "f8c_aug_region_id_r2_r5_split_block4_uint8.npy"
    np.save(mask_path, split_region.astype(np.uint8, copy=False))

    rows = []
    for rid in [1, 2, 3, 4, 5]:
        rows.append(
            {
                "region_id": rid,
                "region_name": REGION_LABELS[rid],
                "blocks_region_mask": int((split_region == rid).sum(dtype=np.uint64)),
                "domain_blocks": int(((split_region == rid) & (domain > 0)).sum(dtype=np.uint64)),
                "land_background_blocks": int(((split_region == rid) & land_mask).sum(dtype=np.uint64)),
            }
        )
    pd.DataFrame(rows).to_csv(audits_dir / "f8c_r2_r5_split_region_inventory.csv", index=False)

    line_lons = np.linspace(float(args.line_start_lon), float(args.line_end_lon), 200)
    line_lats = line_lat_for_lon(line_lons, args)
    reference_path = contact_dir / "f8c_r2_r5_split_region_reference_map.png"
    plot_reference(split_region, land_mask, line_lons, line_lats, lon_grid, lat_grid, reference_path)
    f8a.write_json(
        audits_dir / "f8c_r2_r5_split_mask_audit.json",
        {
            "ok": True,
            "source_region_mask": str(args.source_f7a_root / "maps" / "f7a_aug_region_id_block4_uint8.npy"),
            "output_region_mask": str(mask_path),
            "split_rule": "old R2 pixels south of diagonal line become R5",
            "line_start_lon": float(args.line_start_lon),
            "line_start_lat": float(args.line_start_lat),
            "line_end_lon": float(args.line_end_lon),
            "line_end_lat": float(args.line_end_lat),
            "reference_path": str(reference_path),
            "region_inventory": rows,
        },
    )
    print("F8C R2/R5 split mask created successfully: yes")
    print(f"Mask: {mask_path}")
    print(f"Reference map: {reference_path}")
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
