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
DEFAULT_F8C_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F8C_R2_R5_split_strict_region_experiment")
DEFAULT_OUTPUT_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F8D_R5_R6_R7_split_strict_region_experiment")
DEFAULT_F8C_MASK = DEFAULT_F8C_ROOT / "maps" / "f8c_aug_region_id_r2_r5_split_block4_uint8.npy"

PRODUCTION_ROOTS = [
    Path("/home/ubuntu/model_outputs/block4_anchor_aware_augsep_lgbm_v1"),
    Path("/home/ubuntu/model_outputs/block4_augsep_lgbm_v1"),
    Path("/home/ubuntu/model_outputs/block4_augsep_final_outputs_v1"),
    Path("/home/ubuntu/model_outputs/block4_augsep_multiyear_threshold_audit_v1"),
]

REGION_COLORS = {
    1: np.array([0.98, 0.86, 0.55], dtype=np.float32),
    2: np.array([0.68, 0.86, 0.64], dtype=np.float32),
    3: np.array([0.82, 0.72, 0.92], dtype=np.float32),
    4: np.array([0.95, 0.74, 0.58], dtype=np.float32),
    5: np.array([0.95, 0.80, 0.86], dtype=np.float32),
    6: np.array([0.62, 0.88, 0.72], dtype=np.float32),
    7: np.array([0.57, 0.70, 0.92], dtype=np.float32),
}
REGION_LABELS = {
    1: "R1 north/top",
    2: "R2 east/northeast",
    3: "R3 central/south",
    4: "R4 west/southwest",
    5: "R5 lower southeast mainland",
    6: "R6 upper southeast transition",
    7: "R7 Tasmania",
}
OCEAN = np.array([0.52, 0.78, 0.86], dtype=np.float32)
BOUNDARY = np.array([0.38, 0.38, 0.38], dtype=np.float32)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split current R5 into retained R5, new R6 upper mainland, and R7 Tasmania.")
    parser.add_argument("--source-f4b-root", type=Path, default=DEFAULT_F4B_ROOT)
    parser.add_argument("--f8c-mask-path", type=Path, default=DEFAULT_F8C_MASK)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--r6-line-start-lon", type=float, default=137.6)
    parser.add_argument("--r6-line-start-lat", type=float, default=-36.8)
    parser.add_argument("--r6-line-end-lon", type=float, default=151.8)
    parser.add_argument("--r6-line-end-lat", type=float, default=-33.2)
    parser.add_argument("--r7-tasmania-lat-cutoff", type=float, default=-39.0)
    return parser.parse_args(argv)


def assert_output_isolated(output_root: Path) -> None:
    out = output_root.resolve()
    for prod in PRODUCTION_ROOTS:
        prod_resolved = prod.resolve()
        if out == prod_resolved or prod_resolved in out.parents or out in prod_resolved.parents:
            raise RuntimeError(f"F8D output root overlaps production root: {out} vs {prod_resolved}")


def safe_load_npy(path: Path, dtype: np.dtype | None = None) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(str(path))
    arr = np.load(path, allow_pickle=False)
    return arr.astype(dtype, copy=False) if dtype is not None else arr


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
    slope = (float(args.r6_line_end_lat) - float(args.r6_line_start_lat)) / (
        float(args.r6_line_end_lon) - float(args.r6_line_start_lon)
    )
    return float(args.r6_line_start_lat) + slope * (lon - float(args.r6_line_start_lon))


def region_boundary(region: np.ndarray, land_mask: np.ndarray) -> np.ndarray:
    boundary = np.zeros(region.shape, dtype=bool)
    vertical_diff = region[:-1, :] != region[1:, :]
    vertical_land = land_mask[:-1, :] & land_mask[1:, :]
    boundary[:-1, :] |= vertical_diff & vertical_land
    boundary[1:, :] |= vertical_diff & vertical_land

    horizontal_diff = region[:, :-1] != region[:, 1:]
    horizontal_land = land_mask[:, :-1] & land_mask[:, 1:]
    boundary[:, :-1] |= horizontal_diff & horizontal_land
    boundary[:, 1:] |= horizontal_diff & horizontal_land
    return boundary & land_mask


def region_background(region: np.ndarray, land_mask: np.ndarray) -> np.ndarray:
    img = np.zeros((*region.shape, 3), dtype=np.float32)
    img[:, :] = OCEAN
    for rid, color in REGION_COLORS.items():
        img[(region == rid) & land_mask] = color
    img[region_boundary(region, land_mask)] = BOUNDARY
    return img


def add_region_labels(ax) -> None:
    labels = [
        (0.55, 0.79, "R1"),
        (0.76, 0.58, "R2"),
        (0.45, 0.41, "R3"),
        (0.22, 0.44, "R4"),
        (0.78, 0.31, "R5"),
        (0.64, 0.42, "R6"),
        (0.72, 0.10, "R7"),
    ]
    for x, y, text in labels:
        ax.text(
            x,
            y,
            text,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=18,
            fontweight="bold",
            color="#222222",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#555555", "alpha": 0.85},
        )


def plot_reference(
    region: np.ndarray,
    land_mask: np.ndarray,
    line_lons: np.ndarray,
    line_lats: np.ndarray,
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13, 8), facecolor="white")
    ax.imshow(region_background(region, land_mask), origin="lower", interpolation="nearest")
    add_region_labels(ax)

    def interp_axis(values: np.ndarray, axis_values: np.ndarray) -> np.ndarray:
        pixel = np.arange(axis_values.size)
        if axis_values[0] > axis_values[-1]:
            return np.interp(values, axis_values[::-1], pixel[::-1])
        return np.interp(values, axis_values, pixel)

    x = interp_axis(line_lons, lon_grid[0, :])
    y = interp_axis(line_lats, lat_grid[:, 0])
    ax.plot(x, y, color="#d7191c", linewidth=2.5)
    ax.set_title("F8D Region Mask: R5 Split Into R5 + R6 + R7", fontsize=22, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    handles = [Patch(facecolor=REGION_COLORS[rid], edgecolor="#666666", label=REGION_LABELS[rid]) for rid in range(1, 8)]
    ax.legend(handles=handles, loc="lower left", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    assert_output_isolated(args.output_root)
    maps_dir = args.output_root / "maps"
    audits_dir = args.output_root / "audits"
    contact_dir = args.output_root / "contact_sheets"
    for path in [maps_dir, audits_dir, contact_dir]:
        path.mkdir(parents=True, exist_ok=True)

    domain = safe_load_npy(
        f8a.d2h_map_dir(args.source_f4b_root, 2019, 8) / "d2h_domain_mask_block4_uint8.npy",
        np.uint8,
    )
    base_region = safe_load_npy(args.f8c_mask_path, np.uint8)
    if base_region.shape != domain.shape:
        raise RuntimeError(f"base region shape {base_region.shape} != domain shape {domain.shape}")

    lon_grid, lat_grid = block_lon_lat(f8a.RAW_TARGET_PATH, domain.shape)
    land_mask = base_plot.natural_earth_australia_land_mask(
        f8a.RAW_TARGET_PATH,
        domain.shape,
        audits_dir / "natural_earth_50m_admin_0_countries.geojson",
    )

    old_r5 = base_region == 5
    tasmania = old_r5 & land_mask & (lat_grid <= float(args.r7_tasmania_lat_cutoff))
    r6_line_lat = line_lat_for_lon(lon_grid, args)
    r6 = old_r5 & land_mask & ~tasmania & (lat_grid >= r6_line_lat)

    split_region = base_region.copy()
    split_region[tasmania] = 7
    split_region[r6] = 6
    # Pixels left as old R5 retain region id 5.

    mask_path = maps_dir / "f8d_aug_region_id_r5_r6_r7_split_block4_uint8.npy"
    np.save(mask_path, split_region.astype(np.uint8, copy=False))

    rows = []
    for rid in range(1, 8):
        rows.append(
            {
                "region_id": rid,
                "region_name": REGION_LABELS[rid],
                "blocks_region_mask": int((split_region == rid).sum(dtype=np.uint64)),
                "domain_blocks": int(((split_region == rid) & (domain > 0)).sum(dtype=np.uint64)),
                "land_background_blocks": int(((split_region == rid) & land_mask).sum(dtype=np.uint64)),
            }
        )
    pd.DataFrame(rows).to_csv(audits_dir / "f8d_r5_r6_r7_split_region_inventory.csv", index=False)

    line_lons = np.linspace(float(args.r6_line_start_lon), float(args.r6_line_end_lon), 200)
    line_lats = line_lat_for_lon(line_lons, args)
    reference_path = contact_dir / "f8d_r5_r6_r7_split_region_reference_map.png"
    plot_reference(split_region, land_mask, line_lons, line_lats, lon_grid, lat_grid, reference_path)
    f8a.write_json(
        audits_dir / "f8d_r5_r6_r7_split_mask_audit.json",
        {
            "ok": True,
            "source_region_mask": str(args.f8c_mask_path),
            "output_region_mask": str(mask_path),
            "split_rule": "old R5 pixels north of R6 diagonal line become R6; old R5 Tasmania pixels become R7; remaining old R5 stays R5",
            "r6_line_start_lon": float(args.r6_line_start_lon),
            "r6_line_start_lat": float(args.r6_line_start_lat),
            "r6_line_end_lon": float(args.r6_line_end_lon),
            "r6_line_end_lat": float(args.r6_line_end_lat),
            "r7_tasmania_lat_cutoff": float(args.r7_tasmania_lat_cutoff),
            "reference_path": str(reference_path),
            "region_inventory": rows,
            "production_roots_written": False,
        },
    )
    print("F8D R5/R6/R7 split mask created successfully: yes")
    print(f"Mask: {mask_path}")
    print(f"Reference map: {reference_path}")
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
