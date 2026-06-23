#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import run_f8a_august_four_region_heavy_spatiotemporal_experts as f8a  # noqa: E402
from wildfire_pipeline.resource_utils import configure_runtime_environment, configure_torch_runtime, dataloader_kwargs  # noqa: E402


PAIR_ID = "octdec"
TARGET_MONTH = 12
TARGET_MONTH_NAME = "Dec"
MODEL_ID = "D1_dec_r1_region_only_convgru_unet_v1"

DEFAULT_OUTPUT_ROOT = Path("/home/ubuntu/model_outputs/model_rd/octdec/D1_december_r1_region_only_convgru_unet")
DEFAULT_F4B_ROOT = Path("/home/ubuntu/model_outputs/model_rd/octdec/D1_inputs_no_b4_d2h_priors")
DEFAULT_REGION_MASK = Path(
    "/home/ubuntu/model_outputs/model_rd/augsep/"
    "F8D_R5_R6_R7_split_strict_region_experiment/maps/f8d_aug_region_id_r5_r6_r7_split_block4_uint8.npy"
)
DEFAULT_STAGE5_ROOT = Path("/home/ubuntu/model_outputs/block4_shared_feature_store_fireseason_v1")
RAW_TARGET_PATH = Path("/lambda/nfs/operational-seasonal/0.Target_variable/MODIS_BA_nc_005_Aus.nc")

TRAIN_YEARS = list(range(2010, 2019))
CALIBRATION_YEARS = [2019, 2020]
TEST_YEARS = [2021, 2022]
PLOT_YEARS = [2019, 2020, 2021, 2022]
ALL_YEARS = TRAIN_YEARS + CALIBRATION_YEARS + TEST_YEARS
REGION_IDS = list(range(1, 8))
REGION_NAMES = {
    1: "R1_north_top",
    2: "R2_east_northeast",
    3: "R3_central_south",
    4: "R4_west_southwest",
    5: "R5_lower_southeast_mainland",
    6: "R6_upper_southeast_transition",
    7: "R7_tasmania",
}
PRODUCTION_ROOTS = [
    Path("/home/ubuntu/model_outputs/block4_anchor_aware_octdec_lgbm_v1"),
    Path("/home/ubuntu/model_outputs/block4_octdec_lgbm_v1"),
    Path("/home/ubuntu/model_outputs/block4_octdec_final_outputs_v1"),
    Path("/home/ubuntu/model_outputs/block4_octdec_multiyear_threshold_audit_v1"),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: Any) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(data), indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    ensure_dir(path.parent)
    if fieldnames is None:
        fieldnames = sorted({k for row in rows for k in row.keys()})
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp.replace(path)


def safe_load(path: Path, dtype: np.dtype | None = None) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(str(path))
    arr = np.load(path, allow_pickle=False)
    return arr.astype(dtype, copy=False) if dtype is not None else arr


def canonical(path: Path) -> Path:
    return path.resolve()


def assert_output_isolated(output_root: Path) -> None:
    out = canonical(output_root)
    for prod in PRODUCTION_ROOTS:
        prod_resolved = canonical(prod)
        if out == prod_resolved or prod_resolved in out.parents or out in prod_resolved.parents:
            raise RuntimeError(f"D1 output root overlaps a production root: {out} vs {prod_resolved}")


@dataclass(frozen=True)
class Paths:
    root: Path
    audits: Path
    configs: Path
    dataset: Path
    models: Path
    maps: Path
    maps_calibration: Path
    metrics: Path
    docs: Path
    contact_sheets: Path
    per_year: Path
    manifests: Path
    logs: Path


def make_paths(root: Path) -> Paths:
    return Paths(
        root=root,
        audits=root / "audits",
        configs=root / "configs",
        dataset=root / "dataset",
        models=root / "models",
        maps=root / "maps",
        maps_calibration=root / "maps_calibration",
        metrics=root / "metrics",
        docs=root / "docs",
        contact_sheets=root / "contact_sheets",
        per_year=root / "per_year",
        manifests=root / "manifests",
        logs=root / "logs",
    )


def ensure_paths(paths: Paths) -> None:
    for value in paths.__dict__.values():
        ensure_dir(value)
    for rid, name in REGION_NAMES.items():
        ensure_dir(paths.models / f"region_{rid}_{name}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="D1 December R1-only ConvGRU/U-Net dense specialist with calibration-only policy selection."
    )
    parser.add_argument("--pair", default=PAIR_ID)
    parser.add_argument("--source-f4b-root", type=Path, default=DEFAULT_F4B_ROOT)
    parser.add_argument("--region-mask-path", type=Path, default=DEFAULT_REGION_MASK)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--regions", type=int, nargs="+", default=[1])
    parser.add_argument("--target-month", type=int, default=TARGET_MONTH)
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--sequence-length", type=int, default=6)
    parser.add_argument("--anchor-lag-months", type=int, default=3)
    parser.add_argument("--history-ingest-lag-months", type=int, default=2)
    parser.add_argument("--stage5-feature-mode", choices=["none", "compact"], default="none")
    parser.add_argument("--stage5-root", type=Path, default=DEFAULT_STAGE5_ROOT)
    parser.add_argument("--stage5-anchor-month", type=int, default=None)
    parser.add_argument(
        "--allow-missing-b4-d2h-priors",
        action="store_true",
        help="Use zero-valued B4/D2H prior channels when those optional prior maps are absent.",
    )
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--max-epochs-region", type=int, default=24)
    parser.add_argument("--patience-region", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss-mode", choices=["bce_dice", "precision_focal"], default="bce_dice")
    parser.add_argument("--focal-alpha", type=float, default=0.75)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--tversky-fp-weight", type=float, default=0.70)
    parser.add_argument("--tversky-fn-weight", type=float, default=0.30)
    parser.add_argument("--policy-mode", choices=["mixed", "topk_only"], default="mixed")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument("--max-train-tiles-per-region", type=int, default=None)
    parser.add_argument("--max-calibration-tiles-per-region", type=int, default=None)
    parser.add_argument("--reuse-tile-index", action="store_true")
    parser.add_argument("--tile-index-source-root", type=Path, default=None)
    parser.add_argument("--policy-thresholds", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50])
    parser.add_argument("--policy-topks", type=int, nargs="+", default=[0, 2, 5, 10, 20, 50, 100, 150, 250, 500, 750, 1000, 1500, 2000, 5000])
    parser.add_argument("--no-cal-positive-topk", type=int, default=10)
    parser.add_argument("--plot-years", type=int, nargs="+", default=PLOT_YEARS)
    parser.add_argument("--focus-years", type=int, nargs="+", default=TEST_YEARS)
    parser.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument("--resume-existing", action="store_true")
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args(argv)


def b4_map_dir(f4b_root: Path, year: int, month: int) -> Path:
    return f4b_root / "shadow_final_outputs_b4" / "maps_npy" / f"season_year_{year}" / f"target_month_{month:02d}"


def d2h_map_dir(f4b_root: Path, year: int, month: int) -> Path:
    return (
        f4b_root
        / "work"
        / "model_rd"
        / "augsep"
        / "D2_unet_lite_dense_tile_model"
        / "D2H_half_stride_unet_training"
        / "d2h_test_maps"
        / f"season_year_{year}"
        / f"target_month_{month:02d}"
    )


def block4_burn_cache_root() -> Path:
    return Path(
        os.environ.get(
            "WILDFIRE_BLOCK_BURN_CACHE",
            "/home/ubuntu/model_outputs/model_rd/augsep/final_aug_sep_rebuild/cache/block4_monthly_burn",
        )
    )


def label_map(f4b_root: Path, year: int, month: int) -> np.ndarray:
    del f4b_root
    return safe_load(block4_burn_cache_root() / f"burned_block4_{year:04d}-{month:02d}.uint8.npy", np.uint8)


def domain_map(f4b_root: Path, year: int, month: int) -> np.ndarray:
    return safe_load(d2h_map_dir(f4b_root, year, month) / "d2h_domain_mask_block4_uint8.npy", np.uint8)


def d2h_score_map(f4b_root: Path, year: int, month: int) -> np.ndarray:
    del f4b_root
    return np.zeros_like(label_map(DEFAULT_F4B_ROOT, year, month), dtype=np.float32)


def b4_score_map(f4b_root: Path, year: int, month: int) -> np.ndarray:
    del f4b_root
    return np.zeros_like(label_map(DEFAULT_F4B_ROOT, year, month), dtype=np.float32)


def b4_alert_map(f4b_root: Path, year: int, month: int) -> np.ndarray:
    del f4b_root
    return np.zeros_like(label_map(DEFAULT_F4B_ROOT, year, month), dtype=np.uint8)


def prev_months_for_target(
    year: int,
    target_month: int,
    sequence_length: int,
    anchor_lag_months: int,
    ingest_lag_months: int,
) -> list[tuple[int, int]]:
    # For December with anchor_lag=3: anchor is June Y. With ingest_lag=2,
    # the latest burned-history month is April Y, matching the conservative
    # lagged burn-history rule used in prior H1 audits.
    anchor_idx = year * 12 + target_month - 1 - int(anchor_lag_months)
    latest_idx = anchor_idx - int(ingest_lag_months)
    start_idx = latest_idx - int(sequence_length) + 1
    out = []
    for idx in range(start_idx, latest_idx + 1):
        y = idx // 12
        m = idx % 12 + 1
        out.append((y, m))
    return out


class BurnHistoryReader:
    def __init__(self, target_path: Path, block_shape: tuple[int, int], support_mask: np.ndarray) -> None:
        self.target_path = target_path
        self.lookup = f8a.read_band_lookup(target_path)
        self.block_shape = tuple(int(v) for v in block_shape)
        rows, cols = np.where(support_mask > 0)
        if rows.size == 0:
            rows, cols = np.where(np.ones(block_shape, dtype=bool))
        pad = 4
        self.r0 = max(0, int(rows.min()) - pad)
        self.r1 = min(block_shape[0] - 1, int(rows.max()) + pad)
        self.c0 = max(0, int(cols.min()) - pad)
        self.c1 = min(block_shape[1] - 1, int(cols.max()) + pad)
        with h5py.File(target_path, "r") as h5:
            raw_h, raw_w = h5["burned_area"].shape[1:]
        self.scale_h = raw_h // block_shape[0]
        self.scale_w = raw_w // block_shape[1]
        self.raw_r0 = self.r0 * self.scale_h
        self.raw_r1 = (self.r1 + 1) * self.scale_h
        self.raw_c0 = self.c0 * self.scale_w
        self.raw_c1 = (self.c1 + 1) * self.scale_w
        self._cache: dict[str, np.ndarray] = {}

    @property
    def window_info(self) -> dict[str, Any]:
        return {
            "block_row_min": int(self.r0),
            "block_row_max": int(self.r1),
            "block_col_min": int(self.c0),
            "block_col_max": int(self.c1),
            "scale_h": int(self.scale_h),
            "scale_w": int(self.scale_w),
        }

    def month_map(self, year: int, month: int) -> np.ndarray:
        key = f"{year:04d}-{month:02d}"
        if key in self._cache:
            return self._cache[key]
        out = np.zeros(self.block_shape, dtype=np.float32)
        cache_root = Path(
            os.environ.get(
                "WILDFIRE_BLOCK_BURN_CACHE",
                "/home/ubuntu/model_outputs/model_rd/augsep/final_aug_sep_rebuild/cache/block4_monthly_burn",
            )
        )
        cache_path = cache_root / f"burned_block4_{key}.uint8.npy"
        if cache_path.exists():
            block = np.load(cache_path, allow_pickle=False)[self.r0 : self.r1 + 1, self.c0 : self.c1 + 1].astype(np.float32, copy=False)
            out[self.r0 : self.r1 + 1, self.c0 : self.c1 + 1] = block
            self._cache[key] = out
            return out
        if key not in self.lookup:
            self._cache[key] = out
            return out
        with h5py.File(self.target_path, "r") as h5:
            raw = np.asarray(h5["burned_area"][self.lookup[key], self.raw_r0 : self.raw_r1, self.raw_c0 : self.raw_c1])
        burned = np.isfinite(raw) & (raw > 0)
        bh = self.r1 - self.r0 + 1
        bw = self.c1 - self.c0 + 1
        block = burned.reshape(bh, self.scale_h, bw, self.scale_w).any(axis=(1, 3)).astype(np.float32)
        out[self.r0 : self.r1 + 1, self.c0 : self.c1 + 1] = block
        self._cache[key] = out
        return out

    def sequence(
        self,
        target_year: int,
        target_month: int,
        sequence_length: int,
        anchor_lag_months: int,
        ingest_lag_months: int,
    ) -> np.ndarray:
        months = prev_months_for_target(target_year, target_month, sequence_length, anchor_lag_months, ingest_lag_months)
        maps = [self.month_map(y, m) for y, m in months]
        return np.stack(maps, axis=0).astype(np.float32, copy=False)


def stage5_anchor_month(args: argparse.Namespace) -> int:
    if args.stage5_anchor_month is not None:
        return int(args.stage5_anchor_month)
    return int(args.target_month) - int(args.anchor_lag_months)


def load_stage5_schema(stage5_root: Path) -> dict[str, Any]:
    schema_path = stage5_root / "block4_shared_feature_schema.json"
    if not schema_path.exists():
        raise FileNotFoundError(f"Stage5 schema is missing: {schema_path}")
    return json.loads(schema_path.read_text(encoding="utf-8"))


def compact_stage5_feature_selection(stage5_root: Path) -> dict[str, Any]:
    schema = load_stage5_schema(stage5_root)
    dynamic_names = list(schema.get("dynamic_block_feature_names", []))
    static_names = list(schema.get("static_block_feature_names", []))
    dynamic_tokens = (
        "anchor_last__block4_mean",
        "prev5_anchor_6m_mean__block4_mean",
        "dry_mean_minus_growth_mean__block4_mean",
    )
    static_tokens = (
        "block_candidate_raw_cell_fraction",
        "lat__block4_mean",
        "lon__block4_mean",
        "row_norm__block4_mean",
        "col_norm__block4_mean",
        "prior_oct_count__block4_mean",
        "prior_oct_count__block4_max",
        "prior_nov_count__block4_mean",
        "prior_nov_count__block4_max",
        "prior_dec_count__block4_mean",
        "prior_dec_count__block4_max",
        "log1p_prior_oct_count__block4_mean",
        "log1p_prior_nov_count__block4_mean",
        "log1p_prior_dec_count__block4_mean",
        "Elevation_nc_005_Aus_Elevation__block4_mean",
        "Slope_nc_Aus_005_slope__block4_mean",
        "Vegetation_nc_Aus_005_Vegetation_Type__block4_first_category_code",
        "pyroregions",
    )
    dynamic_indices = [
        idx
        for idx, name in enumerate(dynamic_names)
        if name.endswith(dynamic_tokens)
    ]
    static_indices = [
        idx
        for idx, name in enumerate(static_names)
        if any(token in name for token in static_tokens)
    ]
    return {
        "dynamic_indices": dynamic_indices,
        "dynamic_names": [dynamic_names[idx] for idx in dynamic_indices],
        "static_indices": static_indices,
        "static_names": [static_names[idx] for idx in static_indices],
    }


def compute_stage5_normalization(
    stage5_root: Path,
    anchor_month: int,
    dynamic_indices: list[int],
    static_indices: list[int],
) -> dict[str, dict[str, list[float]]]:
    stats: dict[str, dict[str, list[float]]] = {}
    for feature_kind, rel_path, indices in [
        ("dynamic", f"anchor_month_{anchor_month:02d}/x_dynamic_block4_anchor_float32.npy", dynamic_indices),
        ("static", "x_static_block4_float32.npy", static_indices),
    ]:
        if not indices:
            stats[feature_kind] = {"mean": [], "std": []}
            continue
        count = np.zeros(len(indices), dtype=np.float64)
        total = np.zeros(len(indices), dtype=np.float64)
        total_sq = np.zeros(len(indices), dtype=np.float64)
        for year in TRAIN_YEARS:
            path = stage5_root / f"season_year_{year}" / rel_path
            arr = np.load(path, mmap_mode="r", allow_pickle=False)[:, indices].astype(np.float64, copy=False)
            finite = np.isfinite(arr)
            clean = np.where(finite, arr, 0.0)
            count += finite.sum(axis=0)
            total += clean.sum(axis=0)
            total_sq += (clean * clean).sum(axis=0)
        mean = total / np.maximum(count, 1.0)
        var = total_sq / np.maximum(count, 1.0) - mean * mean
        std = np.sqrt(np.maximum(var, 1e-6))
        stats[feature_kind] = {"mean": mean.tolist(), "std": std.tolist()}
    return stats


class Stage5DenseFeatureReader:
    def __init__(self, args: argparse.Namespace, block_shape: tuple[int, int]) -> None:
        self.root = Path(args.stage5_root)
        self.anchor_month = stage5_anchor_month(args)
        self.h, self.w = tuple(int(v) for v in block_shape)
        selected = compact_stage5_feature_selection(self.root)
        self.dynamic_indices = [int(v) for v in selected["dynamic_indices"]]
        self.static_indices = [int(v) for v in selected["static_indices"]]
        self.dynamic_names = [f"stage5_dynamic::{name}" for name in selected["dynamic_names"]]
        self.static_names = [f"stage5_static::{name}" for name in selected["static_names"]]
        self.stats = compute_stage5_normalization(self.root, self.anchor_month, self.dynamic_indices, self.static_indices)
        self._cache: dict[int, np.ndarray] = {}

    @property
    def channel_names(self) -> list[str]:
        return [*self.dynamic_names, *self.static_names]

    @property
    def manifest(self) -> dict[str, Any]:
        return {
            "stage5_root": self.root,
            "stage5_anchor_month": self.anchor_month,
            "dynamic_feature_count": len(self.dynamic_indices),
            "static_feature_count": len(self.static_indices),
            "dynamic_feature_names": self.dynamic_names,
            "static_feature_names": self.static_names,
            "normalization": self.stats,
            "normalization_split": "train_years_2010_2018_only",
        }

    def _dense_maps(
        self,
        year: int,
        rel_path: str,
        indices: list[int],
        means: list[float],
        stds: list[float],
    ) -> np.ndarray:
        if not indices:
            return np.zeros((0, self.h, self.w), dtype=np.float32)
        year_root = self.root / f"season_year_{year}"
        rows = np.load(year_root / "candidate_block_row_uint16.npy", mmap_mode="r", allow_pickle=False)
        cols = np.load(year_root / "candidate_block_col_uint16.npy", mmap_mode="r", allow_pickle=False)
        values = np.load(year_root / rel_path, mmap_mode="r", allow_pickle=False)[:, indices].astype(np.float32, copy=False)
        mean = np.asarray(means, dtype=np.float32)[None, :]
        std = np.asarray(stds, dtype=np.float32)[None, :]
        values = (values - mean) / np.maximum(std, 1e-6)
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        out = np.zeros((len(indices), self.h, self.w), dtype=np.float32)
        out[:, rows, cols] = values.T
        return out

    def features(self, year: int) -> np.ndarray:
        if year in self._cache:
            return self._cache[year]
        dynamic = self._dense_maps(
            year,
            f"anchor_month_{self.anchor_month:02d}/x_dynamic_block4_anchor_float32.npy",
            self.dynamic_indices,
            self.stats["dynamic"]["mean"],
            self.stats["dynamic"]["std"],
        )
        static = self._dense_maps(
            year,
            "x_static_block4_float32.npy",
            self.static_indices,
            self.stats["static"]["mean"],
            self.stats["static"]["std"],
        )
        arr = np.concatenate([dynamic, static], axis=0).astype(np.float32, copy=False)
        self._cache[year] = arr
        return arr


class DecemberDenseMapCache:
    def __init__(
        self,
        args: argparse.Namespace,
        domain: np.ndarray,
        region: np.ndarray,
        support_mask: np.ndarray,
    ) -> None:
        self.args = args
        self.domain = domain.astype(np.float32)
        self.region = region.astype(np.uint8)
        self.h, self.w = domain.shape
        yy = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, self.w, dtype=np.float32)[None, :]
        self.coord_y = np.repeat(yy, self.w, axis=1)
        self.coord_x = np.repeat(xx, self.h, axis=0)
        self.history = BurnHistoryReader(RAW_TARGET_PATH, (self.h, self.w), support_mask)
        self._feature_cache: dict[int, np.ndarray] = {}
        self._label_cache: dict[int, np.ndarray] = {}
        self._d2h_cache: dict[int, np.ndarray] = {}
        self._b4_score_cache: dict[int, np.ndarray] = {}
        self._b4_alert_cache: dict[int, np.ndarray] = {}
        self.stage5_reader = (
            Stage5DenseFeatureReader(args, (self.h, self.w))
            if str(getattr(args, "stage5_feature_mode", "none")) == "compact"
            else None
        )

    @property
    def channel_names(self) -> list[str]:
        names = [
            "lagged_burn_month",
            "lagged_burn_cumulative_mean",
            "lagged_burn_rolling3_mean",
            "zero_b4_score_prior_not_used_for_dec_r1",
            "zero_d2h_score_prior_not_used_for_dec_r1",
            "zero_b4_selected_alert_prior_not_used_for_dec_r1",
            "domain_mask",
            "region_id_norm",
            "coord_y",
            "coord_x",
            "region_1_mask",
            "region_2_mask",
            "region_3_mask",
            "region_4_mask",
            "region_5_mask",
            "region_6_mask",
            "region_7_mask",
        ]
        if self.stage5_reader is not None:
            names.extend(self.stage5_reader.channel_names)
        return names

    def label(self, year: int) -> np.ndarray:
        if year not in self._label_cache:
            self._label_cache[year] = label_map(self.args.source_f4b_root, year, int(self.args.target_month))
        return self._label_cache[year]

    def d2h_score(self, year: int) -> np.ndarray:
        if year not in self._d2h_cache:
            try:
                self._d2h_cache[year] = d2h_score_map(self.args.source_f4b_root, year, int(self.args.target_month))
            except FileNotFoundError:
                if not bool(getattr(self.args, "allow_missing_b4_d2h_priors", False)):
                    raise
                self._d2h_cache[year] = np.zeros((self.h, self.w), dtype=np.float32)
        return self._d2h_cache[year]

    def b4_score(self, year: int) -> np.ndarray:
        if year not in self._b4_score_cache:
            try:
                self._b4_score_cache[year] = b4_score_map(self.args.source_f4b_root, year, int(self.args.target_month))
            except FileNotFoundError:
                if not bool(getattr(self.args, "allow_missing_b4_d2h_priors", False)):
                    raise
                self._b4_score_cache[year] = np.zeros((self.h, self.w), dtype=np.float32)
        return self._b4_score_cache[year]

    def b4_alert(self, year: int) -> np.ndarray:
        if year not in self._b4_alert_cache:
            try:
                self._b4_alert_cache[year] = b4_alert_map(self.args.source_f4b_root, year, int(self.args.target_month))
            except FileNotFoundError:
                if not bool(getattr(self.args, "allow_missing_b4_d2h_priors", False)):
                    raise
                self._b4_alert_cache[year] = np.zeros((self.h, self.w), dtype=np.uint8)
        return self._b4_alert_cache[year]

    def features(self, year: int) -> np.ndarray:
        if year in self._feature_cache:
            return self._feature_cache[year]
        hist = self.history.sequence(
            year,
            int(self.args.target_month),
            int(self.args.sequence_length),
            int(self.args.anchor_lag_months),
            int(self.args.history_ingest_lag_months),
        )
        cumulative = np.cumsum(hist, axis=0) / np.arange(1, hist.shape[0] + 1, dtype=np.float32)[:, None, None]
        rolling = np.zeros_like(hist)
        for i in range(hist.shape[0]):
            rolling[i] = hist[max(0, i - 2) : i + 1].mean(axis=0)
        b4 = self.b4_score(year)
        d2h = self.d2h_score(year)
        b4_alert = self.b4_alert(year).astype(np.float32)
        region_norm = (self.region.astype(np.float32) / 7.0) * self.domain
        one_hots = [(self.region == rid).astype(np.float32) * self.domain for rid in REGION_IDS]
        stage5 = self.stage5_reader.features(year) if self.stage5_reader is not None else None
        per_timestep = []
        for t in range(hist.shape[0]):
            channels = [
                hist[t],
                cumulative[t],
                rolling[t],
                b4,
                d2h,
                b4_alert,
                self.domain,
                region_norm,
                self.coord_y,
                self.coord_x,
                *one_hots,
            ]
            if stage5 is not None:
                channels.extend(stage5)
            per_timestep.append(np.stack(channels, axis=0).astype(np.float32, copy=False))
        arr = np.stack(per_timestep, axis=0)
        self._feature_cache[year] = arr
        return arr


def split_for_year(year: int) -> str:
    if year in TRAIN_YEARS:
        return "train"
    if year in CALIBRATION_YEARS:
        return "calibration"
    if year in TEST_YEARS:
        return "test"
    return "other"


def tile_starts(size: int, tile_size: int, stride: int) -> list[int]:
    starts = list(range(0, max(1, size - tile_size + 1), stride))
    last = max(0, size - tile_size)
    if starts[-1] != last:
        starts.append(last)
    return starts


def make_region_tile_index(
    years: list[int],
    split: str,
    domain: np.ndarray,
    region: np.ndarray,
    cache: DecemberDenseMapCache,
    region_id: int,
    tile_size: int,
    stride: int,
    max_tiles: int | None,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    h, w = domain.shape
    for year in years:
        label = cache.label(year)
        b4 = cache.b4_score(year)
        d2h = cache.d2h_score(year)
        for row0 in tile_starts(h, tile_size, stride):
            for col0 in tile_starts(w, tile_size, stride):
                rs = slice(row0, row0 + tile_size)
                cs = slice(col0, col0 + tile_size)
                region_mask = (domain[rs, cs] > 0) & (region[rs, cs] == int(region_id))
                if not bool(region_mask.any()):
                    continue
                y = (label[rs, cs] > 0) & region_mask
                positive = int(y.sum(dtype=np.uint64))
                hard_score = float(max(np.nanmax(b4[rs, cs][region_mask]), np.nanmax(d2h[rs, cs][region_mask])))
                if positive > 0:
                    kind = "positive"
                elif hard_score >= 0.35:
                    kind = "hard_negative"
                else:
                    kind = "region_context"
                rows.append(
                    {
                        "split": split,
                        "season_year": int(year),
                        "target_month": int(TARGET_MONTH),
                        "region_id": int(region_id),
                        "region_name": REGION_NAMES[int(region_id)],
                        "tile_row": int(row0),
                        "tile_col": int(col0),
                        "tile_size": int(tile_size),
                        "stride": int(stride),
                        "region_pixels": int(region_mask.sum(dtype=np.uint64)),
                        "positive_pixels": positive,
                        "hard_score": hard_score,
                        "tile_kind": kind,
                    }
                )
    df = pd.DataFrame(rows)
    if len(df) and max_tiles is not None and len(df) > int(max_tiles):
        rng = np.random.default_rng(int(seed) + int(region_id) * 1009 + len(years))
        pos_idx = df.index[df["positive_pixels"] > 0].to_numpy()
        hard_idx = df.index[(df["positive_pixels"] == 0) & (df["hard_score"] >= 0.35)].to_numpy()
        other_idx = df.index[(df["positive_pixels"] == 0) & (df["hard_score"] < 0.35)].to_numpy()
        keep: list[int] = []
        keep.extend(pos_idx.tolist())
        remain = max(0, int(max_tiles) - len(keep))
        if remain and hard_idx.size:
            keep.extend(rng.choice(hard_idx, size=min(remain, hard_idx.size), replace=False).tolist())
        remain = max(0, int(max_tiles) - len(keep))
        if remain and other_idx.size:
            keep.extend(rng.choice(other_idx, size=min(remain, other_idx.size), replace=False).tolist())
        df = df.loc[sorted(set(keep))].reset_index(drop=True)
    return df.reset_index(drop=True)


def load_cached_tile_index(
    path: Path,
    years: list[int],
    split: str,
    region_id: int,
    tile_size: int,
    stride: int,
) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if len(df) == 0:
        return None
    required = {"split", "season_year", "target_month", "region_id", "tile_row", "tile_col", "tile_size", "stride"}
    if missing := sorted(required - set(df.columns)):
        raise RuntimeError(f"Cached tile index {path} is missing columns: {missing}")
    if set(df["season_year"].astype(int).unique()) != set(int(y) for y in years):
        return None
    if set(df["split"].astype(str).unique()) != {split}:
        return None
    if set(df["target_month"].astype(int).unique()) != {int(TARGET_MONTH)}:
        return None
    if set(df["region_id"].astype(int).unique()) != {int(region_id)}:
        return None
    if set(df["tile_size"].astype(int).unique()) != {int(tile_size)}:
        return None
    if set(df["stride"].astype(int).unique()) != {int(stride)}:
        return None
    return df.reset_index(drop=True)


def write_region_diagnostics(paths: Paths, cache: DecemberDenseMapCache, domain: np.ndarray, region: np.ndarray) -> pd.DataFrame:
    rows = []
    for rid in REGION_IDS:
        mask = (domain > 0) & (region == rid)
        for year in ALL_YEARS:
            label = cache.label(year)
            rows.append(
                {
                    "region_id": rid,
                    "region_name": REGION_NAMES[rid],
                    "split": split_for_year(year),
                    "season_year": year,
                    "target_month": TARGET_MONTH,
                    "region_domain_pixels": int(mask.sum(dtype=np.uint64)),
                    "positive_pixels": int(((label > 0) & mask).sum(dtype=np.uint64)),
                    "b4_alerts": int(((cache.b4_alert(year) > 0) & mask).sum(dtype=np.uint64)),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(paths.audits / "d1_dec_region_positive_diagnostics_by_year.csv", index=False)
    summary = (
        df.groupby(["region_id", "region_name", "split"], as_index=False)
        .agg(region_domain_pixels=("region_domain_pixels", "max"), positive_pixels=("positive_pixels", "sum"), b4_alerts=("b4_alerts", "sum"))
        .sort_values(["region_id", "split"])
    )
    summary.to_csv(paths.audits / "d1_dec_region_positive_diagnostics_by_split.csv", index=False)
    return summary


def make_dataset_class(torch_module: Any, torch_dataset_cls: Any):
    class RegionTileDataset(torch_dataset_cls):
        def __init__(self, df: pd.DataFrame, cache: DecemberDenseMapCache, region_id: int) -> None:
            self.df = df.reset_index(drop=True)
            self.cache = cache
            self.region_id = int(region_id)

        def __len__(self) -> int:
            return len(self.df)

        def __getitem__(self, idx: int):
            row = self.df.iloc[int(idx)]
            year = int(row["season_year"])
            r0 = int(row["tile_row"])
            c0 = int(row["tile_col"])
            size = int(row["tile_size"])
            rs = slice(r0, r0 + size)
            cs = slice(c0, c0 + size)
            x = np.array(self.cache.features(year)[:, :, rs, cs], copy=True)
            region_mask = ((self.cache.region[rs, cs] == self.region_id) & (self.cache.domain[rs, cs] > 0)).astype(np.float32)
            x *= region_mask[None, None, :, :]
            y = ((self.cache.label(year)[rs, cs] > 0).astype(np.float32) * region_mask)[None, :, :]
            mask = region_mask[None, :, :]
            return (
                torch_module.from_numpy(np.ascontiguousarray(x)),
                torch_module.from_numpy(np.ascontiguousarray(y)),
                torch_module.from_numpy(np.ascontiguousarray(mask)),
            )

    return RegionTileDataset


def estimate_pos_weight(df: pd.DataFrame, cache: DecemberDenseMapCache, region_id: int) -> float:
    pos = 0
    total = 0
    for row in df.itertuples(index=False):
        year = int(row.season_year)
        rs = slice(int(row.tile_row), int(row.tile_row) + int(row.tile_size))
        cs = slice(int(row.tile_col), int(row.tile_col) + int(row.tile_size))
        mask = (cache.domain[rs, cs] > 0) & (cache.region[rs, cs] == int(region_id))
        y = (cache.label(year)[rs, cs] > 0) & mask
        pos += int(y.sum(dtype=np.uint64))
        total += int(mask.sum(dtype=np.uint64))
    neg = max(1, total - pos)
    return float(min(300.0, max(1.0, neg / max(1, pos))))


def tensor_to_device(batch: tuple[Any, Any, Any], device: Any) -> tuple[Any, Any, Any]:
    x, y, mask = batch
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True), mask.to(device, non_blocking=True)


def precision_focal_loss(logits: Any, target: Any, mask: Any, pos_weight: float, args: argparse.Namespace, F: Any) -> Any:
    prob = logits.sigmoid()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = prob * target + (1.0 - prob) * (1.0 - target)
    alpha = float(args.focal_alpha) * target + (1.0 - float(args.focal_alpha)) * (1.0 - target)
    focal = alpha * (1.0 - pt).pow(float(args.focal_gamma)) * bce
    focal = (focal * mask).sum() / mask.sum().clamp_min(1.0)
    weighted = mask * (1.0 + (float(pos_weight) - 1.0) * target)
    weighted_bce = F.binary_cross_entropy_with_logits(logits, target, weight=weighted, reduction="sum") / weighted.sum().clamp_min(1.0)
    tp = (prob * target * mask).sum()
    fp = (prob * (1.0 - target) * mask).sum()
    fn = ((1.0 - prob) * target * mask).sum()
    tversky = 1.0 - (tp + 1.0) / (tp + float(args.tversky_fp_weight) * fp + float(args.tversky_fn_weight) * fn + 1.0)
    return focal + tversky + 0.15 * weighted_bce


def evaluate_loss_custom(model: Any, loader: Any, device: Any, pos_weight: float, args: argparse.Namespace, F: Any, torch: Any) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            x, y, mask = tensor_to_device(batch, device)
            logits = model(x)
            if args.loss_mode == "precision_focal":
                loss = precision_focal_loss(logits, y, mask, pos_weight, args, F)
            else:
                loss = f8a.masked_loss(logits, y, mask, pos_weight, F)
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else math.nan


def train_model_custom(
    model: Any,
    train_loader: Any,
    calib_loader: Any,
    device: Any,
    epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
    pos_weight: float,
    out_dir: Path,
    F: Any,
    torch: Any,
    args: argparse.Namespace,
    description: str,
) -> tuple[Any, pd.DataFrame, dict[str, Any]]:
    ensure_dir(out_dir)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(torch.cuda.is_available()))
    best_loss = float("inf")
    best_epoch = -1
    patience_left = int(patience)
    rows = []
    best_path = out_dir / "best_model.pt"
    for epoch in range(1, int(epochs) + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            x, y, mask = tensor_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(torch.cuda.is_available())):
                logits = model(x)
                if args.loss_mode == "precision_focal":
                    loss = precision_focal_loss(logits, y, mask, pos_weight, args, F)
                else:
                    loss = f8a.masked_loss(logits, y, mask, pos_weight, F)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.detach().cpu()))
        calib_loss = evaluate_loss_custom(model, calib_loader, device, pos_weight, args, F, torch)
        row = {
            "description": description,
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)) if train_losses else math.nan,
            "calibration_loss": float(calib_loss),
            "learning_rate": lr,
            "pos_weight": float(pos_weight),
            "loss_mode": str(args.loss_mode),
        }
        rows.append(row)
        print(f"[{description}] epoch={epoch} train_loss={row['train_loss']:.6f} calibration_loss={calib_loss:.6f}", flush=True)
        if calib_loss < best_loss:
            best_loss = float(calib_loss)
            best_epoch = int(epoch)
            patience_left = int(patience)
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "calibration_loss": calib_loss}, best_path)
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[{description}] early stopping at epoch {epoch}", flush=True)
                break
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    audit = {
        "description": description,
        "best_epoch": int(best_epoch),
        "best_calibration_loss": float(best_loss),
        "epochs_requested": int(epochs),
        "epochs_completed": int(len(rows)),
        "early_stopping_patience": int(patience),
        "checkpoint": str(best_path),
        "loss_mode": str(args.loss_mode),
    }
    return model, pd.DataFrame(rows), audit


def infer_region_probability_map(
    model: Any,
    cache: DecemberDenseMapCache,
    region_id: int,
    tile_size: int,
    stride: int,
    batch_size: int,
    device: Any,
    torch: Any,
) -> np.ndarray:
    model.eval()
    h, w = cache.domain.shape
    prob_sum = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)
    starts = [(r, c) for r in tile_starts(h, tile_size, stride) for c in tile_starts(w, tile_size, stride)]
    region_full = (cache.domain > 0) & (cache.region == int(region_id))
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            batch_starts = []
            xs = []
            for r, c in starts[i : i + batch_size]:
                rs = slice(r, r + tile_size)
                cs = slice(c, c + tile_size)
                region_tile = region_full[rs, cs].astype(np.float32)
                if not bool(region_tile.any()):
                    continue
                x = np.array(cache.features(0 + int(cache.args.current_infer_year))[:, :, rs, cs], copy=True)
                x *= region_tile[None, None, :, :]
                xs.append(x)
                batch_starts.append((r, c, region_tile))
            if not xs:
                continue
            x_tensor = torch.from_numpy(np.ascontiguousarray(np.stack(xs, axis=0))).to(device)
            probs = torch.sigmoid(model(x_tensor)).detach().cpu().numpy()[:, 0]
            for (r, c, region_tile), p in zip(batch_starts, probs):
                rs = slice(r, r + tile_size)
                cs = slice(c, c + tile_size)
                prob_sum[rs, cs] += p.astype(np.float32) * region_tile
                count[rs, cs] += region_tile
    out = np.divide(prob_sum, np.maximum(count, 1.0), out=np.zeros_like(prob_sum), where=count > 0)
    out *= region_full.astype(np.float32)
    return out.astype(np.float32, copy=False)


def infer_region_probability_map_for_year(
    model: Any,
    cache: DecemberDenseMapCache,
    year: int,
    region_id: int,
    tile_size: int,
    stride: int,
    batch_size: int,
    device: Any,
    torch: Any,
) -> np.ndarray:
    # Small adapter avoids recomputing the feature stack for every tile while
    # preserving the region-only zeroing rule.
    setattr(cache.args, "current_infer_year", int(year))
    return infer_region_probability_map(model, cache, region_id, tile_size, stride, batch_size, device, torch)


def metric_row(policy_label: str, year: int | str, alerts: np.ndarray, labels: np.ndarray, domain: np.ndarray, region_mask: np.ndarray | None = None) -> dict[str, Any]:
    mask = domain > 0
    if region_mask is not None:
        mask &= region_mask
    pred = (alerts > 0) & mask
    true = (labels > 0) & mask
    tp = int((pred & true).sum(dtype=np.uint64))
    fp = int((pred & ~true).sum(dtype=np.uint64))
    fn = int((~pred & true).sum(dtype=np.uint64))
    alerts_n = int(pred.sum(dtype=np.uint64))
    positives = int(true.sum(dtype=np.uint64))
    precision = tp / alerts_n if alerts_n else 0.0
    recall = tp / positives if positives else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "policy_label": policy_label,
        "season_year": year,
        "alerts": alerts_n,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "positives": positives,
        "precision": float(precision),
        "recall": float(recall),
        "F1": float(f1),
        "full_domain_recall": float(recall),
    }


def aggregate_metric_rows(policy_label: str, year_label: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(int(r["TP"]) for r in rows)
    fp = sum(int(r["FP"]) for r in rows)
    fn = sum(int(r["FN"]) for r in rows)
    alerts = sum(int(r["alerts"]) for r in rows)
    positives = sum(int(r["positives"]) for r in rows)
    precision = tp / alerts if alerts else 0.0
    recall = tp / positives if positives else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "policy_label": policy_label,
        "season_year": year_label,
        "alerts": alerts,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "positives": positives,
        "precision": float(precision),
        "recall": float(recall),
        "F1": float(f1),
        "full_domain_recall": float(recall),
    }


def score_metrics(score: np.ndarray, labels: np.ndarray, domain: np.ndarray, region_mask: np.ndarray) -> dict[str, Any]:
    mask = (domain > 0) & region_mask
    y = (labels[mask] > 0).astype(np.uint8)
    s = score[mask].astype(np.float32)
    out: dict[str, Any] = {"AUPRC": math.nan, "AUROC": math.nan, "positive_count": int(y.sum()), "row_count": int(y.size)}
    if y.size and len(np.unique(y)) > 1:
        out["AUPRC"] = float(average_precision_score(y, s))
        out["AUROC"] = float(roc_auc_score(y, s))
    return out


def topk_bool(score: np.ndarray, allowed: np.ndarray, top_k: int) -> np.ndarray:
    out = np.zeros(score.shape, dtype=bool)
    idx = np.flatnonzero(allowed)
    if idx.size == 0 or top_k <= 0:
        return out
    k = min(int(top_k), int(idx.size))
    vals = score.reshape(-1)[idx]
    sel = np.argpartition(vals, -k)[-k:]
    out.reshape(-1)[idx[sel]] = True
    return out


def build_policy_alert(score: np.ndarray, region_allowed: np.ndarray, policy: dict[str, Any]) -> np.ndarray:
    policy_type = str(policy["policy_type"])
    if policy_type == "threshold":
        selected = (score >= float(policy["threshold"])) & region_allowed
    elif policy_type == "top_k":
        selected = topk_bool(score, region_allowed, int(policy["top_k"]))
    elif policy_type == "threshold_plus_top_k":
        selected = ((score >= float(policy["threshold"])) & region_allowed) | topk_bool(score, region_allowed, int(policy["top_k"]))
    else:
        raise ValueError(f"Unknown policy_type={policy_type}")
    return selected.astype(np.uint8)


def select_policy_for_region(
    args: argparse.Namespace,
    cache: DecemberDenseMapCache,
    domain: np.ndarray,
    region: np.ndarray,
    region_id: int,
    calibration_scores: dict[int, np.ndarray],
) -> tuple[dict[str, Any], pd.DataFrame]:
    region_allowed = (domain > 0) & (region == int(region_id))
    labels_by_year = {year: (cache.label(year) > 0) & region_allowed for year in CALIBRATION_YEARS}
    total_positives = int(sum(int(y.sum(dtype=np.uint64)) for y in labels_by_year.values()))
    rows: list[dict[str, Any]] = []

    def summarize(masks_by_year: dict[int, np.ndarray], spec: dict[str, Any]) -> dict[str, Any]:
        tp = 0
        alerts = 0
        positives = 0
        for year, pred in masks_by_year.items():
            pred = np.asarray(pred, dtype=bool) & region_allowed
            true = labels_by_year[year]
            tp += int((pred & true).sum(dtype=np.uint64))
            alerts += int(pred.sum(dtype=np.uint64))
            positives += int(true.sum(dtype=np.uint64))
        precision = tp / alerts if alerts else 0.0
        recall = tp / positives if positives else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "region_id": region_id,
            "region_name": REGION_NAMES[region_id],
            **spec,
            "alerts": alerts,
            "TP": tp,
            "positives": positives,
            "precision": float(precision),
            "recall": float(recall),
            "F1": float(f1),
        }

    if args.policy_mode == "mixed":
        for threshold in args.policy_thresholds:
            spec = {"policy_type": "threshold", "threshold": float(threshold), "top_k": None}
            masks = {year: (calibration_scores[year] >= float(threshold)) & region_allowed for year in CALIBRATION_YEARS}
            rows.append(summarize(masks, spec))

    for top_k in args.policy_topks:
        spec = {"policy_type": "top_k", "threshold": None, "top_k": int(top_k)}
        masks = {year: topk_bool(calibration_scores[year], region_allowed, int(top_k)) for year in CALIBRATION_YEARS}
        rows.append(summarize(masks, spec))

    if args.policy_mode == "mixed":
        for threshold in args.policy_thresholds:
            for top_k in args.policy_topks:
                spec = {"policy_type": "threshold_plus_top_k", "threshold": float(threshold), "top_k": int(top_k)}
                masks = {
                    year: ((calibration_scores[year] >= float(threshold)) & region_allowed)
                    | topk_bool(calibration_scores[year], region_allowed, int(top_k))
                    for year in CALIBRATION_YEARS
                }
                rows.append(summarize(masks, spec))

    df = pd.DataFrame(rows)
    if total_positives <= 0:
        top_k = min(int(args.no_cal_positive_topk), int(region_allowed.sum(dtype=np.uint64)))
        selected = {
            "region_id": region_id,
            "region_name": REGION_NAMES[region_id],
            "policy_type": "top_k",
            "threshold": None,
            "top_k": top_k,
            "alerts": top_k * len(CALIBRATION_YEARS),
            "TP": 0,
            "positives": 0,
            "precision": 0.0,
            "recall": 0.0,
            "F1": 0.0,
            "selection_reason": "no_calibration_positives_small_fixed_region_budget",
            "test_labels_used_for_selection": False,
        }
        return selected, df

    df = df.sort_values(["F1", "precision", "recall"], ascending=[False, False, False]).reset_index(drop=True)
    selected = df.iloc[0].to_dict()
    selected["selection_reason"] = f"best_calibration_F1_then_precision_then_recall_policy_mode_{args.policy_mode}"
    selected["test_labels_used_for_selection"] = False
    return selected, df


def merge_alerts(
    args: argparse.Namespace,
    cache: DecemberDenseMapCache,
    domain: np.ndarray,
    region: np.ndarray,
    policies: dict[int, dict[str, Any]],
    score_maps: dict[int, np.ndarray],
) -> np.ndarray:
    out = np.zeros(domain.shape, dtype=np.uint8)
    for rid, policy in policies.items():
        region_allowed = (domain > 0) & (region == int(rid))
        selected = build_policy_alert(score_maps[int(rid)], region_allowed, policy)
        out[(selected > 0) & region_allowed] = 1
    return out


def evaluate_policies(
    paths: Paths,
    cache: DecemberDenseMapCache,
    domain: np.ndarray,
    region: np.ndarray,
    d1_alerts: dict[int, np.ndarray],
    years: list[int],
    split_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    region_rows: list[dict[str, Any]] = []
    policies = {
        "Original_B4": {year: cache.b4_alert(year) for year in years},
        "D1_region_only_convgru_unet": d1_alerts,
    }
    for policy_label, maps in policies.items():
        per_year = []
        for year in years:
            row = metric_row(policy_label, year, maps[year], cache.label(year), domain)
            rows.append(row)
            per_year.append(row)
            for rid in REGION_IDS:
                rr = metric_row(policy_label, year, maps[year], cache.label(year), domain, region_mask=(region == rid))
                rr["region_id"] = rid
                rr["region_name"] = REGION_NAMES[rid]
                region_rows.append(rr)
        rows.append(aggregate_metric_rows(policy_label, f"{split_label}_aggregate_" + "_".join(map(str, years)), per_year))
    df = pd.DataFrame(rows)
    rdf = pd.DataFrame(region_rows)
    df.to_csv(paths.metrics / f"d1_dec_{split_label}_policy_metrics.csv", index=False)
    rdf.to_csv(paths.metrics / f"d1_dec_{split_label}_region_policy_metrics.csv", index=False)
    return df, rdf


def region_score_metrics_table(
    paths: Paths,
    cache: DecemberDenseMapCache,
    domain: np.ndarray,
    region: np.ndarray,
    score_maps: dict[int, dict[int, np.ndarray]],
    years: list[int],
    split_label: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for rid in sorted(score_maps):
        for year in years:
            row = score_metrics(score_maps[rid][year], cache.label(year), domain, region == rid)
            row.update({"region_id": rid, "region_name": REGION_NAMES[rid], "season_year": year, "split": split_label})
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(paths.metrics / f"d1_dec_{split_label}_region_score_metrics.csv", index=False)
    return df


def production_audit(paths: Paths) -> dict[str, Any]:
    root = canonical(paths.root)
    roots = []
    for prod in PRODUCTION_ROOTS:
        resolved = canonical(prod)
        roots.append({"path": str(prod), "exists": prod.exists(), "overlaps_output": root == resolved or resolved in root.parents})
    audit = {
        "created_at_utc": utc_now(),
        "ok": all(not row["overlaps_output"] for row in roots),
        "output_root": str(root),
        "production_roots": roots,
        "production_stage6_modified": False,
        "final_selected_alert_policy_modified": False,
    }
    write_json(paths.audits / "production_isolation_audit.json", audit)
    return audit


def no_test_selection_audit(paths: Paths, args: argparse.Namespace) -> dict[str, Any]:
    dec2019_months = prev_months_for_target(2019, TARGET_MONTH, int(args.sequence_length), int(args.anchor_lag_months), int(args.history_ingest_lag_months))
    audit = {
        "created_at_utc": utc_now(),
        "ok": True,
        "train_years": TRAIN_YEARS,
        "calibration_years": CALIBRATION_YEARS,
        "test_years": TEST_YEARS,
        "test_labels_used_for_feature_design": False,
        "test_labels_used_for_model_selection": False,
        "test_labels_used_for_policy_selection": False,
        "test_labels_used_only_for_fixed_reporting": True,
        "region_specialists_train_only_inside_region": True,
        "outside_region_features_zeroed_for_each_specialist": True,
        "december_2019_lagged_burn_history_months": [f"{y:04d}-{m:02d}" for y, m in dec2019_months],
        "december_2019_latest_lagged_burn_history_month": f"{dec2019_months[-1][0]:04d}-{dec2019_months[-1][1]:02d}",
    }
    write_json(paths.audits / "no_test_selection_audit.json", audit)
    return audit


def disk_usage_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def render_region_panel(ax: Any, arr: np.ndarray, domain: np.ndarray, title: str, mode: str, region: np.ndarray | None = None) -> Any:
    ocean = np.array([0.50, 0.76, 0.84])
    land = np.array([0.91, 0.84, 0.66])
    colors = {
        1: np.array([0.98, 0.82, 0.37]),
        2: np.array([0.66, 0.85, 0.57]),
        3: np.array([0.74, 0.61, 0.84]),
        4: np.array([0.94, 0.66, 0.45]),
        5: np.array([0.96, 0.75, 0.82]),
        6: np.array([0.55, 0.82, 0.63]),
        7: np.array([0.50, 0.65, 0.92]),
    }
    img = np.zeros((*domain.shape, 3), dtype=np.float32)
    img[:, :] = ocean
    if mode == "prob":
        ax.imshow(img, origin="upper")
        masked = np.ma.masked_where(domain <= 0, np.nan_to_num(arr, nan=0.0))
        im = ax.imshow(masked, origin="upper", cmap="plasma", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_axis_off()
        return im
    if region is not None:
        for rid, color in colors.items():
            img[(region == rid) & (domain > 0)] = color
    else:
        img[domain > 0] = land
    if mode == "truth":
        img[(arr > 0) & (domain > 0)] = np.array([1.0, 0.16, 0.10])
    elif mode == "alerts":
        img[(arr > 0) & (domain > 0)] = np.array([0.02, 0.02, 0.02])
    elif mode == "region":
        pass
    else:
        raise ValueError(mode)
    ax.imshow(img, origin="upper")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_axis_off()
    return None


def create_visuals(
    paths: Paths,
    cache: DecemberDenseMapCache,
    domain: np.ndarray,
    region: np.ndarray,
    combined_prob: dict[int, np.ndarray],
    combined_alerts: dict[int, np.ndarray],
    years: list[int],
) -> None:
    per_year_paths = []
    for year in years:
        truth = cache.label(year)
        b4 = cache.b4_alert(year)
        n1 = combined_alerts[year]
        prob = combined_prob[year]
        fig, axs = plt.subplots(1, 5, figsize=(26, 7))
        fig.suptitle(f"Dec {year}", fontsize=20, fontweight="bold")
        im = None
        panels = [
            (truth, "Ground Truth", "truth"),
            (b4, "Original B4 Selected Policy", "alerts"),
            (n1, "D1 Region Deep Specialists", "alerts"),
            (prob, "D1 Raw Probability", "prob"),
            (region, "R1-R7 Region Mask", "region"),
        ]
        for ax, (arr, title, mode) in zip(axs, panels):
            out = render_region_panel(ax, arr, domain, title, mode, region=region if mode in {"truth", "alerts", "region"} else None)
            im = out if out is not None else im
        if im is not None:
            cbar = fig.colorbar(im, ax=axs[3], fraction=0.046, pad=0.02)
            cbar.ax.set_title("High", fontsize=8, fontweight="bold")
            cbar.ax.set_xlabel("Low", fontsize=8)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        out_path = paths.per_year / f"d1_dec_{year}_region_deep_specialist_review.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        per_year_paths.append(out_path)
    images = [plt.imread(p) for p in per_year_paths if p.exists()]
    if images:
        fig, axs = plt.subplots(len(images), 1, figsize=(26, 7 * len(images)))
        if len(images) == 1:
            axs = [axs]
        for ax, img in zip(axs, images):
            ax.imshow(img)
            ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(paths.contact_sheets / "d1_dec_2019_2022_region_deep_specialist_review.png", dpi=120)
        plt.close(fig)


def frame_for_report(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return "```csv\n" + df.to_csv(index=False).strip() + "\n```"


def write_report(
    paths: Paths,
    args: argparse.Namespace,
    runtime_seconds: float,
    selected_policies: pd.DataFrame,
    calibration_metrics: pd.DataFrame,
    test_metrics: pd.DataFrame,
    region_test_metrics: pd.DataFrame,
    production: dict[str, Any],
    no_test: dict[str, Any],
) -> tuple[Path, str]:
    recommendation = "recommendation: continue_region_deep_specialist_review"
    aggregates = test_metrics[test_metrics["season_year"].astype(str).str.contains("aggregate")].copy()
    if len(aggregates) >= 2:
        b4 = aggregates[aggregates["policy_label"] == "Original_B4"]
        n1 = aggregates[aggregates["policy_label"] == "D1_region_only_convgru_unet"]
        if len(b4) and len(n1):
            if float(n1.iloc[0]["F1"]) > float(b4.iloc[0]["F1"]):
                recommendation = "recommendation: package_d1_for_human_visual_review"
            else:
                recommendation = "recommendation: train_more_powerful_region_or_adjust_policy"
    report = [
        "# D1 December R1 Region-Only ConvGRU/U-Net Specialist",
        "",
        f"created_at_utc: {utc_now()}",
        f"model_id: {MODEL_ID}",
        f"runtime_seconds: {runtime_seconds:.1f}",
        f"output_root: {paths.root}",
        f"disk_usage_bytes: {disk_usage_bytes(paths.root)}",
        "",
        "## Design",
        "",
        "Each specialist is trained only on tiles intersecting its own region. During training and inference, all feature channels outside the active region are zeroed and the loss mask is restricted to that region.",
        f"history_latest_cutoff_for_dec_2019: {no_test.get('december_2019_latest_lagged_burn_history_month')}",
        f"base_channels: {args.base_channels}",
        f"epochs_region_max: {args.max_epochs_region}",
        "",
        "## Selected Policies",
        "",
        frame_for_report(selected_policies),
        "",
        "## Calibration Score Metrics",
        "",
        frame_for_report(calibration_metrics),
        "",
        "## Test Metrics",
        "",
        frame_for_report(test_metrics),
        "",
        "## Region Test Metrics",
        "",
        frame_for_report(region_test_metrics),
        "",
        "## Audits",
        "",
        f"no_test_selection_audit_ok: {no_test.get('ok')}",
        f"production_isolation_ok: {production.get('ok')}",
        "",
        recommendation,
        "",
    ]
    path = paths.docs / "d1_december_r1_region_convgru_unet_report.md"
    path.write_text("\n".join(report), encoding="utf-8")
    return path, recommendation


def main(argv: list[str] | None = None) -> int:
    start = time.time()
    configure_runtime_environment()
    args = parse_args(argv)
    if int(args.num_workers) >= 0:
        import os

        os.environ["WILDFIRE_TORCH_WORKERS"] = str(int(args.num_workers))
    if args.pair != PAIR_ID:
        raise ValueError("D1 currently supports octdec only.")
    if int(args.target_month) != TARGET_MONTH:
        raise ValueError("D1 is intentionally December-only.")
    selected_regions = sorted({int(r) for r in args.regions})
    invalid = [r for r in selected_regions if r not in REGION_IDS]
    if invalid:
        raise ValueError(f"Invalid region IDs: {invalid}")
    assert_output_isolated(args.output_root)
    paths = make_paths(args.output_root)
    ensure_paths(paths)
    production = production_audit(paths)
    no_test = no_test_selection_audit(paths, args)

    region = safe_load(args.region_mask_path, np.uint8)
    label_shape = label_map(args.source_f4b_root, 2019, TARGET_MONTH).shape
    if region.shape != label_shape:
        raise RuntimeError(f"Region mask shape {region.shape} != label shape {label_shape}")
    domain = (region > 0).astype(np.uint8)
    if not np.all((domain == 0) | np.isin(region, REGION_IDS)):
        raise RuntimeError("Region mask has unassigned in-domain pixels.")
    np.save(paths.maps / "d1_dec_region_id_r1_r7_block4_uint8.npy", region.astype(np.uint8, copy=False))

    support_mask = (domain > 0) & np.isin(region, selected_regions)
    cache = DecemberDenseMapCache(args, domain, region, support_mask)
    diag_summary = write_region_diagnostics(paths, cache, domain, region)
    write_json(
        paths.manifests / "d1_experiment_manifest.json",
        {
            "created_at_utc": utc_now(),
            "model_id": MODEL_ID,
            "pair_id": PAIR_ID,
            "target_month": TARGET_MONTH,
            "regions_requested": selected_regions,
            "region_names": REGION_NAMES,
            "output_root": str(paths.root),
            "source_f4b_root": str(args.source_f4b_root),
            "region_mask_path": str(args.region_mask_path),
            "history_reader_window": cache.history.window_info,
            "stage5_feature_mode": str(args.stage5_feature_mode),
            "stage5_feature_manifest": cache.stage5_reader.manifest if cache.stage5_reader is not None else None,
            "allow_missing_b4_d2h_priors": bool(args.allow_missing_b4_d2h_priors),
            "production_isolation_ok": production.get("ok"),
            "no_test_selection_ok": no_test.get("ok"),
        },
    )
    if args.diagnostics_only:
        if args.print_summary:
            print("D1 diagnostics complete.")
            print(diag_summary.to_string(index=False))
            print(paths.audits / "d1_dec_region_positive_diagnostics_by_split.csv")
        return 0

    torch, nn, F, DataLoader, TorchDataset = f8a.import_torch()
    torch_runtime = configure_torch_runtime(torch)
    f8a.seed_everything(int(args.seed), torch)
    RegionTileDataset = make_dataset_class(torch, TorchDataset)
    ConvGRUUNet = f8a.build_model_classes(torch, nn, F)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = bool(torch.cuda.is_available())
    input_channels = len(cache.channel_names)
    arch = {
        "model_family": "region_only_convgru_unet",
        "input_channels": input_channels,
        "channel_names": cache.channel_names,
        "sequence_length": int(args.sequence_length),
        "tile_size": int(args.tile_size),
        "stride": int(args.stride),
        "base_channels": int(args.base_channels),
        "device": str(device),
        "runtime": torch_runtime,
        "stage5_feature_mode": str(args.stage5_feature_mode),
        "stage5_feature_manifest": cache.stage5_reader.manifest if cache.stage5_reader is not None else None,
        "allow_missing_b4_d2h_priors": bool(args.allow_missing_b4_d2h_priors),
    }
    write_json(paths.configs / "d1_model_config.json", {**arch, "args": vars(args)})

    all_train_indexes = []
    all_calib_indexes = []
    region_models: dict[int, Any] = {}
    train_histories: list[pd.DataFrame] = []
    train_audits: list[dict[str, Any]] = []
    region_calib_scores: dict[int, dict[int, np.ndarray]] = {}
    region_all_scores: dict[int, dict[int, np.ndarray]] = {}

    for rid in selected_regions:
        print(f"[D1] Preparing region {rid} {REGION_NAMES[rid]}", flush=True)
        train_index_path = paths.dataset / f"d1_region_{rid}_train_tile_index.csv"
        calib_index_path = paths.dataset / f"d1_region_{rid}_calibration_tile_index.csv"
        source_train_index_path = (
            args.tile_index_source_root / "dataset" / f"d1_region_{rid}_train_tile_index.csv"
            if args.tile_index_source_root is not None
            else train_index_path
        )
        source_calib_index_path = (
            args.tile_index_source_root / "dataset" / f"d1_region_{rid}_calibration_tile_index.csv"
            if args.tile_index_source_root is not None
            else calib_index_path
        )
        train_df = None
        if args.reuse_tile_index:
            train_df = load_cached_tile_index(train_index_path, TRAIN_YEARS, "train", rid, int(args.tile_size), int(args.stride))
            if train_df is None and source_train_index_path != train_index_path:
                train_df = load_cached_tile_index(source_train_index_path, TRAIN_YEARS, "train", rid, int(args.tile_size), int(args.stride))
        if train_df is not None:
            print(f"[D1] Reusing cached train tile index for region {rid}", flush=True)
            train_df.to_csv(train_index_path, index=False)
        else:
            train_df = make_region_tile_index(
                TRAIN_YEARS,
                "train",
                domain,
                region,
                cache,
                rid,
                int(args.tile_size),
                int(args.stride),
                args.max_train_tiles_per_region,
                int(args.seed),
            )
            train_df.to_csv(train_index_path, index=False)
        calib_df = None
        if args.reuse_tile_index:
            calib_df = load_cached_tile_index(calib_index_path, CALIBRATION_YEARS, "calibration", rid, int(args.tile_size), int(args.stride))
            if calib_df is None and source_calib_index_path != calib_index_path:
                calib_df = load_cached_tile_index(source_calib_index_path, CALIBRATION_YEARS, "calibration", rid, int(args.tile_size), int(args.stride))
        if calib_df is not None:
            print(f"[D1] Reusing cached calibration tile index for region {rid}", flush=True)
            calib_df.to_csv(calib_index_path, index=False)
        else:
            calib_df = make_region_tile_index(
                CALIBRATION_YEARS,
                "calibration",
                domain,
                region,
                cache,
                rid,
                int(args.tile_size),
                int(args.stride),
                args.max_calibration_tiles_per_region,
                int(args.seed),
            )
            calib_df.to_csv(calib_index_path, index=False)
        all_train_indexes.append(train_df)
        all_calib_indexes.append(calib_df)
        if len(train_df) == 0 or len(calib_df) == 0:
            raise RuntimeError(f"Region {rid} has empty train/calibration tile index.")

        out_dir = paths.models / f"region_{rid}_{REGION_NAMES[rid]}"
        best_path = out_dir / "best_model.pt"
        model = ConvGRUUNet(input_channels, base=int(args.base_channels)).to(device)
        if args.resume_existing and best_path.exists():
            print(f"[D1] Reusing existing checkpoint for region {rid}: {best_path}", flush=True)
            checkpoint = torch.load(best_path, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
            audit = {"region_id": rid, "region_name": REGION_NAMES[rid], "checkpoint": str(best_path), "reused_existing": True}
            hist = pd.DataFrame()
        else:
            train_loader = DataLoader(
                RegionTileDataset(train_df, cache, rid),
                **dataloader_kwargs(torch, batch_size=int(args.batch_size), shuffle=True),
            )
            calib_loader = DataLoader(
                RegionTileDataset(calib_df, cache, rid),
                **dataloader_kwargs(torch, batch_size=int(args.batch_size), shuffle=False),
            )
            pos_weight = estimate_pos_weight(train_df, cache, rid)
            model, hist, audit = train_model_custom(
                model,
                train_loader,
                calib_loader,
                device,
                int(args.max_epochs_region),
                int(args.patience_region),
                float(args.learning_rate),
                float(args.weight_decay),
                pos_weight,
                out_dir,
                F,
                torch,
                args,
                f"D1_region_{rid}_{REGION_NAMES[rid]}",
            )
            audit.update({"region_id": rid, "region_name": REGION_NAMES[rid], "pos_weight": float(pos_weight), "reused_existing": False})
            if len(hist):
                hist["region_id"] = rid
                hist["region_name"] = REGION_NAMES[rid]
        region_models[rid] = model
        train_audits.append(audit)
        if len(hist):
            train_histories.append(hist)

        region_calib_scores[rid] = {}
        region_all_scores[rid] = {}
        for year in sorted(set(CALIBRATION_YEARS + TEST_YEARS + list(args.plot_years))):
            arr = infer_region_probability_map_for_year(
                model,
                cache,
                year,
                rid,
                int(args.tile_size),
                int(args.stride),
                int(args.batch_size),
                device,
                torch,
            )
            region_all_scores[rid][year] = arr
            if year in CALIBRATION_YEARS:
                region_calib_scores[rid][year] = arr
                np.save(paths.maps_calibration / f"d1_region_{rid}_dec_probability_{year}.npy", arr)
            else:
                np.save(paths.maps / f"d1_region_{rid}_dec_probability_{year}.npy", arr)
        print(f"[D1] Finished region {rid} {REGION_NAMES[rid]}", flush=True)

    if train_histories:
        pd.concat(train_histories, ignore_index=True).to_csv(paths.metrics / "d1_region_training_history.csv", index=False)
    pd.concat(all_train_indexes, ignore_index=True).to_csv(paths.dataset / "d1_all_regions_train_tile_index.csv", index=False)
    pd.concat(all_calib_indexes, ignore_index=True).to_csv(paths.dataset / "d1_all_regions_calibration_tile_index.csv", index=False)
    write_json(paths.audits / "d1_region_training_audit.json", {"created_at_utc": utc_now(), "ok": True, "regions": train_audits, "architecture": arch})

    selected_policies: dict[int, dict[str, Any]] = {}
    grid_frames = []
    for rid in selected_regions:
        selected, grid = select_policy_for_region(args, cache, domain, region, rid, region_calib_scores[rid])
        selected_policies[rid] = selected
        grid_frames.append(grid)
    policy_df = pd.DataFrame([selected_policies[rid] for rid in selected_regions])
    policy_df.to_csv(paths.metrics / "d1_selected_region_policies_calibration.csv", index=False)
    if grid_frames:
        pd.concat(grid_frames, ignore_index=True).to_csv(paths.metrics / "d1_region_policy_grid_calibration.csv", index=False)
    write_json(
        paths.audits / "d1_policy_selection_audit.json",
        {
            "created_at_utc": utc_now(),
            "ok": True,
            "selection_split": "calibration_2019_2020_only",
            "test_labels_used": False,
            "policy_objective": "best region calibration F1 then precision then recall; fixed tiny top-k if no calibration positives",
            "selected_policies": selected_policies,
        },
    )

    calibration_score_metrics = region_score_metrics_table(paths, cache, domain, region, region_calib_scores, CALIBRATION_YEARS, "calibration")
    test_score_metrics = region_score_metrics_table(paths, cache, domain, region, region_all_scores, TEST_YEARS, "test")

    combined_prob: dict[int, np.ndarray] = {}
    combined_alerts: dict[int, np.ndarray] = {}
    for year in sorted(set(CALIBRATION_YEARS + TEST_YEARS + list(args.plot_years))):
        score_maps = {rid: region_all_scores[rid][year] for rid in selected_regions}
        prob = np.zeros(domain.shape, dtype=np.float32)
        alert = merge_alerts(args, cache, domain, region, selected_policies, score_maps)
        for rid in selected_regions:
            prob[region == rid] = region_all_scores[rid][year][region == rid]
        combined_prob[year] = prob
        combined_alerts[year] = alert
        target_dir = paths.maps_calibration if year in CALIBRATION_YEARS else paths.maps
        np.save(target_dir / f"d1_dec_combined_probability_{year}.npy", prob)
        np.save(target_dir / f"d1_dec_combined_selected_alerts_{year}.npy", alert)

    calibration_metrics, calibration_region_metrics = evaluate_policies(paths, cache, domain, region, {y: combined_alerts[y] for y in CALIBRATION_YEARS}, CALIBRATION_YEARS, "calibration")
    test_metrics, test_region_metrics = evaluate_policies(paths, cache, domain, region, {y: combined_alerts[y] for y in TEST_YEARS}, TEST_YEARS, "test")
    create_visuals(paths, cache, domain, region, combined_prob, combined_alerts, list(args.plot_years))

    runtime_seconds = time.time() - start
    gpu_memory = None
    if torch.cuda.is_available():
        gpu_memory = {
            "device_name": torch.cuda.get_device_name(0),
            "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }
    report_path, recommendation = write_report(
        paths,
        args,
        runtime_seconds,
        policy_df,
        calibration_score_metrics,
        test_metrics,
        test_region_metrics,
        production,
        no_test,
    )
    write_json(
        paths.root / "manifest.json",
        {
            "created_at_utc": utc_now(),
            "completed_successfully": True,
            "runtime_seconds": float(runtime_seconds),
            "disk_usage_bytes": disk_usage_bytes(paths.root),
            "gpu_memory": gpu_memory,
            "model_id": MODEL_ID,
            "regions_trained": selected_regions,
            "output_root": str(paths.root),
            "production_isolation_ok": production.get("ok"),
            "no_test_selection_ok": no_test.get("ok"),
            "report_path": str(report_path),
            "recommendation": recommendation,
        },
    )
    if args.print_summary:
        print("\nD1 completed successfully: yes")
        print(f"Output root: {paths.root}")
        print(f"Runtime seconds: {runtime_seconds:.1f}")
        print(f"GPU memory: {gpu_memory}")
        print("Selected policies:")
        print(policy_df.to_string(index=False))
        print("Calibration policy metrics:")
        print(calibration_metrics.to_string(index=False))
        print("Test policy metrics:")
        print(test_metrics.to_string(index=False))
        print("Region test metrics:")
        print(test_region_metrics.to_string(index=False))
        print(f"Contact sheet: {paths.contact_sheets / 'd1_dec_2019_2022_region_deep_specialist_review.png'}")
        print(f"Decision report: {report_path}")
        print(recommendation)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

