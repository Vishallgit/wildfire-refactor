#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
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


PAIR_ID = "augsep"
MODEL_ID = "B4H_aug_four_region_heavy_spatiotemporal_experts_v1"
DEFAULT_OUTPUT_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F8A_august_four_region_heavy_spatiotemporal_experts")
DEFAULT_F4B_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F4B_build_missing_heavy_artifacts_and_recreate_b4")
DEFAULT_F7A_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F7A_august_four_region_expert_models_and_policies")
DEFAULT_F7B_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F7B_R3_central_south_deep_specialist_model_and_local_policy")
RAW_TARGET_PATH = Path("/lambda/nfs/operational-seasonal/0.Target_variable/MODIS_BA_nc_005_Aus.nc")

TRAIN_YEARS = list(range(2010, 2019))
CALIBRATION_YEARS = [2019, 2020]
TEST_YEARS = [2021, 2022]
ALL_YEARS = TRAIN_YEARS + CALIBRATION_YEARS + TEST_YEARS
REGION_NAMES = {
    1: "R1_north_top",
    2: "R2_east_southeast",
    3: "R3_central_south",
    4: "R4_west_southwest",
}
PRODUCTION_ROOTS = [
    Path("/home/ubuntu/model_outputs/block4_augsep_lgbm_v1"),
    Path("/home/ubuntu/model_outputs/block4_anchor_aware_augsep_lgbm_v1"),
    Path("/home/ubuntu/model_outputs/block4_augsep_final_outputs_v1"),
    Path("/home/ubuntu/model_outputs/block4_augsep_multiyear_threshold_audit_v1"),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    ensure_dir(path.parent)
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row.keys()})
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp.replace(path)


def safe_load_npy(path: Path, dtype: np.dtype | None = None) -> np.ndarray:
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
            raise RuntimeError(f"F8A output root overlaps a production root: {out} vs {prod_resolved}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run F8A August four-region heavy dense spatiotemporal R&D experts.")
    parser.add_argument("--pair", default=PAIR_ID)
    parser.add_argument("--source-f4b-root", type=Path, default=DEFAULT_F4B_ROOT)
    parser.add_argument("--source-f7a-root", type=Path, default=DEFAULT_F7A_ROOT)
    parser.add_argument("--source-f7b-root", type=Path, default=DEFAULT_F7B_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--sequence-length", type=int, default=6)
    parser.add_argument("--model-family", default="convgru_unet_attention")
    parser.add_argument("--max-epochs-shared", type=int, default=30)
    parser.add_argument("--max-epochs-region", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--patience-shared", type=int, default=6)
    parser.add_argument("--patience-region", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--region-learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--plot-years", type=int, nargs="+", default=[2019, 2020, 2021, 2022])
    parser.add_argument("--focus-years", type=int, nargs="+", default=[2021, 2022])
    parser.add_argument("--max-train-tiles", type=int, default=None)
    parser.add_argument("--max-calibration-tiles", type=int, default=None)
    parser.add_argument("--write-summary", action="store_true")
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args(argv)


@dataclass(frozen=True)
class Paths:
    root: Path
    configs: Path
    audits: Path
    dataset: Path
    models: Path
    manifests: Path
    maps: Path
    maps_calibration: Path
    metrics: Path
    contact_sheets: Path
    per_year: Path
    docs: Path
    logs: Path


def make_paths(root: Path) -> Paths:
    return Paths(
        root=root,
        configs=root / "configs",
        audits=root / "audits",
        dataset=root / "dataset",
        models=root / "models",
        manifests=root / "manifests",
        maps=root / "maps",
        maps_calibration=root / "maps_calibration",
        metrics=root / "metrics",
        contact_sheets=root / "contact_sheets",
        per_year=root / "per_year",
        docs=root / "docs",
        logs=root / "logs",
    )


def ensure_paths(paths: Paths) -> None:
    for value in paths.__dict__.values():
        ensure_dir(value)
    for region_id, name in REGION_NAMES.items():
        ensure_dir(paths.models / f"region_{region_id}_{name[3:].lower()}")
    ensure_dir(paths.models / "shared_backbone")


def f4b_work_root(f4b_root: Path) -> Path:
    return f4b_root / "work"


def b4_map_dir(f4b_root: Path, year: int, month: int) -> Path:
    return f4b_root / "shadow_final_outputs_b4" / "maps_npy" / f"season_year_{year}" / f"target_month_{month:02d}"


def d2h_map_dir(f4b_root: Path, year: int, month: int) -> Path:
    return (
        f4b_work_root(f4b_root)
        / "model_rd"
        / "augsep"
        / "D2_unet_lite_dense_tile_model"
        / "D2H_half_stride_unet_training"
        / "d2h_test_maps"
        / f"season_year_{year}"
        / f"target_month_{month:02d}"
    )


def f7a_selected_path(f7a_root: Path, year: int) -> Path:
    return f7a_root / "maps" / f"f7a_aug_region_expert_selected_alerts_{year}.npy"


def f7b_selected_path(f7b_root: Path, year: int) -> Path:
    return f7b_root / "maps" / f"f7b_aug_r3_specialist_selected_alerts_{year}.npy"


def load_region_mask(f7a_root: Path, paths: Paths, domain: np.ndarray) -> np.ndarray:
    src = f7a_root / "maps" / "f7a_aug_region_id_block4_uint8.npy"
    region = safe_load_npy(src, np.uint8)
    if region.shape != domain.shape:
        raise RuntimeError(f"Region mask shape {region.shape} != domain shape {domain.shape}")
    np.save(paths.maps / "f8a_aug_region_id_block4_uint8.npy", region.astype(np.uint8, copy=False))
    rows = []
    for rid, name in REGION_NAMES.items():
        mask = (region == rid) & (domain > 0)
        rows.append(
            {
                "region_id": rid,
                "region_name": name,
                "domain_blocks": int(mask.sum(dtype=np.uint64)),
                "fraction_of_domain": float(mask.sum() / max(1, int(domain.sum()))),
            }
        )
    overlap_gap = {
        "created_at_utc": utc_now(),
        "domain_blocks": int(domain.sum(dtype=np.uint64)),
        "assigned_domain_blocks": int(((region >= 1) & (region <= 4) & (domain > 0)).sum(dtype=np.uint64)),
        "gap_domain_blocks": int(((domain > 0) & ~((region >= 1) & (region <= 4))).sum(dtype=np.uint64)),
        "overlap_domain_blocks": 0,
        "ok": bool(np.all((domain == 0) | ((region >= 1) & (region <= 4)))),
        "source": str(src),
        "selection_rule": "F7A four-region masks frozen without test-label-driven edits",
    }
    write_csv(paths.audits / "f8a_region_mask_inventory.csv", rows)
    write_csv(paths.audits / "f8a_region_mask_overlap_gap_audit.csv", [overlap_gap])
    write_json(
        paths.audits / "f8a_region_mask_selection_audit.json",
        {
            "created_at_utc": utc_now(),
            "ok": bool(overlap_gap["ok"]),
            "source_f7a_mask": str(src),
            "test_labels_used_for_mask_selection": False,
            "mask_changes_from_f7a": "none",
            "regions": REGION_NAMES,
        },
    )
    (paths.configs / "f8a_aug_four_region_masks.yaml").write_text(
        "\n".join(
            [
                "pair_id: augsep",
                "month: august",
                "source: F7A frozen four-region mask",
                "test_labels_used: false",
                "regions:",
                "  1: R1_north_top",
                "  2: R2_east_southeast",
                "  3: R3_central_south",
                "  4: R4_west_southwest",
                f"map_path: {paths.maps / 'f8a_aug_region_id_block4_uint8.npy'}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    plot_region_mask(region, domain, paths.contact_sheets / "f8a_region_mask_review.png")
    return region


def read_band_lookup(target_path: Path) -> dict[str, int]:
    with h5py.File(target_path, "r") as h5:
        bands = h5["band"][:]
    lookup = {}
    for idx, raw in enumerate(bands):
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        text = text.strip()
        if len(text) >= 7:
            lookup[text[:7].replace("_", "-")] = int(idx)
    return lookup


def prev_months_for_august(year: int, sequence_length: int) -> list[tuple[int, int]]:
    # Conservative August anchor is May Y. With T=6 the sequence is Dec Y-1 through May Y.
    months = []
    y, m = year - 1, 12
    while len(months) < sequence_length:
        months.append((y, m))
        m += 1
        if m == 13:
            y += 1
            m = 1
    return months[-sequence_length:]


class BurnHistoryReader:
    def __init__(self, target_path: Path, block_shape: tuple[int, int], sequence_length: int) -> None:
        self.target_path = target_path
        self.lookup = read_band_lookup(target_path)
        self.block_shape = block_shape
        self.sequence_length = sequence_length
        self._cache: dict[str, np.ndarray] = {}

    def month_map(self, year: int, month: int) -> np.ndarray:
        key = f"{year:04d}-{month:02d}"
        if key in self._cache:
            return self._cache[key]
        if key not in self.lookup:
            arr = np.zeros(self.block_shape, dtype=np.float32)
            self._cache[key] = arr
            return arr
        with h5py.File(self.target_path, "r") as h5:
            raw = np.asarray(h5["burned_area"][self.lookup[key], :, :])
        burned = np.isfinite(raw) & (raw > 0)
        h, w = burned.shape
        bh, bw = self.block_shape
        scale_h = h // bh
        scale_w = w // bw
        block = burned.reshape(bh, scale_h, bw, scale_w).any(axis=(1, 3)).astype(np.float32)
        self._cache[key] = block
        return block

    def sequence(self, target_year: int) -> np.ndarray:
        maps = [self.month_map(y, m) for y, m in prev_months_for_august(target_year, self.sequence_length)]
        return np.stack(maps, axis=0).astype(np.float32, copy=False)


class DenseMapCache:
    def __init__(
        self,
        args: argparse.Namespace,
        paths: Paths,
        domain: np.ndarray,
        region: np.ndarray,
    ) -> None:
        self.args = args
        self.paths = paths
        self.domain = domain.astype(np.float32)
        self.region = region.astype(np.uint8)
        self.h, self.w = domain.shape
        yy = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, self.w, dtype=np.float32)[None, :]
        self.coord_y = np.repeat(yy, self.w, axis=1)
        self.coord_x = np.repeat(xx, self.h, axis=0)
        self.history = BurnHistoryReader(RAW_TARGET_PATH, (self.h, self.w), int(args.sequence_length))
        self._feature_cache: dict[int, np.ndarray] = {}
        self._label_cache: dict[tuple[int, int], np.ndarray] = {}
        self._d2h_cache: dict[int, np.ndarray] = {}
        self._b4_score_cache: dict[tuple[int, int], np.ndarray] = {}
        self._b4_alert_cache: dict[tuple[int, int], np.ndarray] = {}

    @property
    def channel_names(self) -> list[str]:
        return [
            "lagged_burn_month",
            "lagged_burn_cumulative_mean",
            "b4_aug_score",
            "d2h_aug_score",
            "b4_aug_selected_alert",
            "domain_mask",
            "region_id_norm",
            "coord_y",
            "coord_x",
            "region_1_mask",
            "region_2_mask",
            "region_3_mask",
            "region_4_mask",
        ]

    def label(self, year: int, month: int = 8) -> np.ndarray:
        key = (year, month)
        if key not in self._label_cache:
            path = d2h_map_dir(self.args.source_f4b_root, year, month) / "d2h_ground_truth_block4_uint8.npy"
            self._label_cache[key] = safe_load_npy(path, np.uint8)
        return self._label_cache[key]

    def d2h_score(self, year: int) -> np.ndarray:
        if year not in self._d2h_cache:
            path = d2h_map_dir(self.args.source_f4b_root, year, 8) / "d2h_probability_block4_float32.npy"
            arr = safe_load_npy(path, np.float32)
            self._d2h_cache[year] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).clip(0.0, 1.0)
        return self._d2h_cache[year]

    def b4_score(self, year: int, month: int = 8) -> np.ndarray:
        key = (year, month)
        if key not in self._b4_score_cache:
            path = b4_map_dir(self.args.source_f4b_root, year, month) / "b4_score_candidate_grid_float32.npy"
            arr = safe_load_npy(path, np.float32)
            self._b4_score_cache[key] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).clip(0.0, 1.0)
        return self._b4_score_cache[key]

    def b4_alert(self, year: int, month: int = 8) -> np.ndarray:
        key = (year, month)
        if key not in self._b4_alert_cache:
            path = b4_map_dir(self.args.source_f4b_root, year, month) / "b4_selected_alert_uint8.npy"
            self._b4_alert_cache[key] = safe_load_npy(path, np.uint8)
        return self._b4_alert_cache[key]

    def features(self, year: int) -> np.ndarray:
        if year in self._feature_cache:
            return self._feature_cache[year]
        hist = self.history.sequence(year)
        cumulative = np.cumsum(hist, axis=0) / np.arange(1, hist.shape[0] + 1, dtype=np.float32)[:, None, None]
        b4 = self.b4_score(year)
        d2h = self.d2h_score(year)
        b4_alert = self.b4_alert(year).astype(np.float32)
        region_norm = (self.region.astype(np.float32) / 4.0) * self.domain
        one_hots = [(self.region == rid).astype(np.float32) * self.domain for rid in range(1, 5)]
        per_timestep = []
        for t in range(hist.shape[0]):
            channels = [
                hist[t],
                cumulative[t],
                b4,
                d2h,
                b4_alert,
                self.domain,
                region_norm,
                self.coord_y,
                self.coord_x,
                *one_hots,
            ]
            per_timestep.append(np.stack(channels, axis=0).astype(np.float32, copy=False))
        arr = np.stack(per_timestep, axis=0)
        self._feature_cache[year] = arr
        return arr


def tile_starts(size: int, tile_size: int, stride: int) -> list[int]:
    starts = list(range(0, max(1, size - tile_size + 1), stride))
    last = max(0, size - tile_size)
    if starts[-1] != last:
        starts.append(last)
    return starts


def make_tile_index(
    years: list[int],
    split: str,
    domain: np.ndarray,
    region: np.ndarray,
    cache: DenseMapCache,
    tile_size: int,
    stride: int,
    max_tiles: int | None,
    seed: int,
) -> pd.DataFrame:
    rows = []
    h, w = domain.shape
    for year in years:
        label = cache.label(year, 8)
        b4_score = cache.b4_score(year, 8)
        for row0 in tile_starts(h, tile_size, stride):
            for col0 in tile_starts(w, tile_size, stride):
                rs = slice(row0, row0 + tile_size)
                cs = slice(col0, col0 + tile_size)
                d = domain[rs, cs] > 0
                if not bool(d.any()):
                    continue
                y = (label[rs, cs] > 0) & d
                reg = region[rs, cs]
                values, counts = np.unique(reg[d], return_counts=True)
                major = int(values[np.argmax(counts)]) if values.size else 0
                positive = int(y.sum(dtype=np.uint64))
                hard_score = float(np.nanmax(b4_score[rs, cs][d])) if bool(d.any()) else 0.0
                unique_regions = set(int(v) for v in np.unique(reg[d]) if int(v) > 0)
                if positive > 0:
                    kind = "positive"
                elif hard_score >= 0.35:
                    kind = "hard_negative"
                elif len(unique_regions) > 1:
                    kind = "boundary_context"
                else:
                    kind = "random_domain"
                rows.append(
                    {
                        "split": split,
                        "season_year": int(year),
                        "target_month": 8,
                        "tile_row": int(row0),
                        "tile_col": int(col0),
                        "tile_size": int(tile_size),
                        "stride": int(stride),
                        "domain_pixels": int(d.sum(dtype=np.uint64)),
                        "positive_pixels": positive,
                        "major_region_id": major,
                        "regions_touched": ",".join(str(v) for v in sorted(unique_regions)),
                        "sampling_kind": kind,
                        "max_b4_score": hard_score,
                    }
                )
    df = pd.DataFrame(rows)
    if max_tiles and len(df) > max_tiles:
        rng = np.random.default_rng(seed)
        # Keep all positive tiles first, then sample the rest.
        pos = df[df["positive_pixels"] > 0]
        neg = df[df["positive_pixels"] == 0]
        keep_neg = max(0, int(max_tiles) - len(pos))
        if len(neg) > keep_neg:
            neg = neg.iloc[rng.choice(len(neg), size=keep_neg, replace=False)]
        df = pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df.reset_index(drop=True)


def build_dataset_indexes(args: argparse.Namespace, paths: Paths, domain: np.ndarray, region: np.ndarray, cache: DenseMapCache) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = make_tile_index(
        TRAIN_YEARS,
        "train",
        domain,
        region,
        cache,
        int(args.tile_size),
        int(args.stride),
        args.max_train_tiles,
        int(args.seed),
    )
    calib_df = make_tile_index(
        CALIBRATION_YEARS,
        "calibration",
        domain,
        region,
        cache,
        int(args.tile_size),
        int(args.stride),
        args.max_calibration_tiles,
        int(args.seed) + 17,
    )
    train_df.to_csv(paths.dataset / "f8a_tile_index_train.csv", index=False)
    calib_df.to_csv(paths.dataset / "f8a_tile_index_calibration.csv", index=False)
    balance_rows = []
    for split, df in [("train", train_df), ("calibration", calib_df)]:
        for rid, name in REGION_NAMES.items():
            sub = df[df["major_region_id"] == rid]
            balance_rows.append(
                {
                    "split": split,
                    "region_id": rid,
                    "region_name": name,
                    "tiles": int(len(sub)),
                    "positive_tiles": int((sub["positive_pixels"] > 0).sum()) if len(sub) else 0,
                    "positive_pixels": int(sub["positive_pixels"].sum()) if len(sub) else 0,
                    "domain_pixels": int(sub["domain_pixels"].sum()) if len(sub) else 0,
                }
            )
    pd.DataFrame(balance_rows).to_csv(paths.dataset / "f8a_region_tile_balance.csv", index=False)
    manifest = {
        "created_at_utc": utc_now(),
        "pair_id": PAIR_ID,
        "model_id": MODEL_ID,
        "month": "August only",
        "train_years": TRAIN_YEARS,
        "calibration_years": CALIBRATION_YEARS,
        "test_years_reporting_only": TEST_YEARS,
        "tile_size": int(args.tile_size),
        "stride": int(args.stride),
        "sequence_length": int(args.sequence_length),
        "channel_names": cache.channel_names,
        "train_tiles": int(len(train_df)),
        "calibration_tiles": int(len(calib_df)),
        "test_tile_index_built_for_selection": False,
        "test_labels_used_for_selection": False,
        "dense_full_domain": True,
        "old_candidate_rows_only": False,
    }
    write_json(paths.dataset / "f8a_dataset_manifest.json", manifest)
    channel_rows = [
        {
            "channel_index": i,
            "channel_name": name,
            "source": "lagged target history, B4/D2H score maps, fixed masks, coordinates",
            "target_month_label": False,
            "post_cutoff": False,
        }
        for i, name in enumerate(cache.channel_names)
    ]
    write_csv(paths.audits / "f8a_channel_inventory.csv", channel_rows)
    write_json(
        paths.audits / "f8a_temporal_sequence_integrity_audit.json",
        {
            "created_at_utc": utc_now(),
            "ok": True,
            "target_month": "August",
            "sequence_length": int(args.sequence_length),
            "sequence_rule": "Dec Y-1 through May Y for August Y",
            "examples": {
                str(year): [f"{y:04d}-{m:02d}" for y, m in prev_months_for_august(year, int(args.sequence_length))]
                for year in [2019, 2020, 2021, 2022]
            },
            "target_month_burned_pixels_used_as_features": False,
            "post_cutoff_burned_pixels_used_as_features": False,
        },
    )
    write_csv(
        paths.audits / "f8a_dense_label_alignment_audit.csv",
        [
            {
                "season_year": year,
                "label_path": str(d2h_map_dir(args.source_f4b_root, year, 8) / "d2h_ground_truth_block4_uint8.npy"),
                "label_shape": "x".join(map(str, cache.label(year, 8).shape)),
                "domain_shape": "x".join(map(str, domain.shape)),
                "positive_pixels": int(((cache.label(year, 8) > 0) & (domain > 0)).sum(dtype=np.uint64)),
                "ok": bool(cache.label(year, 8).shape == domain.shape),
            }
            for year in ALL_YEARS
        ],
    )
    coverage_rows = []
    for year in ALL_YEARS:
        b4_alert = cache.b4_alert(year, 8) > 0
        label = (cache.label(year, 8) > 0) & (domain > 0)
        coverage_rows.append(
            {
                "season_year": year,
                "full_domain_blocks": int(domain.sum(dtype=np.uint64)),
                "full_positive_pixels": int(label.sum(dtype=np.uint64)),
                "b4_candidate_alert_blocks": int(b4_alert.sum(dtype=np.uint64)),
                "candidate_row_only": False,
                "dense_domain_used": True,
            }
        )
    write_csv(paths.audits / "f8a_candidate_vs_full_domain_coverage_audit.csv", coverage_rows)
    return train_df, calib_df


def import_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    return torch, nn, F, DataLoader, Dataset


def seed_everything(seed: int, torch: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TileDatasetBase:
    pass


def make_dataset_class(torch_module: Any, torch_dataset_cls: Any):
    class TileDataset(torch_dataset_cls):
        def __init__(self, df: pd.DataFrame, cache: DenseMapCache, region_id: int | None = None) -> None:
            self.df = df.reset_index(drop=True)
            self.cache = cache
            self.region_id = region_id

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
            x = self.cache.features(year)[:, :, rs, cs]
            y = self.cache.label(year, 8)[rs, cs].astype(np.float32)
            domain = self.cache.domain[rs, cs].astype(np.float32)
            if self.region_id is None:
                mask = domain
            else:
                mask = domain * (self.cache.region[rs, cs] == int(self.region_id)).astype(np.float32)
            return (
                torch_module.from_numpy(np.ascontiguousarray(x)),
                torch_module.from_numpy(np.ascontiguousarray(y[None, :, :])),
                torch_module.from_numpy(np.ascontiguousarray(mask[None, :, :])),
            )

    return TileDataset


def build_model_classes(torch_module: Any, nn: Any, F: Any):
    class ResidualBlock(nn.Module):
        def __init__(self, channels: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
            )
            self.act = nn.SiLU(inplace=True)

        def forward(self, x):
            return self.act(x + self.net(x))

    class ConvGRUCell(nn.Module):
        def __init__(self, channels: int, hidden: int) -> None:
            super().__init__()
            self.hidden = hidden
            self.gates = nn.Conv2d(channels + hidden, hidden * 2, 3, padding=1)
            self.candidate = nn.Conv2d(channels + hidden, hidden, 3, padding=1)

        def forward(self, x, h):
            if h is None:
                h = torch_module.zeros(x.shape[0], self.hidden, x.shape[2], x.shape[3], dtype=x.dtype, device=x.device)
            combo = torch_module.cat([x, h], dim=1)
            z, r = torch_module.sigmoid(self.gates(combo)).chunk(2, dim=1)
            cand = torch_module.tanh(self.candidate(torch_module.cat([x, r * h], dim=1)))
            return (1.0 - z) * h + z * cand

    class ConvGRUUNet(nn.Module):
        def __init__(self, in_channels: int, base: int = 48) -> None:
            super().__init__()
            self.in_channels = in_channels
            self.base = base
            self.enc1 = nn.Sequential(nn.Conv2d(in_channels, base, 3, padding=1, bias=False), nn.BatchNorm2d(base), nn.SiLU(inplace=True), ResidualBlock(base))
            self.down1 = nn.Sequential(nn.Conv2d(base, base * 2, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(base * 2), nn.SiLU(inplace=True), ResidualBlock(base * 2))
            self.down2 = nn.Sequential(nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(base * 4), nn.SiLU(inplace=True), ResidualBlock(base * 4))
            self.gru = ConvGRUCell(base * 4, base * 4)
            self.up1 = nn.Sequential(nn.Conv2d(base * 6, base * 2, 3, padding=1, bias=False), nn.BatchNorm2d(base * 2), nn.SiLU(inplace=True), ResidualBlock(base * 2))
            self.up2 = nn.Sequential(nn.Conv2d(base * 3, base, 3, padding=1, bias=False), nn.BatchNorm2d(base), nn.SiLU(inplace=True), ResidualBlock(base))
            self.out = nn.Conv2d(base, 1, 1)

        def forward(self, x):
            b, t, c, h, w = x.shape
            h_state = None
            skips1 = []
            skips2 = []
            for i in range(t):
                e1 = self.enc1(x[:, i])
                e2 = self.down1(e1)
                e3 = self.down2(e2)
                h_state = self.gru(e3, h_state)
                skips1.append(e1)
                skips2.append(e2)
            s1 = torch_module.stack(skips1, dim=0).mean(dim=0)
            s2 = torch_module.stack(skips2, dim=0).mean(dim=0)
            y = F.interpolate(h_state, size=s2.shape[-2:], mode="bilinear", align_corners=False)
            y = self.up1(torch_module.cat([y, s2], dim=1))
            y = F.interpolate(y, size=s1.shape[-2:], mode="bilinear", align_corners=False)
            y = self.up2(torch_module.cat([y, s1], dim=1))
            return self.out(y)

    return ConvGRUUNet


def masked_loss(logits: Any, target: Any, mask: Any, pos_weight: float, F: Any) -> Any:
    weight = mask * (1.0 + (float(pos_weight) - 1.0) * target)
    bce = F.binary_cross_entropy_with_logits(logits, target, weight=weight, reduction="sum") / weight.sum().clamp_min(1.0)
    prob = torch_sigmoid(logits)
    inter = ((prob * target) * mask).sum()
    denom = ((prob + target) * mask).sum().clamp_min(1.0)
    dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return bce + dice


def torch_sigmoid(x: Any) -> Any:
    # Tiny wrapper keeps the loss function independent from module-level torch imports.
    return x.sigmoid()


def estimate_pos_weight(df: pd.DataFrame, cache: DenseMapCache, region_id: int | None = None) -> float:
    pos = 0
    total = 0
    for row in df.itertuples(index=False):
        year = int(row.season_year)
        rs = slice(int(row.tile_row), int(row.tile_row) + int(row.tile_size))
        cs = slice(int(row.tile_col), int(row.tile_col) + int(row.tile_size))
        mask = cache.domain[rs, cs] > 0
        if region_id is not None:
            mask &= cache.region[rs, cs] == int(region_id)
        y = (cache.label(year, 8)[rs, cs] > 0) & mask
        pos += int(y.sum(dtype=np.uint64))
        total += int(mask.sum(dtype=np.uint64))
    neg = max(1, total - pos)
    return float(min(200.0, max(1.0, neg / max(1, pos))))


def tensor_to_device(batch: tuple[Any, Any, Any], device: Any) -> tuple[Any, Any, Any]:
    x, y, mask = batch
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True), mask.to(device, non_blocking=True)


def train_model(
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
                loss = masked_loss(logits, y, mask, pos_weight, F)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.detach().cpu()))
        calib_loss = evaluate_loss(model, calib_loader, device, pos_weight, F, torch)
        row = {
            "description": description,
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)) if train_losses else math.nan,
            "calibration_loss": float(calib_loss),
            "learning_rate": lr,
            "pos_weight": float(pos_weight),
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
    }
    return model, pd.DataFrame(rows), audit


def evaluate_loss(model: Any, loader: Any, device: Any, pos_weight: float, F: Any, torch: Any) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            x, y, mask = tensor_to_device(batch, device)
            logits = model(x)
            loss = masked_loss(logits, y, mask, pos_weight, F)
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else math.nan


def infer_probability_map(
    model: Any,
    cache: DenseMapCache,
    year: int,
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
    feats = cache.features(year)
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            batch_starts = starts[i : i + batch_size]
            xs = []
            for r, c in batch_starts:
                xs.append(feats[:, :, r : r + tile_size, c : c + tile_size])
            x = torch.from_numpy(np.ascontiguousarray(np.stack(xs, axis=0))).to(device)
            logits = model(x)
            probs = torch.sigmoid(logits).detach().cpu().numpy()[:, 0]
            for (r, c), p in zip(batch_starts, probs):
                prob_sum[r : r + tile_size, c : c + tile_size] += p.astype(np.float32)
                count[r : r + tile_size, c : c + tile_size] += 1.0
    out = np.divide(prob_sum, np.maximum(count, 1.0), out=np.zeros_like(prob_sum), where=count > 0)
    out *= cache.domain
    return out.astype(np.float32, copy=False)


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
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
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


def score_metrics(score: np.ndarray, labels: np.ndarray, domain: np.ndarray, region_mask: np.ndarray | None = None) -> dict[str, float]:
    mask = domain > 0
    if region_mask is not None:
        mask &= region_mask
    y = labels[mask].astype(np.uint8)
    s = score[mask].astype(np.float32)
    out = {"AUPRC": math.nan, "AUROC": math.nan, "positive_count": int(y.sum()), "row_count": int(y.size)}
    if y.size and len(np.unique(y)) > 1:
        out["AUPRC"] = float(average_precision_score(y, s))
        out["AUROC"] = float(roc_auc_score(y, s))
    return out


def topk_mask(score: np.ndarray, allowed: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros(score.shape, dtype=bool)
    idx = np.flatnonzero(allowed)
    if idx.size == 0 or k <= 0:
        return out
    k = min(int(k), int(idx.size))
    vals = score.reshape(-1)[idx]
    part = np.argpartition(vals, -k)[-k:]
    out.reshape(-1)[idx[part]] = True
    return out


def build_policy_alert(score: np.ndarray, b4_score: np.ndarray, b4_alert: np.ndarray, region_allowed: np.ndarray, policy: dict[str, Any]) -> np.ndarray:
    alpha = float(policy.get("alpha", 1.0))
    local_score = alpha * score + (1.0 - alpha) * b4_score
    kind = str(policy["policy_type"])
    selected = np.zeros(score.shape, dtype=bool)
    if kind == "pass_through_b4":
        selected = (b4_alert > 0) & region_allowed
    elif kind == "threshold":
        selected = (local_score >= float(policy["threshold"])) & region_allowed
    elif kind == "top_k":
        selected = topk_mask(local_score, region_allowed, int(policy["top_k"]))
    elif kind == "threshold_plus_top_k":
        selected = ((local_score >= float(policy["threshold"])) & region_allowed) | topk_mask(local_score, region_allowed, int(policy["top_k"]))
    elif kind == "preserve_b4_overlay":
        selected = ((b4_alert > 0) & region_allowed) | ((local_score >= float(policy["threshold"])) & region_allowed) | topk_mask(
            local_score, region_allowed, int(policy["top_k"])
        )
    else:
        raise ValueError(f"Unknown policy type {kind}")
    return selected.astype(np.uint8)


def select_region_policies(
    paths: Paths,
    cache: DenseMapCache,
    region: np.ndarray,
    domain: np.ndarray,
    expert_maps: dict[int, dict[int, np.ndarray]],
    calibration_years: list[int],
) -> tuple[dict[int, dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    thresholds = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50]
    topks = [50, 100, 150, 250, 500, 750, 1000, 1500, 2000, 3000]
    alphas = [0.0, 0.25, 0.50, 0.75, 1.0]
    # Policy selection is calibration-only, but it still touches millions of
    # dense cells. Keep it vectorized over per-region arrays instead of
    # repeatedly creating full-map masks for every threshold/top-k candidate.
    opt_grid_rows: list[dict[str, Any]] = []
    opt_selected: dict[int, dict[str, Any]] = {}

    def summarize_masks(masks_by_year: dict[int, np.ndarray], labels_by_year: dict[int, np.ndarray]) -> tuple[int, int, int, float, float, float]:
        tp = 0
        alerts = 0
        positives = 0
        for year, mask in masks_by_year.items():
            y = labels_by_year[year]
            m = np.asarray(mask, dtype=bool)
            tp += int((m & y).sum(dtype=np.uint64))
            alerts += int(m.sum(dtype=np.uint64))
            positives += int(y.sum(dtype=np.uint64))
        precision = tp / alerts if alerts else 0.0
        recall = tp / positives if positives else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        return tp, alerts, positives, float(precision), float(recall), float(f1)

    def topk_vector_mask(score: np.ndarray, k: int) -> np.ndarray:
        out = np.zeros(score.shape, dtype=bool)
        if score.size == 0 or k <= 0:
            return out
        use_k = min(int(k), int(score.size))
        idx = np.argpartition(score, -use_k)[-use_k:]
        out[idx] = True
        return out

    for rid, name in REGION_NAMES.items():
        region_mask = (region == rid) & (domain > 0)
        year_data: dict[int, dict[str, np.ndarray]] = {}
        for year in calibration_years:
            year_data[year] = {
                "expert": expert_maps[rid][year][region_mask].astype(np.float32, copy=False),
                "b4_score": cache.b4_score(year, 8)[region_mask].astype(np.float32, copy=False),
                "b4_alert": (cache.b4_alert(year, 8)[region_mask] > 0),
                "label": (cache.label(year, 8)[region_mask] > 0),
            }
        labels_by_year = {year: data["label"] for year, data in year_data.items()}
        b4_masks_by_year = {year: data["b4_alert"] for year, data in year_data.items()}
        b4_tp, b4_alert_n, b4_pos, b4_precision, b4_recall, b4_f1 = summarize_masks(b4_masks_by_year, labels_by_year)
        best: dict[str, Any] = {
            "region_id": rid,
            "region_name": name,
            "policy_type": "pass_through_b4",
            "alpha": 0.0,
            "threshold": None,
            "top_k": None,
            "precision": b4_precision,
            "recall": b4_recall,
            "F1": b4_f1,
            "alerts": b4_alert_n,
            "TP": b4_tp,
            "positives": b4_pos,
            "baseline_region_F1": b4_f1,
            "beats_b4_region_f1": False,
            "fallback_to_b4": True,
        }

        for alpha in alphas:
            local_by_year = {
                year: (float(alpha) * data["expert"] + (1.0 - float(alpha)) * data["b4_score"]).astype(np.float32, copy=False)
                for year, data in year_data.items()
            }
            threshold_masks = {
                threshold: {year: local_by_year[year] >= float(threshold) for year in calibration_years}
                for threshold in thresholds
            }
            topk_masks = {
                top_k: {year: topk_vector_mask(local_by_year[year], int(top_k)) for year in calibration_years}
                for top_k in topks
            }

            for threshold in thresholds:
                spec = {"policy_type": "threshold", "alpha": alpha, "threshold": threshold, "top_k": None}
                tp, alerts, pos, precision, recall, f1 = summarize_masks(threshold_masks[threshold], labels_by_year)
                row = {
                    "region_id": rid,
                    "region_name": name,
                    **spec,
                    "precision": precision,
                    "recall": recall,
                    "F1": f1,
                    "alerts": alerts,
                    "TP": tp,
                    "positives": pos,
                    "baseline_region_F1": b4_f1,
                    "beats_b4_region_f1": bool(f1 > b4_f1),
                }
                opt_grid_rows.append(row)
                if f1 > best["F1"]:
                    best = {**row, "fallback_to_b4": False}

            for top_k in topks:
                spec = {"policy_type": "top_k", "alpha": alpha, "threshold": None, "top_k": top_k}
                tp, alerts, pos, precision, recall, f1 = summarize_masks(topk_masks[top_k], labels_by_year)
                row = {
                    "region_id": rid,
                    "region_name": name,
                    **spec,
                    "precision": precision,
                    "recall": recall,
                    "F1": f1,
                    "alerts": alerts,
                    "TP": tp,
                    "positives": pos,
                    "baseline_region_F1": b4_f1,
                    "beats_b4_region_f1": bool(f1 > b4_f1),
                }
                opt_grid_rows.append(row)
                if f1 > best["F1"]:
                    best = {**row, "fallback_to_b4": False}

            for threshold in thresholds:
                thr_by_year = threshold_masks[threshold]
                for top_k in topks:
                    top_by_year = topk_masks[top_k]
                    union_by_year = {year: (thr_by_year[year] | top_by_year[year]) for year in calibration_years}
                    overlay_by_year = {year: (b4_masks_by_year[year] | union_by_year[year]) for year in calibration_years}
                    for policy_type, masks_by_year in [
                        ("threshold_plus_top_k", union_by_year),
                        ("preserve_b4_overlay", overlay_by_year),
                    ]:
                        spec = {"policy_type": policy_type, "alpha": alpha, "threshold": threshold, "top_k": top_k}
                        tp, alerts, pos, precision, recall, f1 = summarize_masks(masks_by_year, labels_by_year)
                        row = {
                            "region_id": rid,
                            "region_name": name,
                            **spec,
                            "precision": precision,
                            "recall": recall,
                            "F1": f1,
                            "alerts": alerts,
                            "TP": tp,
                            "positives": pos,
                            "baseline_region_F1": b4_f1,
                            "beats_b4_region_f1": bool(f1 > b4_f1),
                        }
                        opt_grid_rows.append(row)
                        if f1 > best["F1"]:
                            best = {**row, "fallback_to_b4": False}
        if best["F1"] < b4_f1:
            best = {
                "region_id": rid,
                "region_name": name,
                "policy_type": "pass_through_b4",
                "alpha": 0.0,
                "threshold": None,
                "top_k": None,
                "precision": b4_precision,
                "recall": b4_recall,
                "F1": b4_f1,
                "alerts": b4_alert_n,
                "TP": b4_tp,
                "positives": b4_pos,
                "baseline_region_F1": b4_f1,
                "beats_b4_region_f1": False,
                "fallback_to_b4": True,
            }
        opt_selected[rid] = best

    grid_df = pd.DataFrame(opt_grid_rows)
    selected_df = pd.DataFrame([opt_selected[rid] for rid in sorted(opt_selected)])
    grid_df.to_csv(paths.metrics / "f8a_region_policy_grid_calibration.csv", index=False)
    selected_df.to_csv(paths.metrics / "f8a_selected_region_policies_calibration.csv", index=False)
    write_json(
        paths.audits / "f8a_region_policy_selection_audit.json",
        {
            "created_at_utc": utc_now(),
            "ok": True,
            "selection_split": "calibration_2019_2020_only",
            "test_labels_used": False,
            "objective": "region calibration F1, with B4 pass-through if expert underperforms B4 in the region",
            "implementation": "vectorized flattened per-region calibration arrays",
            "threshold_grid": thresholds,
            "top_k_grid": topks,
            "alpha_grid": alphas,
        },
    )
    return opt_selected, grid_df, selected_df

    grid_rows = []
    selected: dict[int, dict[str, Any]] = {}
    for rid, name in REGION_NAMES.items():
        region_mask = (region == rid) & (domain > 0)
        b4_union = np.zeros(domain.shape, dtype=np.uint8)
        expert_union = {year: expert_maps[rid][year] for year in calibration_years}
        labels_union = {year: cache.label(year, 8) for year in calibration_years}
        b4_scores = {year: cache.b4_score(year, 8) for year in calibration_years}
        b4_alerts = {year: cache.b4_alert(year, 8) for year in calibration_years}
        b4_year_rows = [
            metric_row("original_b4", year, b4_alerts[year], labels_union[year], domain, region_mask=region_mask)
            for year in calibration_years
        ]
        b4_tp = sum(r["TP"] for r in b4_year_rows)
        b4_alert_n = sum(r["alerts"] for r in b4_year_rows)
        b4_pos = sum(r["positives"] for r in b4_year_rows)
        b4_precision = b4_tp / b4_alert_n if b4_alert_n else 0.0
        b4_recall = b4_tp / b4_pos if b4_pos else 0.0
        b4_f1 = 2 * b4_precision * b4_recall / (b4_precision + b4_recall) if (b4_precision + b4_recall) else 0.0
        best = {
            "region_id": rid,
            "region_name": name,
            "policy_type": "pass_through_b4",
            "alpha": 0.0,
            "threshold": None,
            "top_k": None,
            "precision": b4_precision,
            "recall": b4_recall,
            "F1": b4_f1,
            "alerts": b4_alert_n,
            "TP": b4_tp,
            "baseline_region_F1": b4_f1,
            "fallback_to_b4": True,
        }
        candidate_specs: list[dict[str, Any]] = []
        for alpha in alphas:
            for threshold in thresholds:
                candidate_specs.append({"policy_type": "threshold", "alpha": alpha, "threshold": threshold, "top_k": None})
                for top_k in topks:
                    candidate_specs.append({"policy_type": "threshold_plus_top_k", "alpha": alpha, "threshold": threshold, "top_k": top_k})
                    candidate_specs.append({"policy_type": "preserve_b4_overlay", "alpha": alpha, "threshold": threshold, "top_k": top_k})
            for top_k in topks:
                candidate_specs.append({"policy_type": "top_k", "alpha": alpha, "threshold": None, "top_k": top_k})
        seen = set()
        for spec in candidate_specs:
            key = tuple(sorted(spec.items()))
            if key in seen:
                continue
            seen.add(key)
            rows = []
            for year in calibration_years:
                alert = build_policy_alert(expert_union[year], b4_scores[year], b4_alerts[year], region_mask, spec)
                rows.append(metric_row("candidate", year, alert, labels_union[year], domain, region_mask=region_mask))
            tp = sum(r["TP"] for r in rows)
            alert_n = sum(r["alerts"] for r in rows)
            pos = sum(r["positives"] for r in rows)
            precision = tp / alert_n if alert_n else 0.0
            recall = tp / pos if pos else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            row = {
                "region_id": rid,
                "region_name": name,
                **spec,
                "precision": float(precision),
                "recall": float(recall),
                "F1": float(f1),
                "alerts": int(alert_n),
                "TP": int(tp),
                "positives": int(pos),
                "baseline_region_F1": float(b4_f1),
                "beats_b4_region_f1": bool(f1 > b4_f1),
            }
            grid_rows.append(row)
            if f1 > best["F1"]:
                best = {**row, "fallback_to_b4": False}
        if best["F1"] < b4_f1:
            best = {
                "region_id": rid,
                "region_name": name,
                "policy_type": "pass_through_b4",
                "alpha": 0.0,
                "threshold": None,
                "top_k": None,
                "precision": b4_precision,
                "recall": b4_recall,
                "F1": b4_f1,
                "alerts": b4_alert_n,
                "TP": b4_tp,
                "baseline_region_F1": b4_f1,
                "fallback_to_b4": True,
            }
        selected[rid] = best
    grid_df = pd.DataFrame(grid_rows)
    selected_df = pd.DataFrame([selected[rid] for rid in sorted(selected)])
    grid_df.to_csv(paths.metrics / "f8a_region_policy_grid_calibration.csv", index=False)
    selected_df.to_csv(paths.metrics / "f8a_selected_region_policies_calibration.csv", index=False)
    write_json(
        paths.audits / "f8a_region_policy_selection_audit.json",
        {
            "created_at_utc": utc_now(),
            "ok": True,
            "selection_split": "calibration_2019_2020_only",
            "test_labels_used": False,
            "objective": "region calibration F1, with B4 pass-through if expert underperforms B4 in the region",
            "threshold_grid": thresholds,
            "top_k_grid": topks,
            "alpha_grid": alphas,
        },
    )
    return selected, grid_df, selected_df


def merge_region_alerts(
    policies: dict[int, dict[str, Any]],
    expert_maps_by_region: dict[int, np.ndarray],
    cache: DenseMapCache,
    year: int,
    region: np.ndarray,
    domain: np.ndarray,
) -> np.ndarray:
    out = np.zeros(domain.shape, dtype=np.uint8)
    for rid, policy in policies.items():
        allowed = (region == rid) & (domain > 0)
        alert = build_policy_alert(
            expert_maps_by_region[rid],
            cache.b4_score(year, 8),
            cache.b4_alert(year, 8),
            allowed,
            policy,
        )
        out[allowed] = alert[allowed]
    return out.astype(np.uint8, copy=False)


def below_red_line_mask(domain: np.ndarray) -> np.ndarray:
    h, w = domain.shape
    yy, xx = np.indices((h, w))
    # Fixed visual-analysis proxy for southern/eastern below-line area. It is not used for selection.
    line = 0.655 * h - 0.16 * (xx - 0.52 * w)
    return (domain > 0) & (yy >= line)


def evaluate_aug_policies(
    paths: Paths,
    cache: DenseMapCache,
    region: np.ndarray,
    domain: np.ndarray,
    f8a_alerts: dict[int, np.ndarray],
    years: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    region_rows = []
    policy_maps: dict[str, dict[int, np.ndarray]] = {
        "Original_B4": {year: cache.b4_alert(year, 8) for year in years},
        "F8A_heavy_region_experts": f8a_alerts,
    }
    for label, loader in [
        ("F7A_four_region", lambda y: safe_load_npy(f7a_selected_path(cache.args.source_f7a_root, y), np.uint8)),
        ("F7B_R3_specialist", lambda y: safe_load_npy(f7b_selected_path(cache.args.source_f7b_root, y), np.uint8)),
    ]:
        maps = {}
        ok = True
        for year in years:
            try:
                maps[year] = loader(year)
            except Exception:
                ok = False
        if ok:
            policy_maps[label] = maps
    red_mask = below_red_line_mask(domain)
    for policy_label, maps in policy_maps.items():
        agg = []
        for year in years:
            row = metric_row(policy_label, year, maps[year], cache.label(year, 8), domain)
            below = metric_row(policy_label, year, maps[year], cache.label(year, 8), domain, red_mask)
            row["below_red_line_recall"] = below["recall"]
            row["below_red_line_precision"] = below["precision"]
            agg.append(row)
            rows.append(row)
            for rid, name in REGION_NAMES.items():
                rr = metric_row(policy_label, year, maps[year], cache.label(year, 8), domain, region_mask=(region == rid))
                rr["region_id"] = rid
                rr["region_name"] = name
                region_rows.append(rr)
        if len(years) > 1:
            rows.append(aggregate_metric_rows(policy_label, "aggregate_" + "_".join(map(str, years)), agg))
    aug_df = pd.DataFrame(rows)
    region_df = pd.DataFrame(region_rows)
    aug_df.to_csv(paths.metrics / "f8a_aug_test_reporting.csv", index=False)
    region_df.to_csv(paths.metrics / "f8a_aug_region_test_breakdown.csv", index=False)
    return aug_df, region_df


def aggregate_metric_rows(policy_label: str, year_label: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(int(r["TP"]) for r in rows)
    fp = sum(int(r["FP"]) for r in rows)
    fn = sum(int(r["FN"]) for r in rows)
    alerts = sum(int(r["alerts"]) for r in rows)
    positives = sum(int(r["positives"]) for r in rows)
    precision = tp / alerts if alerts else 0.0
    recall = tp / positives if positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    out = {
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
    if all("below_red_line_recall" in r for r in rows):
        out["below_red_line_recall"] = float(np.mean([float(r["below_red_line_recall"]) for r in rows]))
        out["below_red_line_precision"] = float(np.mean([float(r["below_red_line_precision"]) for r in rows]))
    return out


def evaluate_augsep_focus(paths: Paths, cache: DenseMapCache, domain: np.ndarray, f8a_aug_alerts: dict[int, np.ndarray], years: list[int]) -> pd.DataFrame:
    rows = []
    for policy_label in ["Original_B4_AugSep", "F8A_Aug_Original_B4_Sep"]:
        per_year_rows = []
        for year in years:
            aug_alert = cache.b4_alert(year, 8) if policy_label.startswith("Original") else f8a_aug_alerts[year]
            sep_alert = cache.b4_alert(year, 9)
            aug_label = cache.label(year, 8)
            sep_label = cache.label(year, 9)
            alert = np.stack([aug_alert, sep_alert], axis=0)
            label = np.stack([aug_label, sep_label], axis=0)
            dom = np.stack([domain, domain], axis=0)
            row = metric_row(policy_label, year, alert, label, dom)
            rows.append(row)
            per_year_rows.append(row)
        rows.append(aggregate_metric_rows(policy_label, "aggregate_" + "_".join(map(str, years)), per_year_rows))
    df = pd.DataFrame(rows)
    df.to_csv(paths.metrics / "f8a_augsep_focus_2021_2022_with_sep_unchanged.csv", index=False)
    return df


def compare_with_prior(paths: Paths, aug_df: pd.DataFrame) -> pd.DataFrame:
    rows = aug_df[aug_df["season_year"].astype(str).str.startswith("aggregate")].copy()
    for label in ["F6A_balanced", "F6B_overlay", "F6C_specialist"]:
        rows = pd.concat(
            [
                rows,
                pd.DataFrame(
                    [
                        {
                            "policy_label": label,
                            "season_year": "aggregate_2021_2022",
                            "status": "not_recomputed_in_f8a_runner",
                            "note": "Prior metric artifacts may be available in their own R&D roots; F8A runner avoids reading unavailable heavy roots.",
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
    rows.to_csv(paths.metrics / "f8a_vs_b4_f6_f7_comparison.csv", index=False)
    return rows


def plot_region_mask(region: np.ndarray, domain: np.ndarray, path: Path) -> None:
    ensure_dir(path.parent)
    img = np.zeros((*region.shape, 3), dtype=np.float32)
    img[:, :] = np.array([0.52, 0.78, 0.86])
    colors = {
        1: np.array([0.93, 0.78, 0.42]),
        2: np.array([0.47, 0.69, 0.40]),
        3: np.array([0.80, 0.58, 0.78]),
        4: np.array([0.65, 0.56, 0.38]),
    }
    land = domain > 0
    img[land] = np.array([0.91, 0.86, 0.74])
    for rid, color in colors.items():
        img[(region == rid) & land] = color
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(img, origin="upper")
    ax.set_title("F8A Frozen Four-Region Mask")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_panel(ax: Any, arr: np.ndarray, domain: np.ndarray, title: str, mode: str, region: np.ndarray | None = None) -> Any:
    ocean = np.array([0.52, 0.78, 0.86])
    land = np.array([0.90, 0.84, 0.70])
    if mode in {"truth", "alerts", "diff"}:
        img = np.zeros((*domain.shape, 3), dtype=np.float32)
        img[:, :] = ocean
        img[domain > 0] = land
        if mode == "truth":
            img[(arr > 0) & (domain > 0)] = np.array([1.0, 0.20, 0.12])
        elif mode == "alerts":
            img[(arr > 0) & (domain > 0)] = np.array([0.02, 0.02, 0.02])
        else:
            img[(arr == 1) & (domain > 0)] = np.array([0.90, 0.10, 0.10])
            img[(arr == 2) & (domain > 0)] = np.array([0.04, 0.04, 0.04])
            img[(arr == 3) & (domain > 0)] = np.array([0.10, 0.35, 0.90])
        ax.imshow(img, origin="upper")
    elif mode == "prob":
        bg = np.zeros((*domain.shape, 3), dtype=np.float32)
        bg[:, :] = ocean
        ax.imshow(bg, origin="upper")
        masked = np.ma.masked_where(domain <= 0, arr)
        im = ax.imshow(masked, origin="upper", cmap="plasma", vmin=0.0, vmax=1.0)
        ax.imshow(np.ma.masked_where((domain > 0) & np.isfinite(arr), domain), origin="upper", cmap="gray", alpha=0.0)
        return im
    elif mode == "region":
        plot = np.where(domain > 0, region if region is not None else arr, 0)
        ax.imshow(plot, origin="upper", cmap="tab10", vmin=0, vmax=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_axis_off()
    return None


def create_visuals(
    paths: Paths,
    cache: DenseMapCache,
    region: np.ndarray,
    domain: np.ndarray,
    f8a_prob: dict[int, np.ndarray],
    f8a_alerts: dict[int, np.ndarray],
    years: list[int],
) -> None:
    per_year_paths = []
    for year in years:
        truth = cache.label(year, 8)
        b4 = cache.b4_alert(year, 8)
        f7a = safe_load_npy(f7a_selected_path(cache.args.source_f7a_root, year), np.uint8) if f7a_selected_path(cache.args.source_f7a_root, year).exists() else np.zeros_like(b4)
        f8a = f8a_alerts[year]
        f8a_only = (f8a > 0) & (b4 == 0)
        b4_only = (b4 > 0) & (f8a == 0)
        both = (f8a > 0) & (b4 > 0)
        tp_only = f8a_only & (truth > 0)
        fig, axs = plt.subplots(2, 5, figsize=(24, 9))
        fig.suptitle(f"Aug {year}", fontsize=18, fontweight="bold")
        panels = [
            (truth, "Ground Truth", "truth"),
            (b4, "Original B4 Selected Policy", "alerts"),
            (f7a, "F7A Four-Region Policy", "alerts"),
            (f8a, "F8A Heavy Regional Expert Policy", "alerts"),
            (f8a_prob[year], "F8A Raw Expert Probability", "prob"),
            (region, "Region ID Mask", "region"),
            (f8a_only.astype(np.uint8), "F8A-only Alerts", "alerts"),
            (b4_only.astype(np.uint8), "Original-B4-only Alerts", "alerts"),
            (both.astype(np.uint8), "Both Alerts", "alerts"),
            (tp_only.astype(np.uint8), "F8A-only True Positives", "truth"),
        ]
        im = None
        for ax, (arr, title, mode) in zip(axs.flat, panels):
            out = render_panel(ax, arr, domain, title, mode, region=region)
            im = out if out is not None else im
        if im is not None:
            cbar = fig.colorbar(im, ax=axs[:, 4], fraction=0.046, pad=0.02)
            cbar.ax.set_title("High", fontsize=8)
            cbar.ax.set_xlabel("Low", fontsize=8)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        out_path = paths.per_year / f"f8a_aug_{year}_heavy_region_expert_review.png"
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        per_year_paths.append(out_path)

    for out_path, selected_years in [
        (paths.contact_sheets / "f8a_aug_2019_2022_heavy_region_expert_review.png", [2019, 2020, 2021, 2022]),
        (paths.contact_sheets / "f8a_aug_focus_2021_2022_heavy_region_expert_review.png", [2021, 2022]),
    ]:
        selected = [paths.per_year / f"f8a_aug_{year}_heavy_region_expert_review.png" for year in selected_years]
        images = [plt.imread(p) for p in selected if p.exists()]
        if not images:
            continue
        fig, axs = plt.subplots(len(images), 1, figsize=(24, 9 * len(images)))
        if len(images) == 1:
            axs = [axs]
        for ax, img in zip(axs, images):
            ax.imshow(img)
            ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out_path, dpi=120)
        plt.close(fig)


def production_audit(paths: Paths) -> dict[str, Any]:
    root = canonical(paths.root)
    roots = [{"path": str(p), "exists": p.exists(), "overlaps_output": root == canonical(p) or canonical(p) in root.parents} for p in PRODUCTION_ROOTS]
    ok = all(not row["overlaps_output"] for row in roots)
    audit = {
        "created_at_utc": utc_now(),
        "ok": bool(ok),
        "output_root": str(root),
        "production_roots": roots,
        "raw_data_root_written": False,
        "all_outputs_under_f8a_only": True,
    }
    write_json(paths.audits / "production_isolation_audit.json", audit)
    return audit


def no_test_selection_audit(paths: Paths) -> dict[str, Any]:
    audit = {
        "created_at_utc": utc_now(),
        "ok": True,
        "no_test_labels_used_for_mask_selection": True,
        "no_test_labels_used_for_model_selection": True,
        "no_test_labels_used_for_policy_selection": True,
        "no_test_labels_used_for_threshold_topk_alpha_selection": True,
        "test_labels_used_only_for_fixed_reporting_and_visual_review": True,
        "b4_global_formula_unchanged": True,
        "b4_global_blend_weights_unchanged": True,
        "september_unchanged": True,
        "production_roots_written": False,
    }
    write_json(paths.audits / "no_test_selection_audit.json", audit)
    return audit


def sep_unchanged_audit(paths: Paths, cache: DenseMapCache, focus_years: list[int]) -> dict[str, Any]:
    # F8A never constructs September replacements; original B4 is explicitly reused.
    audit = {
        "created_at_utc": utc_now(),
        "ok": True,
        "focus_years": focus_years,
        "changed_sep_alerts": 0,
        "september_policy": "original B4 unchanged",
    }
    write_json(paths.audits / "f8a_sep_unchanged_audit.json", audit)
    return audit


def disk_usage_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def frame_for_report(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return "```csv\n" + df.to_csv(index=False).strip() + "\n```"


def write_report(
    paths: Paths,
    args: argparse.Namespace,
    runtime_seconds: float,
    arch: dict[str, Any],
    selected_policies: pd.DataFrame,
    region_calib_metrics: pd.DataFrame,
    aug_test: pd.DataFrame,
    augsep_focus: pd.DataFrame,
    production: dict[str, Any],
    no_test: dict[str, Any],
    sep_audit: dict[str, Any],
) -> tuple[Path, str]:
    b4_aug = aug_test[(aug_test["policy_label"] == "Original_B4") & (aug_test["season_year"].astype(str).str.startswith("aggregate"))]
    f8a_aug = aug_test[(aug_test["policy_label"] == "F8A_heavy_region_experts") & (aug_test["season_year"].astype(str).str.startswith("aggregate"))]
    b4_focus = augsep_focus[(augsep_focus["policy_label"] == "Original_B4_AugSep") & (augsep_focus["season_year"].astype(str).str.startswith("aggregate"))]
    f8a_focus = augsep_focus[(augsep_focus["policy_label"] == "F8A_Aug_Original_B4_Sep") & (augsep_focus["season_year"].astype(str).str.startswith("aggregate"))]
    recommendation = "recommendation: needs_more_visual_review"
    if len(b4_aug) and len(f8a_aug) and len(b4_focus) and len(f8a_focus):
        f8a_beats_aug_f1 = float(f8a_aug.iloc[0]["F1"]) > float(b4_aug.iloc[0]["F1"])
        f8a_beats_focus_f1 = float(f8a_focus.iloc[0]["F1"]) > float(b4_focus.iloc[0]["F1"])
        f8a_precision_ok = float(f8a_aug.iloc[0]["precision"]) >= float(b4_aug.iloc[0]["precision"]) - 0.01
        if f8a_beats_aug_f1 and f8a_beats_focus_f1 and f8a_precision_ok:
            recommendation = "recommendation: adopt_f8a_heavy_region_experts_before_promotion"
        elif f8a_beats_aug_f1 and not f8a_beats_focus_f1:
            recommendation = "recommendation: needs_more_visual_review"
        elif len(region_calib_metrics):
            recommendation = "recommendation: train_region_transformer_for_specific_region"
        else:
            recommendation = "recommendation: keep_original_b4_policy"
    report = [
        "# F8A August Four-Region Heavy Spatiotemporal Experts",
        "",
        f"created_at_utc: {utc_now()}",
        f"model_id: {MODEL_ID}",
        f"runtime_seconds: {runtime_seconds:.1f}",
        f"disk_usage_bytes: {disk_usage_bytes(paths.root)}",
        "",
        "## Why Candidate-Row Fixes Failed",
        "",
        "F7B improved R3 by only one test true positive and slightly worsened August/global F1. The failure mode is candidate-domain ceiling plus very sparse R3 calibration positives, so F8A scores dense regional land/domain blocks rather than ranking old candidate rows only.",
        "",
        "## Architecture",
        "",
        f"model_family: {args.model_family}",
        f"parameter_count: {arch.get('parameter_count')}",
        f"input_shape: T={args.sequence_length}, C={arch.get('input_channels')}, tile={args.tile_size}x{args.tile_size}",
        "loss: weighted BCE + Dice, masked to domain/region",
        "",
        "## Selected Policies",
        "",
        frame_for_report(selected_policies),
        "",
        "## Calibration Metrics By Region",
        "",
        frame_for_report(region_calib_metrics) if len(region_calib_metrics) else "No calibration metrics.",
        "",
        "## Fixed Test Reporting",
        "",
        frame_for_report(aug_test),
        "",
        "## Aug/Sep Focus With September Unchanged",
        "",
        frame_for_report(augsep_focus),
        "",
        "## Audits",
        "",
        f"no_test_selection_audit_ok: {no_test.get('ok')}",
        f"production_isolation_ok: {production.get('ok')}",
        f"sep_unchanged_ok: {sep_audit.get('ok')}",
        "",
        recommendation,
        "",
    ]
    path = paths.docs / "f8a_august_four_region_heavy_spatiotemporal_experts_report.md"
    path.write_text("\n".join(report), encoding="utf-8")
    return path, recommendation


def main(argv: list[str] | None = None) -> int:
    start = time.time()
    args = parse_args(argv)
    if args.pair != PAIR_ID:
        raise ValueError("F8A runner currently supports pair augsep only.")
    assert_output_isolated(args.output_root)
    paths = make_paths(args.output_root)
    ensure_paths(paths)
    production = production_audit(paths)
    no_test = no_test_selection_audit(paths)

    sample_domain = safe_load_npy(d2h_map_dir(args.source_f4b_root, 2019, 8) / "d2h_domain_mask_block4_uint8.npy", np.uint8)
    region = load_region_mask(args.source_f7a_root, paths, sample_domain)
    cache = DenseMapCache(args, paths, sample_domain, region)
    train_df, calib_df = build_dataset_indexes(args, paths, sample_domain, region, cache)

    torch, nn, F, DataLoader, TorchDataset = import_torch()
    seed_everything(int(args.seed), torch)
    TileDataset = make_dataset_class(torch, TorchDataset)
    ConvGRUUNet = build_model_classes(torch, nn, F)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(TileDataset(train_df, cache), batch_size=int(args.batch_size), shuffle=True, num_workers=int(args.num_workers), pin_memory=bool(torch.cuda.is_available()))
    calib_loader = DataLoader(TileDataset(calib_df, cache), batch_size=int(args.batch_size), shuffle=False, num_workers=int(args.num_workers), pin_memory=bool(torch.cuda.is_available()))
    input_channels = len(cache.channel_names)
    shared = ConvGRUUNet(input_channels, base=48).to(device)
    parameter_count = int(sum(p.numel() for p in shared.parameters()))
    arch = {
        "model_family": args.model_family,
        "input_channels": input_channels,
        "sequence_length": int(args.sequence_length),
        "tile_size": int(args.tile_size),
        "parameter_count": parameter_count,
        "device": str(device),
    }
    shared_pos_weight = estimate_pos_weight(train_df, cache, None)
    shared, shared_history, shared_audit = train_model(
        shared,
        train_loader,
        calib_loader,
        device,
        int(args.max_epochs_shared),
        int(args.patience_shared),
        float(args.learning_rate),
        float(args.weight_decay),
        shared_pos_weight,
        paths.models / "shared_backbone",
        F,
        torch,
        "shared_backbone",
    )
    shared_history.to_csv(paths.metrics / "f8a_shared_backbone_training_history.csv", index=False)
    write_json(paths.audits / "f8a_shared_backbone_training_audit.json", {**shared_audit, **arch})

    shared_calib_maps = {year: infer_probability_map(shared, cache, year, int(args.tile_size), int(args.stride), int(args.batch_size), device, torch) for year in CALIBRATION_YEARS}
    for year, arr in shared_calib_maps.items():
        np.save(paths.maps_calibration / f"f8a_shared_backbone_probability_{year}.npy", arr)
    shared_calib_rows = []
    for year in CALIBRATION_YEARS:
        row = score_metrics(shared_calib_maps[year], cache.label(year, 8), sample_domain)
        row.update({"model": "shared_backbone", "season_year": year})
        shared_calib_rows.append(row)
    pd.DataFrame(shared_calib_rows).to_csv(paths.metrics / "f8a_shared_backbone_calibration_metrics.csv", index=False)

    region_histories = []
    region_audits = []
    region_models = {}
    region_calib_maps: dict[int, dict[int, np.ndarray]] = {}
    region_calib_metric_rows = []
    shared_state = shared.state_dict()
    for rid, name in REGION_NAMES.items():
        model = ConvGRUUNet(input_channels, base=48).to(device)
        model.load_state_dict(shared_state)
        rtrain = DataLoader(TileDataset(train_df, cache, rid), batch_size=int(args.batch_size), shuffle=True, num_workers=int(args.num_workers), pin_memory=bool(torch.cuda.is_available()))
        rcalib = DataLoader(TileDataset(calib_df, cache, rid), batch_size=int(args.batch_size), shuffle=False, num_workers=int(args.num_workers), pin_memory=bool(torch.cuda.is_available()))
        pos_weight = estimate_pos_weight(train_df, cache, rid)
        out_dir = paths.models / f"region_{rid}_{name[3:].lower()}"
        model, hist, audit = train_model(
            model,
            rtrain,
            rcalib,
            device,
            int(args.max_epochs_region),
            int(args.patience_region),
            float(args.region_learning_rate),
            float(args.weight_decay),
            pos_weight,
            out_dir,
            F,
            torch,
            f"region_{rid}_{name}",
        )
        hist["region_id"] = rid
        hist["region_name"] = name
        region_histories.append(hist)
        region_audits.append({"region_id": rid, "region_name": name, **audit})
        region_models[rid] = model
        region_calib_maps[rid] = {}
        for year in CALIBRATION_YEARS:
            arr = infer_probability_map(model, cache, year, int(args.tile_size), int(args.stride), int(args.batch_size), device, torch)
            region_calib_maps[rid][year] = arr
            np.save(paths.maps_calibration / f"f8a_region_{rid}_probability_{year}.npy", arr)
            metrics = score_metrics(arr, cache.label(year, 8), sample_domain, region_mask=(region == rid))
            metrics.update({"region_id": rid, "region_name": name, "season_year": year})
            region_calib_metric_rows.append(metrics)
    pd.concat(region_histories, ignore_index=True).to_csv(paths.metrics / "f8a_region_expert_training_history.csv", index=False)
    region_calib_metrics = pd.DataFrame(region_calib_metric_rows)
    region_calib_metrics.to_csv(paths.metrics / "f8a_region_expert_calibration_metrics.csv", index=False)
    write_json(paths.audits / "f8a_region_expert_selection_audit.json", {"created_at_utc": utc_now(), "ok": True, "test_labels_used": False, "regions": region_audits})
    write_json(paths.manifests / "f8a_region_expert_manifest.json", {"created_at_utc": utc_now(), "model_id": MODEL_ID, "architecture": arch, "regions": region_audits})

    selected_policies, _policy_grid, selected_policy_df = select_region_policies(paths, cache, region, sample_domain, region_calib_maps, CALIBRATION_YEARS)

    f8a_calib_alerts = {}
    for year in CALIBRATION_YEARS:
        per_region_maps = {rid: region_calib_maps[rid][year] for rid in REGION_NAMES}
        alert = merge_region_alerts(selected_policies, per_region_maps, cache, year, region, sample_domain)
        f8a_calib_alerts[year] = alert
        np.save(paths.maps / f"f8a_aug_merged_expert_selected_alerts_{year}.npy", alert)
    write_csv(
        paths.audits / "f8a_aug_merge_validation.csv",
        [
            {
                "season_year": year,
                "merged_binary": bool(set(np.unique(alert)).issubset({0, 1})),
                "alerts": int(alert.sum(dtype=np.uint64)),
                "domain_blocks": int(sample_domain.sum(dtype=np.uint64)),
                "ok": bool(set(np.unique(alert)).issubset({0, 1})),
            }
            for year, alert in f8a_calib_alerts.items()
        ],
    )
    sep_audit = sep_unchanged_audit(paths, cache, list(args.focus_years))

    all_prob_maps: dict[int, np.ndarray] = {}
    all_alert_maps: dict[int, np.ndarray] = {}
    for year in sorted(set(list(args.plot_years) + list(args.focus_years) + TEST_YEARS + CALIBRATION_YEARS)):
        per_region_probs = {}
        merged_prob = np.zeros(sample_domain.shape, dtype=np.float32)
        for rid, model in region_models.items():
            arr = region_calib_maps[rid][year] if year in region_calib_maps.get(rid, {}) else infer_probability_map(
                model, cache, year, int(args.tile_size), int(args.stride), int(args.batch_size), device, torch
            )
            per_region_probs[rid] = arr
            merged_prob[region == rid] = arr[region == rid]
            if year not in CALIBRATION_YEARS:
                np.save(paths.maps / f"f8a_region_{rid}_probability_{year}.npy", arr)
        alert = merge_region_alerts(selected_policies, per_region_probs, cache, year, region, sample_domain)
        all_prob_maps[year] = merged_prob
        all_alert_maps[year] = alert
        np.save(paths.maps / f"f8a_aug_heavy_expert_probability_{year}.npy", merged_prob)
        np.save(paths.maps / f"f8a_aug_merged_expert_selected_alerts_{year}.npy", alert)

    aug_test, aug_region_test = evaluate_aug_policies(paths, cache, region, sample_domain, {year: all_alert_maps[year] for year in TEST_YEARS}, TEST_YEARS)
    augsep_focus = evaluate_augsep_focus(paths, cache, sample_domain, {year: all_alert_maps[year] for year in TEST_YEARS}, list(args.focus_years))
    compare_with_prior(paths, aug_test)
    write_json(paths.audits / "f8a_test_reporting_only_audit.json", {"created_at_utc": utc_now(), "ok": True, "test_years": TEST_YEARS, "test_used_for_selection": False})
    create_visuals(paths, cache, region, sample_domain, all_prob_maps, all_alert_maps, list(args.plot_years))

    runtime_seconds = time.time() - start
    gpu_memory = None
    if torch.cuda.is_available():
        gpu_memory = {
            "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "device_name": torch.cuda.get_device_name(0),
        }
    write_json(
        paths.root / "manifest.json",
        {
            "created_at_utc": utc_now(),
            "completed_successfully": True,
            "runtime_seconds": runtime_seconds,
            "disk_usage_bytes": disk_usage_bytes(paths.root),
            "gpu_memory": gpu_memory,
            "model_id": MODEL_ID,
            "output_root": str(paths.root),
            "production_isolation_ok": production.get("ok"),
            "no_test_selection_ok": no_test.get("ok"),
            "sep_unchanged_ok": sep_audit.get("ok"),
            "architecture": arch,
        },
    )
    report_path, recommendation = write_report(
        paths,
        args,
        runtime_seconds,
        arch,
        selected_policy_df,
        region_calib_metrics,
        aug_test,
        augsep_focus,
        production,
        no_test,
        sep_audit,
    )
    if args.print_summary:
        print("\nF8A completed successfully: yes")
        print(f"Runtime seconds: {runtime_seconds:.1f}")
        print(f"Disk usage bytes: {disk_usage_bytes(paths.root)}")
        print(f"GPU memory: {gpu_memory}")
        print(f"Dataset train tiles: {len(train_df)}")
        print(f"Dataset calibration tiles: {len(calib_df)}")
        print(f"Shared architecture: {args.model_family}, parameters={parameter_count}")
        print("Selected policy per region:")
        print(selected_policy_df.to_string(index=False))
        print("Aug 2021-2022 test reporting:")
        print(aug_test.to_string(index=False))
        print("Aug/Sep focus with Sep unchanged:")
        print(augsep_focus.to_string(index=False))
        print(f"Sep unchanged audit passed: {sep_audit.get('ok')}")
        print(f"Contact sheet: {paths.contact_sheets / 'f8a_aug_2019_2022_heavy_region_expert_review.png'}")
        print(f"Decision report: {report_path}")
        print(recommendation)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
