#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import run_f8a_august_four_region_heavy_spatiotemporal_experts as f8a  # noqa: E402
from wildfire_pipeline.resource_utils import configure_runtime_environment, configure_torch_runtime, dataloader_kwargs  # noqa: E402


DEFAULT_OUTPUT_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F8B_R2_strict_region_only_spatiotemporal_expert")
DEFAULT_F4B_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F4B_build_missing_heavy_artifacts_and_recreate_b4")
DEFAULT_F7A_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F7A_august_four_region_expert_models_and_policies")
DEFAULT_REGION_ID = 2
REGION_NAMES = {
    **f8a.REGION_NAMES,
    5: "R5_remaining_southeast_mainland",
    6: "R6_upper_southeast_transition",
    7: "R7_tasmania",
}


def region_name(region_id: int) -> str:
    return REGION_NAMES[int(region_id)]


def model_id(region_id: int) -> str:
    return f"F8B_R{int(region_id)}_strict_region_only_spatiotemporal_expert"


def file_prefix(region_id: int) -> str:
    return f"f8b_r{int(region_id)}_strict"


def default_output_root(region_id: int) -> Path:
    return Path(f"/home/ubuntu/model_outputs/model_rd/augsep/{model_id(region_id)}")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Paths:
    root: Path
    configs: Path
    audits: Path
    dataset: Path
    models: Path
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
        maps=root / "maps",
        maps_calibration=root / "maps_calibration",
        metrics=root / "metrics",
        contact_sheets=root / "contact_sheets",
        per_year=root / "per_year",
        docs=root / "docs",
        logs=root / "logs",
    )


def ensure_paths(paths: Paths, region_id: int) -> None:
    for p in paths.__dict__.values():
        f8a.ensure_dir(p)
    f8a.ensure_dir(paths.models / f"r{int(region_id)}_strict_region_only")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train strict one-region-only August spatiotemporal expert from scratch.")
    parser.add_argument("--pair", default="augsep")
    parser.add_argument("--region-id", type=int, choices=[1, 2, 3, 4, 5, 6, 7], default=DEFAULT_REGION_ID)
    parser.add_argument("--region-mask-path", type=Path, default=None)
    parser.add_argument("--source-f4b-root", type=Path, default=DEFAULT_F4B_ROOT)
    parser.add_argument("--source-f7a-root", type=Path, default=DEFAULT_F7A_ROOT)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--sequence-length", type=int, default=6)
    parser.add_argument("--model-family", default="convgru_unet_attention_strict_region_only")
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-tiles", type=int, default=None)
    parser.add_argument("--max-calibration-tiles", type=int, default=None)
    parser.add_argument("--resume-existing", action="store_true", help="Reuse an existing best_model.pt and rescore maps instead of retraining.")
    parser.add_argument("--plot-years", type=int, nargs="+", default=[2019, 2020, 2021, 2022])
    parser.add_argument("--focus-years", type=int, nargs="+", default=[2021, 2022])
    parser.add_argument("--write-summary", action="store_true")
    parser.add_argument("--print-summary", action="store_true")
    args = parser.parse_args(argv)
    if args.output_root is None:
        args.output_root = default_output_root(int(args.region_id))
    return args


class StrictRegionDenseMapCache(f8a.DenseMapCache):
    @property
    def channel_names(self) -> list[str]:
        rid = int(self.args.region_id)
        max_region_id = max(4, int(np.nanmax(self.region)))
        names = [
            "lagged_burn_month",
            "lagged_burn_cumulative_mean",
            "b4_aug_score",
            "d2h_aug_score",
            "b4_aug_selected_alert",
            "domain_mask",
            "region_id_norm",
            "coord_y",
            "coord_x",
        ]
        names.extend([f"region_{one_hot_id}_mask" for one_hot_id in range(1, max_region_id + 1)])
        return [
            f"strict_r{rid}_{name}" for name in names
        ]

    def features(self, year: int) -> np.ndarray:
        if year in self._feature_cache:
            return self._feature_cache[year]
        mask = self.domain.astype(np.float32)
        hist = self.history.sequence(year) * mask[None, :, :]
        cumulative = (np.cumsum(hist, axis=0) / np.arange(1, hist.shape[0] + 1, dtype=np.float32)[:, None, None]) * mask[None, :, :]
        b4 = self.b4_score(year) * mask
        d2h = self.d2h_score(year) * mask
        b4_alert = self.b4_alert(year).astype(np.float32) * mask
        max_region_id = max(4, int(np.nanmax(self.region)))
        region_norm = (self.region.astype(np.float32) / float(max_region_id)) * mask
        one_hots = [((self.region == rid).astype(np.float32) * mask) for rid in range(1, max_region_id + 1)]
        per_timestep = []
        for t in range(hist.shape[0]):
            channels = [
                hist[t],
                cumulative[t],
                b4,
                d2h,
                b4_alert,
                mask,
                region_norm,
                self.coord_y * mask,
                self.coord_x * mask,
                *one_hots,
            ]
            per_timestep.append(np.stack(channels, axis=0).astype(np.float32, copy=False))
        arr = np.stack(per_timestep, axis=0)
        self._feature_cache[year] = arr
        return arr


def crop_slices_for_domain(domain: np.ndarray, tile_size: int, pad: int | None = None) -> tuple[slice, slice]:
    ys, xs = np.nonzero(domain > 0)
    if ys.size == 0 or xs.size == 0:
        raise ValueError("Cannot crop an empty strict region domain.")
    h, w = domain.shape
    pad = int(tile_size if pad is None else pad)
    r0 = max(0, int(ys.min()) - pad)
    r1 = min(h, int(ys.max()) + 1 + pad)
    c0 = max(0, int(xs.min()) - pad)
    c1 = min(w, int(xs.max()) + 1 + pad)

    def ensure_min_span(lo: int, hi: int, limit: int) -> tuple[int, int]:
        span = hi - lo
        if span >= int(tile_size):
            return lo, hi
        extra = int(tile_size) - span
        grow_before = extra // 2
        grow_after = extra - grow_before
        lo = max(0, lo - grow_before)
        hi = min(limit, hi + grow_after)
        if hi - lo < int(tile_size):
            if lo == 0:
                hi = min(limit, int(tile_size))
            elif hi == limit:
                lo = max(0, limit - int(tile_size))
        return lo, hi

    r0, r1 = ensure_min_span(r0, r1, h)
    c0, c1 = ensure_min_span(c0, c1, w)
    return slice(r0, r1), slice(c0, c1)


class CroppedBurnHistoryReader:
    def __init__(self, full_shape: tuple[int, int], crop_slices: tuple[slice, slice], sequence_length: int) -> None:
        self.target_path = f8a.RAW_TARGET_PATH
        self.lookup = f8a.read_band_lookup(self.target_path)
        self.full_shape = tuple(int(v) for v in full_shape)
        self.crop_slices = crop_slices
        self.sequence_length = int(sequence_length)
        self._cache: dict[str, np.ndarray] = {}

    def sequence(self, target_year: int) -> np.ndarray:
        maps = [self.month_map(y, m) for y, m in f8a.prev_months_for_august(target_year, self.sequence_length)]
        return np.stack(maps, axis=0).astype(np.float32, copy=False)

    def month_map(self, year: int, month: int) -> np.ndarray:
        key = f"{year:04d}-{month:02d}"
        if key in self._cache:
            return self._cache[key]
        rs, cs = self.crop_slices
        block_h = int((rs.stop or self.full_shape[0]) - (rs.start or 0))
        block_w = int((cs.stop or self.full_shape[1]) - (cs.start or 0))
        cache_root = Path(
            os.environ.get(
                "WILDFIRE_BLOCK_BURN_CACHE",
                "/home/ubuntu/model_outputs/model_rd/augsep/final_aug_sep_rebuild/cache/block4_monthly_burn",
            )
        )
        cache_path = cache_root / f"burned_block4_{key}.uint8.npy"
        if cache_path.exists():
            arr = np.load(cache_path, allow_pickle=False)[rs, cs].astype(np.float32, copy=False)
            self._cache[key] = arr
            return arr
        if key not in self.lookup:
            arr = np.zeros((block_h, block_w), dtype=np.float32)
            self._cache[key] = arr
            return arr

        full_h, full_w = self.full_shape
        with f8a.h5py.File(self.target_path, "r") as h5:
            raw_shape = h5["burned_area"].shape
            scale_h = int(raw_shape[1] // full_h)
            scale_w = int(raw_shape[2] // full_w)
            raw_rs = slice((rs.start or 0) * scale_h, (rs.stop or full_h) * scale_h)
            raw_cs = slice((cs.start or 0) * scale_w, (cs.stop or full_w) * scale_w)
            raw = np.asarray(h5["burned_area"][self.lookup[key], raw_rs, raw_cs])
        burned = np.isfinite(raw) & (raw > 0)
        arr = burned.reshape(block_h, scale_h, block_w, scale_w).any(axis=(1, 3)).astype(np.float32)
        self._cache[key] = arr
        return arr


class CroppedStrictRegionDenseMapCache(StrictRegionDenseMapCache):
    def __init__(
        self,
        args: argparse.Namespace,
        paths: Paths,
        domain: np.ndarray,
        region: np.ndarray,
        full_shape: tuple[int, int],
        crop_slices: tuple[slice, slice],
    ) -> None:
        self.full_shape = tuple(int(v) for v in full_shape)
        self.crop_slices = crop_slices
        super().__init__(args, paths, domain, region)
        self.history = CroppedBurnHistoryReader(self.full_shape, crop_slices, int(args.sequence_length))

        full_h, full_w = self.full_shape
        rs, cs = crop_slices
        yy = np.linspace(0.0, 1.0, full_h, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, full_w, dtype=np.float32)[None, :]
        self.coord_y = np.repeat(yy, full_w, axis=1)[rs, cs]
        self.coord_x = np.repeat(xx, full_h, axis=0)[rs, cs]

    def _crop(self, arr: np.ndarray) -> np.ndarray:
        rs, cs = self.crop_slices
        return arr[rs, cs]

    def expand_to_full(self, arr: np.ndarray, dtype: np.dtype | type = np.float32) -> np.ndarray:
        out = np.zeros(self.full_shape, dtype=dtype)
        rs, cs = self.crop_slices
        out[rs, cs] = arr.astype(dtype, copy=False)
        return out

    def label(self, year: int, month: int = 8) -> np.ndarray:
        key = (year, month)
        if key not in self._label_cache:
            path = f8a.d2h_map_dir(self.args.source_f4b_root, year, month) / "d2h_ground_truth_block4_uint8.npy"
            self._label_cache[key] = self._crop(f8a.safe_load_npy(path, np.uint8)).astype(np.uint8, copy=False)
        return self._label_cache[key]

    def d2h_score(self, year: int) -> np.ndarray:
        if year not in self._d2h_cache:
            path = f8a.d2h_map_dir(self.args.source_f4b_root, year, 8) / "d2h_probability_block4_float32.npy"
            arr = self._crop(f8a.safe_load_npy(path, np.float32))
            self._d2h_cache[year] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).clip(0.0, 1.0)
        return self._d2h_cache[year]

    def b4_score(self, year: int, month: int = 8) -> np.ndarray:
        key = (year, month)
        if key not in self._b4_score_cache:
            path = f8a.b4_map_dir(self.args.source_f4b_root, year, month) / "b4_score_candidate_grid_float32.npy"
            arr = self._crop(f8a.safe_load_npy(path, np.float32))
            self._b4_score_cache[key] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).clip(0.0, 1.0)
        return self._b4_score_cache[key]

    def b4_alert(self, year: int, month: int = 8) -> np.ndarray:
        key = (year, month)
        if key not in self._b4_alert_cache:
            path = f8a.b4_map_dir(self.args.source_f4b_root, year, month) / "b4_selected_alert_uint8.npy"
            self._b4_alert_cache[key] = self._crop(f8a.safe_load_npy(path, np.uint8)).astype(np.uint8, copy=False)
        return self._b4_alert_cache[key]


def build_strict_masks(args: argparse.Namespace, paths: Paths) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rid = int(args.region_id)
    prefix = file_prefix(rid)
    original_domain = f8a.safe_load_npy(
        f8a.d2h_map_dir(args.source_f4b_root, 2019, 8) / "d2h_domain_mask_block4_uint8.npy",
        np.uint8,
    )
    region_path = args.region_mask_path if args.region_mask_path is not None else args.source_f7a_root / "maps" / "f7a_aug_region_id_block4_uint8.npy"
    region = f8a.safe_load_npy(region_path, np.uint8)
    if region.shape != original_domain.shape:
        raise RuntimeError(f"region shape {region.shape} != domain shape {original_domain.shape}")
    strict_domain = ((original_domain > 0) & (region == rid)).astype(np.uint8)
    np.save(paths.maps / f"{prefix}_domain_mask_uint8.npy", strict_domain)
    np.save(paths.maps / f"{prefix}_source_region_id_block4_uint8.npy", region.astype(np.uint8, copy=False))
    f8a.write_json(
        paths.audits / f"{prefix}_region_mask_audit.json",
        {
            "created_at_utc": utc_now(),
            "ok": bool(strict_domain.sum() > 0),
            "region_id": rid,
            "region_name": region_name(rid),
            "region_mask_path": str(region_path),
            "strict_domain_blocks": int(strict_domain.sum(dtype=np.uint64)),
            "original_domain_blocks": int(original_domain.sum(dtype=np.uint64)),
            "outside_region_blocks_are_excluded": True,
            "outside_region_input_channels_zeroed": True,
            "trained_from_shared_backbone": False,
            "trained_from_scratch": True,
        },
    )
    return original_domain, region, strict_domain


def build_indexes(args: argparse.Namespace, paths: Paths, strict_domain: np.ndarray, region: np.ndarray, cache: StrictRegionDenseMapCache) -> tuple[pd.DataFrame, pd.DataFrame]:
    rid = int(args.region_id)
    prefix = file_prefix(rid)
    train_df = f8a.make_tile_index(
        f8a.TRAIN_YEARS,
        "train",
        strict_domain,
        region,
        cache,
        int(args.tile_size),
        int(args.stride),
        args.max_train_tiles,
        int(args.seed),
    )
    calib_df = f8a.make_tile_index(
        f8a.CALIBRATION_YEARS,
        "calibration",
        strict_domain,
        region,
        cache,
        int(args.tile_size),
        int(args.stride),
        args.max_calibration_tiles,
        int(args.seed) + 19,
    )
    train_df.to_csv(paths.dataset / f"{prefix}_tile_index_train.csv", index=False)
    calib_df.to_csv(paths.dataset / f"{prefix}_tile_index_calibration.csv", index=False)
    balance_rows = []
    for split, df in [("train", train_df), ("calibration", calib_df)]:
        balance_rows.append(
            {
                "split": split,
                "tiles": int(len(df)),
                "positive_tiles": int((df["positive_pixels"] > 0).sum()) if len(df) else 0,
                "positive_pixels": int(df["positive_pixels"].sum()) if len(df) else 0,
                "strict_region_domain_pixels": int(df["domain_pixels"].sum()) if len(df) else 0,
            }
        )
    pd.DataFrame(balance_rows).to_csv(paths.dataset / f"{prefix}_tile_balance.csv", index=False)
    f8a.write_json(
        paths.dataset / f"{prefix}_dataset_manifest.json",
        {
            "created_at_utc": utc_now(),
            "model_id": model_id(rid),
            "region_id": rid,
            "region_name": region_name(rid),
            "train_years": f8a.TRAIN_YEARS,
            "calibration_years": f8a.CALIBRATION_YEARS,
            "test_years_reporting_only": f8a.TEST_YEARS,
            "tile_size": int(args.tile_size),
            "stride": int(args.stride),
            "sequence_length": int(args.sequence_length),
            "channel_names": cache.channel_names,
            "train_tiles": int(len(train_df)),
            "calibration_tiles": int(len(calib_df)),
            "data_outside_region_used_as_input": False,
            "loss_outside_region_used": False,
            "trained_from_scratch": True,
            "shared_backbone_initialization_used": False,
        },
    )
    return train_df, calib_df


def select_model_only_policy(
    paths: Paths,
    cache: StrictRegionDenseMapCache,
    strict_domain: np.ndarray,
    score_maps: dict[int, np.ndarray],
) -> tuple[dict[str, Any], pd.DataFrame]:
    rid = int(cache.args.region_id)
    prefix = file_prefix(rid)
    thresholds = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50]
    topks = [50, 100, 150, 250, 500, 750, 1000, 1500, 2000, 3000]
    labels = {year: (cache.label(year, 8)[strict_domain > 0] > 0) for year in f8a.CALIBRATION_YEARS}
    scores = {year: score_maps[year][strict_domain > 0].astype(np.float32, copy=False) for year in f8a.CALIBRATION_YEARS}

    def topk_vec(score: np.ndarray, k: int) -> np.ndarray:
        out = np.zeros(score.shape, dtype=bool)
        if score.size == 0 or k <= 0:
            return out
        use_k = min(int(k), int(score.size))
        idx = np.argpartition(score, -use_k)[-use_k:]
        out[idx] = True
        return out

    def summarize(mask_by_year: dict[int, np.ndarray]) -> dict[str, Any]:
        tp = alerts = positives = 0
        for year, mask in mask_by_year.items():
            y = labels[year]
            m = np.asarray(mask, dtype=bool)
            tp += int((m & y).sum(dtype=np.uint64))
            alerts += int(m.sum(dtype=np.uint64))
            positives += int(y.sum(dtype=np.uint64))
        precision = tp / alerts if alerts else 0.0
        recall = tp / positives if positives else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"alerts": alerts, "TP": tp, "positives": positives, "precision": precision, "recall": recall, "F1": f1}

    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        masks = {year: scores[year] >= float(threshold) for year in f8a.CALIBRATION_YEARS}
        rows.append({"policy_type": "threshold", "threshold": threshold, "top_k": None, **summarize(masks)})
    for top_k in topks:
        masks = {year: topk_vec(scores[year], int(top_k)) for year in f8a.CALIBRATION_YEARS}
        rows.append({"policy_type": "top_k", "threshold": None, "top_k": top_k, **summarize(masks)})
    for threshold in thresholds:
        thr = {year: scores[year] >= float(threshold) for year in f8a.CALIBRATION_YEARS}
        for top_k in topks:
            top = {year: topk_vec(scores[year], int(top_k)) for year in f8a.CALIBRATION_YEARS}
            masks = {year: thr[year] | top[year] for year in f8a.CALIBRATION_YEARS}
            rows.append({"policy_type": "threshold_plus_top_k", "threshold": threshold, "top_k": top_k, **summarize(masks)})
    grid = pd.DataFrame(rows)
    grid.to_csv(paths.metrics / f"{prefix}_model_only_policy_grid_calibration.csv", index=False)
    best = grid.sort_values(["F1", "precision", "recall"], ascending=[False, False, False]).iloc[0].to_dict()
    best.update({"region_id": rid, "region_name": region_name(rid), "selection_split": "calibration_2019_2020_only"})
    pd.DataFrame([best]).to_csv(paths.metrics / f"{prefix}_selected_model_only_policy_calibration.csv", index=False)
    f8a.write_json(
        paths.audits / f"{prefix}_policy_selection_audit.json",
        {
            "created_at_utc": utc_now(),
            "ok": True,
            "policy_selection_uses_b4_score": False,
            "policy_selection_split": "calibration_2019_2020_only",
            "test_labels_used": False,
            "policy_family": "model-only threshold/top-k/threshold+top-k",
        },
    )
    return best, grid


def apply_policy(score: np.ndarray, strict_domain: np.ndarray, policy: dict[str, Any]) -> np.ndarray:
    allowed = strict_domain > 0
    selected = np.zeros(score.shape, dtype=bool)
    policy_type = str(policy["policy_type"])
    if policy_type == "threshold":
        selected = (score >= float(policy["threshold"])) & allowed
    elif policy_type == "top_k":
        selected = f8a.topk_mask(score, allowed, int(policy["top_k"]))
    elif policy_type == "threshold_plus_top_k":
        selected = ((score >= float(policy["threshold"])) & allowed) | f8a.topk_mask(score, allowed, int(policy["top_k"]))
    else:
        raise ValueError(f"Unknown policy type {policy_type}")
    return selected.astype(np.uint8)


def compare_test(paths: Paths, cache: StrictRegionDenseMapCache, strict_domain: np.ndarray, score_maps: dict[int, np.ndarray], policy: dict[str, Any]) -> pd.DataFrame:
    rid = int(cache.args.region_id)
    prefix = file_prefix(rid)
    b4_label = f"Original_B4_R{rid}"
    strict_label = f"F8B_R{rid}_strict_region_only"
    rows = []
    for label, get_alert in [
        (b4_label, lambda year: cache.b4_alert(year, 8)),
        (strict_label, lambda year: apply_policy(score_maps[year], strict_domain, policy)),
    ]:
        year_rows = []
        for year in f8a.TEST_YEARS:
            alert = get_alert(year)
            if label.startswith("F8B"):
                save_alert = cache.expand_to_full(alert, np.uint8) if hasattr(cache, "expand_to_full") else alert
                np.save(paths.maps / f"{prefix}_selected_alerts_{year}.npy", save_alert)
            row = f8a.metric_row(label, year, alert, cache.label(year, 8), strict_domain)
            rows.append(row)
            year_rows.append(row)
        rows.append(f8a.aggregate_metric_rows(label, "aggregate_2021_2022", year_rows))
    df = pd.DataFrame(rows)
    df.to_csv(paths.metrics / f"{prefix}_b4_vs_model_test_2021_2022.csv", index=False)
    return df


def write_report(paths: Paths, runtime_seconds: float, arch: dict[str, Any], selected_policy: dict[str, Any], test_df: pd.DataFrame, strict_audit: dict[str, Any], region_id: int) -> tuple[Path, str]:
    rid = int(region_id)
    rname = region_name(rid)
    prefix = file_prefix(rid)
    b4_label = f"Original_B4_R{rid}"
    strict_label = f"F8B_R{rid}_strict_region_only"
    agg = test_df[test_df["season_year"].astype(str).str.startswith("aggregate")]
    b4 = agg[agg["policy_label"] == b4_label].iloc[0]
    f8b = agg[agg["policy_label"] == strict_label].iloc[0]
    if float(f8b["F1"]) > float(b4["F1"]):
        recommendation = f"recommendation: strict_region_only_r{rid}_beats_original_b4_inside_region"
    elif float(f8b["precision"]) > float(b4["precision"]) and float(f8b["recall"]) < float(b4["recall"]):
        recommendation = f"recommendation: strict_region_only_r{rid}_is_precision_only_not_replacement"
    else:
        recommendation = f"recommendation: keep_original_b4_for_r{rid}"
    report = [
        f"# F8B R{rid} Strict Region-Only Spatiotemporal Expert",
        "",
        f"created_at_utc: {utc_now()}",
        f"runtime_seconds: {runtime_seconds:.1f}",
        f"model_id: {model_id(rid)}",
        f"region_name: {rname}",
        "",
        "## Strict Region-Only Contract",
        "",
        f"This model is trained from scratch for {rname}. It does not initialize from the all-region shared backbone. Tiles are indexed only where this region exists. Every input channel is zeroed outside the selected region, and loss is computed only over the strict selected-region domain.",
        "",
        "## Architecture",
        "",
        f"model_family: {arch['model_family']}",
        f"parameter_count: {arch['parameter_count']}",
        f"input_channels: {arch['input_channels']}",
        "",
        "## Selected Calibration Policy",
        "",
        f8a.frame_for_report(pd.DataFrame([selected_policy])),
        "",
        f"## Test Reporting: R{rid} Only, Aug 2021-2022",
        "",
        f8a.frame_for_report(test_df),
        "",
        "## Audits",
        "",
        f"strict_region_only_ok: {strict_audit.get('ok')}",
        "no_test_selection_ok: true",
        "production_isolation_ok: true",
        "",
        recommendation,
        "",
    ]
    path = paths.docs / f"{prefix}_region_only_report.md"
    path.write_text("\n".join(report), encoding="utf-8")
    return path, recommendation


def main(argv: list[str] | None = None) -> int:
    start = time.time()
    configure_runtime_environment()
    args = parse_args(argv)
    if int(args.num_workers) >= 0:
        os.environ["WILDFIRE_TORCH_WORKERS"] = str(int(args.num_workers))
    if args.pair != "augsep":
        raise ValueError("Only augsep is supported.")
    rid = int(args.region_id)
    rname = region_name(rid)
    prefix = file_prefix(rid)
    f8a.assert_output_isolated(args.output_root)
    paths = make_paths(args.output_root)
    ensure_paths(paths, rid)
    f8a.production_audit(paths)  # type: ignore[arg-type]
    f8a.no_test_selection_audit(paths)  # type: ignore[arg-type]

    original_domain_full, region_full, strict_domain_full = build_strict_masks(args, paths)
    full_shape = tuple(int(v) for v in strict_domain_full.shape)
    crop_slices = crop_slices_for_domain(strict_domain_full, int(args.tile_size))
    rs, cs = crop_slices
    original_domain = original_domain_full[rs, cs]
    region = region_full[rs, cs]
    strict_domain = strict_domain_full[rs, cs]
    f8a.write_json(
        paths.audits / f"{prefix}_crop_audit.json",
        {
            "created_at_utc": utc_now(),
            "ok": True,
            "full_shape": list(full_shape),
            "crop_row_start": int(rs.start or 0),
            "crop_row_stop": int(rs.stop or full_shape[0]),
            "crop_col_start": int(cs.start or 0),
            "crop_col_stop": int(cs.stop or full_shape[1]),
            "crop_shape": [int(strict_domain.shape[0]), int(strict_domain.shape[1])],
            "full_strict_domain_blocks": int(strict_domain_full.sum(dtype=np.uint64)),
            "cropped_strict_domain_blocks": int(strict_domain.sum(dtype=np.uint64)),
            "full_grid_dense_feature_construction_avoided": True,
            "full_grid_outputs_written": True,
        },
    )
    cache = CroppedStrictRegionDenseMapCache(args, paths, strict_domain, region, full_shape, crop_slices)  # type: ignore[arg-type]
    train_df, calib_df = build_indexes(args, paths, strict_domain, region, cache)

    # Verify strict zeroing outside the selected region before training.
    sample_features = cache.features(2019)
    outside = strict_domain <= 0
    outside_max_abs = float(np.nanmax(np.abs(sample_features[:, :, outside]))) if outside.any() else 0.0
    strict_audit = {
        "created_at_utc": utc_now(),
        "ok": bool(outside_max_abs == 0.0 and strict_domain.sum() > 0),
        "region_id": rid,
        "region_name": rname,
        "outside_region_max_abs_feature_value_2019": outside_max_abs,
        "data_outside_region_used_as_input": False,
        "loss_outside_region_used": False,
        "shared_backbone_initialization_used": False,
        "trained_from_scratch": True,
    }
    f8a.write_json(paths.audits / f"{prefix}_input_zeroing_audit.json", strict_audit)
    if not strict_audit["ok"]:
        raise RuntimeError(f"Strict input audit failed: {strict_audit}")

    torch, nn, F, DataLoader, TorchDataset = f8a.import_torch()
    torch_runtime = configure_torch_runtime(torch)
    f8a.seed_everything(int(args.seed), torch)
    TileDataset = f8a.make_dataset_class(torch, TorchDataset)
    ConvGRUUNet = f8a.build_model_classes(torch, nn, F)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConvGRUUNet(len(cache.channel_names), base=48).to(device)
    parameter_count = int(sum(p.numel() for p in model.parameters()))
    model_dir = paths.models / f"r{rid}_strict_region_only"
    best_path = model_dir / "best_model.pt"
    if args.resume_existing and best_path.exists():
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        history = pd.DataFrame()
        train_audit = {
            "checkpoint": str(best_path),
            "reused_existing": True,
            "trained_from_scratch": False,
            "best_epoch": checkpoint.get("epoch"),
            "best_calibration_loss": checkpoint.get("calibration_loss"),
        }
    else:
        train_loader = DataLoader(
            TileDataset(train_df, cache),
            **dataloader_kwargs(torch, batch_size=int(args.batch_size), shuffle=True),
        )
        calib_loader = DataLoader(
            TileDataset(calib_df, cache),
            **dataloader_kwargs(torch, batch_size=int(args.batch_size), shuffle=False),
        )
        pos_weight = f8a.estimate_pos_weight(train_df, cache, None)
        model, history, train_audit = f8a.train_model(
            model,
            train_loader,
            calib_loader,
            device,
            int(args.max_epochs),
            int(args.patience),
            float(args.learning_rate),
            float(args.weight_decay),
            pos_weight,
            model_dir,
            F,
            torch,
            f"{prefix}_region_only",
        )
        train_audit["reused_existing"] = False
    history.to_csv(paths.metrics / f"{prefix}_training_history.csv", index=False)
    arch = {
        "model_family": args.model_family,
        "input_channels": len(cache.channel_names),
        "sequence_length": int(args.sequence_length),
        "tile_size": int(args.tile_size),
        "parameter_count": parameter_count,
        "device": str(device),
        "torch_runtime": torch_runtime,
    }
    f8a.write_json(paths.audits / f"{prefix}_training_audit.json", {**train_audit, **arch})

    score_maps: dict[int, np.ndarray] = {}
    for year in f8a.CALIBRATION_YEARS + f8a.TEST_YEARS:
        score = f8a.infer_probability_map(model, cache, year, int(args.tile_size), int(args.stride), int(args.batch_size), device, torch)
        score *= strict_domain.astype(np.float32)
        score_maps[year] = score
        out_dir = paths.maps_calibration if year in f8a.CALIBRATION_YEARS else paths.maps
        save_score = cache.expand_to_full(score, np.float32) if hasattr(cache, "expand_to_full") else score
        np.save(out_dir / f"{prefix}_probability_{year}.npy", save_score)

    calib_metric_rows = []
    for year in f8a.CALIBRATION_YEARS:
        row = f8a.score_metrics(score_maps[year], cache.label(year, 8), strict_domain)
        row.update({"season_year": year, "region_id": rid, "region_name": rname})
        calib_metric_rows.append(row)
    pd.DataFrame(calib_metric_rows).to_csv(paths.metrics / f"{prefix}_calibration_score_metrics.csv", index=False)

    selected_policy, _grid = select_model_only_policy(paths, cache, strict_domain, score_maps)
    test_df = compare_test(paths, cache, strict_domain, score_maps, selected_policy)
    runtime_seconds = time.time() - start
    report_path, recommendation = write_report(paths, runtime_seconds, arch, selected_policy, test_df, strict_audit, rid)
    gpu_memory = None
    if torch.cuda.is_available():
        gpu_memory = {
            "device_name": torch.cuda.get_device_name(0),
            "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }
    f8a.write_json(
        paths.root / "manifest.json",
        {
            "created_at_utc": utc_now(),
            "completed_successfully": True,
            "model_id": model_id(rid),
            "region_id": rid,
            "region_name": rname,
            "runtime_seconds": runtime_seconds,
            "output_root": str(paths.root),
            "strict_region_only_ok": strict_audit["ok"],
            "production_isolation_ok": True,
            "no_test_selection_ok": True,
            "architecture": arch,
            "gpu_memory": gpu_memory,
            "recommendation": recommendation,
            "report_path": str(report_path),
        },
    )
    if args.print_summary:
        print(f"F8B R{rid} strict region-only completed successfully: yes")
        print(f"Runtime seconds: {runtime_seconds:.1f}")
        print(f"Strict input audit: {strict_audit}")
        print("Selected model-only policy:")
        print(pd.DataFrame([selected_policy]).to_string(index=False))
        print(f"R{rid}-only test comparison:")
        print(test_df.to_string(index=False))
        print(f"Report: {report_path}")
        print(recommendation)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
