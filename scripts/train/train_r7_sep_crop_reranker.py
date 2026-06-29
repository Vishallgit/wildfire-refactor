#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
TRAIN_ROOT = SCRIPT_ROOT / "train"
PREPARE_ROOT = SCRIPT_ROOT / "prepare"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SCRIPT_ROOT))
sys.path.insert(0, str(TRAIN_ROOT))
sys.path.insert(0, str(PREPARE_ROOT))

from train_r7_sep_tabular_hardneg import EXPECTED_POSITIVES, EXPECTED_R7_CELLS, MONTH_VIEW, REGION, load_years  # noqa: E402
from train_r7_sep_strong_tabular_rankers import print_table, rank_percentile, write_json  # noqa: E402
from audit_r7_sep_crop_reranker_inputs import (  # noqa: E402
    DEFAULT_PARENT,
    EXPECTED_DYNAMIC_CHANNELS,
    EXPECTED_FEATURES,
    EXPECTED_SEQUENCE_MONTHS,
    EXPECTED_STATIC_FEATURES,
    R7CropExtractor,
    burn_cache_path,
    build_grid_context,
    component_recall_audit,
    data_sanity,
    dynamic_cache_path,
    label_components,
    source_months_for_sep_year,
)
from wildfire_pipeline.dynamic_catalog import DYNAMIC_SOURCES  # noqa: E402


POLICY_K = [2000, 5000, 7500, 10000, 15000, 20000]
ALL_EVAL_K = [2000, 5000, 7500, 10000, 15000, 20000, 30000, 60000]
FUSION_WEIGHTS = {
    "crop_only": 1.0,
    "crop70_prior30": 0.7,
    "crop50_prior50": 0.5,
    "crop30_prior70": 0.3,
    "prior_only": 0.0,
}
SAMPLE_TYPE_TARGETS = {
    "positive": 0.25,
    "hard_negative": 0.30,
    "temporal_counterfactual": 0.15,
    "random_negative": 0.20,
    "near_positive_buffer": 0.10,
}
SAMPLE_TYPE_LOSS_WEIGHTS = {
    "positive": 1.0,
    "random_negative": 0.75,
    "hard_negative": 1.0,
    "temporal_counterfactual": 0.75,
    "near_positive_buffer": 0.25,
}


@dataclass(frozen=True)
class VariantSpec:
    model_name: str
    crop_size: int
    pairwise: bool
    priority: int


@dataclass
class VariantResult:
    model_name: str
    crop_size: int
    pairwise: bool
    parameters: int
    selected_epoch: int
    checkpoint_path: str
    final_checkpoint_path: str
    skipped: bool = False
    notes: str = ""


@dataclass(frozen=True)
class PoolSpec:
    source: str
    m: int
    csv_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Sep V2 R7 centre-cell crop reranker.")
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--feature-root", type=Path, default=None)
    parser.add_argument("--audit-run", type=Path, required=True)
    parser.add_argument("--existing-pred-root", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_PARENT / "r7_sep_crop_reranker")
    parser.add_argument("--train-years", nargs="+", type=int, default=list(range(2008, 2019)))
    parser.add_argument("--cal-years", nargs="+", type=int, default=[2019, 2020])
    parser.add_argument("--test-years", nargs="+", type=int, default=[2021, 2022])
    parser.add_argument("--primary-pool-source", default="baseline_listwise_rankavg")
    parser.add_argument("--primary-pool-m", type=int, default=20000)
    parser.add_argument("--optional-pools", nargs="*", default=[])
    parser.add_argument("--crop-sizes", nargs="+", type=int, default=[32, 48])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument("--run-locked-eval", action="store_true")
    parser.add_argument("--locked-eval-script", type=Path, default=Path("scripts/eval/eval_r7_sep_locked.py"))
    parser.add_argument("--run-component-eval", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--steps-per-epoch", type=int, default=240)
    parser.add_argument("--max-val-rows", type=int, default=12000)
    parser.add_argument("--norm-sample-size", type=int, default=768)
    parser.add_argument("--score-batch-size", type=int, default=128)
    parser.add_argument("--log-every-batches", type=int, default=20)
    parser.add_argument("--print-max-rows", type=int, default=260)
    parser.add_argument("--fast-batch-crops", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--year-grouped-batches", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def timestamp_slug() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL).decode("utf-8").strip()
    except Exception:
        return None


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (set, tuple)):
        return list(value)
    return value


def split_for_year(year: int) -> str:
    if 2008 <= int(year) <= 2018:
        return "train"
    if 2019 <= int(year) <= 2020:
        return "calibration"
    if 2021 <= int(year) <= 2022:
        return "test_reporting_only"
    raise ValueError(year)


def read_index(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    parquet = path.with_suffix(".parquet")
    if parquet.exists():
        return pd.read_parquet(parquet)
    raise FileNotFoundError(path)


def normalize_sample_type(value: str) -> str:
    v = str(value)
    if v.startswith("near_positive_buffer"):
        return "near_positive_buffer"
    return v


def sample_loss_weight(value: str) -> float:
    return SAMPLE_TYPE_LOSS_WEIGHTS.get(normalize_sample_type(value), 0.75)


def load_audit_indices(audit_run: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sample_dir = audit_run / "sample_indices"
    train = read_index(sample_dir / "train_sample_index.csv")
    cal = read_index(sample_dir / "calibration_candidate_index.csv")
    test = read_index(sample_dir / "test_reporting_candidate_index.csv")
    summary = pd.read_csv(sample_dir / "sample_index_summary.csv")
    for df in [train, cal, test]:
        df["sample_group"] = df["sample_type"].map(normalize_sample_type)
    return train, cal, test, summary


def variant_specs(args: argparse.Namespace) -> list[VariantSpec]:
    specs: list[VariantSpec] = []
    if 32 in args.crop_sizes:
        specs.append(VariantSpec("r7_crop32_bce_v1", 32, False, 2))
        specs.append(VariantSpec("r7_crop32_bce_pairrank_v1", 32, True, 1))
    if 48 in args.crop_sizes:
        specs.append(VariantSpec("r7_crop48_bce_pairrank_v1", 48, True, 3))
    specs = sorted(specs, key=lambda s: s.priority)
    if args.smoke_test:
        specs = [s for s in specs if s.model_name == "r7_crop32_bce_pairrank_v1"] or specs[:1]
    return specs


def set_seed(seed: int, torch: Any | None = None) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    if torch is not None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))


class R7CropIndexDataset:
    def __init__(self, index_df: pd.DataFrame, extractor: R7CropExtractor, crop_size: int, stats: dict[str, np.ndarray]) -> None:
        self.df = index_df.reset_index(drop=True)
        self.extractor = extractor
        self.crop_size = int(crop_size)
        self.stats = stats

    def __len__(self) -> int:
        return int(self.df.shape[0])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import torch

        row = self.df.iloc[int(idx)]
        crop = self.extractor.extract(row, self.crop_size)
        dyn = (crop["dynamic"] - self.stats["dyn_mean"][None, :, None, None]) / self.stats["dyn_std"][None, :, None, None]
        st = (crop["static"] - self.stats["static_mean"][:, None, None]) / self.stats["static_std"][:, None, None]
        can = (crop["canonical"] - self.stats["canonical_mean"]) / self.stats["canonical_std"]
        return {
            "dynamic": torch.from_numpy(np.ascontiguousarray(dyn.astype(np.float32))),
            "static": torch.from_numpy(np.ascontiguousarray(st.astype(np.float32))),
            "canonical": torch.from_numpy(np.ascontiguousarray(can.astype(np.float32))),
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
            "weight": torch.tensor(float(row.get("sample_weight", sample_loss_weight(row["sample_type"]))), dtype=torch.float32),
            "year": torch.tensor(int(row["target_year"]), dtype=torch.int64),
            "sample_type": str(row["sample_type"]),
            "cell_id": int(row["cell_id"]),
        }


class R7CandidateDataset:
    def __init__(self, pool_df: pd.DataFrame, extractor: R7CropExtractor, crop_size: int, stats: dict[str, np.ndarray]) -> None:
        self.df = pool_df.reset_index(drop=True)
        self.extractor = extractor
        self.crop_size = int(crop_size)
        self.stats = stats

    def __len__(self) -> int:
        return int(self.df.shape[0])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import torch

        row = self.df.iloc[int(idx)]
        crop = self.extractor.extract({"target_year": int(row.year), "cell_id": int(row.row_id), "label": int(row.label), "sample_type": "candidate"}, self.crop_size)
        dyn = (crop["dynamic"] - self.stats["dyn_mean"][None, :, None, None]) / self.stats["dyn_std"][None, :, None, None]
        st = (crop["static"] - self.stats["static_mean"][:, None, None]) / self.stats["static_std"][:, None, None]
        can = (crop["canonical"] - self.stats["canonical_mean"]) / self.stats["canonical_std"]
        return {
            "dynamic": torch.from_numpy(np.ascontiguousarray(dyn.astype(np.float32))),
            "static": torch.from_numpy(np.ascontiguousarray(st.astype(np.float32))),
            "canonical": torch.from_numpy(np.ascontiguousarray(can.astype(np.float32))),
            "year": torch.tensor(int(row.year), dtype=torch.int64),
            "row_id": torch.tensor(int(row.row_id), dtype=torch.int64),
            "label": torch.tensor(int(row.label), dtype=torch.int64),
            "prior_rank": torch.tensor(float(row.rank_score), dtype=torch.float32),
        }


class FastBatchCropper:
    """Vectorized batch crop extraction over the audited raw rasters.

    The original Dataset path calls R7CropExtractor.extract once per sample.
    This class keeps the exact same sources/window definitions but slices a
    whole batch at once from each month/channel raster.
    """

    def __init__(self, extractor: R7CropExtractor) -> None:
        self.extractor = extractor
        self.parent = extractor.parent
        self.ctx = extractor.ctx
        self.cache = extractor.cache
        self.static = extractor.static
        self.static_count = int(extractor.static_count)
        self.full_h = int(extractor.ctx.full_shape[0])
        self.full_w = int(extractor.ctx.full_shape[1])

    def monthly(self, year: int) -> np.ndarray:
        return self.extractor.monthly(int(year))

    def _columns(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        year_col = "target_year" if "target_year" in frame.columns else "year"
        cell_col = "cell_id" if "cell_id" in frame.columns else "row_id"
        years = frame[year_col].to_numpy(np.int16, copy=False)
        cell_id = frame[cell_col].to_numpy(np.int64, copy=False)
        if "row" in frame.columns and "col" in frame.columns:
            rows = frame["row"].to_numpy(np.int32, copy=False)
            cols = frame["col"].to_numpy(np.int32, copy=False)
        else:
            rows = self.ctx.domain_rows[cell_id].astype(np.int32, copy=False)
            cols = self.ctx.domain_cols[cell_id].astype(np.int32, copy=False)
        return years, cell_id, rows, cols

    def extract_frame(self, frame: pd.DataFrame, crop_size: int, stats: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
        if frame.empty:
            raise ValueError("Cannot extract empty crop batch")
        years, cell_id, rows, cols = self._columns(frame)
        p = int(crop_size)
        n = int(frame.shape[0])
        offsets = np.arange(p, dtype=np.int32) - (p // 2)
        rr = rows[:, None, None] + offsets[None, :, None]
        cc = cols[:, None, None] + offsets[None, None, :]
        valid = (rr >= 0) & (rr < self.full_h) & (cc >= 0) & (cc < self.full_w)
        rr_clip = np.clip(rr, 0, self.full_h - 1)
        cc_clip = np.clip(cc, 0, self.full_w - 1)

        dyn = np.zeros((n, EXPECTED_SEQUENCE_MONTHS, EXPECTED_DYNAMIC_CHANNELS, p, p), dtype=np.float32)
        for year in np.unique(years):
            idx = np.flatnonzero(years == year)
            rr_y = rr_clip[idx]
            cc_y = cc_clip[idx]
            valid_y = valid[idx]
            months = source_months_for_sep_year(int(year))
            for t, month in enumerate(months):
                channel = 0
                for source_name, *_ in DYNAMIC_SOURCES:
                    arr = self.cache.get(dynamic_cache_path(self.parent, source_name, month))
                    vals = np.asarray(arr[rr_y, cc_y], dtype=np.float32)
                    vals[~valid_y] = 0.0
                    dyn[idx, t, channel] = vals
                    channel += 1
                burn = self.cache.get(burn_cache_path(self.parent, month))
                vals = np.asarray(burn[rr_y, cc_y], dtype=np.float32)
                vals[~valid_y] = 0.0
                dyn[idx, t, channel] = vals

        grid_idx = self.ctx.grid_to_domain[rr_clip, cc_clip]
        valid_static = valid & (grid_idx >= 0)
        static_bhwc = np.zeros((n, p, p, self.static_count), dtype=np.float32)
        if np.any(valid_static):
            static_bhwc[valid_static] = np.asarray(self.static[grid_idx[valid_static].astype(np.int64)], dtype=np.float32)
        static_crop = np.ascontiguousarray(np.transpose(static_bhwc, (0, 3, 1, 2)))

        canonical = np.zeros((n, EXPECTED_FEATURES), dtype=np.float32)
        canonical[:, : self.static_count] = np.asarray(self.static[cell_id], dtype=np.float32)
        for year in np.unique(years):
            idx = np.flatnonzero(years == year)
            canonical[idx, self.static_count :] = np.asarray(self.monthly(int(year))[cell_id[idx]], dtype=np.float32)

        if stats is not None:
            dyn = (dyn - stats["dyn_mean"][None, None, :, None, None]) / stats["dyn_std"][None, None, :, None, None]
            static_crop = (static_crop - stats["static_mean"][None, :, None, None]) / stats["static_std"][None, :, None, None]
            canonical = (canonical - stats["canonical_mean"][None, :]) / stats["canonical_std"][None, :]

        label = frame["label"].to_numpy(np.float32, copy=False) if "label" in frame.columns else np.zeros(n, dtype=np.float32)
        weight = (
            frame["sample_weight"].to_numpy(np.float32, copy=False)
            if "sample_weight" in frame.columns
            else np.ones(n, dtype=np.float32)
        )
        prior_rank = (
            frame["rank_score"].to_numpy(np.float32, copy=False)
            if "rank_score" in frame.columns
            else np.full(n, np.nan, dtype=np.float32)
        )
        return {
            "dynamic": np.ascontiguousarray(dyn.astype(np.float32, copy=False)),
            "static": np.ascontiguousarray(static_crop.astype(np.float32, copy=False)),
            "canonical": np.ascontiguousarray(canonical.astype(np.float32, copy=False)),
            "label": np.ascontiguousarray(label.astype(np.float32, copy=False)),
            "weight": np.ascontiguousarray(weight.astype(np.float32, copy=False)),
            "year": years.astype(np.int64, copy=False),
            "cell_id": cell_id.astype(np.int64, copy=False),
            "prior_rank": prior_rank.astype(np.float32, copy=False),
        }


def dataframe_batches(df: pd.DataFrame, batch_size: int, seed: int, year_grouped: bool = True) -> list[pd.DataFrame]:
    if df.empty:
        return []
    year_col = "target_year" if "target_year" in df.columns else "year"
    rng = np.random.default_rng(int(seed))
    batches: list[pd.DataFrame] = []
    if year_grouped and year_col in df.columns:
        years = np.asarray(sorted(df[year_col].dropna().unique()), dtype=np.int64)
        rng.shuffle(years)
        for year in years:
            sub = df[df[year_col] == int(year)].sample(frac=1.0, random_state=int(seed) + int(year)).reset_index(drop=True)
            for start in range(0, sub.shape[0], int(batch_size)):
                batches.append(sub.iloc[start : start + int(batch_size)].reset_index(drop=True))
    else:
        sub = df.sample(frac=1.0, random_state=int(seed)).reset_index(drop=True)
        for start in range(0, sub.shape[0], int(batch_size)):
            batches.append(sub.iloc[start : start + int(batch_size)].reset_index(drop=True))
    return batches


def numpy_batch_to_device(batch: dict[str, np.ndarray], torch: Any, device: Any) -> dict[str, Any]:
    return {
        "dynamic": torch.from_numpy(batch["dynamic"]).to(device, non_blocking=False),
        "static": torch.from_numpy(batch["static"]).to(device, non_blocking=False),
        "canonical": torch.from_numpy(batch["canonical"]).to(device, non_blocking=False),
        "label": torch.from_numpy(batch["label"]).to(device, non_blocking=False),
        "weight": torch.from_numpy(batch["weight"]).to(device, non_blocking=False),
        "year": torch.from_numpy(batch["year"]).to(device, non_blocking=False),
    }


def balanced_epoch_frame(index_df: pd.DataFrame, years: list[int], steps: int, batch_size: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(int(seed))
    n = int(steps) * int(batch_size)
    years = [int(y) for y in years]
    available_groups = sorted(set(index_df["sample_group"]))
    targets = {k: v for k, v in SAMPLE_TYPE_TARGETS.items() if k in available_groups}
    missing_mass = 1.0 - sum(targets.values())
    if missing_mass > 1e-9:
        for k in ["hard_negative", "random_negative"]:
            if k in targets:
                targets[k] += missing_mass / 2.0
    total = sum(targets.values())
    targets = {k: v / total for k, v in targets.items()}
    frames: list[pd.DataFrame] = []
    for group, frac in targets.items():
        count = max(1, int(round(n * frac)))
        per_year = max(1, int(math.ceil(count / len(years))))
        for year in years:
            sub = index_df[(index_df["target_year"] == year) & (index_df["sample_group"] == group)]
            if sub.empty:
                continue
            replace = sub.shape[0] < per_year
            take = sub.iloc[rng.choice(sub.shape[0], size=per_year, replace=replace)]
            frames.append(take)
    out = pd.concat(frames, ignore_index=True) if frames else index_df.head(0).copy()
    if out.shape[0] > n:
        out = out.iloc[rng.choice(out.shape[0], size=n, replace=False)]
    elif out.shape[0] < n and not out.empty:
        extra = out.iloc[rng.choice(out.shape[0], size=n - out.shape[0], replace=True)]
        out = pd.concat([out, extra], ignore_index=True)
    out = out.sample(frac=1.0, random_state=int(seed)).reset_index(drop=True)
    out["sample_weight"] = out["sample_type"].map(sample_loss_weight).astype(float)
    return out


def validation_frame(index_df: pd.DataFrame, year: int = 2018, max_rows: int | None = None, seed: int = 0) -> pd.DataFrame:
    sub = index_df[index_df["target_year"] == int(year)].copy()
    if max_rows is not None and int(max_rows) > 0 and sub.shape[0] > int(max_rows):
        rng = np.random.default_rng(int(seed))
        pos = sub[sub["label"].astype(int) == 1]
        neg = sub[sub["label"].astype(int) == 0]
        neg_budget = max(0, int(max_rows) - pos.shape[0])
        neg_frames: list[pd.DataFrame] = []
        groups = sorted(neg["sample_group"].dropna().unique().tolist())
        if groups and neg_budget > 0:
            per_group = max(1, math.ceil(neg_budget / len(groups)))
            for group in groups:
                g = neg[neg["sample_group"] == group]
                if g.empty:
                    continue
                take_n = min(per_group, g.shape[0])
                take_idx = rng.choice(g.index.to_numpy(), size=take_n, replace=False)
                neg_frames.append(g.loc[take_idx])
        neg_take = pd.concat(neg_frames, ignore_index=False) if neg_frames else neg.head(0)
        if neg_take.shape[0] > neg_budget:
            take_idx = rng.choice(neg_take.index.to_numpy(), size=neg_budget, replace=False)
            neg_take = neg_take.loc[take_idx]
        elif neg_take.shape[0] < neg_budget:
            remaining = neg.drop(index=neg_take.index, errors="ignore")
            extra_n = min(neg_budget - neg_take.shape[0], remaining.shape[0])
            if extra_n > 0:
                extra_idx = rng.choice(remaining.index.to_numpy(), size=extra_n, replace=False)
                neg_take = pd.concat([neg_take, remaining.loc[extra_idx]], ignore_index=False)
        sub = pd.concat([pos, neg_take], ignore_index=False).sample(frac=1.0, random_state=int(seed)).reset_index(drop=True)
    # This is not full-R7, but it is a train-only candidate-like validation set
    # with all positives and abundant balanced negatives.
    sub["sample_weight"] = sub["sample_type"].map(sample_loss_weight).astype(float)
    return sub.reset_index(drop=True)


def compute_norm_stats(index_df: pd.DataFrame, extractor: R7CropExtractor, sample_size: int, seed: int, out_path: Path) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    if index_df.shape[0] > int(sample_size):
        sample = index_df.iloc[rng.choice(index_df.shape[0], size=int(sample_size), replace=False)].reset_index(drop=True)
    else:
        sample = index_df.reset_index(drop=True)
    dyn_sum = np.zeros(EXPECTED_DYNAMIC_CHANNELS, dtype=np.float64)
    dyn_sq = np.zeros(EXPECTED_DYNAMIC_CHANNELS, dtype=np.float64)
    dyn_count = np.zeros(EXPECTED_DYNAMIC_CHANNELS, dtype=np.int64)
    static_sum = np.zeros(EXPECTED_STATIC_FEATURES, dtype=np.float64)
    static_sq = np.zeros(EXPECTED_STATIC_FEATURES, dtype=np.float64)
    static_count = np.zeros(EXPECTED_STATIC_FEATURES, dtype=np.int64)
    canon_vals: list[np.ndarray] = []
    for _, row in sample.iterrows():
        crop = extractor.extract(row, 32)
        dyn = crop["dynamic"].astype(np.float64, copy=False)
        st = crop["static"].astype(np.float64, copy=False)
        can = crop["canonical"].astype(np.float64, copy=False)
        for ch in range(EXPECTED_DYNAMIC_CHANNELS):
            vals = dyn[:, ch].reshape(-1)
            vals = vals[np.isfinite(vals)]
            dyn_sum[ch] += vals.sum()
            dyn_sq[ch] += np.square(vals).sum()
            dyn_count[ch] += vals.size
        for ch in range(EXPECTED_STATIC_FEATURES):
            vals = st[ch].reshape(-1)
            vals = vals[np.isfinite(vals)]
            static_sum[ch] += vals.sum()
            static_sq[ch] += np.square(vals).sum()
            static_count[ch] += vals.size
        canon_vals.append(can)
    dyn_mean = dyn_sum / np.maximum(dyn_count, 1)
    dyn_var = dyn_sq / np.maximum(dyn_count, 1) - np.square(dyn_mean)
    static_mean = static_sum / np.maximum(static_count, 1)
    static_var = static_sq / np.maximum(static_count, 1) - np.square(static_mean)
    canonical = np.stack(canon_vals, axis=0) if canon_vals else np.zeros((1, EXPECTED_FEATURES), dtype=np.float64)
    canonical_mean = np.nanmean(canonical, axis=0)
    canonical_std = np.nanstd(canonical, axis=0)
    dyn_std = np.sqrt(np.maximum(dyn_var, 1e-8))
    static_std = np.sqrt(np.maximum(static_var, 1e-8))
    dyn_std[~np.isfinite(dyn_std) | (dyn_std <= 0)] = 1.0
    static_std[~np.isfinite(static_std) | (static_std <= 0)] = 1.0
    canonical_std[~np.isfinite(canonical_std) | (canonical_std <= 0)] = 1.0
    stats = {
        "dyn_mean": dyn_mean.astype(np.float32),
        "dyn_std": dyn_std.astype(np.float32),
        "static_mean": static_mean.astype(np.float32),
        "static_std": static_std.astype(np.float32),
        "canonical_mean": canonical_mean.astype(np.float32),
        "canonical_std": canonical_std.astype(np.float32),
    }
    np.savez_compressed(out_path, **stats)
    return stats


def compute_norm_stats_fast(
    index_df: pd.DataFrame,
    cropper: FastBatchCropper,
    crop_size: int,
    sample_size: int,
    batch_size: int,
    seed: int,
    out_path: Path,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    if index_df.shape[0] > int(sample_size):
        sample = index_df.iloc[rng.choice(index_df.shape[0], size=int(sample_size), replace=False)].reset_index(drop=True)
    else:
        sample = index_df.reset_index(drop=True)
    dyn_sum = np.zeros(EXPECTED_DYNAMIC_CHANNELS, dtype=np.float64)
    dyn_sq = np.zeros(EXPECTED_DYNAMIC_CHANNELS, dtype=np.float64)
    dyn_count = np.zeros(EXPECTED_DYNAMIC_CHANNELS, dtype=np.int64)
    static_sum = np.zeros(EXPECTED_STATIC_FEATURES, dtype=np.float64)
    static_sq = np.zeros(EXPECTED_STATIC_FEATURES, dtype=np.float64)
    static_count = np.zeros(EXPECTED_STATIC_FEATURES, dtype=np.int64)
    canon_chunks: list[np.ndarray] = []
    for batch_df in dataframe_batches(sample, max(1, min(int(batch_size), 64)), int(seed), year_grouped=True):
        batch = cropper.extract_frame(batch_df, int(crop_size), stats=None)
        dyn = batch["dynamic"].astype(np.float64, copy=False)
        st = batch["static"].astype(np.float64, copy=False)
        canon_chunks.append(batch["canonical"].astype(np.float64, copy=False))
        dyn_finite = np.isfinite(dyn)
        for ch in range(EXPECTED_DYNAMIC_CHANNELS):
            vals = dyn[:, :, ch][dyn_finite[:, :, ch]]
            dyn_sum[ch] += vals.sum()
            dyn_sq[ch] += np.square(vals).sum()
            dyn_count[ch] += vals.size
        static_finite = np.isfinite(st)
        for ch in range(EXPECTED_STATIC_FEATURES):
            vals = st[:, ch][static_finite[:, ch]]
            static_sum[ch] += vals.sum()
            static_sq[ch] += np.square(vals).sum()
            static_count[ch] += vals.size
    dyn_mean = dyn_sum / np.maximum(dyn_count, 1)
    dyn_var = dyn_sq / np.maximum(dyn_count, 1) - np.square(dyn_mean)
    static_mean = static_sum / np.maximum(static_count, 1)
    static_var = static_sq / np.maximum(static_count, 1) - np.square(static_mean)
    canonical = np.concatenate(canon_chunks, axis=0) if canon_chunks else np.zeros((1, EXPECTED_FEATURES), dtype=np.float64)
    canonical_mean = np.nanmean(canonical, axis=0)
    canonical_std = np.nanstd(canonical, axis=0)
    dyn_std = np.sqrt(np.maximum(dyn_var, 1e-8))
    static_std = np.sqrt(np.maximum(static_var, 1e-8))
    dyn_std[~np.isfinite(dyn_std) | (dyn_std <= 0)] = 1.0
    static_std[~np.isfinite(static_std) | (static_std <= 0)] = 1.0
    canonical_std[~np.isfinite(canonical_std) | (canonical_std <= 0)] = 1.0
    stats = {
        "dyn_mean": dyn_mean.astype(np.float32),
        "dyn_std": dyn_std.astype(np.float32),
        "static_mean": static_mean.astype(np.float32),
        "static_std": static_std.astype(np.float32),
        "canonical_mean": canonical_mean.astype(np.float32),
        "canonical_std": canonical_std.astype(np.float32),
    }
    np.savez_compressed(out_path, **stats)
    return stats


def normalization_summary(stats: dict[str, np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "dyn_channels": int(stats["dyn_mean"].shape[0]),
                "static_channels": int(stats["static_mean"].shape[0]),
                "canonical_features": int(stats["canonical_mean"].shape[0]),
                "finite_ok": bool(all(np.isfinite(v).all() for v in stats.values())),
                "dynamic_zero_std_count": int(np.count_nonzero(stats["dyn_std"] == 1.0)),
                "static_zero_std_count": int(np.count_nonzero(stats["static_std"] == 1.0)),
                "canonical_zero_std_count": int(np.count_nonzero(stats["canonical_std"] == 1.0)),
            }
        ]
    )


def import_torch() -> tuple[Any, Any, Any, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    return torch, nn, F, DataLoader


def build_model_class(torch: Any, nn: Any, F: Any) -> Any:
    class R7SepCropRerankerNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.month_encoder = nn.Sequential(
                nn.Conv2d(18, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.SiLU(inplace=True),
                nn.Conv2d(32, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.SiLU(inplace=True),
                nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, 64),
                nn.SiLU(inplace=True),
                nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, 96),
                nn.SiLU(inplace=True),
            )
            self.temporal_gru = nn.GRU(input_size=192, hidden_size=128, num_layers=1, batch_first=True)
            self.attn = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
            self.static_encoder = nn.Sequential(
                nn.Conv2d(52, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.SiLU(inplace=True),
                nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, 64),
                nn.SiLU(inplace=True),
                nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, 64),
                nn.SiLU(inplace=True),
            )
            self.canonical = nn.Sequential(nn.LayerNorm(408), nn.Linear(408, 256), nn.SiLU(), nn.Dropout(0.10), nn.Linear(256, 128), nn.SiLU())
            self.head = nn.Sequential(nn.Linear(128 + 128 + 64 + 64 + 128, 256), nn.SiLU(), nn.Dropout(0.20), nn.Linear(256, 128), nn.SiLU(), nn.Dropout(0.10), nn.Linear(128, 1))

        @staticmethod
        def global_and_center(x: Any) -> Any:
            glob = F.adaptive_avg_pool2d(x, 1).flatten(1)
            h, w = x.shape[-2:]
            r0 = max(0, h // 2 - 1)
            c0 = max(0, w // 2 - 1)
            center = x[:, :, r0 : min(h, r0 + 3), c0 : min(w, c0 + 3)].mean(dim=(-2, -1))
            return glob, center

        def forward(self, dyn: Any, static: Any, canonical: Any) -> Any:
            b, t, c, h, w = dyn.shape
            x = dyn.reshape(b * t, c, h, w)
            enc = self.month_encoder(x)
            g, cent = self.global_and_center(enc)
            month_vec = torch.cat([g, cent], dim=1).reshape(b, t, -1)
            hs, _ = self.temporal_gru(month_vec)
            alpha = torch.softmax(self.attn(hs).squeeze(-1), dim=1)
            temporal = (hs * alpha.unsqueeze(-1)).sum(dim=1)
            final = hs[:, -1]
            st = self.static_encoder(static)
            st_g, st_c = self.global_and_center(st)
            can = self.canonical(canonical)
            fused = torch.cat([temporal, final, st_g, st_c, can], dim=1)
            return self.head(fused).squeeze(1)

    return R7SepCropRerankerNet


def count_parameters(model: Any) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def pairwise_loss(logits: Any, labels: Any, years: Any, tau: float = 1.0) -> tuple[Any, int]:
    import torch
    import torch.nn.functional as F

    losses = []
    pairs = 0
    for year in torch.unique(years):
        mask = years == year
        pos = logits[mask & (labels > 0.5)]
        neg = logits[mask & (labels <= 0.5)]
        if pos.numel() == 0 or neg.numel() == 0:
            continue
        # Deterministic compact subset keeps pair cost bounded.
        pos = pos[:16]
        neg = neg[:32]
        diff = (neg[:, None] - pos[None, :]) / float(tau)
        losses.append(F.softplus(diff).mean())
        pairs += int(pos.numel() * neg.numel())
    if not losses:
        return logits.new_tensor(0.0), 0
    return torch.stack(losses).mean(), pairs


def score_frame(model: Any, loader: Any, device: Any, torch: Any) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        n_batches = len(loader)
        for batch_idx, batch in enumerate(loader, start=1):
            logits = model(batch["dynamic"].to(device, non_blocking=True), batch["static"].to(device, non_blocking=True), batch["canonical"].to(device, non_blocking=True))
            scores = logits.detach().cpu().numpy().astype(np.float64)
            for i, score in enumerate(scores):
                rows.append(
                    {
                        "year": int(batch["year"][i].item()),
                        "row_id": int(batch["row_id"][i].item()) if "row_id" in batch else int(batch["cell_id"][i]),
                        "label": int(batch["label"][i].item()),
                        "crop_score": float(score),
                        "prior_rank": float(batch["prior_rank"][i].item()) if "prior_rank" in batch else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def validation_metrics(model: Any, val_loader: Any, device: Any, torch: Any) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

    rows: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            logits = model(batch["dynamic"].to(device), batch["static"].to(device), batch["canonical"].to(device))
            for i, logit in enumerate(logits.detach().cpu().numpy()):
                rows.append({"score": float(logit), "label": int(batch["label"][i].item()), "cell_id": int(batch["cell_id"][i])})
    df = pd.DataFrame(rows)
    if df.empty or df["label"].nunique() < 2:
        return {"auprc": np.nan, "auroc": np.nan, "logloss": np.nan, "recall_5000": 0.0, "recall_10000": 0.0, "lift_5000": 0.0, "lift_10000": 0.0}
    order = np.lexsort((df["cell_id"].to_numpy(np.uint64), -df["score"].to_numpy(np.float64)))
    labels = df["label"].to_numpy(np.uint8).astype(bool)
    positives = int(labels.sum())
    prevalence = positives / labels.shape[0]
    out: dict[str, float] = {}
    for k in [5000, 10000]:
        kk = min(k, labels.shape[0])
        tp = int(labels[order[:kk]].sum())
        precision = tp / kk if kk else 0.0
        out[f"recall_{k}"] = tp / positives if positives else 0.0
        out[f"lift_{k}"] = precision / prevalence if prevalence else 0.0
    probs = 1.0 / (1.0 + np.exp(-np.clip(df["score"].to_numpy(np.float64), -40, 40)))
    out["auprc"] = float(average_precision_score(df["label"], probs))
    out["auroc"] = float(roc_auc_score(df["label"], probs))
    out["logloss"] = float(log_loss(df["label"], probs, labels=[0, 1]))
    return out


def validation_metrics_fast(
    model: Any,
    val_df: pd.DataFrame,
    cropper: FastBatchCropper,
    crop_size: int,
    stats: dict[str, np.ndarray],
    batch_size: int,
    device: Any,
    torch: Any,
    seed: int,
    year_grouped: bool,
) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

    rows: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for batch_df in dataframe_batches(val_df, int(batch_size), int(seed), year_grouped=year_grouped):
            batch_np = cropper.extract_frame(batch_df, int(crop_size), stats=stats)
            batch = numpy_batch_to_device(batch_np, torch, device)
            logits = model(batch["dynamic"], batch["static"], batch["canonical"])
            scores = logits.detach().cpu().numpy().astype(np.float64)
            for i, score in enumerate(scores):
                rows.append({"score": float(score), "label": int(batch_np["label"][i]), "cell_id": int(batch_np["cell_id"][i])})
    df = pd.DataFrame(rows)
    if df.empty or df["label"].nunique() < 2:
        return {"auprc": np.nan, "auroc": np.nan, "logloss": np.nan, "recall_5000": 0.0, "recall_10000": 0.0, "lift_5000": 0.0, "lift_10000": 0.0}
    order = np.lexsort((df["cell_id"].to_numpy(np.uint64), -df["score"].to_numpy(np.float64)))
    labels = df["label"].to_numpy(np.uint8).astype(bool)
    positives = int(labels.sum())
    prevalence = positives / labels.shape[0]
    out: dict[str, float] = {}
    for k in [5000, 10000]:
        kk = min(k, labels.shape[0])
        tp = int(labels[order[:kk]].sum())
        precision = tp / kk if kk else 0.0
        out[f"recall_{k}"] = tp / positives if positives else 0.0
        out[f"lift_{k}"] = precision / prevalence if prevalence else 0.0
    probs = 1.0 / (1.0 + np.exp(-np.clip(df["score"].to_numpy(np.float64), -40, 40)))
    out["auprc"] = float(average_precision_score(df["label"], probs))
    out["auroc"] = float(roc_auc_score(df["label"], probs))
    out["logloss"] = float(log_loss(df["label"], probs, labels=[0, 1]))
    return out


def train_one_model(
    *,
    args: argparse.Namespace,
    spec: VariantSpec,
    train_index: pd.DataFrame,
    extractor: R7CropExtractor,
    stats: dict[str, np.ndarray],
    run_dir: Path,
    final_refit: bool,
) -> tuple[VariantResult, pd.DataFrame, Any]:
    torch, nn, F, DataLoader = import_torch()
    set_seed(int(args.seed) + spec.crop_size + int(spec.pairwise), torch)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Model = build_model_class(torch, nn, F)
    model = Model().to(device)
    params = count_parameters(model)
    batch_size = int(args.batch_size)
    if spec.crop_size >= 48 and batch_size > 16:
        batch_size = 16
    steps_per_epoch = 12 if args.smoke_test else int(args.steps_per_epoch)
    max_epochs = 2 if args.smoke_test else int(args.max_epochs)
    patience = 1 if args.smoke_test else int(args.patience)

    fit_years = [int(y) for y in args.train_years if int(y) < 2018]
    val_df = validation_frame(train_index, 2018, max_rows=int(args.max_val_rows), seed=int(args.seed) + spec.priority)
    if args.smoke_test:
        val_df = val_df.groupby("sample_group", group_keys=False).head(64).reset_index(drop=True)
    print(
        f"{spec.model_name}: internal 2018 validation rows={val_df.shape[0]} positives={int(val_df['label'].sum())}",
        flush=True,
    )
    val_ds = R7CropIndexDataset(val_df, extractor, spec.crop_size, stats)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(1.0, device=device))

    hist_rows: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = 0
    best_path = run_dir / "checkpoints" / f"{spec.model_name}_best_internal.pt"
    best_path.parent.mkdir(parents=True, exist_ok=True)
    stale = 0
    for epoch in range(1, max_epochs + 1):
        epoch_df = balanced_epoch_frame(train_index[train_index["target_year"].isin(fit_years)], fit_years, steps_per_epoch, batch_size, int(args.seed) + epoch)
        ds = R7CropIndexDataset(epoch_df, extractor, spec.crop_size, stats)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=int(args.num_workers), pin_memory=torch.cuda.is_available())
        model.train()
        bce_losses: list[float] = []
        pair_losses: list[float] = []
        total_losses: list[float] = []
        valid_pairs = 0
        n_batches = len(loader)
        for batch_idx, batch in enumerate(loader, start=1):
            dyn = batch["dynamic"].to(device, non_blocking=True)
            st = batch["static"].to(device, non_blocking=True)
            can = batch["canonical"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)
            weight = batch["weight"].to(device, non_blocking=True)
            years = batch["year"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits = model(dyn, st, can)
                loss_bce = (bce(logits, label) * weight).mean()
                loss_pair, n_pairs = pairwise_loss(logits, label, years) if spec.pairwise else (logits.new_tensor(0.0), 0)
                loss = loss_bce + (0.25 * loss_pair if spec.pairwise else 0.0)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            bce_losses.append(float(loss_bce.detach().cpu()))
            pair_losses.append(float(loss_pair.detach().cpu()))
            total_losses.append(float(loss.detach().cpu()))
            valid_pairs += int(n_pairs)
            if batch_idx == 1 or batch_idx % max(1, int(args.log_every_batches)) == 0 or batch_idx == n_batches:
                print(f"{spec.model_name}: epoch {epoch}/{max_epochs} train batch {batch_idx}/{n_batches}", flush=True)
        print(f"{spec.model_name}: epoch {epoch}/{max_epochs} validating {val_df.shape[0]} rows", flush=True)
        metrics = validation_metrics(model, val_loader, device, torch)
        row = {
            "model_name": spec.model_name,
            "epoch": epoch,
            "train_bce": float(np.mean(bce_losses)) if bce_losses else np.nan,
            "train_pairwise": float(np.mean(pair_losses)) if pair_losses else 0.0,
            "train_total": float(np.mean(total_losses)) if total_losses else np.nan,
            "valid_pair_count": int(valid_pairs),
            "val_2018_auprc": metrics["auprc"],
            "val_2018_auroc": metrics["auroc"],
            "val_recall_5000": metrics["recall_5000"],
            "val_recall_10000": metrics["recall_10000"],
            "val_lift_5000": metrics["lift_5000"],
            "val_lift_10000": metrics["lift_10000"],
            "val_logloss": metrics["logloss"],
        }
        hist_rows.append(row)
        score = float(metrics["recall_5000"] + metrics["recall_10000"] + 0.05 * (metrics["auprc"] if np.isfinite(metrics["auprc"]) else 0.0))
        if score > best_score:
            best_score = score
            best_epoch = epoch
            stale = 0
            torch.save({"model_state_dict": model.state_dict(), "spec": spec.__dict__, "stats_path": str(run_dir / "normalization_stats.npz"), "epoch": epoch}, best_path)
        else:
            stale += 1
        print(f"[{spec.model_name}] epoch={epoch} bce={row['train_bce']:.4f} pair={row['train_pairwise']:.4f} val_r5k={metrics['recall_5000']:.4f} val_r10k={metrics['recall_10000']:.4f} val_ap={metrics['auprc']:.5f}", flush=True)
        if stale >= patience:
            break

    final_model = Model().to(device)
    if final_refit:
        final_model.train()
        final_optimizer = torch.optim.AdamW(final_model.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
        final_scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
        final_years = [int(y) for y in args.train_years]
        for epoch in range(1, best_epoch + 1):
            epoch_df = balanced_epoch_frame(train_index[train_index["target_year"].isin(final_years)], final_years, steps_per_epoch, batch_size, int(args.seed) + 10_000 + epoch)
            ds = R7CropIndexDataset(epoch_df, extractor, spec.crop_size, stats)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=int(args.num_workers), pin_memory=torch.cuda.is_available())
            n_batches = len(loader)
            for batch_idx, batch in enumerate(loader, start=1):
                dyn = batch["dynamic"].to(device, non_blocking=True)
                st = batch["static"].to(device, non_blocking=True)
                can = batch["canonical"].to(device, non_blocking=True)
                label = batch["label"].to(device, non_blocking=True)
                weight = batch["weight"].to(device, non_blocking=True)
                years = batch["year"].to(device, non_blocking=True)
                final_optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    logits = final_model(dyn, st, can)
                    loss_bce = (bce(logits, label) * weight).mean()
                    loss_pair, _ = pairwise_loss(logits, label, years) if spec.pairwise else (logits.new_tensor(0.0), 0)
                    loss = loss_bce + (0.25 * loss_pair if spec.pairwise else 0.0)
                final_scaler.scale(loss).backward()
                final_scaler.unscale_(final_optimizer)
                torch.nn.utils.clip_grad_norm_(final_model.parameters(), 1.0)
                final_scaler.step(final_optimizer)
                final_scaler.update()
                if batch_idx == 1 or batch_idx % max(1, int(args.log_every_batches)) == 0 or batch_idx == n_batches:
                    print(f"{spec.model_name}: final refit epoch {epoch}/{best_epoch} train batch {batch_idx}/{n_batches}", flush=True)
    else:
        state = torch.load(best_path, map_location=device)
        final_model.load_state_dict(state["model_state_dict"])
    final_path = run_dir / "checkpoints" / f"{spec.model_name}_final.pt"
    torch.save({"model_state_dict": final_model.state_dict(), "spec": spec.__dict__, "selected_epoch": best_epoch, "final_refit_used": final_refit}, final_path)
    return VariantResult(spec.model_name, spec.crop_size, spec.pairwise, params, best_epoch, str(best_path), str(final_path)), pd.DataFrame(hist_rows), final_model


def train_one_model_fast(
    *,
    args: argparse.Namespace,
    spec: VariantSpec,
    train_index: pd.DataFrame,
    cropper: FastBatchCropper,
    stats: dict[str, np.ndarray],
    run_dir: Path,
    final_refit: bool,
) -> tuple[VariantResult, pd.DataFrame, Any]:
    torch, nn, F, _ = import_torch()
    set_seed(int(args.seed) + spec.crop_size + int(spec.pairwise), torch)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Model = build_model_class(torch, nn, F)
    model = Model().to(device)
    params = count_parameters(model)
    batch_size = int(args.batch_size)
    steps_per_epoch = 12 if args.smoke_test else int(args.steps_per_epoch)
    max_epochs = 2 if args.smoke_test else int(args.max_epochs)
    patience = 1 if args.smoke_test else int(args.patience)

    fit_years = [int(y) for y in args.train_years if int(y) < 2018]
    val_df = validation_frame(train_index, 2018, max_rows=int(args.max_val_rows), seed=int(args.seed) + spec.priority)
    if args.smoke_test:
        val_df = val_df.groupby("sample_group", group_keys=False).head(64).reset_index(drop=True)
    print(
        f"{spec.model_name}: FAST internal 2018 validation rows={val_df.shape[0]} positives={int(val_df['label'].sum())}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(1.0, device=device))

    hist_rows: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = 0
    best_path = run_dir / "checkpoints" / f"{spec.model_name}_best_internal.pt"
    best_path.parent.mkdir(parents=True, exist_ok=True)
    stale = 0
    for epoch in range(1, max_epochs + 1):
        epoch_t0 = time.time()
        epoch_df = balanced_epoch_frame(train_index[train_index["target_year"].isin(fit_years)], fit_years, steps_per_epoch, batch_size, int(args.seed) + epoch)
        batches = dataframe_batches(epoch_df, batch_size, int(args.seed) + 100 * epoch, year_grouped=bool(args.year_grouped_batches))
        model.train()
        bce_losses: list[float] = []
        pair_losses: list[float] = []
        total_losses: list[float] = []
        valid_pairs = 0
        n_batches = len(batches)
        for batch_idx, batch_df in enumerate(batches, start=1):
            batch_np = cropper.extract_frame(batch_df, spec.crop_size, stats=stats)
            batch = numpy_batch_to_device(batch_np, torch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits = model(batch["dynamic"], batch["static"], batch["canonical"])
                loss_bce = (bce(logits, batch["label"]) * batch["weight"]).mean()
                loss_pair, n_pairs = pairwise_loss(logits, batch["label"], batch["year"]) if spec.pairwise else (logits.new_tensor(0.0), 0)
                loss = loss_bce + (0.25 * loss_pair if spec.pairwise else 0.0)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            bce_losses.append(float(loss_bce.detach().cpu()))
            pair_losses.append(float(loss_pair.detach().cpu()))
            total_losses.append(float(loss.detach().cpu()))
            valid_pairs += int(n_pairs)
            if batch_idx == 1 or batch_idx % max(1, int(args.log_every_batches)) == 0 or batch_idx == n_batches:
                elapsed = time.time() - epoch_t0
                rate = batch_idx * batch_size / max(elapsed, 1e-6)
                print(
                    f"{spec.model_name}: epoch {epoch}/{max_epochs} fast train batch {batch_idx}/{n_batches} "
                    f"({rate:.1f} samples/s)",
                    flush=True,
                )

        print(f"{spec.model_name}: epoch {epoch}/{max_epochs} fast validating {val_df.shape[0]} rows", flush=True)
        metrics = validation_metrics_fast(
            model,
            val_df,
            cropper,
            spec.crop_size,
            stats,
            max(batch_size, int(args.score_batch_size)),
            device,
            torch,
            int(args.seed) + 999 + epoch,
            bool(args.year_grouped_batches),
        )
        row = {
            "model_name": spec.model_name,
            "epoch": epoch,
            "train_bce": float(np.mean(bce_losses)) if bce_losses else np.nan,
            "train_pairwise": float(np.mean(pair_losses)) if pair_losses else 0.0,
            "train_total": float(np.mean(total_losses)) if total_losses else np.nan,
            "valid_pair_count": int(valid_pairs),
            "val_2018_auprc": metrics["auprc"],
            "val_2018_auroc": metrics["auroc"],
            "val_recall_5000": metrics["recall_5000"],
            "val_recall_10000": metrics["recall_10000"],
            "val_lift_5000": metrics["lift_5000"],
            "val_lift_10000": metrics["lift_10000"],
            "val_logloss": metrics["logloss"],
            "epoch_seconds": float(time.time() - epoch_t0),
            "fast_batch_crops": True,
        }
        hist_rows.append(row)
        score = float(metrics["recall_5000"] + metrics["recall_10000"] + 0.05 * (metrics["auprc"] if np.isfinite(metrics["auprc"]) else 0.0))
        if score > best_score:
            best_score = score
            best_epoch = epoch
            stale = 0
            torch.save({"model_state_dict": model.state_dict(), "spec": spec.__dict__, "stats_path": str(run_dir / "normalization_stats.npz"), "epoch": epoch}, best_path)
        else:
            stale += 1
        print(
            f"[{spec.model_name}] epoch={epoch} seconds={row['epoch_seconds']:.1f} bce={row['train_bce']:.4f} "
            f"pair={row['train_pairwise']:.4f} val_r5k={metrics['recall_5000']:.4f} "
            f"val_r10k={metrics['recall_10000']:.4f} val_ap={metrics['auprc']:.5f}",
            flush=True,
        )
        if stale >= patience:
            break

    if best_epoch <= 0:
        best_epoch = 1
    final_model = Model().to(device)
    if final_refit:
        final_model.train()
        final_optimizer = torch.optim.AdamW(final_model.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
        final_scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
        final_years = [int(y) for y in args.train_years]
        for epoch in range(1, best_epoch + 1):
            epoch_t0 = time.time()
            epoch_df = balanced_epoch_frame(train_index[train_index["target_year"].isin(final_years)], final_years, steps_per_epoch, batch_size, int(args.seed) + 10_000 + epoch)
            batches = dataframe_batches(epoch_df, batch_size, int(args.seed) + 20_000 + epoch, year_grouped=bool(args.year_grouped_batches))
            n_batches = len(batches)
            for batch_idx, batch_df in enumerate(batches, start=1):
                batch_np = cropper.extract_frame(batch_df, spec.crop_size, stats=stats)
                batch = numpy_batch_to_device(batch_np, torch, device)
                final_optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    logits = final_model(batch["dynamic"], batch["static"], batch["canonical"])
                    loss_bce = (bce(logits, batch["label"]) * batch["weight"]).mean()
                    loss_pair, _ = pairwise_loss(logits, batch["label"], batch["year"]) if spec.pairwise else (logits.new_tensor(0.0), 0)
                    loss = loss_bce + (0.25 * loss_pair if spec.pairwise else 0.0)
                final_scaler.scale(loss).backward()
                final_scaler.unscale_(final_optimizer)
                torch.nn.utils.clip_grad_norm_(final_model.parameters(), 1.0)
                final_scaler.step(final_optimizer)
                final_scaler.update()
                if batch_idx == 1 or batch_idx % max(1, int(args.log_every_batches)) == 0 or batch_idx == n_batches:
                    elapsed = time.time() - epoch_t0
                    rate = batch_idx * batch_size / max(elapsed, 1e-6)
                    print(
                        f"{spec.model_name}: final fast refit epoch {epoch}/{best_epoch} "
                        f"batch {batch_idx}/{n_batches} ({rate:.1f} samples/s)",
                        flush=True,
                    )
    else:
        state = torch.load(best_path, map_location=device)
        final_model.load_state_dict(state["model_state_dict"])
    final_path = run_dir / "checkpoints" / f"{spec.model_name}_final.pt"
    torch.save({"model_state_dict": final_model.state_dict(), "spec": spec.__dict__, "selected_epoch": best_epoch, "final_refit_used": final_refit}, final_path)
    return VariantResult(spec.model_name, spec.crop_size, spec.pairwise, params, best_epoch, str(best_path), str(final_path)), pd.DataFrame(hist_rows), final_model


def discover_pool_specs(audit_run: Path, primary_source: str, primary_m: int, optional: list[str]) -> list[PoolSpec]:
    pool_dir = audit_run / "candidate_pools"
    specs: list[PoolSpec] = []

    def find(source: str, m: int) -> PoolSpec | None:
        matches = sorted(pool_dir.glob(f"*__{source}__M{int(m)}.csv"))
        return PoolSpec(source, int(m), matches[0]) if matches else None

    primary = find(primary_source, primary_m)
    if primary is None:
        raise FileNotFoundError(f"Primary candidate pool not found: {primary_source} M={primary_m} under {pool_dir}")
    specs.append(primary)
    parsed_optional: list[tuple[str, int]] = []
    for item in optional:
        if ":" in str(item):
            name, m = str(item).rsplit(":", 1)
            parsed_optional.append((name, int(m)))
    for source, m in parsed_optional:
        found = find(source, m)
        if found is not None and all(not (p.source == found.source and p.m == found.m) for p in specs):
            specs.append(found)
    return specs


def load_pool(pool: PoolSpec) -> pd.DataFrame:
    df = pd.read_csv(pool.csv_path)
    df = df.rename(columns={"row_id": "row_id", "rank_score": "rank_score"})
    return df[["year", "row_id", "label", "rank", "rank_score", "score"]].copy()


def score_pool(
    *,
    model: Any,
    model_name: str,
    pool: PoolSpec,
    extractor: R7CropExtractor,
    crop_size: int,
    stats: dict[str, np.ndarray],
    args: argparse.Namespace,
    run_dir: Path,
) -> pd.DataFrame:
    torch, _, _, DataLoader = import_torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    pool_df = load_pool(pool)
    ds = R7CandidateDataset(pool_df, extractor, crop_size, stats)
    loader = DataLoader(ds, batch_size=int(args.score_batch_size), shuffle=False, num_workers=int(args.num_workers), pin_memory=torch.cuda.is_available())
    scored = score_frame(model, loader, device, torch)
    out = pool_df.merge(scored[["year", "row_id", "crop_score"]], on=["year", "row_id"], how="left")
    out_path = run_dir / "candidate_scores" / f"{model_name}__{pool.source}__M{pool.m}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out


def score_pool_fast(
    *,
    model: Any,
    model_name: str,
    pool: PoolSpec,
    cropper: FastBatchCropper,
    crop_size: int,
    stats: dict[str, np.ndarray],
    args: argparse.Namespace,
    run_dir: Path,
) -> pd.DataFrame:
    torch, _, _, _ = import_torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    pool_df = load_pool(pool)
    score_rows: list[dict[str, Any]] = []
    t0 = time.time()
    with torch.no_grad():
        batches = dataframe_batches(pool_df, int(args.score_batch_size), int(args.seed) + 4242, year_grouped=True)
        n_batches = len(batches)
        for batch_idx, batch_df in enumerate(batches, start=1):
            frame = batch_df.rename(columns={"year": "target_year", "row_id": "cell_id"})
            batch_np = cropper.extract_frame(frame, crop_size, stats=stats)
            batch = numpy_batch_to_device(batch_np, torch, device)
            logits = model(batch["dynamic"], batch["static"], batch["canonical"])
            scores = logits.detach().cpu().numpy().astype(np.float64)
            for i, score in enumerate(scores):
                score_rows.append(
                    {
                        "year": int(batch_np["year"][i]),
                        "row_id": int(batch_np["cell_id"][i]),
                        "crop_score": float(score),
                    }
                )
            if batch_idx == 1 or batch_idx % max(1, int(args.log_every_batches)) == 0 or batch_idx == n_batches:
                elapsed = time.time() - t0
                rate = batch_idx * int(args.score_batch_size) / max(elapsed, 1e-6)
                print(
                    f"{model_name}: fast score pool={pool.source} M={pool.m} batch {batch_idx}/{n_batches} "
                    f"({rate:.1f} candidates/s)",
                    flush=True,
                )
    scored = pd.DataFrame(score_rows)
    out = pool_df.merge(scored, on=["year", "row_id"], how="left")
    if out["crop_score"].isna().any():
        raise RuntimeError(f"Missing crop scores after fast scoring for {model_name} {pool.source} M={pool.m}")
    out_path = run_dir / "candidate_scores" / f"{model_name}__{pool.source}__M{pool.m}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out


def full_prediction_arrays(scored: pd.DataFrame, year_data: dict[int, Any], pool: PoolSpec, fusion_name: str, weight: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    all_rows: list[np.ndarray] = []
    all_month: list[np.ndarray] = []
    all_label: list[np.ndarray] = []
    all_score: list[np.ndarray] = []
    month_map: dict[str, str] = {}
    for month_idx, year in enumerate([2019, 2020, 2021, 2022]):
        yd = year_data[int(year)]
        row_id = np.asarray(yd.row_index, dtype=np.uint32)
        label = np.asarray(yd.labels, dtype=np.uint8)
        full_score = -1_000_000.0 + (np.arange(row_id.shape[0], dtype=np.float64) * -1e-9)
        sub = scored[scored["year"] == int(year)].copy()
        if not sub.empty:
            crop_rank = rank_percentile(sub["crop_score"].to_numpy(np.float64), sub["row_id"].to_numpy(np.uint32))
            prior_rank = sub["rank_score"].to_numpy(np.float64)
            fused = float(weight) * crop_rank + (1.0 - float(weight)) * prior_rank
            pos = np.searchsorted(row_id, sub["row_id"].to_numpy(np.uint32))
            valid = (pos >= 0) & (pos < row_id.shape[0])
            idx = np.where(valid)[0]
            valid[idx] = row_id[pos[idx]] == sub["row_id"].to_numpy(np.uint32)[idx]
            if not np.all(valid):
                raise ValueError(f"{pool.source} {year}: candidate rows outside canonical R7")
            full_score[pos] = fused
        all_rows.append(row_id)
        all_month.append(np.full(row_id.shape[0], month_idx, dtype=np.uint16))
        all_label.append(label)
        all_score.append(full_score.astype(np.float32))
        month_map[str(month_idx)] = f"{year}-09"
    return np.concatenate(all_rows), np.concatenate(all_month), np.concatenate(all_label), np.concatenate(all_score), month_map


def save_prediction_npz(run_dir: Path, model_name: str, arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, str]]) -> Path:
    pred_dir = run_dir / "predictions" / MONTH_VIEW / REGION
    pred_dir.mkdir(parents=True, exist_ok=True)
    row_id, month, label, score, month_map = arrays
    path = pred_dir / f"{model_name}_scores.npz"
    np.savez_compressed(path, row_id=row_id.astype(np.uint32), target_month_index=month.astype(np.uint16), label=label.astype(np.uint8), score=score.astype(np.float32))
    write_json(pred_dir / "target_month_map.json", month_map)
    return path


def compute_budget_table(pred_specs: list[dict[str, Any]], year_data: dict[int, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for spec in pred_specs:
        z = np.load(spec["prediction_path"], allow_pickle=False)
        row_id = np.asarray(z["row_id"], dtype=np.uint32)
        month_idx = np.asarray(z["target_month_index"], dtype=np.int16)
        score = np.asarray(z["score"], dtype=np.float64)
        label = np.asarray(z["label"], dtype=np.uint8)
        for mi, year in enumerate([2019, 2020, 2021, 2022]):
            mask = month_idx == mi
            y = label[mask].astype(bool)
            s = score[mask]
            rid = row_id[mask]
            order = np.lexsort((rid.astype(np.uint64), -s))
            positives = int(y.sum())
            prevalence = positives / y.shape[0]
            for k in ALL_EVAL_K:
                kk = min(int(k), int(y.shape[0]))
                tp = int(y[order[:kk]].sum())
                precision = tp / kk if kk else 0.0
                rows.append(
                    {
                        "model_name": spec["model_name"],
                        "pool_source": spec["pool_source"],
                        "M": int(spec["M"]),
                        "fusion_weight": float(spec["fusion_weight"]),
                        "fusion_name": spec["fusion_name"],
                        "year": year,
                        "K": int(k),
                        "TP": tp,
                        "recall": tp / positives if positives else 0.0,
                        "precision": precision,
                        "lift": precision / prevalence if prevalence else 0.0,
                    }
                )
        z.close()
    return pd.DataFrame(rows)


def calibration_policy_table(budget: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    cal = budget[budget["year"].isin([2019, 2020])]
    for keys, group in cal.groupby(["model_name", "pool_source", "M", "fusion_weight", "fusion_name", "K"]):
        by_year = {int(r.year): r for r in group.itertuples(index=False)}
        if 2019 not in by_year or 2020 not in by_year:
            continue
        rows.append(
            {
                "model_name": keys[0],
                "pool_source": keys[1],
                "M": int(keys[2]),
                "fusion_weight": float(keys[3]),
                "fusion_name": keys[4],
                "K": int(keys[5]),
                "TP_2019": int(by_year[2019].TP),
                "recall_2019": float(by_year[2019].recall),
                "precision_2019": float(by_year[2019].precision),
                "lift_2019": float(by_year[2019].lift),
                "TP_2020": int(by_year[2020].TP),
                "recall_2020": float(by_year[2020].recall),
                "precision_2020": float(by_year[2020].precision),
                "lift_2020": float(by_year[2020].lift),
                "min_recall_cal": float(min(by_year[2019].recall, by_year[2020].recall)),
                "min_lift_cal": float(min(by_year[2019].lift, by_year[2020].lift)),
                "mean_recall_cal": float((by_year[2019].recall + by_year[2020].recall) / 2.0),
                "mean_lift_cal": float((by_year[2019].lift + by_year[2020].lift) / 2.0),
            }
        )
    return pd.DataFrame(rows)


def select_policies(cal: pd.DataFrame, primary_source: str, primary_m: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []

    def choose(rule: str, df: pd.DataFrame) -> None:
        if df.empty:
            return
        r = df.sort_values(["min_recall_cal", "min_lift_cal", "K"], ascending=[False, False, True]).iloc[0]
        rows.append({"rule": rule, **r.to_dict()})

    choose("rule1_mid_budget_operational", cal[(cal["M"] <= 20000) & (cal["K"] <= 20000) & (cal["min_lift_cal"] >= 3.0)])
    choose("rule2_low_budget_precision", cal[(cal["M"] <= 20000) & (cal["K"] <= 10000) & (cal["min_lift_cal"] >= 4.5)])
    choose("rule3_strict_lift", cal[(cal["K"] <= 7500) & (cal["min_lift_cal"] >= 5.0)])

    qual_rows: list[dict[str, Any]] = []
    primary = cal[(cal["pool_source"] == primary_source) & (cal["M"] == int(primary_m))]
    prior = primary[primary["fusion_name"] == "prior_only"]
    for r in primary[primary["fusion_name"] != "prior_only"].itertuples(index=False):
        p = prior[(prior["K"] == int(r.K))]
        if p.empty:
            continue
        p0 = p.iloc[0]
        if float(r.min_recall_cal) > float(p0.min_recall_cal) and float(r.min_lift_cal) >= 0.95 * float(p0.min_lift_cal):
            qual_rows.append(
                {
                    "rule": "rule4_prior_comparison",
                    "model_name": r.model_name,
                    "pool_source": r.pool_source,
                    "M": int(r.M),
                    "fusion_weight": float(r.fusion_weight),
                    "fusion_name": r.fusion_name,
                    "K": int(r.K),
                    "min_recall_cal": float(r.min_recall_cal),
                    "prior_min_recall_cal": float(p0.min_recall_cal),
                    "min_lift_cal": float(r.min_lift_cal),
                    "prior_min_lift_cal": float(p0.min_lift_cal),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(qual_rows)


def reporting_selected(budget: pd.DataFrame, selections: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for sel in selections.itertuples(index=False):
        sub = budget[
            (budget["model_name"] == sel.model_name)
            & (budget["pool_source"] == sel.pool_source)
            & (budget["M"] == int(sel.M))
            & (budget["fusion_name"] == sel.fusion_name)
            & (budget["K"] == int(sel.K))
            & (budget["year"].isin([2021, 2022]))
        ]
        by_year = {int(r.year): r for r in sub.itertuples(index=False)}
        rows.append(
            {
                "selected_rule": sel.rule,
                "selected_model": sel.model_name,
                "pool_source": sel.pool_source,
                "M": int(sel.M),
                "K": int(sel.K),
                "fusion_weight": float(sel.fusion_weight),
                "fusion_name": sel.fusion_name,
                "recall_2021": float(by_year[2021].recall) if 2021 in by_year else np.nan,
                "recall_2022": float(by_year[2022].recall) if 2022 in by_year else np.nan,
                "lift_2021": float(by_year[2021].lift) if 2021 in by_year else np.nan,
                "lift_2022": float(by_year[2022].lift) if 2022 in by_year else np.nan,
                "TP_2021": int(by_year[2021].TP) if 2021 in by_year else np.nan,
                "TP_2022": int(by_year[2022].TP) if 2022 in by_year else np.nan,
            }
        )
    return pd.DataFrame(rows)


def prior_vs_crop_delta(cal: pd.DataFrame, primary_source: str, primary_m: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    primary = cal[(cal["pool_source"] == primary_source) & (cal["M"] == int(primary_m))]
    prior = primary[primary["fusion_name"] == "prior_only"]
    for r in primary[primary["fusion_name"] != "prior_only"].itertuples(index=False):
        p = prior[prior["K"] == int(r.K)]
        if p.empty:
            continue
        p0 = p.iloc[0]
        rows.append(
            {
                "K": int(r.K),
                "prior_min_recall": float(p0.min_recall_cal),
                "crop_or_fusion_min_recall": float(r.min_recall_cal),
                "delta_min_recall": float(r.min_recall_cal - p0.min_recall_cal),
                "prior_min_lift": float(p0.min_lift_cal),
                "crop_or_fusion_min_lift": float(r.min_lift_cal),
                "delta_min_lift": float(r.min_lift_cal - p0.min_lift_cal),
                "model_name": r.model_name,
                "fusion_weight": float(r.fusion_weight),
                "fusion_name": r.fusion_name,
            }
        )
    return pd.DataFrame(rows).sort_values(["K", "delta_min_recall", "delta_min_lift"], ascending=[True, False, False]) if rows else pd.DataFrame()


def run_locked_eval(args: argparse.Namespace, run_dir: Path) -> tuple[str, Path]:
    cmd = [
        sys.executable,
        str((PROJECT_ROOT / args.locked_eval_script).resolve() if not args.locked_eval_script.is_absolute() else args.locked_eval_script),
        "--parent-root",
        str(args.parent_root),
        "--pred-root",
        str(run_dir),
        "--auto-discover",
        "--years",
        "2019",
        "2020",
        "2021",
        "2022",
        "--out-dir",
        str(run_dir / "eval"),
        "--max-print-rows",
        "260",
    ]
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    return " ".join(cmd), run_dir / "eval"


def component_eval_for_policies(
    *,
    pred_specs: list[dict[str, Any]],
    selections: pd.DataFrame,
    budget: pd.DataFrame,
    year_data: dict[int, Any],
    args: argparse.Namespace,
    run_dir: Path,
) -> pd.DataFrame:
    if selections.empty:
        return pd.DataFrame()
    ctx = build_grid_context(args.parent_root, year_data[2008].row_index)
    component_info, _ = label_components(year_data, ctx, [*args.train_years, *args.cal_years, *args.test_years])
    rows: list[dict[str, Any]] = []
    for sel in selections.itertuples(index=False):
        spec = next((p for p in pred_specs if p["model_name"] == sel.model_name and p["pool_source"] == sel.pool_source and int(p["M"]) == int(sel.M) and p["fusion_name"] == sel.fusion_name), None)
        if spec is None:
            continue
        z = np.load(spec["prediction_path"], allow_pickle=False)
        for mi, year in enumerate([2019, 2020, 2021, 2022]):
            mask = np.asarray(z["target_month_index"]) == mi
            row_id = np.asarray(z["row_id"][mask], dtype=np.uint32)
            score = np.asarray(z["score"][mask], dtype=np.float64)
            label = np.asarray(z["label"][mask], dtype=np.uint8).astype(bool)
            order = np.lexsort((row_id.astype(np.uint64), -score))
            kk = min(int(sel.K), order.shape[0])
            pred = order[:kk]
            info = component_info[int(year)]
            pos = np.searchsorted(year_data[int(year)].row_index, row_id)
            row_comp = info["row_component"][pos]
            hit_comp = np.unique(row_comp[pred][row_comp[pred] > 0])
            n_components = int(info["n_components"])
            rows.append(
                {
                    "policy_name": sel.rule,
                    "model_name": sel.model_name,
                    "fusion_name": sel.fusion_name,
                    "year": int(year),
                    "split": split_for_year(int(year)),
                    "K": int(sel.K),
                    "n_components": n_components,
                    "components_hit": int(hit_comp.size),
                    "component_recall": float(hit_comp.size / n_components) if n_components else 0.0,
                    "pixel_recall": float(label[pred].sum() / label.sum()) if label.sum() else 0.0,
                }
            )
        z.close()
    out = pd.DataFrame(rows)
    (run_dir / "component_eval").mkdir(exist_ok=True)
    out.to_csv(run_dir / "component_eval" / "selected_policy_component_recall.csv", index=False)
    return out


def reference_comparison(cal: pd.DataFrame) -> pd.DataFrame:
    refs = [
        ("baseline_MLP_K7500", 7500, 0.302013, 5.155),
        ("listwise_quick_K10000", 10000, 0.355705, 4.554),
        ("learned_extra_trees_K5000", 5000, 0.268456, 6.874),
        ("baseline_listwise_rankavg_K20000", 20000, 0.557, 3.566),
        ("existing_K30000", 30000, 0.630872, 2.692),
        ("existing_K60000", 60000, 0.798658, 1.704),
    ]
    rows = []
    for name, k, r_ref, l_ref in refs:
        sub = cal[cal["K"] == int(k)].sort_values(["min_recall_cal", "min_lift_cal"], ascending=False)
        if sub.empty:
            rows.append({"reference": name, "K": k, "reference_min_recall": r_ref, "reference_min_lift": l_ref, "best_model_at_K": "", "best_min_recall_at_K": np.nan, "best_min_lift_at_K": np.nan, "beats_recall_with_lift_ok": False})
            continue
        b = sub.iloc[0]
        rows.append({"reference": name, "K": k, "reference_min_recall": r_ref, "reference_min_lift": l_ref, "best_model_at_K": b.model_name, "best_fusion": b.fusion_name, "best_min_recall_at_K": float(b.min_recall_cal), "best_min_lift_at_K": float(b.min_lift_cal), "beats_recall_with_lift_ok": bool(float(b.min_recall_cal) > r_ref and float(b.min_lift_cal) >= 0.95 * l_ref)})
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    if args.feature_root is None:
        args.feature_root = args.parent_root
    run_dir = args.out_root / timestamp_slug()
    for child in ["checkpoints", "predictions", "eval", "component_eval", "candidate_scores"]:
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    write_json(
        run_dir / "run_manifest.json",
        {
            "created_at_utc": iso_now(),
            "script": str(Path(__file__).resolve()),
            "run_dir": str(run_dir),
            "parent_root": str(args.parent_root),
            "audit_run": str(args.audit_run),
            "git_commit": git_commit(),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version,
            "seed": int(args.seed),
            "leakage_contract": "fit/norm/checkpoint 2008-2018 only; calibration policy 2019-2020 only; test reporting only",
        },
    )
    write_json(run_dir / "train_config.json", vars(args))
    print(f"Run directory: {run_dir}", flush=True)

    torch, nn, F, DataLoader = import_torch()
    set_seed(int(args.seed), torch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    all_years = [*args.train_years, *args.cal_years, *args.test_years]
    year_data = load_years(args.parent_root, all_years, allow_mismatch=False)
    sanity = pd.DataFrame(data_sanity(year_data))
    sanity.to_csv(run_dir / "data_sanity.csv", index=False)
    if not bool(sanity["match_ok"].all()):
        raise RuntimeError("Data sanity failed")
    if (args.audit_run / "data_source_manifest.csv").exists():
        pd.read_csv(args.audit_run / "data_source_manifest.csv").to_csv(run_dir / "data_source_manifest.csv", index=False)

    train_index, cal_index, test_index, sample_summary = load_audit_indices(args.audit_run)
    sample_summary.to_csv(run_dir / "training_sample_summary.csv", index=False)
    fit_index = train_index[train_index["target_year"].isin(args.train_years)].reset_index(drop=True)
    if args.smoke_test:
        fit_index = fit_index.groupby(["target_year", "sample_group"], group_keys=False).head(96).reset_index(drop=True)

    ctx = build_grid_context(args.parent_root, year_data[int(args.train_years[0])].row_index)
    extractor = R7CropExtractor(args.parent_root, year_data, ctx)
    cropper = FastBatchCropper(extractor)
    stats_path = run_dir / "normalization_stats.npz"
    print("Computing train-only normalization stats...", flush=True)
    if args.fast_batch_crops:
        stats = compute_norm_stats_fast(
            fit_index[fit_index["target_year"] <= 2018],
            cropper,
            max(int(v) for v in args.crop_sizes),
            96 if args.smoke_test else int(args.norm_sample_size),
            int(args.batch_size),
            int(args.seed),
            stats_path,
        )
    else:
        stats = compute_norm_stats(fit_index[fit_index["target_year"] <= 2018], extractor, 96 if args.smoke_test else int(args.norm_sample_size), int(args.seed), stats_path)
    norm_summary = normalization_summary(stats)
    norm_summary.to_csv(run_dir / "normalization_summary.csv", index=False)

    model_arch_lines = [
        "R7SepCropRerankerNet",
        "dynamic: shared 2D CNN per month over [18,P,P], global + centre pooling",
        "temporal: 1-layer GRU hidden=128 + attention pooling",
        "static: compact CNN over [52,P,P], global + centre pooling",
        "canonical: LayerNorm(408) -> 256 -> 128",
        "fusion: temporal/final/static/canonical -> 256 -> 128 -> logit",
        "prior scalar: not used as model input; only used in post-hoc rank fusion",
    ]
    (run_dir / "model_architecture.txt").write_text("\n".join(model_arch_lines) + "\n", encoding="utf-8")

    results: list[VariantResult] = []
    histories: list[pd.DataFrame] = []
    final_models: dict[str, Any] = {}
    for spec in variant_specs(args):
        if spec.crop_size == 48 and torch.cuda.is_available():
            free_mem = torch.cuda.mem_get_info()[0] if hasattr(torch.cuda, "mem_get_info") else 0
            if free_mem and free_mem < 8 * 1024**3:
                warnings.append(f"skipped {spec.model_name}: free GPU memory below 8 GiB")
                results.append(VariantResult(spec.model_name, spec.crop_size, spec.pairwise, 0, 0, "", "", True, "free GPU memory below 8 GiB"))
                continue
        print(f"Training {spec.model_name}", flush=True)
        if args.fast_batch_crops:
            result, hist, final_model = train_one_model_fast(args=args, spec=spec, train_index=fit_index, cropper=cropper, stats=stats, run_dir=run_dir, final_refit=True)
        else:
            result, hist, final_model = train_one_model(args=args, spec=spec, train_index=fit_index, extractor=extractor, stats=stats, run_dir=run_dir, final_refit=True)
        results.append(result)
        histories.append(hist)
        final_models[spec.model_name] = final_model
        hist.to_csv(run_dir / "training_history.csv", mode="a", index=False, header=not (run_dir / "training_history.csv").exists())

    arch_summary = pd.DataFrame(
        [
            {
                "model_name": r.model_name,
                "crop_size": r.crop_size,
                "parameters": r.parameters,
                "uses_pairwise_loss": r.pairwise,
                "uses_prior_input": False,
                "notes": r.notes,
                "skipped": r.skipped,
            }
            for r in results
        ]
    )
    arch_summary.to_csv(run_dir / "model_architecture_summary.csv", index=False)
    checkpoint_df = pd.DataFrame(
        [
            {
                "model_name": r.model_name,
                "selected_epoch": r.selected_epoch,
                "selected_by_metric": "2018_validation_recall@5000+recall@10000+0.05*AUPRC",
                "final_refit_used": bool(not r.skipped),
                "checkpoint_path": r.checkpoint_path,
                "final_checkpoint_path": r.final_checkpoint_path,
                "skipped": r.skipped,
                "notes": r.notes,
            }
            for r in results
        ]
    )
    checkpoint_df.to_csv(run_dir / "checkpoint_manifest.csv", index=False)

    pools = discover_pool_specs(args.audit_run, args.primary_pool_source, int(args.primary_pool_m), list(args.optional_pools))
    pred_specs: list[dict[str, Any]] = []
    inference_rows: list[dict[str, Any]] = []
    for result in results:
        if result.skipped or result.model_name not in final_models:
            continue
        model = final_models[result.model_name]
        for pool in pools:
            print(f"Scoring {result.model_name} on pool={pool.source} M={pool.m}", flush=True)
            if args.fast_batch_crops:
                scored = score_pool_fast(model=model, model_name=result.model_name, pool=pool, cropper=cropper, crop_size=result.crop_size, stats=stats, args=args, run_dir=run_dir)
            else:
                scored = score_pool(model=model, model_name=result.model_name, pool=pool, extractor=extractor, crop_size=result.crop_size, stats=stats, args=args, run_dir=run_dir)
            counts = scored.groupby("year").size().to_dict()
            for fusion_name, weight in FUSION_WEIGHTS.items():
                out_model = f"{result.model_name}__pool_{pool.source}_m{pool.m}__{fusion_name}"
                arrays = full_prediction_arrays(scored, year_data, pool, fusion_name, weight)
                pred_path = save_prediction_npz(run_dir, out_model, arrays)
                pred_specs.append({"model_name": out_model, "base_model": result.model_name, "pool_source": pool.source, "M": pool.m, "fusion_name": fusion_name, "fusion_weight": weight, "prediction_path": str(pred_path)})
            inference_rows.append({"model_name": result.model_name, "pool_source": pool.source, "M": pool.m, "years_scored": "2019,2020,2021,2022", "candidate_count_per_year": json.dumps({str(k): int(v) for k, v in counts.items()}), "prediction_path": str(run_dir / "predictions" / MONTH_VIEW / REGION)})
    inference_df = pd.DataFrame(inference_rows)
    inference_df.to_csv(run_dir / "inference_summary.csv", index=False)

    eval_cmd = ""
    if args.run_locked_eval and pred_specs:
        eval_cmd, _ = run_locked_eval(args, run_dir)
    budget = compute_budget_table(pred_specs, year_data)
    budget.to_csv(run_dir / "metrics_by_model_year_budget_internal.csv", index=False)
    cal = calibration_policy_table(budget)
    cal.to_csv(run_dir / "calibration_fixed_budget_table.csv", index=False)
    selections, rule4 = select_policies(cal, args.primary_pool_source, int(args.primary_pool_m))
    selections.to_csv(run_dir / "policy_selection.csv", index=False)
    rule4.to_csv(run_dir / "rule4_prior_comparison_qualifiers.csv", index=False)
    reporting = reporting_selected(budget, selections) if not selections.empty else pd.DataFrame()
    reporting.to_csv(run_dir / "reporting_only_selected_policies.csv", index=False)
    deltas = prior_vs_crop_delta(cal, args.primary_pool_source, int(args.primary_pool_m))
    deltas.to_csv(run_dir / "prior_vs_crop_delta.csv", index=False)
    refs = reference_comparison(cal)
    refs.to_csv(run_dir / "reference_comparison.csv", index=False)
    comp = pd.DataFrame()
    if args.run_component_eval and not selections.empty:
        comp = component_eval_for_policies(pred_specs=pred_specs, selections=selections, budget=budget, year_data=year_data, args=args, run_dir=run_dir)
    (run_dir / "warnings.txt").write_text("\n".join(warnings) + ("\n" if warnings else ""), encoding="utf-8")

    history = pd.concat(histories, ignore_index=True) if histories else pd.DataFrame()
    print_table("Data sanity", sanity[["year", "n_cells", "positives", "expected_positives", "match_ok"]], args.print_max_rows)
    print_table("Training sample summary", sample_summary, args.print_max_rows)
    print_table("Normalization summary", norm_summary, args.print_max_rows)
    print_table("Model architecture summary", arch_summary, args.print_max_rows)
    print_table("Training history summary", history, args.print_max_rows)
    print_table("Best checkpoint / final fit summary", checkpoint_df, args.print_max_rows)
    print_table("Inference summary", inference_df, args.print_max_rows)
    print("\n=== Locked evaluator command ===", flush=True)
    print(eval_cmd or "(not run)", flush=True)
    print_table(
        "Calibration fixed-budget table",
        cal[cal["K"].isin(POLICY_K)][["model_name", "pool_source", "M", "fusion_weight", "K", "recall_2019", "recall_2020", "min_recall_cal", "lift_2019", "lift_2020", "min_lift_cal", "TP_2019", "TP_2020"]].sort_values(["K", "min_recall_cal", "min_lift_cal"], ascending=[True, False, False]),
        args.print_max_rows,
    )
    print_table("Prior-vs-crop delta table", deltas, args.print_max_rows)
    print_table("Candidate selections", selections, args.print_max_rows)
    print_table("REPORTING ONLY test table", reporting, args.print_max_rows)
    if not comp.empty:
        print_table("Component/event recall", comp, args.print_max_rows)
    print_table("Reference comparison", refs, args.print_max_rows)
    print("\n=== Short diagnosis ===", flush=True)
    if not deltas.empty:
        best_delta = deltas.sort_values(["delta_min_recall", "delta_min_lift"], ascending=False).iloc[0]
        print(f"- Best primary-pool crop/fusion delta at K={int(best_delta.K)}: delta_recall={best_delta.delta_min_recall:.4f}, delta_lift={best_delta.delta_min_lift:.4f} ({best_delta.model_name} {best_delta.fusion_name}).", flush=True)
    if not cal.empty:
        best = cal.sort_values(["min_recall_cal", "min_lift_cal"], ascending=False).iloc[0]
        print(f"- Best calibration row: {best.model_name} K={int(best.K)} min_recall={best.min_recall_cal:.4f} min_lift={best.min_lift_cal:.4f}.", flush=True)
    print("- Crop-only, crop+prior fusion, pairwise-vs-BCE, and P=48-vs-P=32 are summarized in the tables above; use calibration only for any next decision.", flush=True)
    print(f"\nRun directory: {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
