#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import socket
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SCRIPT_ROOT))

from train_month_region_specialist import feature_paths, resolve_view  # noqa: E402


DEFAULT_PARENT = Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs")) / (
    "canonical_monthly_feature_store_v2"
)
MONTH_VIEW = "sep_v2"
REGION = "R7"
EXPECTED_R7_CELLS = 128_028
EXPECTED_POSITIVES = {
    2008: 72,
    2009: 544,
    2010: 56,
    2011: 932,
    2012: 836,
    2013: 286,
    2014: 141,
    2015: 260,
    2016: 153,
    2017: 272,
    2018: 132,
    2019: 739,
    2020: 149,
    2021: 198,
    2022: 35,
}
DEFAULT_YEARS = [2019, 2020, 2021, 2022]
BUDGETS = [500, 1000, 2000, 5000, 7500, 10000, 15000, 20000, 30000, 60000]
PRINT_BUDGETS = [2000, 5000, 7500, 10000, 15000, 30000, 60000]
THRESHOLDS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
ID_KEYS = {"row_id", "cell_id", "target_month_index", "label", "labels", "year", "row", "col", "month"}
POLICY_KEYS = {"selected", "keep", "final_keep", "second_stage_keep", "rescue", "first_stage_selected"}


@dataclass
class YearPayload:
    model: str
    source_path: str
    score_name: str
    year: int
    row_id: np.ndarray
    score: np.ndarray
    label: np.ndarray | None
    embedded_n: int


@dataclass
class FullYearPayload:
    model: str
    source_path: str
    score_name: str
    year: int
    row_id: np.ndarray
    score: np.ndarray
    label: np.ndarray
    source_present: np.ndarray
    warnings: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Locked September V2 R7 evaluator/audit.")
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--pred-paths", nargs="*", type=Path, default=[])
    parser.add_argument("--pred-root", type=Path, default=None)
    parser.add_argument("--label-path", type=Path, default=None, help="Optional external labels; repo labels are used by default.")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--years", nargs="+", type=int, default=DEFAULT_YEARS)
    parser.add_argument("--allow-mismatch", action="store_true")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--auto-discover", action="store_true")
    parser.add_argument("--max-print-rows", type=int, default=220)
    return parser.parse_args()


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def timestamp_slug() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def git_commit() -> str | None:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return None


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=json_safe)
        f.write("\n")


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
    if 2008 <= year <= 2018:
        return "train"
    if 2019 <= year <= 2020:
        return "calibration"
    if 2021 <= year <= 2022:
        return "test_reporting_only"
    raise ValueError(f"No known Sep V2 R7 split for year {year}")


def load_canonical_year(parent: Path, year: int) -> tuple[np.ndarray, np.ndarray, str]:
    view = resolve_view(parent, MONTH_VIEW, REGION, split_for_year(year))
    target_month = f"{year}-09"
    if target_month not in view.target_months:
        raise KeyError(f"{target_month} not present in {view.manifest_path}")
    _, _, label_path = feature_paths(view, target_month)
    labels = np.load(label_path, mmap_mode="r", allow_pickle=False)
    row_id = np.asarray(view.row_index, dtype=np.uint32)
    y = np.asarray(labels[row_id.astype(np.int64, copy=False)], dtype=np.uint8)
    return row_id, y, str(label_path)


def discover_prediction_files(root: Path) -> list[Path]:
    search_root = root
    if (root / "models" / "sep").exists():
        search_root = root / "models" / "sep"
    elif (root / "sep").exists():
        search_root = root / "sep"
    candidates: list[Path] = []
    # Auto-discovery is intentionally conservative: CSV files in this repo often
    # contain metrics, manifests, or score-distribution summaries rather than
    # per-cell predictions. Explicit CSV paths are still supported via --pred-paths.
    for path in search_root.rglob("*.npz"):
        lower = str(path).lower()
        name = path.name.lower()
        normalized = lower.replace("\\", "/")
        if "r7" not in lower and "/r7/" not in normalized:
            continue
        if "sep_v2" not in normalized and "stage6r7" not in normalized and "stage7r7" not in normalized:
            continue
        if not any(token in name for token in ("score", "pred")):
            continue
        if path.stat().st_size == 0:
            continue
        candidates.append(path)
    return sorted(set(candidates))


def nearby_month_map(path: Path) -> dict[int, str] | None:
    candidates: list[Path] = []
    stem = path.stem
    prefixes = [
        stem.replace("_test_scores", "").replace("_calibration_scores", "").replace("_scores", ""),
        stem,
    ]
    for prefix in prefixes:
        candidates.extend(path.parent.glob(f"{prefix}*target_month_map.json"))
    candidates.extend(path.parent.glob("*target_month_map.json"))
    for parent in list(path.parents)[:5]:
        candidates.append(parent / "target_month_map.json")
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen or not candidate.exists():
            continue
        seen.add(candidate)
        payload = read_json(candidate)
        if isinstance(payload, dict):
            out: dict[int, str] = {}
            for key, value in payload.items():
                try:
                    out[int(key)] = str(value)
                except Exception:
                    continue
            if out:
                return out
    return None


def fallback_month_map(path: Path, max_index: int | None = None) -> dict[int, str]:
    lower = str(path).lower()
    if "test_reporting_only" in lower or "test_scores" in lower or "/test/" in lower:
        years = [2021, 2022]
    elif "calibration" in lower:
        years = [2019, 2020]
    elif "/train/" in lower or "\\train\\" in lower:
        years = list(range(2008, 2019))
    elif "temporal_cv" in lower:
        years = list(range(2012, 2019))
    else:
        years = DEFAULT_YEARS
    if max_index is not None and max_index + 1 <= len(years):
        years = years[: max_index + 1]
    return {i: f"{year}-09" for i, year in enumerate(years)}


def month_index_to_year(path: Path, month_index: np.ndarray) -> np.ndarray:
    max_index = int(np.max(month_index)) if month_index.size else 0
    mapping = nearby_month_map(path) or fallback_month_map(path, max_index)
    years = np.empty(month_index.shape[0], dtype=np.int16)
    for idx in np.unique(month_index):
        target_month = mapping.get(int(idx))
        if target_month is None:
            target_month = fallback_month_map(path, int(idx)).get(int(idx))
        if target_month is None:
            raise KeyError(f"No target month mapping for index {int(idx)} in {path}")
        years[month_index == idx] = int(str(target_month)[:4])
    return years


def canonical_base_model(path: Path) -> str:
    parts = list(path.parts)
    lower_parts = [p.lower() for p in parts]
    if "stage7v2_calibration_scores" in lower_parts or "stage7v2_test_scores" in lower_parts:
        return "baseline_mlp_stage7v2"
    if "stage7a_calibration_scores" in lower_parts or "stage7b_test_scores" in lower_parts:
        return "baseline_mlp_stage7_sep_v1"
    if "models" in lower_parts:
        try:
            idx = lower_parts.index("sep")
            stage = parts[idx + 1]
            if stage == "stage7r7_candidate_model_visual_review_v1":
                return f"candidate_visual_review__{path.stem}"
            return stage
        except Exception:
            pass
    return path.stem


def model_id(path: Path, score_name: str, override: str | None, score_count: int) -> str:
    if override and score_count == 1:
        return override
    base = override or canonical_base_model(path)
    if score_name == "score" and base.startswith("baseline_mlp"):
        return f"{base}::score"
    if score_name == "score" and score_count == 1:
        return f"{base}::score"
    return f"{base}::{score_name}"


def is_score_column(name: str, arr: np.ndarray, n: int) -> bool:
    if arr.ndim != 1 or arr.shape[0] != n:
        return False
    if name in ID_KEYS:
        return False
    if name in POLICY_KEYS:
        return True
    if name.endswith("_row_index") or name.endswith("_labels"):
        return False
    if any(token in name.lower() for token in ("score", "prob", "mlp", "listwise", "hard_negative", "forest")):
        return np.issubdtype(arr.dtype, np.number)
    return False


def load_npz_payloads(path: Path, override_model: str | None, years_filter: set[int]) -> list[YearPayload]:
    z = np.load(path, allow_pickle=False)
    try:
        files = list(z.files)
        payloads: list[YearPayload] = []
        year_key_score_names = sorted(
            key[:-7]
            for key in files
            if key.endswith("_scores") and len(key) >= len("YYYY-MM_scores") and key[:4].isdigit()
        )
        if year_key_score_names:
            score_count = 1
            for prefix in year_key_score_names:
                year = int(prefix[:4])
                if year not in years_filter:
                    continue
                score = np.asarray(z[f"{prefix}_scores"], dtype=np.float64)
                label = np.asarray(z[f"{prefix}_labels"], dtype=np.uint8) if f"{prefix}_labels" in files else None
                if f"{prefix}_row_index" in files:
                    row_id = np.asarray(z[f"{prefix}_row_index"], dtype=np.uint32)
                else:
                    row_id = np.arange(score.shape[0], dtype=np.uint32)
                payloads.append(
                    YearPayload(
                        model=model_id(path, "score", override_model, score_count),
                        source_path=str(path),
                        score_name="score",
                        year=year,
                        row_id=row_id,
                        score=score,
                        label=label,
                        embedded_n=int(score.shape[0]),
                    )
                )
            return payloads

        if "target_month_index" in files:
            month_index = np.asarray(z["target_month_index"], dtype=np.int64)
            years = month_index_to_year(path, month_index)
        elif "year" in files:
            years = np.asarray(z["year"], dtype=np.int16)
        else:
            raise ValueError(f"{path} has no target_month_index or year field")

        if "row_id" in files:
            row_id = np.asarray(z["row_id"], dtype=np.uint32)
        elif "cell_id" in files:
            row_id = np.asarray(z["cell_id"], dtype=np.uint32)
        else:
            row_id = np.arange(years.shape[0], dtype=np.uint32)

        label = None
        if "label" in files:
            label = np.asarray(z["label"], dtype=np.uint8)
        elif "labels" in files:
            label = np.asarray(z["labels"], dtype=np.uint8)

        score_keys = [key for key in files if is_score_column(key, np.asarray(z[key]), row_id.shape[0])]
        if not score_keys:
            raise ValueError(f"{path} has no recognized score columns; keys={files}")
        for score_key in score_keys:
            score = np.asarray(z[score_key], dtype=np.float64)
            mid = model_id(path, score_key, override_model, len(score_keys))
            for year in sorted(set(int(v) for v in np.unique(years))):
                if year not in years_filter:
                    continue
                mask = years == year
                payloads.append(
                    YearPayload(
                        model=mid,
                        source_path=str(path),
                        score_name=score_key,
                        year=year,
                        row_id=row_id[mask],
                        score=score[mask],
                        label=label[mask] if label is not None else None,
                        embedded_n=int(np.count_nonzero(mask)),
                    )
                )
        return payloads
    finally:
        z.close()


def load_csv_payloads(path: Path, override_model: str | None, years_filter: set[int]) -> list[YearPayload]:
    df = pd.read_csv(path)
    if "year" not in df.columns:
        raise ValueError(f"{path} CSV has no year column")
    if "cell_id" in df.columns:
        row_id = df["cell_id"].to_numpy(dtype=np.uint32)
    elif "row_id" in df.columns:
        row_id = df["row_id"].to_numpy(dtype=np.uint32)
    elif {"row", "col"}.issubset(df.columns):
        row_id = (df["row"].astype(np.uint64) * 1_000_000 + df["col"].astype(np.uint64)).to_numpy(dtype=np.uint32)
    else:
        row_id = np.arange(df.shape[0], dtype=np.uint32)
    label = df["label"].to_numpy(dtype=np.uint8) if "label" in df.columns else None
    score_cols = [col for col in df.columns if col not in ID_KEYS and pd.api.types.is_numeric_dtype(df[col])]
    score_cols = [col for col in score_cols if any(token in col.lower() for token in ("score", "prob", "pred")) or col in POLICY_KEYS]
    if not score_cols:
        raise ValueError(f"{path} CSV has no recognized score columns")
    payloads: list[YearPayload] = []
    years = df["year"].to_numpy(dtype=np.int16)
    for score_col in score_cols:
        mid = model_id(path, score_col, override_model, len(score_cols))
        score = df[score_col].to_numpy(dtype=np.float64)
        for year in sorted(set(int(v) for v in np.unique(years))):
            if year not in years_filter:
                continue
            mask = years == year
            payloads.append(
                YearPayload(
                    model=mid,
                    source_path=str(path),
                    score_name=score_col,
                    year=year,
                    row_id=row_id[mask],
                    score=score[mask],
                    label=label[mask] if label is not None else None,
                    embedded_n=int(np.count_nonzero(mask)),
                )
            )
    return payloads


def load_prediction_payloads(path: Path, override_model: str | None, years_filter: set[int]) -> list[YearPayload]:
    suffix = path.suffix.lower()
    if suffix == ".npz":
        return load_npz_payloads(path, override_model, years_filter)
    if suffix == ".csv":
        return load_csv_payloads(path, override_model, years_filter)
    raise ValueError(f"Unsupported prediction file type: {path}")


def deterministic_order(score: np.ndarray, row_id: np.ndarray) -> np.ndarray:
    # np.lexsort uses the last key as primary. This gives score descending, row_id ascending.
    return np.lexsort((row_id.astype(np.uint64, copy=False), -score.astype(np.float64, copy=False)))


def expand_to_full_r7(payload: YearPayload, parent: Path, allow_mismatch: bool) -> FullYearPayload:
    canonical_rows, canonical_label, _ = load_canonical_year(parent, payload.year)
    warnings: list[str] = []
    if canonical_rows.shape[0] != EXPECTED_R7_CELLS:
        raise ValueError(f"{payload.year} canonical R7 cells {canonical_rows.shape[0]} != {EXPECTED_R7_CELLS}")
    expected_pos = EXPECTED_POSITIVES.get(payload.year)
    actual_pos = int(np.count_nonzero(canonical_label))
    if expected_pos is not None and actual_pos != expected_pos:
        msg = f"{payload.year} canonical positives {actual_pos} != expected {expected_pos}"
        if allow_mismatch:
            warnings.append(msg)
        else:
            raise ValueError(msg)

    score = np.asarray(payload.score, dtype=np.float64)
    row_id = np.asarray(payload.row_id, dtype=np.uint32)
    if score.shape[0] != row_id.shape[0]:
        raise ValueError(f"{payload.source_path} score/row_id length mismatch for {payload.year}")
    if payload.label is not None:
        embedded_label = np.asarray(payload.label, dtype=np.uint8)
        if embedded_label.shape[0] != row_id.shape[0]:
            raise ValueError(f"{payload.source_path} label/row_id length mismatch for {payload.year}")
    else:
        embedded_label = None

    score_full = np.full(canonical_rows.shape[0], np.nan, dtype=np.float64)
    present = np.zeros(canonical_rows.shape[0], dtype=bool)
    positions = np.searchsorted(canonical_rows, row_id)
    valid = (positions >= 0) & (positions < canonical_rows.shape[0])
    valid_positions = np.where(valid)[0]
    if valid_positions.size:
        valid[valid_positions] = canonical_rows[positions[valid_positions]] == row_id[valid_positions]
    if not np.all(valid):
        bad = int(np.count_nonzero(~valid))
        msg = f"{payload.model} {payload.year}: {bad} rows are outside canonical R7 row_index"
        if allow_mismatch:
            warnings.append(msg)
            row_id = row_id[valid]
            score = score[valid]
            positions = positions[valid]
            if embedded_label is not None:
                embedded_label = embedded_label[valid]
        else:
            raise ValueError(msg)

    if np.unique(positions).shape[0] != positions.shape[0]:
        msg = f"{payload.model} {payload.year}: duplicate row ids in prediction file"
        if allow_mismatch:
            warnings.append(msg)
            _, unique_idx = np.unique(positions, return_index=True)
            positions = positions[np.sort(unique_idx)]
            score = score[np.sort(unique_idx)]
            if embedded_label is not None:
                embedded_label = embedded_label[np.sort(unique_idx)]
        else:
            raise ValueError(msg)

    score_full[positions] = score
    present[positions] = True
    if not np.all(present):
        finite = score[np.isfinite(score)]
        fill = float(np.min(finite) - 1.0) if finite.size else -1.0
        score_full[~present] = fill
        warnings.append(
            f"{payload.model} {payload.year}: expanded sparse predictions from {payload.embedded_n} to "
            f"{EXPECTED_R7_CELLS}; missing rows filled with {fill:.6g}"
        )

    if embedded_label is not None:
        canonical_at_positions = canonical_label[positions]
        mismatch = int(np.count_nonzero(canonical_at_positions != embedded_label))
        if mismatch:
            msg = f"{payload.model} {payload.year}: {mismatch} embedded labels disagree with canonical labels"
            if allow_mismatch:
                warnings.append(msg)
            else:
                raise ValueError(msg)

    return FullYearPayload(
        model=payload.model,
        source_path=payload.source_path,
        score_name=payload.score_name,
        year=payload.year,
        row_id=canonical_rows,
        score=score_full,
        label=canonical_label.astype(np.uint8, copy=False),
        source_present=present,
        warnings=warnings,
    )


def binary_metrics(pred: np.ndarray, label: np.ndarray) -> dict[str, Any]:
    y = label.astype(bool, copy=False)
    p = pred.astype(bool, copy=False)
    tp = int(np.count_nonzero(p & y))
    fp = int(np.count_nonzero(p & ~y))
    fn = int(np.count_nonzero(~p & y))
    alerts = int(np.count_nonzero(p))
    positives = int(np.count_nonzero(y))
    precision = tp / alerts if alerts else 0.0
    recall = tp / positives if positives else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    prevalence = positives / label.shape[0] if label.shape[0] else 0.0
    return {
        "alerts": alerts,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "precision_lift": precision / prevalence if prevalence else 0.0,
    }


def ranking_metrics(score: np.ndarray, label: np.ndarray) -> dict[str, float]:
    y = label.astype(np.uint8, copy=False)
    if np.unique(y).shape[0] < 2:
        return {"auprc": math.nan, "auroc": math.nan, "average_precision": math.nan}
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        ap = float(average_precision_score(y, score))
        auc = float(roc_auc_score(y, score))
        return {"auprc": ap, "auroc": auc, "average_precision": ap}
    except Exception:
        order = np.argsort(-score, kind="mergesort")
        ys = y[order].astype(np.float64)
        tp = np.cumsum(ys)
        fp = np.cumsum(1.0 - ys)
        positives = float(ys.sum())
        negatives = float(ys.shape[0] - ys.sum())
        recall = tp / positives if positives else np.zeros_like(tp)
        precision = tp / np.maximum(tp + fp, 1.0)
        ap = float(np.sum((recall - np.r_[0.0, recall[:-1]]) * precision))
        tpr = recall
        fpr = fp / negatives if negatives else np.zeros_like(fp)
        auc = float(np.trapz(tpr, fpr))
        return {"auprc": ap, "auroc": auc, "average_precision": ap}


def quantiles(score: np.ndarray) -> dict[str, float]:
    qs = np.quantile(score, [0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99])
    return {
        "score_min": float(np.min(score)),
        "score_mean": float(np.mean(score)),
        "score_std": float(np.std(score)),
        "score_p01": float(qs[0]),
        "score_p05": float(qs[1]),
        "score_p10": float(qs[2]),
        "score_p50": float(qs[3]),
        "score_p90": float(qs[4]),
        "score_p95": float(qs[5]),
        "score_p99": float(qs[6]),
        "score_max": float(np.max(score)),
    }


def evaluate_year(payload: FullYearPayload) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    n = int(payload.label.shape[0])
    positives = int(np.count_nonzero(payload.label))
    prevalence = positives / n if n else 0.0
    summary = {
        "model": payload.model,
        "year": payload.year,
        "source_path": payload.source_path,
        "score_name": payload.score_name,
        "n_cells": n,
        "embedded_rows": int(np.count_nonzero(payload.source_present)),
        "sparse_expanded": bool(not np.all(payload.source_present)),
        "positives": positives,
        "expected_positives": EXPECTED_POSITIVES.get(payload.year),
        "match_ok": bool(n == EXPECTED_R7_CELLS and positives == EXPECTED_POSITIVES.get(payload.year)),
        "prevalence": prevalence,
        **quantiles(payload.score),
        **ranking_metrics(payload.score, payload.label),
    }
    order = deterministic_order(payload.score, payload.row_id)
    budget_rows: list[dict[str, Any]] = []
    for budget in BUDGETS:
        k = min(int(budget), n)
        pred = np.zeros(n, dtype=bool)
        pred[order[:k]] = True
        row = {
            "model": payload.model,
            "year": payload.year,
            "k": int(budget),
            "n_cells": n,
            "positives": positives,
            "prevalence": prevalence,
        }
        row.update(binary_metrics(pred, payload.label))
        budget_rows.append(row)
    threshold_rows: list[dict[str, Any]] = []
    for threshold in THRESHOLDS:
        pred = payload.score >= float(threshold)
        row = {
            "model": payload.model,
            "year": payload.year,
            "threshold": float(threshold),
            "n_cells": n,
            "positives": positives,
            "prevalence": prevalence,
        }
        row.update(binary_metrics(pred, payload.label))
        threshold_rows.append(row)
    return summary, budget_rows, threshold_rows


def pooled_rows(
    full_payloads: list[FullYearPayload], years: list[int], budgets: list[int], thresholds: list[float]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_model: dict[str, list[FullYearPayload]] = {}
    for payload in full_payloads:
        if payload.year in years:
            by_model.setdefault(payload.model, []).append(payload)
    budget_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    for model, items in sorted(by_model.items()):
        year_set = sorted({item.year for item in items})
        if not year_set:
            continue
        score = np.concatenate([item.score for item in sorted(items, key=lambda v: v.year)])
        label = np.concatenate([item.label for item in sorted(items, key=lambda v: v.year)])
        row_id = np.concatenate([item.row_id for item in sorted(items, key=lambda v: v.year)])
        year_arr = np.concatenate([np.full(item.row_id.shape[0], item.year, dtype=np.int16) for item in sorted(items, key=lambda v: v.year)])
        n = int(label.shape[0])
        positives = int(np.count_nonzero(label))
        prevalence = positives / n if n else 0.0
        # Pooled budgets are applied independently per year, then summed, to match fixed monthly alert budgets.
        for budget in budgets:
            pred = np.zeros(n, dtype=bool)
            for year in year_set:
                mask = year_arr == year
                idx = np.where(mask)[0]
                order = deterministic_order(score[idx], row_id[idx])
                pred[idx[order[: min(int(budget), idx.shape[0])]]] = True
            row = {
                "pool": f"{min(year_set)}-{max(year_set)}",
                "model": model,
                "k_per_year": int(budget),
                "years": ",".join(str(y) for y in year_set),
                "n_cells": n,
                "positives": positives,
                "prevalence": prevalence,
            }
            row.update(binary_metrics(pred, label))
            budget_rows.append(row)
        for threshold in thresholds:
            pred = score >= float(threshold)
            row = {
                "pool": f"{min(year_set)}-{max(year_set)}",
                "model": model,
                "threshold": float(threshold),
                "years": ",".join(str(y) for y in year_set),
                "n_cells": n,
                "positives": positives,
                "prevalence": prevalence,
            }
            row.update(binary_metrics(pred, label))
            threshold_rows.append(row)
    return budget_rows, threshold_rows


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def print_table(title: str, df: pd.DataFrame, max_rows: int) -> None:
    print(f"\n=== {title} ===")
    if df.empty:
        print("(none)")
        return
    with pd.option_context("display.max_rows", max_rows, "display.max_columns", 40, "display.width", 220):
        print(df.to_string(index=False))


def baseline_reproduction(threshold_df: pd.DataFrame) -> pd.DataFrame:
    if threshold_df.empty:
        return pd.DataFrame()
    mask = (threshold_df["model"] == "baseline_mlp_stage7v2::score") & (
        np.isclose(threshold_df["threshold"].astype(float), 0.3)
    )
    cols = ["year", "positives", "alerts", "tp", "precision", "recall", "f1", "precision_lift"]
    return threshold_df.loc[mask, cols].sort_values("year")


def calibration_robust_summary(budget_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "model",
        "k",
        "recall_2019",
        "recall_2020",
        "min_recall_cal",
        "lift_2019",
        "lift_2020",
        "min_lift_cal",
    ]
    if budget_df.empty:
        return pd.DataFrame(columns=columns)
    rows: list[dict[str, Any]] = []
    for (model, k), group in budget_df[budget_df["year"].isin([2019, 2020])].groupby(["model", "k"]):
        by_year = {int(row.year): row for row in group.itertuples(index=False)}
        if 2019 not in by_year or 2020 not in by_year:
            continue
        rows.append(
            {
                "model": model,
                "k": int(k),
                "recall_2019": float(by_year[2019].recall),
                "recall_2020": float(by_year[2020].recall),
                "min_recall_cal": float(min(by_year[2019].recall, by_year[2020].recall)),
                "lift_2019": float(by_year[2019].precision_lift),
                "lift_2020": float(by_year[2020].precision_lift),
                "min_lift_cal": float(min(by_year[2019].precision_lift, by_year[2020].precision_lift)),
            }
        )
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows).sort_values(["k", "min_recall_cal", "min_lift_cal"], ascending=[True, False, False])


def test_reporting_summary(budget_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "model",
        "k",
        "recall_2021",
        "recall_2022",
        "lift_2021",
        "lift_2022",
    ]
    if budget_df.empty:
        return pd.DataFrame(columns=columns)
    rows: list[dict[str, Any]] = []
    for (model, k), group in budget_df[budget_df["year"].isin([2021, 2022])].groupby(["model", "k"]):
        by_year = {int(row.year): row for row in group.itertuples(index=False)}
        if 2021 not in by_year or 2022 not in by_year:
            continue
        rows.append(
            {
                "model": model,
                "k": int(k),
                "recall_2021": float(by_year[2021].recall),
                "recall_2022": float(by_year[2022].recall),
                "lift_2021": float(by_year[2021].precision_lift),
                "lift_2022": float(by_year[2022].precision_lift),
            }
        )
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows).sort_values(["k", "recall_2021", "recall_2022"], ascending=[True, False, False])


def main() -> int:
    args = parse_args()
    years_filter = set(int(year) for year in args.years)
    out_dir = args.out_dir or PROJECT_ROOT / "reports" / "r7_sep_locked_eval" / timestamp_slug()
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_paths = [path.expanduser().resolve() for path in args.pred_paths]
    pred_root = (args.pred_root or args.parent_root).expanduser().resolve()
    discovered: list[Path] = []
    if args.auto_discover:
        discovered = discover_prediction_files(pred_root)
        pred_paths.extend(discovered)
    pred_paths = sorted(set(pred_paths))

    print("Discovered/evaluating prediction files:")
    for path in pred_paths:
        print(f"  {path}")

    canonical_labels: dict[int, str] = {}
    for year in sorted(years_filter):
        try:
            _, _, label_path = load_canonical_year(args.parent_root, year)
            canonical_labels[year] = label_path
        except Exception as exc:
            canonical_labels[year] = f"ERROR: {exc}"

    full_payloads: list[FullYearPayload] = []
    warnings: list[str] = []
    missing: list[str] = []
    all_payloads: list[YearPayload] = []
    for path in pred_paths:
        try:
            payloads = load_prediction_payloads(path, args.model_name, years_filter)
            if not payloads:
                missing.append(f"{path}: no requested years present")
                continue
            all_payloads.extend(payloads)
        except Exception as exc:
            missing.append(f"{path}: unreadable prediction file: {exc}")

    seen_model_year: set[tuple[str, int]] = set()
    for payload in all_payloads:
        key = (payload.model, payload.year)
        if key in seen_model_year:
            warnings.append(f"duplicate model/year skipped: {payload.model} {payload.year} from {payload.source_path}")
            continue
        seen_model_year.add(key)
        try:
            full = expand_to_full_r7(payload, args.parent_root, args.allow_mismatch)
            warnings.extend(full.warnings)
            full_payloads.append(full)
        except Exception as exc:
            missing.append(f"{payload.source_path}::{payload.score_name} {payload.year}: failed validation: {exc}")

    summary_rows: list[dict[str, Any]] = []
    budget_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    for payload in full_payloads:
        summary, budgets, thresholds = evaluate_year(payload)
        summary_rows.append(summary)
        budget_rows.extend(budgets)
        threshold_rows.extend(thresholds)

    summary_df = pd.DataFrame(summary_rows)
    budget_df = pd.DataFrame(budget_rows)
    threshold_df = pd.DataFrame(threshold_rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(["model", "year"])
    if not budget_df.empty:
        budget_df = budget_df.sort_values(["model", "year", "k"])
    if not threshold_df.empty:
        threshold_df = threshold_df.sort_values(["model", "year", "threshold"])

    cal_budget, cal_threshold = pooled_rows(full_payloads, [2019, 2020], BUDGETS, THRESHOLDS)
    test_budget, test_threshold = pooled_rows(full_payloads, [2021, 2022], BUDGETS, THRESHOLDS)
    pooled_budget_df = pd.DataFrame(cal_budget + test_budget)
    pooled_threshold_df = pd.DataFrame(cal_threshold + test_threshold)

    quantile_cols = [
        "model",
        "year",
        "score_min",
        "score_mean",
        "score_std",
        "score_p01",
        "score_p05",
        "score_p10",
        "score_p50",
        "score_p90",
        "score_p95",
        "score_p99",
        "score_max",
    ]
    quantile_df = summary_df[quantile_cols] if not summary_df.empty else pd.DataFrame(columns=quantile_cols)

    summary_df.to_csv(out_dir / "metrics_by_model_year_summary.csv", index=False)
    budget_df.to_csv(out_dir / "metrics_by_model_year_budget.csv", index=False)
    threshold_df.to_csv(out_dir / "metrics_by_model_year_threshold.csv", index=False)
    pooled_budget_df.to_csv(out_dir / "metrics_pooled_budget.csv", index=False)
    pooled_threshold_df.to_csv(out_dir / "metrics_pooled_threshold.csv", index=False)
    quantile_df.to_csv(out_dir / "score_quantiles_by_model_year.csv", index=False)
    write_text(out_dir / "missing_or_unreadable_predictions.txt", "\n".join(missing) + ("\n" if missing else ""))

    manifest = {
        "timestamp": iso_now(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "git_commit": git_commit(),
        "script_path": str(Path(__file__).resolve()),
        "command": " ".join(sys.argv),
        "parent_root": str(args.parent_root),
        "pred_root": str(pred_root),
        "years": sorted(years_filter),
        "discovered_prediction_files": [str(path) for path in discovered],
        "evaluated_prediction_files": sorted({payload.source_path for payload in full_payloads}),
        "label_source_used": canonical_labels,
        "evaluated_models": sorted({payload.model for payload in full_payloads}),
        "warnings": warnings,
        "missing_or_unreadable_predictions": missing,
        "connected_component_event_recall": "not computed; this locked audit is cell-level only",
    }
    write_json(out_dir / "audit_manifest.json", manifest)

    sanity_cols = ["model", "year", "n_cells", "positives", "expected_positives", "match_ok"]
    sanity = summary_df[sanity_cols] if not summary_df.empty else pd.DataFrame(columns=sanity_cols)
    print_table("Data sanity table", sanity, args.max_print_rows)

    baseline = baseline_reproduction(threshold_df)
    print_table("Baseline threshold 0.3 reproduction", baseline, args.max_print_rows)

    print_budget = budget_df[budget_df["k"].isin(PRINT_BUDGETS)].copy() if not budget_df.empty else budget_df
    print_cols = ["model", "year", "k", "tp", "alerts", "precision", "recall", "f1", "precision_lift"]
    print_table("Fixed-budget metrics", print_budget[print_cols] if not print_budget.empty else pd.DataFrame(columns=print_cols), args.max_print_rows)

    cal_summary = calibration_robust_summary(budget_df)
    print_table("Calibration robust summary", cal_summary[cal_summary["k"].isin(PRINT_BUDGETS)] if not cal_summary.empty else cal_summary, args.max_print_rows)

    test_summary = test_reporting_summary(budget_df)
    print_table("Test/reporting summary", test_summary[test_summary["k"].isin(PRINT_BUDGETS)] if not test_summary.empty else test_summary, args.max_print_rows)

    print("\n=== Warnings / mismatches ===")
    if warnings:
        for item in warnings:
            print(f"- {item}")
    else:
        print("(none)")
    if missing:
        print("\n=== Missing or unreadable predictions ===")
        for item in missing:
            print(f"- {item}")

    print(f"\nExact command used: {' '.join(sys.argv)}")
    print(f"Output report directory: {out_dir}")
    print("\nNote: connected-component/event recall was skipped in this locked cell-level evaluator.")
    return 0 if full_payloads else 2


if __name__ == "__main__":
    raise SystemExit(main())
