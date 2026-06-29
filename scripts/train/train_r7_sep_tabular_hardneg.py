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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SCRIPT_ROOT))

from train_month_region_specialist import feature_paths, resolve_view  # noqa: E402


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
DEFAULT_PARENT = Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs")) / (
    "canonical_monthly_feature_store_v2"
)
DEFAULT_TRAIN_YEARS = list(range(2008, 2019))
DEFAULT_EVAL_YEARS = [2019, 2020, 2021, 2022]
BUDGETS = [500, 1000, 2000, 5000, 7500, 10000, 15000, 20000, 30000, 60000]
POLICY_BUDGETS = [2000, 5000, 7500, 10000, 15000, 20000, 30000, 60000]
NEG_TYPE_FACTORS = {
    "positive": 1.0,
    "random": 0.75,
    "hard_oof": 1.25,
    "temporal_counterfactual": 1.0,
}
NEG_TYPE_PRIORITY = {
    "random": 0,
    "temporal_counterfactual": 1,
    "hard_oof": 2,
    "positive": 3,
}


@dataclass(frozen=True)
class YearData:
    year: int
    split: str
    target_month: str
    split_month_index: int
    row_index: np.ndarray
    labels: np.ndarray
    static_path: Path
    monthly_path: Path
    label_path: Path
    feature_count: int


@dataclass(frozen=True)
class BackendSpec:
    requested: str
    selected: str
    versions: dict[str, str]


@dataclass
class VariantResult:
    variant: str
    backend: str
    train_rows: int
    positives: int
    negatives: int
    best_iteration: int
    val_auprc: float
    val_auroc: float
    prediction_path: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Sep V2 R7 tabular hard-negative-mined rankers.")
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--feature-root", type=Path, default=None)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_PARENT / "r7_sep_tabular_hardneg")
    parser.add_argument("--train-years", nargs="+", type=int, default=DEFAULT_TRAIN_YEARS)
    parser.add_argument("--eval-years", nargs="+", type=int, default=DEFAULT_EVAL_YEARS)
    parser.add_argument("--backend", default="auto", choices=["auto", "lightgbm", "catboost", "xgboost", "sklearn_hgb", "sklearn_extra_trees"])
    parser.add_argument("--max-hard-neg-per-year", type=int, default=10_000)
    parser.add_argument("--random-neg-multiplier", type=int, default=50)
    parser.add_argument("--counterfactuals-per-positive", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260907)
    parser.add_argument("--run-locked-eval", action="store_true")
    parser.add_argument("--locked-eval-script", type=Path, default=Path("scripts/eval/eval_r7_sep_locked.py"))
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--allow-mismatch", action="store_true")
    parser.add_argument("--fold-scheme", choices=["loyo", "blocked"], default="loyo")
    parser.add_argument("--mine-max-iter", type=int, default=90)
    parser.add_argument("--max-iter-grid", nargs="+", type=int, default=[80, 140, 220, 320])
    parser.add_argument("--learning-rate", type=float, default=0.035)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--min-data-in-leaf", type=int, default=300)
    parser.add_argument("--feature-fraction", type=float, default=0.85)
    parser.add_argument("--lambda-l2", type=float, default=3.0)
    parser.add_argument("--score-batch-size", type=int, default=65_536)
    parser.add_argument("--print-max-rows", type=int, default=260)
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


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (tuple, set)):
        return list(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=json_safe)
        f.write("\n")


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))


def split_for_year(year: int) -> str:
    if 2008 <= int(year) <= 2018:
        return "train"
    if 2019 <= int(year) <= 2020:
        return "calibration"
    if 2021 <= int(year) <= 2022:
        return "test_reporting_only"
    raise ValueError(f"No known Sep V2 split for year {year}")


def load_year_data(parent: Path, year: int, allow_mismatch: bool) -> YearData:
    split = split_for_year(int(year))
    view = resolve_view(parent, MONTH_VIEW, REGION, split)
    target_month = f"{int(year)}-09"
    if target_month not in view.target_months:
        raise KeyError(f"{target_month} not present in {view.manifest_path}")
    split_month_index = view.target_months.index(target_month)
    static_path, monthly_path, label_path = feature_paths(view, target_month)
    row_index = np.asarray(view.row_index, dtype=np.uint32)
    labels_all = np.load(label_path, mmap_mode="r", allow_pickle=False)
    labels = np.asarray(labels_all[row_index.astype(np.int64, copy=False)], dtype=np.uint8)
    static = np.load(static_path, mmap_mode="r", allow_pickle=False)
    monthly = np.load(monthly_path, mmap_mode="r", allow_pickle=False)
    feature_count = int(static.shape[1] + monthly.shape[1])
    problems: list[str] = []
    if row_index.shape[0] != EXPECTED_R7_CELLS:
        problems.append(f"{year} row count {row_index.shape[0]} != {EXPECTED_R7_CELLS}")
    expected = EXPECTED_POSITIVES.get(int(year))
    positives = int(labels.sum())
    if expected is not None and positives != expected:
        problems.append(f"{year} positives {positives} != expected {expected}")
    if feature_count != 408:
        problems.append(f"{year} feature count {feature_count} != 408")
    if problems and not allow_mismatch:
        raise ValueError("; ".join(problems))
    return YearData(
        year=int(year),
        split=split,
        target_month=target_month,
        split_month_index=int(split_month_index),
        row_index=row_index,
        labels=labels,
        static_path=static_path,
        monthly_path=monthly_path,
        label_path=label_path,
        feature_count=feature_count,
    )


def load_years(parent: Path, years: list[int], allow_mismatch: bool) -> dict[int, YearData]:
    return {int(year): load_year_data(parent, int(year), allow_mismatch) for year in years}


def data_sanity_rows(year_data: dict[int, YearData]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for year in sorted(year_data):
        yd = year_data[year]
        positives = int(yd.labels.sum())
        expected = EXPECTED_POSITIVES.get(year)
        rows.append(
            {
                "year": year,
                "split": yd.split,
                "n_cells": int(yd.row_index.shape[0]),
                "positives": positives,
                "expected_positives": expected,
                "match_ok": bool(yd.row_index.shape[0] == EXPECTED_R7_CELLS and positives == expected and yd.feature_count == 408),
                "feature_count": yd.feature_count,
            }
        )
    return rows


def choose_backend(requested: str) -> BackendSpec:
    versions: dict[str, str] = {}
    for name in ["lightgbm", "catboost", "xgboost", "sklearn"]:
        try:
            module = __import__(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except Exception as exc:
            versions[name] = f"unavailable: {exc.__class__.__name__}"
    if requested == "auto":
        if versions["lightgbm"].startswith("unavailable"):
            try:
                from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401
                from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401

                selected = "sklearn_hgb"
            except Exception:
                selected = "sklearn_extra_trees"
        else:
            selected = "lightgbm"
    else:
        selected = requested
    if selected in {"lightgbm", "catboost", "xgboost"} and versions[selected].startswith("unavailable"):
        raise ImportError(f"Requested backend {selected} is not installed: {versions[selected]}")
    return BackendSpec(requested=requested, selected=selected, versions=versions)


def make_model(backend: BackendSpec, args: argparse.Namespace, *, max_iter: int, seed: int, warm_start: bool = False) -> Any:
    if backend.selected == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMClassifier(
            objective="binary",
            learning_rate=float(args.learning_rate),
            n_estimators=int(max_iter),
            num_leaves=int(args.num_leaves),
            max_depth=int(args.max_depth),
            min_data_in_leaf=int(args.min_data_in_leaf),
            feature_fraction=float(args.feature_fraction),
            bagging_fraction=0.85,
            bagging_freq=1,
            lambda_l1=0.0,
            lambda_l2=float(args.lambda_l2),
            random_state=int(seed),
            n_jobs=-1,
            verbosity=-1,
        )
    if backend.selected == "sklearn_hgb":
        from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            loss="auto",
            learning_rate=float(args.learning_rate),
            max_iter=int(max_iter),
            max_leaf_nodes=int(args.num_leaves),
            max_depth=int(args.max_depth),
            min_samples_leaf=int(args.min_data_in_leaf),
            l2_regularization=float(args.lambda_l2),
            warm_start=bool(warm_start),
            early_stopping=False,
            random_state=int(seed),
            verbose=0,
        )
    if backend.selected == "sklearn_extra_trees":
        from sklearn.ensemble import ExtraTreesClassifier

        return ExtraTreesClassifier(
            n_estimators=int(max_iter),
            max_depth=int(args.max_depth) if int(args.max_depth) > 0 else None,
            min_samples_leaf=max(1, int(args.min_data_in_leaf // 100)),
            max_features="sqrt",
            n_jobs=-1,
            random_state=int(seed),
            class_weight=None,
        )
    raise NotImplementedError(f"Backend {backend.selected} is detected but not implemented in this script.")


def model_scores(model: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        return np.asarray(proba[:, 1], dtype=np.float64)
    pred = model.predict(x)
    return np.asarray(pred, dtype=np.float64)


def feature_names_for_year(yd: YearData) -> list[str]:
    static_names_path = yd.static_path.with_name("static_feature_names.json")
    monthly_names_path = yd.monthly_path.with_name("monthly_feature_names.json")
    if static_names_path.exists() and monthly_names_path.exists():
        with static_names_path.open("r", encoding="utf-8") as f:
            static_names = json.load(f)
        with monthly_names_path.open("r", encoding="utf-8") as f:
            monthly_names = json.load(f)
        names = [str(v) for v in static_names] + [str(v) for v in monthly_names]
    else:
        static = np.load(yd.static_path, mmap_mode="r", allow_pickle=False)
        monthly = np.load(yd.monthly_path, mmap_mode="r", allow_pickle=False)
        names = [f"static_{i}" for i in range(static.shape[1])] + [f"monthly_{i}" for i in range(monthly.shape[1])]
    if len(names) != yd.feature_count:
        names = [f"feature_{i}" for i in range(yd.feature_count)]
    return names


def load_feature_matrix_for_examples(
    examples: pd.DataFrame,
    year_data: dict[int, YearData],
    *,
    include_labels: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    total = int(examples.shape[0])
    if total == 0:
        raise ValueError("No examples to load.")
    first = year_data[int(examples["year"].iloc[0])]
    feature_count = int(first.feature_count)
    x = np.empty((total, feature_count), dtype=np.float32)
    y = np.empty(total, dtype=np.uint8)
    years = np.empty(total, dtype=np.int16)
    row_ids = np.empty(total, dtype=np.uint32)
    cursor = 0
    static_cache: dict[Path, np.ndarray] = {}
    for year, group in examples.groupby("year", sort=True):
        yd = year_data[int(year)]
        rows = group["row_id"].to_numpy(dtype=np.uint32)
        n = int(rows.shape[0])
        idx = rows.astype(np.int64, copy=False)
        if yd.static_path not in static_cache:
            static_cache[yd.static_path] = np.load(yd.static_path, mmap_mode="r", allow_pickle=False)
        static = static_cache[yd.static_path]
        monthly = np.load(yd.monthly_path, mmap_mode="r", allow_pickle=False)
        end = cursor + n
        static_count = int(static.shape[1])
        x[cursor:end, :static_count] = np.asarray(static[idx], dtype=np.float32)
        x[cursor:end, static_count:] = np.asarray(monthly[idx], dtype=np.float32)
        if include_labels:
            y[cursor:end] = group["label"].to_numpy(dtype=np.uint8)
        else:
            pos = np.searchsorted(yd.row_index, rows)
            y[cursor:end] = yd.labels[pos]
        years[cursor:end] = np.int16(year)
        row_ids[cursor:end] = rows
        cursor = end
    return x[:cursor], y[:cursor], years[:cursor], row_ids[:cursor]


def examples_for_years(
    *,
    year_data: dict[int, YearData],
    years: list[int],
    include_random: bool,
    random_neg_multiplier: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(int(seed))
    records: list[dict[str, Any]] = []
    for year in years:
        yd = year_data[int(year)]
        pos_rows = yd.row_index[yd.labels.astype(bool, copy=False)]
        neg_rows = yd.row_index[~yd.labels.astype(bool, copy=False)]
        for row_id in pos_rows:
            records.append({"year": int(year), "row_id": int(row_id), "label": 1, "neg_type": "positive"})
        if include_random:
            count = min(int(neg_rows.size), max(20_000, int(random_neg_multiplier) * int(pos_rows.size)))
            chosen = rng.choice(neg_rows, size=count, replace=False) if count else np.array([], dtype=np.uint32)
            for row_id in chosen:
                records.append({"year": int(year), "row_id": int(row_id), "label": 0, "neg_type": "random"})
    return pd.DataFrame.from_records(records)


def dedupe_examples(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = df.copy()
    out["priority"] = out["neg_type"].map(NEG_TYPE_PRIORITY).fillna(0).astype(int)
    out = out.sort_values(["year", "row_id", "priority"], ascending=[True, True, False])
    out = out.drop_duplicates(["year", "row_id"], keep="first")
    out = out.drop(columns=["priority"]).sort_values(["year", "label", "neg_type", "row_id"]).reset_index(drop=True)
    return out


def add_sample_weights(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    counts = out.groupby(["year", "label"]).size().to_dict()
    weights = []
    for row in out.itertuples(index=False):
        base = 1.0 / float(counts[(int(row.year), int(row.label))])
        factor = NEG_TYPE_FACTORS.get(str(row.neg_type), 1.0)
        weights.append(base * factor)
    w = np.asarray(weights, dtype=np.float64)
    w = w / float(w.mean()) if w.size and w.mean() > 0 else np.ones(out.shape[0], dtype=np.float64)
    out["sample_weight"] = w
    return out


def sample_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = (
        df.groupby(["year", "label", "neg_type"], dropna=False)
        .agg(rows=("row_id", "size"), weight_sum=("sample_weight", "sum"))
        .reset_index()
        .sort_values(["year", "label", "neg_type"])
    )
    by_year = (
        df.assign(class_name=np.where(df["label"].to_numpy(dtype=np.uint8) == 1, "positive", "negative"))
        .groupby(["year", "class_name"])
        .agg(rows=("row_id", "size"), weight_sum=("sample_weight", "sum"))
        .reset_index()
        .sort_values(["year", "class_name"])
    )
    return summary, by_year


def topk_metrics(score: np.ndarray, label: np.ndarray, row_id: np.ndarray, budgets: list[int] = BUDGETS) -> dict[str, float]:
    order = np.lexsort((row_id.astype(np.uint64, copy=False), -score.astype(np.float64, copy=False)))
    y = label.astype(bool, copy=False)
    out: dict[str, float] = {}
    positives = int(y.sum())
    for k in budgets:
        kk = min(int(k), int(score.shape[0]))
        pred_idx = order[:kk]
        tp = int(np.count_nonzero(y[pred_idx]))
        recall = tp / positives if positives else 0.0
        precision = tp / kk if kk else 0.0
        out[f"tp@{k}"] = float(tp)
        out[f"recall@{k}"] = float(recall)
        out[f"precision@{k}"] = float(precision)
    return out


def score_full_year(model: Any, yd: YearData, batch_size: int) -> np.ndarray:
    rows = yd.row_index
    static = np.load(yd.static_path, mmap_mode="r", allow_pickle=False)
    monthly = np.load(yd.monthly_path, mmap_mode="r", allow_pickle=False)
    scores = np.empty(rows.shape[0], dtype=np.float64)
    static_count = int(static.shape[1])
    for start in range(0, int(rows.shape[0]), int(batch_size)):
        chunk = rows[start : start + int(batch_size)].astype(np.int64, copy=False)
        x = np.empty((chunk.shape[0], yd.feature_count), dtype=np.float32)
        x[:, :static_count] = np.asarray(static[chunk], dtype=np.float32)
        x[:, static_count:] = np.asarray(monthly[chunk], dtype=np.float32)
        scores[start : start + chunk.shape[0]] = model_scores(model, x)
    return scores


def fit_once(
    backend: BackendSpec,
    args: argparse.Namespace,
    x: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    *,
    max_iter: int,
    seed: int,
    warm_start_model: Any | None = None,
) -> Any:
    if warm_start_model is not None and backend.selected == "sklearn_hgb":
        warm_start_model.max_iter = int(max_iter)
        model = warm_start_model
    else:
        model = make_model(backend, args, max_iter=max_iter, seed=seed, warm_start=backend.selected == "sklearn_hgb")
    model.fit(x, y, sample_weight=sample_weight)
    return model


def internal_iteration_selection(
    backend: BackendSpec,
    args: argparse.Namespace,
    variant: str,
    examples: pd.DataFrame,
    year_data: dict[int, YearData],
    train_years_for_fit: list[int],
    validation_year: int,
    run_dir: Path,
) -> tuple[int, float, float, pd.DataFrame]:
    fit_examples = examples[examples["year"].isin(train_years_for_fit)].reset_index(drop=True)
    x_train, y_train, _, _ = load_feature_matrix_for_examples(fit_examples, year_data)
    w_train = fit_examples["sample_weight"].to_numpy(dtype=np.float64)
    yd_val = year_data[int(validation_year)]
    val_examples = pd.DataFrame(
        {"year": validation_year, "row_id": yd_val.row_index.astype(np.uint32), "label": yd_val.labels.astype(np.uint8), "neg_type": "validation"}
    )
    x_val, y_val, _, row_val = load_feature_matrix_for_examples(val_examples, year_data)

    rows: list[dict[str, Any]] = []
    best_iter = int(args.max_iter_grid[0])
    best_ap = -1.0
    best_auc = math.nan
    warm_model = None
    iter_grid = [int(v) for v in args.max_iter_grid]
    if args.smoke_test:
        iter_grid = [min(iter_grid[0], 40)]
    for max_iter in iter_grid:
        if backend.selected == "sklearn_extra_trees":
            warm_model = None
        model = fit_once(
            backend,
            args,
            x_train,
            y_train,
            w_train,
            max_iter=int(max_iter),
            seed=int(args.seed) + int(max_iter),
            warm_start_model=warm_model,
        )
        warm_model = model if backend.selected == "sklearn_hgb" else None
        score = model_scores(model, x_val)
        ap = float(average_precision_score(y_val, score))
        auc = float(roc_auc_score(y_val, score)) if np.unique(y_val).size == 2 else math.nan
        row = {
            "variant": variant,
            "max_iter": int(max_iter),
            "validation_year": int(validation_year),
            "auprc": ap,
            "auroc": auc,
        }
        row.update(topk_metrics(score, y_val, row_val, budgets=[5000, 7500, 10000, 30000]))
        rows.append(row)
        if ap > best_ap:
            best_ap = ap
            best_auc = auc
            best_iter = int(max_iter)
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "training" / f"{variant}_internal_validation.csv", index=False)
    return best_iter, best_ap, best_auc, df


def fit_final_variant(
    backend: BackendSpec,
    args: argparse.Namespace,
    variant: str,
    examples: pd.DataFrame,
    year_data: dict[int, YearData],
    run_dir: Path,
) -> tuple[Any, VariantResult, pd.DataFrame, pd.DataFrame]:
    validation_year = 2018 if 2018 in set(args.train_years) and len(args.train_years) > 1 else max(args.train_years)
    train_years_for_fit = [int(y) for y in args.train_years if int(y) != int(validation_year)]
    best_iter, val_ap, val_auc, val_df = internal_iteration_selection(
        backend,
        args,
        variant,
        examples,
        year_data,
        train_years_for_fit,
        int(validation_year),
        run_dir,
    )
    x_train, y_train, _, _ = load_feature_matrix_for_examples(examples.reset_index(drop=True), year_data)
    w_train = examples["sample_weight"].to_numpy(dtype=np.float64)
    model = fit_once(
        backend,
        args,
        x_train,
        y_train,
        w_train,
        max_iter=int(best_iter),
        seed=int(args.seed) + 10_000 + len(variant),
    )
    model_path = run_dir / "models" / f"{variant}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    result = VariantResult(
        variant=variant,
        backend=backend.selected,
        train_rows=int(examples.shape[0]),
        positives=int(examples["label"].sum()),
        negatives=int(examples.shape[0] - int(examples["label"].sum())),
        best_iteration=int(best_iter),
        val_auprc=float(val_ap),
        val_auroc=float(val_auc),
        prediction_path="",
    )
    sample_type_summary, sample_year_summary = sample_summary(examples)
    sample_type_summary.to_csv(run_dir / "training" / f"{variant}_sample_type_summary.csv", index=False)
    sample_year_summary.to_csv(run_dir / "training" / f"{variant}_sample_year_weight_summary.csv", index=False)
    return model, result, sample_type_summary, val_df


def make_folds(train_years: list[int], scheme: str, smoke: bool) -> list[tuple[list[int], list[int]]]:
    years = [int(y) for y in train_years]
    if scheme == "blocked":
        folds = [
            ([y for y in years if 2008 <= y <= 2013], [y for y in [2014, 2015] if y in years]),
            ([y for y in years if 2008 <= y <= 2015], [2016] if 2016 in years else []),
            ([y for y in years if 2008 <= y <= 2016], [2017] if 2017 in years else []),
            ([y for y in years if 2008 <= y <= 2017], [2018] if 2018 in years else []),
        ]
        folds = [(tr, va) for tr, va in folds if tr and va]
    else:
        folds = [([yy for yy in years if yy != y], [y]) for y in years if len(years) > 1]
    if smoke:
        folds = folds[-2:] if len(folds) > 2 else folds
    return folds


def mine_hard_negatives(
    backend: BackendSpec,
    args: argparse.Namespace,
    year_data: dict[int, YearData],
    run_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    hard_records: list[dict[str, Any]] = []
    summary_records: list[dict[str, Any]] = []
    folds = make_folds(args.train_years, args.fold_scheme, args.smoke_test)
    for fold_idx, (fit_years, val_years) in enumerate(folds, start=1):
        provisional = examples_for_years(
            year_data=year_data,
            years=fit_years,
            include_random=True,
            random_neg_multiplier=int(args.random_neg_multiplier),
            seed=int(args.seed) + fold_idx * 100,
        )
        if args.smoke_test:
            provisional = provisional.groupby(["year", "label"], group_keys=False).head(3000).reset_index(drop=True)
        provisional = add_sample_weights(dedupe_examples(provisional))
        x_train, y_train, _, _ = load_feature_matrix_for_examples(provisional, year_data)
        w_train = provisional["sample_weight"].to_numpy(dtype=np.float64)
        model = fit_once(
            backend,
            args,
            x_train,
            y_train,
            w_train,
            max_iter=min(int(args.mine_max_iter), 40) if args.smoke_test else int(args.mine_max_iter),
            seed=int(args.seed) + fold_idx,
        )
        for val_year in val_years:
            yd = year_data[int(val_year)]
            val_examples = pd.DataFrame(
                {"year": val_year, "row_id": yd.row_index, "label": yd.labels, "neg_type": "validation"}
            )
            x_val, y_val, _, row_val = load_feature_matrix_for_examples(val_examples, year_data)
            score = model_scores(model, x_val)
            neg_mask = y_val == 0
            neg_rows = row_val[neg_mask]
            neg_scores = score[neg_mask]
            top_debug = min(20_000, int(neg_scores.shape[0]))
            order = np.lexsort((neg_rows.astype(np.uint64, copy=False), -neg_scores.astype(np.float64, copy=False)))[:top_debug]
            selected_train_cut = min(int(args.max_hard_neg_per_year), top_debug)
            q = np.quantile(neg_scores[order[:selected_train_cut]], [0.0, 0.25, 0.5, 0.75, 0.95, 1.0]) if selected_train_cut else np.zeros(6)
            ap = float(average_precision_score(y_val, score))
            auc = float(roc_auc_score(y_val, score)) if np.unique(y_val).size == 2 else math.nan
            metrics = topk_metrics(score, y_val, row_val, budgets=[5000, 7500, 10000, 30000])
            summary = {
                "variant": "shared_for_B_C",
                "fold": fold_idx,
                "train_years": ",".join(str(y) for y in fit_years),
                "validation_years": ",".join(str(y) for y in val_years),
                "validation_year": int(val_year),
                "validation_rows": int(y_val.shape[0]),
                "validation_positives": int(y_val.sum()),
                "selected_hard_negatives": int(selected_train_cut),
                "debug_top_negatives_saved": int(top_debug),
                "oof_auprc": ap,
                "oof_auroc": auc,
                "hard_score_min": float(q[0]),
                "hard_score_p25": float(q[1]),
                "hard_score_p50": float(q[2]),
                "hard_score_p75": float(q[3]),
                "hard_score_p95": float(q[4]),
                "hard_score_max": float(q[5]),
            }
            summary.update(metrics)
            summary_records.append(summary)
            for rank, local_idx in enumerate(order, start=1):
                hard_records.append(
                    {
                        "year": int(val_year),
                        "row_id": int(neg_rows[local_idx]),
                        "label": 0,
                        "neg_type": "hard_oof",
                        "fold": int(fold_idx),
                        "rank": int(rank),
                        "score": float(neg_scores[local_idx]),
                        "in_top_5000": bool(rank <= 5000),
                        "in_top_10000": bool(rank <= 10000),
                        "in_top_20000": bool(rank <= 20000),
                        "selected_for_training": bool(rank <= int(args.max_hard_neg_per_year)),
                    }
                )
    hard_df = pd.DataFrame.from_records(hard_records)
    summary_df = pd.DataFrame.from_records(summary_records)
    hard_df.to_csv(run_dir / "hard_negative_index.csv", index=False)
    summary_df.to_csv(run_dir / "hard_negative_mining_summary.csv", index=False)
    return hard_df, summary_df


def build_counterfactuals(args: argparse.Namespace, year_data: dict[int, YearData], run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(int(args.seed) + 202)
    train_years = [int(y) for y in args.train_years]
    row_index = year_data[train_years[0]].row_index
    records: list[dict[str, Any]] = []
    positives_total = 0
    positives_with_cf = 0
    for year in train_years:
        yd = year_data[int(year)]
        pos_rows = yd.row_index[yd.labels.astype(bool, copy=False)]
        for row_id in pos_rows:
            positives_total += 1
            pos = int(np.searchsorted(row_index, row_id))
            candidates = [y2 for y2 in train_years if y2 != year and int(year_data[y2].labels[pos]) == 0]
            candidates = sorted(candidates, key=lambda y2: (abs(y2 - year), rng.random()))
            chosen = candidates[: int(args.counterfactuals_per_positive)]
            if chosen:
                positives_with_cf += 1
            for y2 in chosen:
                records.append(
                    {
                        "source_fire_year": int(year),
                        "year": int(y2),
                        "row_id": int(row_id),
                        "label": 0,
                        "neg_type": "temporal_counterfactual",
                    }
                )
    cf_df = pd.DataFrame.from_records(records)
    if not cf_df.empty:
        cf_df = cf_df.drop_duplicates(["year", "row_id"]).sort_values(["year", "row_id"]).reset_index(drop=True)
    by_year = (
        cf_df.groupby("year").size().reset_index(name="counterfactual_negatives")
        if not cf_df.empty
        else pd.DataFrame(columns=["year", "counterfactual_negatives"])
    )
    summary = pd.DataFrame(
        [
            {
                "variant": "r7_sep_lgbm_hardneg_cf_v1",
                "positive_cell_year_examples": int(positives_total),
                "positives_with_counterfactuals": int(positives_with_cf),
                "total_counterfactual_negatives": int(cf_df.shape[0]),
            }
        ]
    )
    cf_df.to_csv(run_dir / "counterfactual_index.csv", index=False)
    by_year.to_csv(run_dir / "counterfactual_by_year.csv", index=False)
    summary.to_csv(run_dir / "counterfactual_summary.csv", index=False)
    return cf_df, summary


def assemble_variant_examples(
    variant: str,
    base_random: pd.DataFrame,
    hard_df: pd.DataFrame,
    cf_df: pd.DataFrame,
) -> pd.DataFrame:
    parts = [base_random]
    if variant in {"r7_sep_lgbm_hardneg_v1", "r7_sep_lgbm_hardneg_cf_v1"} and not hard_df.empty:
        parts.append(hard_df[hard_df["selected_for_training"]][["year", "row_id", "label", "neg_type"]])
    if variant == "r7_sep_lgbm_hardneg_cf_v1" and not cf_df.empty:
        parts.append(cf_df[["year", "row_id", "label", "neg_type"]])
    df = pd.concat(parts, ignore_index=True)
    df = dedupe_examples(df)
    df = add_sample_weights(df)
    return df


def save_predictions(
    model: Any,
    variant: str,
    year_data: dict[int, YearData],
    eval_years: list[int],
    run_dir: Path,
    score_batch_size: int,
) -> str:
    pred_dir = run_dir / "predictions" / MONTH_VIEW / REGION
    pred_dir.mkdir(parents=True, exist_ok=True)
    row_chunks: list[np.ndarray] = []
    month_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    score_chunks: list[np.ndarray] = []
    target_month_map: dict[str, str] = {}
    for month_index, year in enumerate(eval_years):
        yd = year_data[int(year)]
        target_month_map[str(month_index)] = yd.target_month
        score = score_full_year(model, yd, score_batch_size)
        order = np.argsort(yd.row_index)
        row_chunks.append(yd.row_index[order].astype(np.uint32, copy=False))
        month_chunks.append(np.full(yd.row_index.shape[0], month_index, dtype=np.uint16)[order])
        label_chunks.append(yd.labels[order].astype(np.uint8, copy=False))
        score_chunks.append(score[order].astype(np.float32, copy=False))
    path = pred_dir / f"{variant}_scores.npz"
    np.savez_compressed(
        path,
        row_id=np.concatenate(row_chunks),
        target_month_index=np.concatenate(month_chunks),
        label=np.concatenate(label_chunks),
        score=np.concatenate(score_chunks),
    )
    write_json(pred_dir / "target_month_map.json", target_month_map)
    return str(path)


def run_locked_evaluator(args: argparse.Namespace, run_dir: Path) -> tuple[Path, str]:
    eval_out = run_dir / "eval" / "locked_eval"
    script = args.locked_eval_script
    if not script.is_absolute():
        script = PROJECT_ROOT / script
    cmd = [
        sys.executable,
        str(script),
        "--parent-root",
        str(args.parent_root),
        "--pred-root",
        str(run_dir),
        "--auto-discover",
        "--years",
        *[str(y) for y in args.eval_years],
        "--out-dir",
        str(eval_out),
        "--max-print-rows",
        str(args.print_max_rows),
    ]
    print("\nRunning locked evaluator:")
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    return eval_out, " ".join(cmd)


def calibration_policy_table(eval_out: Path) -> pd.DataFrame:
    budget = pd.read_csv(eval_out / "metrics_by_model_year_budget.csv")
    rows: list[dict[str, Any]] = []
    for (model, k), group in budget[budget["year"].isin([2019, 2020]) & budget["k"].isin(POLICY_BUDGETS)].groupby(["model", "k"]):
        by_year = {int(row.year): row for row in group.itertuples(index=False)}
        if 2019 not in by_year or 2020 not in by_year:
            continue
        rows.append(
            {
                "model": model,
                "K": int(k),
                "TP_2019": int(by_year[2019].tp),
                "recall_2019": float(by_year[2019].recall),
                "precision_2019": float(by_year[2019].precision),
                "lift_2019": float(by_year[2019].precision_lift),
                "TP_2020": int(by_year[2020].tp),
                "recall_2020": float(by_year[2020].recall),
                "precision_2020": float(by_year[2020].precision),
                "lift_2020": float(by_year[2020].precision_lift),
                "min_recall_cal": float(min(by_year[2019].recall, by_year[2020].recall)),
                "min_lift_cal": float(min(by_year[2019].precision_lift, by_year[2020].precision_lift)),
                "mean_recall_cal": float((by_year[2019].recall + by_year[2020].recall) / 2.0),
                "mean_lift_cal": float((by_year[2019].precision_lift + by_year[2020].precision_lift) / 2.0),
            }
        )
    table = pd.DataFrame(rows).sort_values(["K", "min_recall_cal", "min_lift_cal"], ascending=[True, False, False])
    table.to_csv(eval_out.parent / "calibration_policy_table.csv", index=False)
    return table


def select_policies(cal: pd.DataFrame) -> pd.DataFrame:
    selections: list[dict[str, Any]] = []
    rules = [
        ("rule1_K_le_30000_lift_ge_3_max_min_recall", (cal["K"] <= 30000) & (cal["min_lift_cal"] >= 3.0), ["min_recall_cal", "min_lift_cal", "K"], [False, False, True]),
        ("rule2_K_le_15000_lift_ge_4_max_min_recall", (cal["K"] <= 15000) & (cal["min_lift_cal"] >= 4.0), ["min_recall_cal", "min_lift_cal", "K"], [False, False, True]),
        ("rule3_K_le_10000_max_lift_recall_ge_0p25", (cal["K"] <= 10000) & (cal["min_recall_cal"] >= 0.25), ["min_lift_cal", "min_recall_cal", "K"], [False, False, True]),
    ]
    for rule, mask, sort_cols, asc in rules:
        sub = cal[mask].sort_values(sort_cols, ascending=asc)
        if sub.empty:
            selections.append({"rule": rule, "selected_model": "", "selected_K": np.nan})
            continue
        row = sub.iloc[0]
        selections.append(
            {
                "rule": rule,
                "selected_model": row["model"],
                "selected_K": int(row["K"]),
                "min_recall_cal": float(row["min_recall_cal"]),
                "min_lift_cal": float(row["min_lift_cal"]),
                "recall_2019": float(row["recall_2019"]),
                "recall_2020": float(row["recall_2020"]),
                "lift_2019": float(row["lift_2019"]),
                "lift_2020": float(row["lift_2020"]),
            }
        )
    return pd.DataFrame(selections)


def reporting_for_selected(eval_out: Path, selections: pd.DataFrame) -> pd.DataFrame:
    budget = pd.read_csv(eval_out / "metrics_by_model_year_budget.csv")
    rows: list[dict[str, Any]] = []
    for sel in selections.itertuples(index=False):
        model = str(sel.selected_model)
        if not model:
            continue
        k = int(sel.selected_K)
        sub = budget[(budget["model"] == model) & (budget["k"] == k) & (budget["year"].isin([2021, 2022]))]
        by_year = {int(row.year): row for row in sub.itertuples(index=False)}
        if 2021 not in by_year or 2022 not in by_year:
            continue
        rows.append(
            {
                "selected_rule": sel.rule,
                "model": model,
                "K": k,
                "recall_2021": float(by_year[2021].recall),
                "recall_2022": float(by_year[2022].recall),
                "lift_2021": float(by_year[2021].precision_lift),
                "lift_2022": float(by_year[2022].precision_lift),
                "TP_2021": int(by_year[2021].tp),
                "TP_2022": int(by_year[2022].tp),
            }
        )
    return pd.DataFrame(rows)


def comparison_table(cal: pd.DataFrame) -> pd.DataFrame:
    refs = [
        ("baseline_MLP_K7500", 7500, 0.302013, 5.155),
        ("listwise_quick_K10000", 10000, 0.355705, 4.554),
        ("learned_extra_trees_K5000", 5000, 0.268456, 6.874),
        ("existing_K30000", 30000, 0.630872, 2.692),
        ("existing_K60000", 60000, 0.798658, 1.704),
    ]
    rows: list[dict[str, Any]] = []
    for name, k, ref_recall, ref_lift in refs:
        sub = cal[cal["K"] == k].copy()
        if sub.empty:
            rows.append({"reference": name, "K": k, "beats_both": False})
            continue
        best = sub.sort_values(["min_recall_cal", "min_lift_cal"], ascending=False).iloc[0]
        rows.append(
            {
                "reference": name,
                "K": k,
                "reference_min_recall": ref_recall,
                "reference_min_lift": ref_lift,
                "best_model_at_K": best["model"],
                "best_min_recall_at_K": float(best["min_recall_cal"]),
                "best_min_lift_at_K": float(best["min_lift_cal"]),
                "beats_both": bool(best["min_recall_cal"] > ref_recall and best["min_lift_cal"] >= ref_lift),
            }
        )
    return pd.DataFrame(rows)


def print_table(title: str, df: pd.DataFrame, max_rows: int = 260) -> None:
    print(f"\n=== {title} ===")
    if df.empty:
        print("(none)")
        return
    with pd.option_context("display.max_rows", max_rows, "display.max_columns", 60, "display.width", 240):
        print(df.to_string(index=False))


def diagnose(cal: pd.DataFrame) -> list[str]:
    lines: list[str] = []
    if cal.empty:
        return ["No calibration table available."]
    best = cal.sort_values(["min_recall_cal", "min_lift_cal"], ascending=False).iloc[0]
    lines.append(
        f"Best calibration min-recall row: {best['model']} at K={int(best['K'])} "
        f"with min_recall={best['min_recall_cal']:.6f}, min_lift={best['min_lift_cal']:.3f}."
    )
    for k in POLICY_BUDGETS:
        sub = cal[cal["K"] == k]
        if sub.empty:
            continue
        a = sub[sub["model"].str.contains("random_balanced", regex=False)]
        b = sub[sub["model"].str.contains("hardneg_v1", regex=False)]
        c = sub[sub["model"].str.contains("hardneg_cf_v1", regex=False)]
        if not a.empty and not b.empty:
            ba = a.iloc[0]
            bb = b.iloc[0]
            lines.append(
                f"K={k}: hardneg vs random min_recall {bb.min_recall_cal:.6f} vs {ba.min_recall_cal:.6f}; "
                f"min_lift {bb.min_lift_cal:.3f} vs {ba.min_lift_cal:.3f}."
            )
        if not b.empty and not c.empty:
            bb = b.iloc[0]
            cc = c.iloc[0]
            lines.append(
                f"K={k}: hardneg+counterfactual vs hardneg min_recall {cc.min_recall_cal:.6f} vs {bb.min_recall_cal:.6f}; "
                f"min_lift {cc.min_lift_cal:.3f} vs {bb.min_lift_cal:.3f}."
            )
            break
    lines.append("Scores are bounded probabilities from the selected backend; check score_quantiles_by_model_year.csv for drift/explosion diagnostics.")
    return lines


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    if args.feature_root is not None and args.feature_root != args.parent_root:
        print(f"Note: --feature-root={args.feature_root} supplied; Sep V2 views are resolved from --parent-root={args.parent_root}.")
    if args.smoke_test:
        args.max_hard_neg_per_year = min(int(args.max_hard_neg_per_year), 1000)
        args.random_neg_multiplier = min(int(args.random_neg_multiplier), 10)
        args.max_iter_grid = [min(int(args.max_iter_grid[0]), 40)]
        args.mine_max_iter = min(int(args.mine_max_iter), 40)
    backend = choose_backend(str(args.backend))
    run_dir = args.out_root / timestamp_slug()
    for sub in ["models", "predictions", "training", "eval"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    years_to_load = sorted(set(int(y) for y in args.train_years + args.eval_years))
    year_data = load_years(args.parent_root, years_to_load, args.allow_mismatch)
    sanity = pd.DataFrame(data_sanity_rows(year_data))
    sanity.to_csv(run_dir / "data_sanity.csv", index=False)
    feature_names = feature_names_for_year(year_data[int(args.train_years[0])])
    write_json(
        run_dir / "feature_manifest.json",
        {
            "month_view": MONTH_VIEW,
            "region": REGION,
            "feature_count": len(feature_names),
            "feature_names": feature_names,
            "year_paths": {
                str(y): {
                    "static_path": str(yd.static_path),
                    "monthly_path": str(yd.monthly_path),
                    "label_path": str(yd.label_path),
                }
                for y, yd in year_data.items()
            },
        },
    )
    write_json(
        run_dir / "train_config.json",
        {
            "args": vars(args),
            "backend": backend.__dict__,
            "variants": [
                "r7_sep_lgbm_random_balanced_v1",
                "r7_sep_lgbm_hardneg_v1",
                "r7_sep_lgbm_hardneg_cf_v1",
            ],
            "note": "Names preserve requested lgbm labels; backend may be sklearn fallback if LightGBM is unavailable.",
        },
    )
    write_json(
        run_dir / "run_manifest.json",
        {
            "timestamp": iso_now(),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "git_commit": git_commit(),
            "script": str(Path(__file__).resolve()),
            "run_dir": str(run_dir),
            "leakage_rules": "Model fitting/mining/early-stopping use train years only; calibration is used only after training for policy selection; test is reporting only.",
        },
    )

    print_table("Data sanity", sanity[["year", "n_cells", "positives", "expected_positives", "match_ok", "feature_count"]])
    print("\nBackend import check:")
    for name, version in backend.versions.items():
        print(f"  {name}: {version}")
    print(f"Selected backend: {backend.selected}")

    print("\nMining train-only hard negatives...")
    hard_df, hard_summary = mine_hard_negatives(backend, args, year_data, run_dir)
    print_table("Hard-negative mining summary", hard_summary)

    print("\nBuilding temporal counterfactual negatives...")
    cf_df, cf_summary = build_counterfactuals(args, year_data, run_dir)
    print_table("Counterfactual summary", cf_summary)

    base_random = examples_for_years(
        year_data=year_data,
        years=[int(y) for y in args.train_years],
        include_random=True,
        random_neg_multiplier=int(args.random_neg_multiplier),
        seed=int(args.seed),
    )
    base_random = dedupe_examples(base_random)
    matched_note = "matched_static_or_pyro negatives skipped: feature-name mapping for pyro/static class was not clear enough to add safely."
    print(matched_note)

    variants = [
        "r7_sep_lgbm_random_balanced_v1",
        "r7_sep_lgbm_hardneg_v1",
        "r7_sep_lgbm_hardneg_cf_v1",
    ]
    variant_results: list[VariantResult] = []
    all_sample_summaries: list[pd.DataFrame] = []
    for variant in variants:
        print(f"\nTraining {variant}...")
        examples = assemble_variant_examples(variant, base_random, hard_df, cf_df)
        examples.to_csv(run_dir / "training" / f"{variant}_sampled_training_index.csv", index=False)
        model, result, sample_type_summary, val_df = fit_final_variant(backend, args, variant, examples, year_data, run_dir)
        pred_path = save_predictions(model, variant, year_data, [int(y) for y in args.eval_years], run_dir, int(args.score_batch_size))
        result.prediction_path = pred_path
        variant_results.append(result)
        sample_type_summary.insert(0, "variant", variant)
        all_sample_summaries.append(sample_type_summary)
        print(f"Saved predictions: {pred_path}")

    backend_info = pd.DataFrame([r.__dict__ for r in variant_results])
    backend_info.to_csv(run_dir / "backend_model_info.csv", index=False)
    if all_sample_summaries:
        pd.concat(all_sample_summaries, ignore_index=True).to_csv(run_dir / "sampled_training_summary_all_variants.csv", index=False)

    eval_command = ""
    eval_out: Path | None = None
    cal = pd.DataFrame()
    selections = pd.DataFrame()
    reporting = pd.DataFrame()
    comp = pd.DataFrame()
    if args.run_locked_eval:
        eval_out, eval_command = run_locked_evaluator(args, run_dir)
        cal = calibration_policy_table(eval_out)
        selections = select_policies(cal)
        reporting = reporting_for_selected(eval_out, selections)
        comp = comparison_table(cal)
        cal.to_csv(run_dir / "eval" / "calibration_policy_table.csv", index=False)
        selections.to_csv(run_dir / "eval" / "candidate_selections.csv", index=False)
        reporting.to_csv(run_dir / "eval" / "reporting_only_selected_policies.csv", index=False)
        comp.to_csv(run_dir / "eval" / "reference_comparison.csv", index=False)

    print_table("Backend/model info", backend_info)
    print_table("Hard-negative mining summary", hard_summary[["variant", "fold", "train_years", "validation_year", "selected_hard_negatives", "oof_auprc", "oof_auroc", "recall@5000", "recall@7500", "recall@10000", "recall@30000"]])
    print_table("Counterfactual summary", cf_summary)
    print("\n=== Locked evaluator command ===")
    print(eval_command or "(not run)")
    if not cal.empty:
        print_table(
            "Calibration fixed-budget table",
            cal[["model", "K", "recall_2019", "recall_2020", "min_recall_cal", "lift_2019", "lift_2020", "min_lift_cal"]],
            args.print_max_rows,
        )
        print_table("Candidate selections", selections, args.print_max_rows)
        print_table("REPORTING ONLY test table for selected policies", reporting, args.print_max_rows)
        print_table("Comparison against known reference points", comp, args.print_max_rows)
        print("\n=== Short diagnosis ===")
        for line in diagnose(cal):
            print(f"- {line}")
    else:
        print("Locked evaluator was not run; calibration policy table is unavailable.")
    print(f"\nRun directory: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
