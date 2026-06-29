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

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SCRIPT_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from train_r7_sep_tabular_hardneg import (  # noqa: E402
    BUDGETS,
    DEFAULT_EVAL_YEARS,
    DEFAULT_PARENT,
    DEFAULT_TRAIN_YEARS,
    EXPECTED_R7_CELLS,
    MONTH_VIEW,
    POLICY_BUDGETS,
    REGION,
    add_sample_weights,
    build_counterfactuals,
    data_sanity_rows,
    dedupe_examples,
    examples_for_years,
    feature_names_for_year,
    json_safe,
    load_feature_matrix_for_examples,
    load_years,
    mine_hard_negatives,
    print_table,
    score_full_year,
    set_seed,
    topk_metrics,
    write_json,
)


@dataclass(frozen=True)
class BackendAvailability:
    package: str
    available: bool
    version: str
    notes: str


@dataclass(frozen=True)
class TrainSpec:
    model_name: str
    objective: str
    hard_neg_cap: int
    hard_neg_weight: float
    random_floor: int
    random_multiplier: int
    cf_used: bool
    cf_weight: float
    conservative: bool = False
    ranker: bool = False


@dataclass
class TrainResult:
    model: str
    backend: str
    objective: str
    train_rows: int
    positives: int
    negatives: int
    hard_neg_cap: int
    hard_neg_weight: float
    cf_used: bool
    best_iteration: int
    val_auprc: float
    val_auroc: float
    prediction_path: str


@dataclass(frozen=True)
class ScoreBundle:
    name: str
    path_notes: str
    usable: bool
    notes: str
    years: dict[int, dict[str, np.ndarray]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train strong Sep V2 R7 tabular rankers and calibration-only rank ensembles.")
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--feature-root", type=Path, default=None)
    parser.add_argument("--previous-hardneg-run", type=Path, default=None)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_PARENT / "r7_sep_strong_tabular_rankers")
    parser.add_argument("--existing-pred-root", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--train-years", nargs="+", type=int, default=DEFAULT_TRAIN_YEARS)
    parser.add_argument("--eval-years", nargs="+", type=int, default=DEFAULT_EVAL_YEARS)
    parser.add_argument("--backend", default="auto", choices=["auto", "lightgbm", "catboost", "xgboost", "sklearn"])
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument("--run-locked-eval", action="store_true")
    parser.add_argument("--locked-eval-script", type=Path, default=Path("scripts/eval/eval_r7_sep_locked.py"))
    parser.add_argument("--max-hard-neg-per-year", type=int, default=10000)
    parser.add_argument("--hard-neg-grid", nargs="+", type=int, default=[2500, 5000, 10000])
    parser.add_argument("--random-neg-multiplier", type=int, default=50)
    parser.add_argument("--counterfactuals-per-positive", type=int, default=3)
    parser.add_argument("--max-estimators", type=int, default=800)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--allow-mismatch", action="store_true")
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


def check_backend_availability() -> tuple[list[BackendAvailability], str]:
    rows: list[BackendAvailability] = []
    for package in ["lightgbm", "catboost", "xgboost", "sklearn"]:
        try:
            module = __import__(package)
            rows.append(BackendAvailability(package, True, str(getattr(module, "__version__", "unknown")), ""))
        except Exception as exc:
            rows.append(BackendAvailability(package, False, "", repr(exc)))
    available = {row.package: row.available for row in rows}
    if available.get("lightgbm"):
        selected = "lightgbm"
    elif available.get("catboost"):
        selected = "catboost"
    elif available.get("xgboost"):
        selected = "xgboost"
    else:
        selected = "sklearn"
    return rows, selected


def latest_previous_run(path: Path | None) -> Path | None:
    if path is None or not path.exists():
        return None
    if (path / "hard_negative_index.csv").exists():
        return path
    children = [p for p in path.iterdir() if p.is_dir() and (p / "hard_negative_index.csv").exists()]
    return sorted(children)[-1] if children else None


def load_or_build_hardneg_and_cf(args: argparse.Namespace, year_data: dict[int, Any], run_dir: Path, backend_name: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prev = latest_previous_run(args.previous_hardneg_run)
    if prev is not None:
        hard_path = prev / "hard_negative_index.csv"
        cf_path = prev / "counterfactual_index.csv"
        cf_summary_path = prev / "counterfactual_summary.csv"
        hard_df = pd.read_csv(hard_path)
        cf_df = pd.read_csv(cf_path) if cf_path.exists() else pd.DataFrame(columns=["year", "row_id", "label", "neg_type"])
        cf_summary = pd.read_csv(cf_summary_path) if cf_summary_path.exists() else pd.DataFrame(
            [{"variant": "reused", "positive_cell_year_examples": np.nan, "positives_with_counterfactuals": np.nan, "total_counterfactual_negatives": int(cf_df.shape[0])}]
        )
        hard_df.to_csv(run_dir / "hard_negative_index_used.csv", index=False)
        cf_df.to_csv(run_dir / "counterfactual_index_used.csv", index=False)
        cf_summary.to_csv(run_dir / "counterfactual_summary.csv", index=False)
        return hard_df, cf_df, cf_summary
    if backend_name != "sklearn":
        # The previous mining helper only needs a fit/predict backend interface. Use sklearn_hgb here if no reusable
        # index exists; this is train-year-only mining and does not affect the final strong backend choice.
        from train_r7_sep_tabular_hardneg import BackendSpec

        mining_backend = BackendSpec("sklearn_hgb", "sklearn_hgb", {"sklearn": "fallback_mining"})
    else:
        from train_r7_sep_tabular_hardneg import BackendSpec

        mining_backend = BackendSpec("sklearn_hgb", "sklearn_hgb", {"sklearn": "fallback_mining"})
    hard_df, _ = mine_hard_negatives(mining_backend, args, year_data, run_dir)
    cf_df, cf_summary = build_counterfactuals(args, year_data, run_dir)
    return hard_df, cf_df, cf_summary


def variant_specs(args: argparse.Namespace, backend_name: str) -> list[TrainSpec]:
    caps = [int(v) for v in args.hard_neg_grid]
    if args.smoke_test:
        caps = caps[:1]
    specs: list[TrainSpec] = []
    for cap in caps:
        for hard_weight in [0.5, 1.0]:
            specs.append(
                TrainSpec(
                    model_name=f"r7_sep_strong_gbdt_binary_hardmix_v2_cap{cap}_hw{str(hard_weight).replace('.', 'p')}",
                    objective="binary",
                    hard_neg_cap=cap,
                    hard_neg_weight=hard_weight,
                    random_floor=20000,
                    random_multiplier=int(args.random_neg_multiplier),
                    cf_used=False,
                    cf_weight=0.0,
                )
            )
    for cap in caps:
        specs.append(
            TrainSpec(
                model_name=f"r7_sep_strong_gbdt_binary_hardmix_cf_v2_cap{cap}_hw0p5_cfw0p5",
                objective="binary",
                hard_neg_cap=cap,
                hard_neg_weight=0.5,
                random_floor=20000,
                random_multiplier=int(args.random_neg_multiplier),
                cf_used=True,
                cf_weight=0.5,
            )
        )
    # LightGBM's LambdaRank implementation on this build rejects query groups
    # above 10,000 rows; an R7 year has 128,028 cells. Keep the year-query
    # ranker disabled rather than silently changing the scientific grouping.
    specs.append(
        TrainSpec(
            model_name="r7_sep_strong_gbdt_conservative_stability_v2",
            objective="binary",
            hard_neg_cap=min(caps),
            hard_neg_weight=0.5,
            random_floor=40000,
            random_multiplier=75,
            cf_used=False,
            cf_weight=0.0,
            conservative=True,
        )
    )
    return specs


def add_weights(df: pd.DataFrame, spec: TrainSpec) -> pd.DataFrame:
    out = df.copy()
    counts = out.groupby(["year", "label"]).size().to_dict()
    weights: list[float] = []
    for row in out.itertuples(index=False):
        base = 1.0 / float(counts[(int(row.year), int(row.label))])
        neg_type = str(row.neg_type)
        if int(row.label) == 1:
            factor = 1.0
        elif neg_type == "hard_oof":
            factor = float(spec.hard_neg_weight)
        elif neg_type == "temporal_counterfactual":
            factor = float(spec.cf_weight)
        else:
            factor = 1.0
        weights.append(base * factor)
    w = np.asarray(weights, dtype=np.float64)
    out["sample_weight"] = w / float(w.mean()) if w.size and w.mean() > 0 else 1.0
    return out


def random_examples(year_data: dict[int, Any], years: list[int], spec: TrainSpec, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    for year in years:
        yd = year_data[int(year)]
        pos_rows = yd.row_index[yd.labels.astype(bool, copy=False)]
        neg_rows = yd.row_index[~yd.labels.astype(bool, copy=False)]
        for row_id in pos_rows:
            records.append({"year": int(year), "row_id": int(row_id), "label": 1, "neg_type": "positive"})
        count = min(int(neg_rows.size), max(int(spec.random_floor), int(spec.random_multiplier) * int(pos_rows.size)))
        chosen = rng.choice(neg_rows, size=count, replace=False)
        for row_id in chosen:
            records.append({"year": int(year), "row_id": int(row_id), "label": 0, "neg_type": "random"})
    return pd.DataFrame.from_records(records)


def assemble_examples(spec: TrainSpec, year_data: dict[int, Any], train_years: list[int], hard_df: pd.DataFrame, cf_df: pd.DataFrame, seed: int) -> pd.DataFrame:
    parts = [random_examples(year_data, train_years, spec, seed)]
    train_year_set = {int(y) for y in train_years}
    if not hard_df.empty:
        hard = hard_df.copy()
        hard = hard[hard["year"].astype(int).isin(train_year_set)]
        hard = hard[hard["rank"].astype(int) <= int(spec.hard_neg_cap)]
        hard = hard[["year", "row_id", "label", "neg_type"]]
        parts.append(hard)
    if spec.cf_used and not cf_df.empty:
        cf = cf_df[cf_df["year"].astype(int).isin(train_year_set)]
        parts.append(cf[["year", "row_id", "label", "neg_type"]])
    df = pd.concat(parts, ignore_index=True)
    df = dedupe_examples(df)
    return add_weights(df, spec)


def make_lgbm_params(spec: TrainSpec, args: argparse.Namespace, seed: int) -> dict[str, Any]:
    common: dict[str, Any] = dict(
        learning_rate=0.02,
        num_leaves=31 if spec.conservative or spec.ranker else 63,
        max_depth=6 if spec.conservative or spec.ranker else 8,
        min_data_in_leaf=700 if spec.conservative else 300,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l1=0.25 if spec.conservative else 0.0,
        lambda_l2=15.0 if spec.conservative or spec.ranker else 8.0,
        min_gain_to_split=0.02 if spec.conservative else 0.0,
        random_state=int(seed),
        num_threads=-1,
        verbosity=-1,
    )
    if spec.ranker:
        common.update({"objective": "lambdarank", "metric": "ndcg", "eval_at": [500, 1000, 2000, 5000]})
    else:
        common.update({"objective": "binary", "metric": "average_precision"})
    return common


def fit_lgbm_with_2018_stop(spec: TrainSpec, args: argparse.Namespace, examples: pd.DataFrame, year_data: dict[int, Any], run_dir: Path) -> tuple[Any, int, pd.DataFrame]:
    import lightgbm as lgb

    val_year = 2018
    fit_examples = examples[examples["year"] != val_year].reset_index(drop=True)
    x_train, y_train, train_years_arr, _ = load_feature_matrix_for_examples(fit_examples, year_data)
    w_train = fit_examples["sample_weight"].to_numpy(dtype=np.float64)
    yd_val = year_data[val_year]
    val_examples = pd.DataFrame({"year": val_year, "row_id": yd_val.row_index, "label": yd_val.labels, "neg_type": "validation", "sample_weight": 1.0})
    x_val, y_val, _, row_val = load_feature_matrix_for_examples(val_examples, year_data)
    max_estimators = int(args.max_estimators if not args.smoke_test else min(args.max_estimators, 120))
    params = make_lgbm_params(spec, args, args.seed + len(spec.model_name))
    callbacks = [lgb.early_stopping(60 if not args.smoke_test else 20, verbose=False), lgb.log_evaluation(0)]
    if spec.ranker:
        train_groups = fit_examples.groupby("year", sort=True).size().to_numpy(dtype=np.int32)
        train_set = lgb.Dataset(x_train, label=y_train, weight=w_train, group=train_groups, free_raw_data=False)
        val_set = lgb.Dataset(x_val, label=y_val, group=np.array([x_val.shape[0]], dtype=np.int32), reference=train_set, free_raw_data=False)
        model = lgb.train(
            params,
            train_set,
            num_boost_round=max_estimators,
            valid_sets=[val_set],
            valid_names=["val2018"],
            callbacks=callbacks,
        )
    else:
        train_set = lgb.Dataset(x_train, label=y_train, weight=w_train, free_raw_data=False)
        val_set = lgb.Dataset(x_val, label=y_val, reference=train_set, free_raw_data=False)
        model = lgb.train(
            params,
            train_set,
            num_boost_round=max_estimators,
            valid_sets=[val_set],
            valid_names=["val2018"],
            callbacks=callbacks,
        )
    best_iter = int(getattr(model, "best_iteration", 0) or max_estimators)
    score = model.predict(x_val, num_iteration=best_iter)
    row = {
        "model": spec.model_name,
        "AUPRC": float(average_precision_score(y_val, score)),
        "AUROC": float(roc_auc_score(y_val, score)),
        "best_iteration": best_iter,
    }
    metrics = topk_metrics(score, y_val, row_val, budgets=[500, 1000, 2000, 5000, 7500, 10000, 15000, 30000])
    positives = float(y_val.sum())
    prevalence = positives / float(y_val.shape[0])
    for k in [500, 1000, 2000, 5000, 7500, 10000, 15000, 30000]:
        precision = metrics[f"precision@{k}"]
        row[f"lift@{k}"] = precision / prevalence if prevalence else 0.0
        row[f"recall@{k}"] = metrics[f"recall@{k}"]
    val_df = pd.DataFrame([row])
    val_df.to_csv(run_dir / "training" / f"{spec.model_name}_internal_2018_validation.csv", index=False)
    return model, best_iter, val_df


def fit_lgbm_final(spec: TrainSpec, args: argparse.Namespace, examples: pd.DataFrame, year_data: dict[int, Any], best_iter: int) -> Any:
    import lightgbm as lgb

    x_train, y_train, _, _ = load_feature_matrix_for_examples(examples.reset_index(drop=True), year_data)
    w_train = examples["sample_weight"].to_numpy(dtype=np.float64)
    params = make_lgbm_params(spec, args, args.seed + 9000 + len(spec.model_name))
    if spec.ranker:
        groups = examples.groupby("year", sort=True).size().to_numpy(dtype=np.int32)
        train_set = lgb.Dataset(x_train, label=y_train, weight=w_train, group=groups)
    else:
        train_set = lgb.Dataset(x_train, label=y_train, weight=w_train)
    return lgb.train(params, train_set, num_boost_round=int(best_iter), callbacks=[lgb.log_evaluation(0)])


def save_predictions(model: Any, model_name: str, year_data: dict[int, Any], eval_years: list[int], run_dir: Path) -> str:
    pred_dir = run_dir / "predictions" / MONTH_VIEW / REGION
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows: list[np.ndarray] = []
    months: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    month_map: dict[str, str] = {}
    for month_index, year in enumerate(eval_years):
        yd = year_data[int(year)]
        month_map[str(month_index)] = yd.target_month
        score = score_full_year(model, yd, 65536)
        order = np.argsort(yd.row_index)
        rows.append(yd.row_index[order].astype(np.uint32))
        months.append(np.full(yd.row_index.shape[0], month_index, dtype=np.uint16))
        labels.append(yd.labels[order].astype(np.uint8))
        scores.append(score[order].astype(np.float32))
    path = pred_dir / f"{model_name}_scores.npz"
    np.savez_compressed(path, row_id=np.concatenate(rows), target_month_index=np.concatenate(months), label=np.concatenate(labels), score=np.concatenate(scores))
    write_json(pred_dir / "target_month_map.json", month_map)
    return str(path)


def run_locked_eval(args: argparse.Namespace, pred_root: Path, out_dir: Path) -> tuple[Path, str]:
    script = args.locked_eval_script if args.locked_eval_script.is_absolute() else PROJECT_ROOT / args.locked_eval_script
    cmd = [
        sys.executable,
        str(script),
        "--parent-root",
        str(args.parent_root),
        "--pred-root",
        str(pred_root),
        "--auto-discover",
        "--years",
        *[str(y) for y in args.eval_years],
        "--out-dir",
        str(out_dir),
        "--max-print-rows",
        str(args.print_max_rows),
    ]
    print("\nRunning locked evaluator:")
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    return out_dir, " ".join(cmd)


def load_month_map(path: Path) -> dict[int, str]:
    candidates = list(path.parent.glob("*target_month_map.json"))
    for candidate in candidates:
        try:
            payload = json.loads(candidate.read_text())
            return {int(k): str(v) for k, v in payload.items()}
        except Exception:
            continue
    lower = str(path).lower()
    if "calibration" in lower:
        return {0: "2019-09", 1: "2020-09"}
    if "test" in lower:
        return {0: "2021-09", 1: "2022-09"}
    return {0: "2019-09", 1: "2020-09", 2: "2021-09", 3: "2022-09"}


def load_score_file(name: str, paths_and_keys: list[tuple[Path, str]], required_years: list[int]) -> ScoreBundle:
    years: dict[int, dict[str, np.ndarray]] = {}
    notes: list[str] = []
    path_notes: list[str] = []
    try:
        for path, key in paths_and_keys:
            path_notes.append(f"{path}::{key}")
            if not path.exists():
                notes.append(f"missing {path}")
                continue
            z = np.load(path, allow_pickle=False)
            try:
                if key not in z.files:
                    notes.append(f"{path} missing key {key}; keys={z.files}")
                    continue
                row_id = np.asarray(z["row_id"], dtype=np.uint32)
                label = np.asarray(z["label"], dtype=np.uint8)
                score = np.asarray(z[key], dtype=np.float64)
                month = np.asarray(z["target_month_index"], dtype=np.int64)
                mmap = load_month_map(path)
                for mi in sorted(np.unique(month)):
                    year = int(mmap[int(mi)][:4])
                    mask = month == mi
                    years[year] = {"row_id": row_id[mask], "label": label[mask], "score": score[mask]}
            finally:
                z.close()
    except Exception as exc:
        return ScoreBundle(name, "; ".join(path_notes), False, repr(exc), {})
    missing = [year for year in required_years if year not in years]
    for year, payload in years.items():
        if payload["row_id"].shape[0] != EXPECTED_R7_CELLS:
            notes.append(f"{year} has {payload['row_id'].shape[0]} rows, expected {EXPECTED_R7_CELLS}")
    usable = not missing and all(years[y]["row_id"].shape[0] == EXPECTED_R7_CELLS for y in required_years if y in years)
    if missing:
        notes.append(f"missing years {missing}")
    return ScoreBundle(name, "; ".join(path_notes), usable, "; ".join(notes), years)


def rank_percentile(score: np.ndarray, row_id: np.ndarray) -> np.ndarray:
    order = np.lexsort((row_id.astype(np.uint64), -score.astype(np.float64)))
    ranks = np.empty(score.shape[0], dtype=np.float64)
    ranks[order] = np.arange(score.shape[0], dtype=np.float64)
    return 1.0 - ranks / max(1.0, float(score.shape[0] - 1))


def eval_bundle_budget(bundle: ScoreBundle, budgets: list[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for year, payload in sorted(bundle.years.items()):
        row_id = payload["row_id"]
        score = payload["score"]
        label = payload["label"].astype(bool)
        order = np.lexsort((row_id.astype(np.uint64), -score.astype(np.float64)))
        positives = int(label.sum())
        prevalence = positives / float(label.shape[0])
        for k in budgets:
            kk = min(k, label.shape[0])
            pred_idx = order[:kk]
            tp = int(label[pred_idx].sum())
            precision = tp / kk if kk else 0.0
            recall = tp / positives if positives else 0.0
            rows.append({"model": bundle.name, "year": year, "K": k, "tp": tp, "precision": precision, "recall": recall, "lift": precision / prevalence if prevalence else 0.0})
    return pd.DataFrame(rows)


def calibration_table_from_bundles(bundles: list[ScoreBundle]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for bundle in bundles:
        if not bundle.usable:
            continue
        metrics = eval_bundle_budget(bundle, POLICY_BUDGETS)
        for k, group in metrics[metrics["year"].isin([2019, 2020])].groupby("K"):
            by_year = {int(r.year): r for r in group.itertuples(index=False)}
            if 2019 not in by_year or 2020 not in by_year:
                continue
            rows.append(
                {
                    "model": bundle.name,
                    "K": int(k),
                    "TP_2019": int(by_year[2019].tp),
                    "recall_2019": float(by_year[2019].recall),
                    "precision_2019": float(by_year[2019].precision),
                    "lift_2019": float(by_year[2019].lift),
                    "TP_2020": int(by_year[2020].tp),
                    "recall_2020": float(by_year[2020].recall),
                    "precision_2020": float(by_year[2020].precision),
                    "lift_2020": float(by_year[2020].lift),
                    "min_recall_cal": float(min(by_year[2019].recall, by_year[2020].recall)),
                    "min_lift_cal": float(min(by_year[2019].lift, by_year[2020].lift)),
                    "mean_recall_cal": float((by_year[2019].recall + by_year[2020].recall) / 2.0),
                    "mean_lift_cal": float((by_year[2019].lift + by_year[2020].lift) / 2.0),
                }
            )
    return pd.DataFrame(rows).sort_values(["K", "min_recall_cal", "min_lift_cal"], ascending=[True, False, False])


def choose_best_new_gbdt(cal: pd.DataFrame) -> str | None:
    sub = cal[(cal["model"].str.contains("strong_gbdt", regex=False)) & (cal["K"] <= 30000)].copy()
    if sub.empty:
        return None
    sub["robust_score"] = 2 * sub["min_recall_cal"] * (sub["min_lift_cal"] / 10.0) / (sub["min_recall_cal"] + sub["min_lift_cal"] / 10.0)
    return str(sub.sort_values(["robust_score", "min_recall_cal", "min_lift_cal"], ascending=False).iloc[0]["model"])


def make_ensemble(name: str, components: list[tuple[ScoreBundle, float]], eval_years: list[int]) -> ScoreBundle:
    years: dict[int, dict[str, np.ndarray]] = {}
    for year in eval_years:
        if any(year not in bundle.years for bundle, _ in components):
            return ScoreBundle(name, "", False, f"missing year {year}", {})
        base = components[0][0].years[year]
        row_id = base["row_id"]
        label = base["label"]
        score = np.zeros(row_id.shape[0], dtype=np.float64)
        total_w = 0.0
        for bundle, weight in components:
            payload = bundle.years[year]
            if not np.array_equal(payload["row_id"], row_id):
                return ScoreBundle(name, "", False, f"row_id mismatch for component {bundle.name} year {year}", {})
            score += float(weight) * rank_percentile(payload["score"], payload["row_id"])
            total_w += float(weight)
        years[year] = {"row_id": row_id, "label": label, "score": score / total_w}
    return ScoreBundle(name, "; ".join(f"{b.name}:{w}" for b, w in components), True, "", years)


def save_bundle_npz(bundle: ScoreBundle, out_dir: Path, eval_years: list[int]) -> str:
    pred_dir = out_dir / "predictions" / MONTH_VIEW / REGION
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows: list[np.ndarray] = []
    months: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    month_map: dict[str, str] = {}
    for month_index, year in enumerate(eval_years):
        payload = bundle.years[int(year)]
        order = np.argsort(payload["row_id"])
        rows.append(payload["row_id"][order].astype(np.uint32))
        months.append(np.full(payload["row_id"].shape[0], month_index, dtype=np.uint16))
        labels.append(payload["label"][order].astype(np.uint8))
        scores.append(payload["score"][order].astype(np.float32))
        month_map[str(month_index)] = f"{year}-09"
    path = pred_dir / f"{bundle.name}_scores.npz"
    np.savez_compressed(path, row_id=np.concatenate(rows), target_month_index=np.concatenate(months), label=np.concatenate(labels), score=np.concatenate(scores))
    write_json(pred_dir / "target_month_map.json", month_map)
    return str(path)


def build_base_bundles(args: argparse.Namespace, run_dir: Path, train_results: list[TrainResult]) -> tuple[list[ScoreBundle], pd.DataFrame]:
    root = args.existing_pred_root
    eval_years = [int(y) for y in args.eval_years]
    specs: list[tuple[str, list[tuple[Path, str]]]] = [
        (
            "baseline_mlp",
            [
                (root / "models/sep/stage7v2_calibration_scores/scores/sep_v2/R7/calibration_scores.npz", "score"),
                (root / "models/sep/stage7v2_test_scores/scores/sep_v2/R7/test_scores.npz", "score"),
            ],
        ),
        (
            "listwise_quick",
            [
                (root / "models/sep/stage6r7_listwise_recall_ranker_quick_v1/scores/calibration/sep_v2/R7/calibration_scores.npz", "score"),
                (root / "models/sep/stage7r7_listwise_fixed_test_reporting_temporal_quick_lowyear_reselect_v1/scores/test_reporting_only/sep_v2/R7/test_scores.npz", "listwise_score"),
            ],
        ),
        (
            "learned_extra_trees_filter",
            [(root / "models/sep/stage7r7_high_recall_learned_filter_full_topk10000_v1/r7_second_stage_oof_scores.npz", "feature_plus_scores__extra_trees_depth6")],
        ),
        (
            "temporal_robust",
            [(root / "models/sep/stage7r7_listwise_fixed_test_reporting_temporal_quick_joint_v1/scores/test_reporting_only/sep_v2/R7/test_scores.npz", "final_score")],
        ),
        (
            "lowyear_selected",
            [(root / "models/sep/stage7r7_listwise_fixed_test_reporting_temporal_quick_lowyear_reselect_v1/scores/test_reporting_only/sep_v2/R7/test_scores.npz", "selected")],
        ),
        (
            "tp_rescue_final_keep",
            [(root / "models/sep/stage7r7_temporal_quick_lowyear_second_stage_tp_rescue_v1/scores/test_reporting_only/sep_v2/R7/test_tp_rescue_scores.npz", "final_keep")],
        ),
        (
            "conservative_keep",
            [(root / "models/sep/stage7r7_temporal_quick_lowyear_second_stage_filter_conservative_v1/scores/test_reporting_only/sep_v2/R7/test_second_stage_scores.npz", "keep")],
        ),
    ]
    bundles = [load_score_file(name, paths, eval_years) for name, paths in specs]
    for result in train_results:
        path = Path(result.prediction_path)
        bundles.append(load_score_file(result.model, [(path, "score")], eval_years))
    availability = pd.DataFrame(
        [
            {
                "base_model_name": b.name,
                "found_path": b.path_notes,
                "usable": b.usable,
                "notes": b.notes,
            }
            for b in bundles
        ]
    )
    availability.to_csv(run_dir / "ensembles" / "ensemble_base_model_availability.csv", index=False)
    return bundles, availability


def build_ensembles(args: argparse.Namespace, run_dir: Path, bundles: list[ScoreBundle]) -> tuple[list[ScoreBundle], pd.DataFrame]:
    usable = {b.name: b for b in bundles if b.usable}
    cal = calibration_table_from_bundles(list(usable.values()))
    best_new = choose_best_new_gbdt(cal)
    skipped: list[dict[str, str]] = []
    component_rows: list[dict[str, Any]] = []

    def get(name: str) -> ScoreBundle | None:
        b = usable.get(name)
        if b is None:
            skipped.append({"ensemble": "pending", "reason": f"missing required base {name}"})
        return b

    ensembles: list[ScoreBundle] = []
    base = get("baseline_mlp")
    listwise = get("listwise_quick")
    extra = get("learned_extra_trees_filter")
    lowyear = get("lowyear_selected")
    gbdt = usable.get(best_new) if best_new else None
    if gbdt is None:
        skipped.append({"ensemble": "all_gbdt_ensembles", "reason": "no usable best new GBDT selected from calibration"})
    candidates: list[tuple[str, list[tuple[ScoreBundle | None, float]]]] = [
        ("ens_equal_top_existing_new", [(base, 1.0), (listwise, 1.0), (gbdt, 1.0)]),
        ("ens_baseline_gbdt_50_50", [(base, 0.5), (gbdt, 0.5)]),
        ("ens_listwise_gbdt_50_50", [(listwise, 0.5), (gbdt, 0.5)]),
        ("ens_extratrees_gbdt_50_50", [(extra, 0.5), (gbdt, 0.5)]),
        ("ens_baseline_listwise_gbdt", [(base, 0.4), (listwise, 0.3), (gbdt, 0.3)]),
        ("ens_precision_heavy", [(extra, 0.5), (base, 0.25), (gbdt, 0.25)]),
        ("ens_recall_heavy", [(lowyear, 0.4), (base, 0.3), (gbdt, 0.3)]),
        ("ens_robust_existing", [(base, 0.34), (listwise, 0.33), (extra, 0.33)]),
    ]
    for name, comps in candidates:
        if any(comp is None for comp, _ in comps):
            skipped.append({"ensemble": name, "reason": "one or more required bases missing/unusable"})
            continue
        clean_comps = [(comp, w) for comp, w in comps if comp is not None]
        ensembles.append(make_ensemble(name, clean_comps, [int(y) for y in args.eval_years]))
        for comp, weight in clean_comps:
            component_rows.append({"ensemble": name, "component": comp.name, "weight": float(weight), "selection_basis": "predeclared"})
    single_cal = cal.copy()
    two = single_cal[(single_cal["K"] <= 10000) & (single_cal["min_lift_cal"] >= 4.0)].sort_values(
        ["min_recall_cal", "min_lift_cal"], ascending=False
    )["model"].drop_duplicates().head(2).tolist()
    three = single_cal[(single_cal["K"] <= 30000) & (single_cal["min_lift_cal"] >= 3.0)].sort_values(
        ["min_recall_cal", "min_lift_cal"], ascending=False
    )["model"].drop_duplicates().head(3).tolist()
    if len(two) == 2:
        clean_comps = [(usable[m], 1.0) for m in two]
        ensembles.append(make_ensemble("ens_best_two_calibration_single_models", clean_comps, [int(y) for y in args.eval_years]))
        for comp, weight in clean_comps:
            component_rows.append({"ensemble": "ens_best_two_calibration_single_models", "component": comp.name, "weight": float(weight), "selection_basis": "calibration_only_top_two"})
    else:
        skipped.append({"ensemble": "ens_best_two_calibration_single_models", "reason": f"only found {len(two)} eligible models"})
    if len(three) == 3:
        clean_comps = [(usable[m], 1.0) for m in three]
        ensembles.append(make_ensemble("ens_best_three_calibration_single_models", clean_comps, [int(y) for y in args.eval_years]))
        for comp, weight in clean_comps:
            component_rows.append({"ensemble": "ens_best_three_calibration_single_models", "component": comp.name, "weight": float(weight), "selection_basis": "calibration_only_top_three"})
    else:
        skipped.append({"ensemble": "ens_best_three_calibration_single_models", "reason": f"only found {len(three)} eligible models"})
    pd.DataFrame(component_rows, columns=["ensemble", "component", "weight", "selection_basis"]).to_csv(run_dir / "ensembles" / "ensemble_component_manifest.csv", index=False)
    skipped_df = pd.DataFrame(skipped)
    skipped_df.to_csv(run_dir / "ensembles" / "skipped_ensembles.csv", index=False)
    return [e for e in ensembles if e.usable], skipped_df


def policy_table(eval_out: Path) -> pd.DataFrame:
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
    return pd.DataFrame(rows).sort_values(["K", "min_recall_cal", "min_lift_cal"], ascending=[True, False, False])


def select_rules(cal: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    rules = [
        ("rule1_K_le_30000_lift_ge_3", (cal["K"] <= 30000) & (cal["min_lift_cal"] >= 3.0), ["min_recall_cal", "min_lift_cal", "K"], [False, False, True]),
        ("rule2_K_le_15000_lift_ge_4", (cal["K"] <= 15000) & (cal["min_lift_cal"] >= 4.0), ["min_recall_cal", "min_lift_cal", "K"], [False, False, True]),
        ("rule3_K_le_10000_recall_ge_0p25", (cal["K"] <= 10000) & (cal["min_recall_cal"] >= 0.25), ["min_lift_cal", "min_recall_cal", "K"], [False, False, True]),
        ("rule4_K_le_10000_lift_ge_5", (cal["K"] <= 10000) & (cal["min_lift_cal"] >= 5.0), ["min_recall_cal", "min_lift_cal", "K"], [False, False, True]),
    ]
    cal = cal.copy()
    cal["robust_score"] = 2 * cal["min_recall_cal"] * (cal["min_lift_cal"] / 10.0) / (
        cal["min_recall_cal"] + cal["min_lift_cal"] / 10.0
    )
    rules.append(("rule5_K_le_30000_harmonic", cal["K"] <= 30000, ["robust_score", "K"], [False, True]))
    for rule, mask, sort_cols, asc in rules:
        sub = cal[mask].sort_values(sort_cols, ascending=asc)
        if sub.empty:
            rows.append({"rule": rule, "selected_model": "", "selected_K": np.nan})
            continue
        r = sub.iloc[0]
        rows.append(
            {
                "rule": rule,
                "selected_model": r["model"],
                "selected_K": int(r["K"]),
                "min_recall_cal": float(r["min_recall_cal"]),
                "min_lift_cal": float(r["min_lift_cal"]),
                "recall_2019": float(r["recall_2019"]),
                "recall_2020": float(r["recall_2020"]),
                "lift_2019": float(r["lift_2019"]),
                "lift_2020": float(r["lift_2020"]),
            }
        )
    return pd.DataFrame(rows)


def reporting_table(eval_out: Path, selections: pd.DataFrame) -> pd.DataFrame:
    budget = pd.read_csv(eval_out / "metrics_by_model_year_budget.csv")
    rows: list[dict[str, Any]] = []
    for sel in selections.itertuples(index=False):
        model = str(sel.selected_model)
        if not model:
            continue
        k = int(sel.selected_K)
        sub = budget[(budget["model"] == model) & (budget["k"] == k) & (budget["year"].isin([2021, 2022]))]
        by_year = {int(row.year): row for row in sub.itertuples(index=False)}
        if 2021 in by_year and 2022 in by_year:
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


def reference_comparison(cal: pd.DataFrame) -> pd.DataFrame:
    refs = [
        ("baseline_MLP_K7500", 7500, 0.302013, 5.155),
        ("listwise_quick_K10000", 10000, 0.355705, 4.554),
        ("learned_extra_trees_K5000", 5000, 0.268456, 6.874),
        ("existing_K30000", 30000, 0.630872, 2.692),
        ("existing_K60000", 60000, 0.798658, 1.704),
    ]
    rows: list[dict[str, Any]] = []
    for name, k, ref_recall, ref_lift in refs:
        sub = cal[cal["K"] == k].sort_values(["min_recall_cal", "min_lift_cal"], ascending=False)
        if sub.empty:
            rows.append({"reference": name, "K": k, "beats_both": False})
            continue
        best = sub.iloc[0]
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


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    availability, selected_backend = check_backend_availability()
    if args.backend != "auto":
        selected_backend = args.backend
    if selected_backend != "lightgbm":
        print("WARNING: intended strong LightGBM backend not available; proceeding with fallback where implemented.")
    if selected_backend != "lightgbm":
        raise RuntimeError("This strong-ranker script currently requires LightGBM for training. Install LightGBM or use the previous sklearn fallback script.")
    run_dir = args.out_root / timestamp_slug()
    for sub in ["models", "predictions", "training", "eval_new_models", "ensembles", "eval_ensembles"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    years_to_load = sorted(set([int(y) for y in args.train_years + args.eval_years]))
    year_data = load_years(args.parent_root, years_to_load, args.allow_mismatch)
    sanity = pd.DataFrame(data_sanity_rows(year_data))
    sanity.to_csv(run_dir / "data_sanity.csv", index=False)
    write_json(run_dir / "backend_versions.json", [row.__dict__ for row in availability])
    write_json(
        run_dir / "run_manifest.json",
        {
            "timestamp": iso_now(),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "git_commit": git_commit(),
            "script": str(Path(__file__).resolve()),
            "run_dir": str(run_dir),
            "selected_backend": selected_backend,
        },
    )
    first_year = int(args.train_years[0])
    write_json(
        run_dir / "feature_manifest.json",
        {
            "month_view": MONTH_VIEW,
            "region": REGION,
            "feature_count": year_data[first_year].feature_count,
            "feature_names": feature_names_for_year(year_data[first_year]),
        },
    )
    write_json(run_dir / "train_config.json", vars(args))
    print_table("Backend availability", pd.DataFrame([row.__dict__ for row in availability]))
    print_table("Data sanity", sanity[["year", "n_cells", "positives", "expected_positives", "match_ok"]])
    hard_df, cf_df, cf_summary = load_or_build_hardneg_and_cf(args, year_data, run_dir, selected_backend)
    specs = variant_specs(args, selected_backend)
    results: list[TrainResult] = []
    val_rows: list[pd.DataFrame] = []
    for idx, spec in enumerate(specs, start=1):
        print(f"\nTraining {idx}/{len(specs)}: {spec.model_name}")
        examples = assemble_examples(spec, year_data, [int(y) for y in args.train_years], hard_df, cf_df, int(args.seed) + idx)
        examples.to_csv(run_dir / "training" / f"{spec.model_name}_sampled_training_index.csv", index=False)
        _, best_iter, val_df = fit_lgbm_with_2018_stop(spec, args, examples, year_data, run_dir)
        final_model = fit_lgbm_final(spec, args, examples, year_data, best_iter)
        model_path = run_dir / "models" / f"{spec.model_name}.joblib"
        joblib.dump(final_model, model_path)
        pred_path = save_predictions(final_model, spec.model_name, year_data, [int(y) for y in args.eval_years], run_dir)
        results.append(
            TrainResult(
                model=spec.model_name,
                backend=selected_backend,
                objective=spec.objective,
                train_rows=int(examples.shape[0]),
                positives=int(examples["label"].sum()),
                negatives=int(examples.shape[0] - examples["label"].sum()),
                hard_neg_cap=int(spec.hard_neg_cap),
                hard_neg_weight=float(spec.hard_neg_weight),
                cf_used=bool(spec.cf_used),
                best_iteration=int(best_iter),
                val_auprc=float(val_df["AUPRC"].iloc[0]),
                val_auroc=float(val_df["AUROC"].iloc[0]),
                prediction_path=pred_path,
            )
        )
        val_rows.append(val_df)
    train_summary = pd.DataFrame([r.__dict__ for r in results])
    val_summary = pd.concat(val_rows, ignore_index=True)
    train_summary.to_csv(run_dir / "training_summary.csv", index=False)
    val_summary.to_csv(run_dir / "internal_2018_validation_summary.csv", index=False)
    eval_new_cmd = ""
    eval_ens_cmd = ""
    if args.run_locked_eval:
        eval_new_out, eval_new_cmd = run_locked_eval(args, run_dir, run_dir / "eval_new_models")
    else:
        eval_new_out = run_dir / "eval_new_models"
    bundles, availability_df = build_base_bundles(args, run_dir, results)
    ensembles, skipped_df = build_ensembles(args, run_dir, bundles)
    ens_pred_paths = []
    for bundle in ensembles:
        ens_pred_paths.append(save_bundle_npz(bundle, run_dir / "ensembles", [int(y) for y in args.eval_years]))
    if args.run_locked_eval and ens_pred_paths:
        eval_ens_out, eval_ens_cmd = run_locked_eval(args, run_dir / "ensembles", run_dir / "eval_ensembles")
    else:
        eval_ens_out = run_dir / "eval_ensembles"
    new_cal = policy_table(eval_new_out) if (eval_new_out / "metrics_by_model_year_budget.csv").exists() else pd.DataFrame()
    ens_cal = policy_table(eval_ens_out) if (eval_ens_out / "metrics_by_model_year_budget.csv").exists() else pd.DataFrame()
    all_cal = pd.concat([new_cal, ens_cal], ignore_index=True)
    selections = select_rules(all_cal) if not all_cal.empty else pd.DataFrame()
    reporting = pd.concat(
        [
            reporting_table(eval_new_out, selections) if not selections.empty else pd.DataFrame(),
            reporting_table(eval_ens_out, selections) if not selections.empty else pd.DataFrame(),
        ],
        ignore_index=True,
    ).drop_duplicates(["selected_rule", "model", "K"], keep="first") if not selections.empty else pd.DataFrame()
    refs = reference_comparison(all_cal) if not all_cal.empty else pd.DataFrame()
    new_cal.to_csv(run_dir / "eval_new_models" / "calibration_policy_table.csv", index=False)
    ens_cal.to_csv(run_dir / "eval_ensembles" / "calibration_policy_table.csv", index=False)
    all_cal.to_csv(run_dir / "calibration_policy_table_all_new_and_ensembles.csv", index=False)
    selections.to_csv(run_dir / "candidate_selections.csv", index=False)
    reporting.to_csv(run_dir / "reporting_only_selected_policies.csv", index=False)
    refs.to_csv(run_dir / "reference_comparison.csv", index=False)
    print_table("Training summary", train_summary)
    print_table(
        "Internal 2018 validation",
        val_summary[["model", "AUPRC", "AUROC", "recall@5000", "recall@7500", "recall@10000", "recall@30000", "lift@5000", "lift@7500", "lift@10000", "lift@30000", "best_iteration"]],
    )
    print_table("New model calibration table", new_cal[["model", "K", "recall_2019", "recall_2020", "min_recall_cal", "lift_2019", "lift_2020", "min_lift_cal"]] if not new_cal.empty else new_cal)
    print_table("Ensemble availability", availability_df)
    print_table("Skipped ensembles", skipped_df)
    print_table("Ensemble calibration table", ens_cal[["model", "K", "recall_2019", "recall_2020", "min_recall_cal", "lift_2019", "lift_2020", "min_lift_cal"]] if not ens_cal.empty else ens_cal)
    print_table("Candidate selections", selections)
    print_table("REPORTING ONLY selected policy test table", reporting)
    print_table("Reference comparison", refs)
    print("\n=== Locked evaluator commands ===")
    print(f"New models: {eval_new_cmd or '(not run)'}")
    print(f"Ensembles: {eval_ens_cmd or '(not run)'}")
    print("\n=== Short diagnosis ===")
    if selected_backend == "lightgbm":
        print("- A real LightGBM backend was used, so this is the intended strong GBDT test.")
    if not new_cal.empty:
        best_new = new_cal.sort_values(["min_recall_cal", "min_lift_cal"], ascending=False).iloc[0]
        print(f"- Best new single model on calibration: {best_new.model} K={int(best_new.K)} min_recall={best_new.min_recall_cal:.6f} min_lift={best_new.min_lift_cal:.3f}.")
    if not ens_cal.empty:
        best_ens = ens_cal.sort_values(["min_recall_cal", "min_lift_cal"], ascending=False).iloc[0]
        print(f"- Best ensemble on calibration: {best_ens.model} K={int(best_ens.K)} min_recall={best_ens.min_recall_cal:.6f} min_lift={best_ens.min_lift_cal:.3f}.")
    if not refs.empty and bool(refs["beats_both"].any()):
        print("- At least one new model/ensemble beat a locked reference point.")
    else:
        print("- No new model/ensemble beat the listed locked reference points on both min recall and min lift.")
    print("- Main failure mode to inspect remains year robustness: a model can look strong in 2019 while under-covering low-fire 2020, or vice versa.")
    print(f"\nRun directory: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
