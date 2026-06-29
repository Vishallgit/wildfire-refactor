#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import platform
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
PREP_ROOT = SCRIPT_ROOT / "prepare"
EVAL_ROOT = SCRIPT_ROOT / "eval"
for p in [PROJECT_ROOT, SCRIPT_ROOT, TRAIN_ROOT, PREP_ROOT, EVAL_ROOT]:
    sys.path.insert(0, str(p))

import eval_r7_sep_locked as locked  # noqa: E402
from train_r7_sep_tabular_hardneg import (  # noqa: E402
    EXPECTED_POSITIVES,
    EXPECTED_R7_CELLS,
    MONTH_VIEW,
    REGION,
    load_years,
)
from train_r7_sep_strong_tabular_rankers import rank_percentile  # noqa: E402
from audit_r7_sep_crop_reranker_inputs import build_grid_context, label_components  # noqa: E402


DEFAULT_PARENT = Path("/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2")
DEFAULT_CROP_RUN = DEFAULT_PARENT / "r7_sep_crop_reranker_fast_full" / "20260627_235515"
DEFAULT_AUDIT_RUN = DEFAULT_PARENT / "r7_sep_crop_reranker_audit" / "20260627_104344"
DEFAULT_STRONG_RUN = DEFAULT_PARENT / "r7_sep_strong_tabular_rankers" / "20260627_101722"
YEARS = [2019, 2020, 2021, 2022]
CAL_YEARS = [2019, 2020]
TEST_YEARS = [2021, 2022]
SOURCE_MS = [10_000, 20_000, 60_000]
FUSION_KS = [5_000, 7_500, 10_000, 15_000, 20_000, 30_000, 60_000]


@dataclass
class SourceBundle:
    name: str
    usable: bool
    path_notes: str
    years: dict[int, dict[str, np.ndarray]]
    notes: str = ""
    score_column: str = "score"


@dataclass
class PoolBundle:
    name: str
    source: str
    m: int
    years: dict[int, pd.DataFrame]
    notes: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R7 September rescue-source and rescue-policy audit.")
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--feature-root", type=Path, default=None)
    parser.add_argument("--audit-run", type=Path, default=DEFAULT_AUDIT_RUN)
    parser.add_argument("--crop-run", type=Path, default=DEFAULT_CROP_RUN)
    parser.add_argument("--strong-tabular-run", type=Path, default=DEFAULT_STRONG_RUN)
    parser.add_argument("--existing-pred-root", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_PARENT / "r7_sep_rescue_policy_audit")
    parser.add_argument("--cal-years", nargs="+", type=int, default=CAL_YEARS)
    parser.add_argument("--test-years", nargs="+", type=int, default=TEST_YEARS)
    parser.add_argument("--fusion-weights", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    parser.add_argument("--rescue-fractions", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.3, 0.4])
    parser.add_argument("--policy-ks", nargs="+", type=int, default=[5_000, 7_500, 10_000, 15_000, 20_000, 30_000])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--run-locked-eval", action="store_true")
    parser.add_argument("--locked-eval-script", type=Path, default=Path("scripts/eval/eval_r7_sep_locked.py"))
    parser.add_argument("--run-component-eval", action="store_true")
    parser.add_argument("--score-rescue-with-crop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--score-batch-size", type=int, default=128)
    parser.add_argument("--log-every-batches", type=int, default=50)
    parser.add_argument("--max-print-rows", type=int, default=260)
    parser.add_argument("--allow-mismatch", action="store_true")
    return parser.parse_args()


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def timestamp_slug() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def json_safe(v: Any) -> Any:
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (set, tuple)):
        return list(v)
    return v


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=json_safe) + "\n", encoding="utf-8")


def print_table(title: str, df: pd.DataFrame, max_rows: int = 260) -> None:
    print(f"\n=== {title} ===", flush=True)
    if df is None or df.empty:
        print("(empty)", flush=True)
        return
    with pd.option_context("display.max_rows", max_rows, "display.max_columns", 80, "display.width", 220):
        print(df.head(max_rows).to_string(index=False), flush=True)


def deterministic_order(score: np.ndarray, row_id: np.ndarray) -> np.ndarray:
    return np.lexsort((row_id.astype(np.uint64, copy=False), -score.astype(np.float64, copy=False)))


def metric_at_k(label: np.ndarray, score: np.ndarray, row_id: np.ndarray, k: int) -> dict[str, Any]:
    order = deterministic_order(score, row_id)
    kk = min(int(k), int(label.shape[0]))
    pred = order[:kk]
    positives = int(np.count_nonzero(label))
    prevalence = positives / float(label.shape[0]) if label.shape[0] else 0.0
    tp = int(np.count_nonzero(label[pred]))
    precision = tp / kk if kk else 0.0
    return {
        "TP": tp,
        "alerts": kk,
        "recall": tp / positives if positives else 0.0,
        "precision": precision,
        "lift": precision / prevalence if prevalence else 0.0,
    }


def calibration_summary(metrics: pd.DataFrame, model_col: str = "model", k_col: str = "K") -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    id_cols = [c for c in [model_col, "pool", "w_crop", "rescue_fraction", "rescue_source", "core_rank_method", "rescue_rank_method", k_col] if c in metrics.columns]
    cal = metrics[metrics["year"].isin(CAL_YEARS)]
    for keys, group in cal.groupby(id_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(id_cols, keys))
        by = {int(r.year): r for r in group.itertuples(index=False)}
        if 2019 not in by or 2020 not in by:
            continue
        row = dict(base)
        for year in CAL_YEARS:
            r = by[year]
            row[f"TP_{year}"] = int(getattr(r, "TP"))
            row[f"recall_{year}"] = float(getattr(r, "recall"))
            row[f"precision_{year}"] = float(getattr(r, "precision"))
            row[f"lift_{year}"] = float(getattr(r, "lift"))
            if hasattr(r, "component_recall"):
                row[f"component_recall_{year}"] = float(getattr(r, "component_recall"))
        row["min_recall_cal"] = min(row["recall_2019"], row["recall_2020"])
        row["min_lift_cal"] = min(row["lift_2019"], row["lift_2020"])
        row["mean_recall_cal"] = (row["recall_2019"] + row["recall_2020"]) / 2.0
        row["mean_lift_cal"] = (row["lift_2019"] + row["lift_2020"]) / 2.0
        if "component_recall_2019" in row:
            row["min_component_recall_cal"] = min(row["component_recall_2019"], row["component_recall_2020"])
        rows.append(row)
    return pd.DataFrame(rows)


def load_source_from_specs(
    *,
    name: str,
    specs: list[tuple[Path, str]],
    years: list[int],
    parent: Path,
    allow_mismatch: bool,
) -> SourceBundle:
    years_filter = set(int(y) for y in years)
    out: dict[int, dict[str, np.ndarray]] = {}
    notes: list[str] = []
    path_notes: list[str] = []
    for path, score_name in specs:
        path_notes.append(f"{path}::{score_name}")
        if not path.exists():
            notes.append(f"missing {path}")
            continue
        try:
            payloads = locked.load_prediction_payloads(path, None, years_filter)
        except Exception as exc:
            notes.append(f"unreadable {path}: {exc}")
            continue
        matched = [p for p in payloads if p.score_name == score_name]
        if not matched:
            available = sorted({p.score_name for p in payloads})
            notes.append(f"{path} missing requested score {score_name}; available={available}")
            continue
        for payload in matched:
            try:
                full = locked.expand_to_full_r7(payload, parent, allow_mismatch)
            except Exception as exc:
                notes.append(f"{path} {payload.year} validation failed: {exc}")
                continue
            out[int(payload.year)] = {
                "row_id": np.asarray(full.row_id, dtype=np.uint32),
                "label": np.asarray(full.label, dtype=np.uint8),
                "score": np.asarray(full.score, dtype=np.float64),
            }
            for w in full.warnings:
                notes.append(f"{name} {payload.year}: {w}")
    missing_years = [int(y) for y in years if int(y) not in out]
    if missing_years:
        notes.append(f"missing years {missing_years}")
    for y, payload in sorted(out.items()):
        n = int(payload["row_id"].shape[0])
        pos = int(payload["label"].sum())
        if n != EXPECTED_R7_CELLS:
            notes.append(f"{y} rows {n} != {EXPECTED_R7_CELLS}")
        if pos != EXPECTED_POSITIVES.get(y):
            notes.append(f"{y} positives {pos} != {EXPECTED_POSITIVES.get(y)}")
    usable = not missing_years and all(out[y]["row_id"].shape[0] == EXPECTED_R7_CELLS for y in years if y in out)
    return SourceBundle(name=name, usable=usable, path_notes="; ".join(path_notes), years=out, notes="; ".join(notes), score_column=score_name if len(specs) == 1 else "mixed")


def make_rank_average(name: str, components: list[tuple[SourceBundle, float]], years: list[int]) -> SourceBundle:
    out: dict[int, dict[str, np.ndarray]] = {}
    notes: list[str] = []
    for year in years:
        if any((not b.usable) or year not in b.years for b, _ in components):
            notes.append(f"{year}: missing component")
            continue
        base = components[0][0].years[year]
        row_id = base["row_id"]
        label = base["label"]
        score = np.zeros(row_id.shape[0], dtype=np.float64)
        total = 0.0
        ok = True
        for bundle, weight in components:
            payload = bundle.years[year]
            if not np.array_equal(payload["row_id"], row_id):
                notes.append(f"{year}: row_id mismatch for {bundle.name}")
                ok = False
                break
            score += float(weight) * rank_percentile(payload["score"], row_id)
            total += float(weight)
        if ok:
            out[int(year)] = {"row_id": row_id.copy(), "label": label.copy(), "score": score / max(total, 1e-12)}
    missing = [y for y in years if y not in out]
    return SourceBundle(name=name, usable=not missing, path_notes="; ".join(f"{b.name}:{w}" for b, w in components), years=out, notes="; ".join(notes))


def discover_sources(args: argparse.Namespace, run_dir: Path, years: list[int]) -> tuple[dict[str, SourceBundle], pd.DataFrame]:
    root = args.existing_pred_root
    strong = args.strong_tabular_run
    specs: dict[str, list[tuple[Path, str]]] = {
        "baseline_mlp": [
            (root / "models/sep/stage7v2_calibration_scores/scores/sep_v2/R7/calibration_scores.npz", "score"),
            (root / "models/sep/stage7v2_test_scores/scores/sep_v2/R7/test_scores.npz", "score"),
        ],
        "listwise_quick": [
            (root / "models/sep/stage6r7_listwise_recall_ranker_quick_v1/scores/calibration/sep_v2/R7/calibration_scores.npz", "score"),
            (root / "models/sep/stage7r7_listwise_fixed_test_reporting_temporal_quick_lowyear_reselect_v1/scores/test_reporting_only/sep_v2/R7/test_scores.npz", "listwise_score"),
        ],
        "learned_extra_trees_filter": [
            (root / "models/sep/stage7r7_high_recall_learned_filter_full_topk10000_v1/r7_second_stage_oof_scores.npz", "feature_plus_scores__extra_trees_depth6"),
        ],
        "temporal_robust": [
            (root / "models/sep/stage7r7_listwise_fixed_test_reporting_temporal_quick_joint_v1/scores/test_reporting_only/sep_v2/R7/test_scores.npz", "final_score"),
        ],
        "lowyear_selected": [
            (root / "models/sep/stage7r7_listwise_fixed_test_reporting_temporal_quick_lowyear_reselect_v1/scores/test_reporting_only/sep_v2/R7/test_scores.npz", "selected"),
        ],
        "tp_rescue_final_keep": [
            (root / "models/sep/stage7r7_temporal_quick_lowyear_second_stage_tp_rescue_v1/scores/test_reporting_only/sep_v2/R7/test_tp_rescue_scores.npz", "final_keep"),
        ],
        "conservative_keep": [
            (root / "models/sep/stage7r7_temporal_quick_lowyear_second_stage_filter_conservative_v1/scores/test_reporting_only/sep_v2/R7/test_second_stage_scores.npz", "keep"),
        ],
        "r7_sep_strong_gbdt_binary_hardmix_v2_cap5000_hw0p5": [
            (strong / "predictions/sep_v2/R7/r7_sep_strong_gbdt_binary_hardmix_v2_cap5000_hw0p5_scores.npz", "score"),
        ],
        "ens_best_two_calibration_single_models": [
            (strong / "ensembles/predictions/sep_v2/R7/ens_best_two_calibration_single_models_scores.npz", "score"),
        ],
        "dense_convgru_unet": [
            (root / "models/sep/stage6r7_spatiotemporal_convgru_unet_v1/scores/calibration_scores.npz", "score"),
        ],
        "dense_spatial_focal_unet": [
            (root / "models/sep/stage6r7_spatial_focal_unet/scores/calibration_scores.npz", "score"),
        ],
        "dense_unet_policy_ensemble": [
            (root / "models/sep/stage7r7_ensemble_policy_search_with_unet/r7_ensemble_selected_calibration_scores.npz", "max_f1_score"),
        ],
    }
    sources = {name: load_source_from_specs(name=name, specs=paths, years=years, parent=args.parent_root, allow_mismatch=args.allow_mismatch) for name, paths in specs.items()}
    if sources["baseline_mlp"].usable and sources["listwise_quick"].usable:
        sources["baseline_listwise_rankavg"] = make_rank_average("baseline_listwise_rankavg", [(sources["baseline_mlp"], 0.5), (sources["listwise_quick"], 0.5)], years)
    else:
        sources["baseline_listwise_rankavg"] = SourceBundle("baseline_listwise_rankavg", False, "baseline_mlp/listwise_quick", {}, "baseline_mlp or listwise_quick unusable")

    rows: list[dict[str, Any]] = []
    for name, source in sources.items():
        rows.append(
            {
                "source_name": name,
                "usable": bool(source.usable),
                "path": source.path_notes,
                "years_available": ",".join(str(y) for y in sorted(source.years)),
                "rows_per_year": ",".join(f"{y}:{source.years[y]['row_id'].shape[0]}" for y in sorted(source.years)),
                "positive_counts": ",".join(f"{y}:{int(source.years[y]['label'].sum())}" for y in sorted(source.years)),
                "score_column": source.score_column,
                "notes": source.notes,
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(run_dir / "source_discovery_manifest.csv", index=False)
    return sources, manifest


def pool_from_source(source: SourceBundle, name: str, m: int, years: list[int]) -> PoolBundle:
    out: dict[int, pd.DataFrame] = {}
    for year in years:
        payload = source.years[int(year)]
        row_id = payload["row_id"]
        label = payload["label"]
        score = payload["score"]
        order = deterministic_order(score, row_id)[: min(int(m), row_id.shape[0])]
        rank_score = rank_percentile(score, row_id)[order]
        out[int(year)] = pd.DataFrame(
            {
                "year": int(year),
                "row_id": row_id[order].astype(np.uint32),
                "label": label[order].astype(np.uint8),
                "rank": np.arange(1, order.shape[0] + 1, dtype=np.int32),
                "rank_score": rank_score.astype(np.float64),
                "score": score[order].astype(np.float64),
                "source": source.name,
                "in_core": False,
                "in_rescue": False,
            }
        )
    return PoolBundle(name=name, source=source.name, m=int(m), years=out)


def union_pool(core: PoolBundle, rescue: PoolBundle, name: str, years: list[int]) -> PoolBundle:
    out: dict[int, pd.DataFrame] = {}
    for year in years:
        c = core.years[int(year)].copy()
        r = rescue.years[int(year)].copy()
        c["in_core"] = True
        c["in_rescue"] = c["row_id"].isin(set(r["row_id"].astype(int)))
        r["in_core"] = r["row_id"].isin(set(c["row_id"].astype(int)))
        r["in_rescue"] = True
        r_only = r[~r["in_core"]].copy()
        merged = pd.concat([c, r_only], ignore_index=True)
        merged["source"] = np.where(merged["in_core"], core.source, rescue.source)
        out[int(year)] = merged
    return PoolBundle(name=name, source=f"{core.source}+{rescue.source}", m=max(core.m, rescue.m), years=out)


def save_pool_csvs(run_dir: Path, pools: dict[str, PoolBundle]) -> pd.DataFrame:
    pool_dir = run_dir / "candidate_pools"
    pool_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for pool in pools.values():
        df = pd.concat([pool.years[y] for y in sorted(pool.years)], ignore_index=True)
        path = pool_dir / f"{pool.name}.csv"
        df.to_csv(path, index=False)
        rows.append(
            {
                "pool": pool.name,
                "source": pool.source,
                "M": int(pool.m),
                "path": str(path),
                "years": ",".join(str(y) for y in sorted(pool.years)),
                "rows": int(df.shape[0]),
                "notes": pool.notes,
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(run_dir / "candidate_pool_manifest.csv", index=False)
    return manifest


def coverage_for_pool(pool: PoolBundle, component_info: dict[int, dict[str, Any]] | None = None) -> pd.DataFrame:
    rows = []
    for year, df in sorted(pool.years.items()):
        positives = EXPECTED_POSITIVES[int(year)]
        tp = int(df["label"].sum())
        size = int(df.shape[0])
        prevalence = positives / EXPECTED_R7_CELLS
        precision = tp / size if size else 0.0
        row = {
            "pool": pool.name,
            "source": pool.source,
            "year": int(year),
            "pool_size": size,
            "positives": positives,
            "TP_in_pool": tp,
            "recall": tp / positives if positives else 0.0,
            "precision": precision,
            "precision_lift": precision / prevalence if prevalence else 0.0,
        }
        if component_info is not None and int(year) in component_info:
            info = component_info[int(year)]
            row_component = info["row_component"]
            row_ids = df["row_id"].to_numpy(np.uint32)
            full_row_id = np.asarray(sorted(row_ids), dtype=np.uint32)
            # row ids are canonical domain indices; component arrays use canonical sorted position.
            # The positions below are against the canonical row ids held in the component info source.
            # They are filled by the caller with row_to_pos in a wrapper when needed.
            row["component_note"] = "computed_in_component_recall_table"
        rows.append(row)
    return pd.DataFrame(rows)


def pool_mask(pool: PoolBundle, year_data: dict[int, Any], year: int) -> np.ndarray:
    yd = year_data[int(year)]
    mask = np.zeros(yd.row_index.shape[0], dtype=bool)
    rows = pool.years[int(year)]["row_id"].to_numpy(np.uint32)
    pos = np.searchsorted(yd.row_index, rows)
    valid = (pos >= 0) & (pos < yd.row_index.shape[0])
    if not np.all(valid) or not np.all(yd.row_index[pos] == rows):
        raise ValueError(f"{pool.name} {year}: pool row_id outside canonical R7")
    mask[pos] = True
    return mask


def selected_component_recall(selected_mask: np.ndarray, label: np.ndarray, info: dict[str, Any]) -> dict[str, Any]:
    row_component = np.asarray(info["row_component"], dtype=np.int32)
    n_components = int(info["n_components"])
    sizes = np.asarray(info["component_sizes"], dtype=np.int64)
    hit = np.unique(row_component[selected_mask][row_component[selected_mask] > 0])
    return {
        "n_components": n_components,
        "components_hit": int(hit.size),
        "component_recall": float(hit.size / n_components) if n_components else 0.0,
        "positive_pixels_in_hit_components": int(sizes[hit].sum()) if hit.size else 0,
        "pixel_recall": float(label[selected_mask].sum() / label.sum()) if label.sum() else 0.0,
    }


def pool_overlap(core: PoolBundle, rescue: PoolBundle, year_data: dict[int, Any]) -> pd.DataFrame:
    rows = []
    for year in YEARS:
        cm = pool_mask(core, year_data, year)
        rm = pool_mask(rescue, year_data, year)
        label = year_data[int(year)].labels.astype(bool)
        overlap = cm & rm
        rescue_only = rm & ~cm
        union = cm | rm
        pos = int(label.sum())
        rows.append(
            {
                "rescue_source": rescue.source,
                "rescue_pool": rescue.name,
                "year": int(year),
                "core_count": int(cm.sum()),
                "rescue_count": int(rm.sum()),
                "overlap_count": int(overlap.sum()),
                "union_count": int(union.sum()),
                "rescue_only_count": int(rescue_only.sum()),
                "positives_in_core": int(label[cm].sum()),
                "positives_in_rescue": int(label[rm].sum()),
                "positives_in_rescue_only": int(label[rescue_only].sum()),
                "recall_core": float(label[cm].sum() / pos) if pos else 0.0,
                "recall_rescue": float(label[rm].sum() / pos) if pos else 0.0,
                "recall_union": float(label[union].sum() / pos) if pos else 0.0,
                "incremental_recall_from_rescue_only": float(label[rescue_only].sum() / pos) if pos else 0.0,
            }
        )
    return pd.DataFrame(rows)


def load_existing_core_crop_scores(args: argparse.Namespace, run_dir: Path) -> pd.DataFrame:
    p = args.crop_run / "candidate_scores" / "r7_crop48_bce_pairrank_v1__baseline_listwise_rankavg__M20000.csv"
    if not p.exists():
        p = args.crop_run / "candidate_scores" / "r7_crop32_bce_pairrank_v1__baseline_listwise_rankavg__M20000.csv"
    if not p.exists():
        raise FileNotFoundError(f"No existing core crop score CSV under {args.crop_run}/candidate_scores")
    df = pd.read_csv(p)
    df["pool"] = "core_baseline_listwise_m20000"
    out = run_dir / "candidate_scores" / p.name
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def load_stats(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    try:
        return {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
    finally:
        z.close()


def crop_score_pool_if_possible(
    args: argparse.Namespace,
    run_dir: Path,
    pool: PoolBundle,
    year_data: dict[int, Any],
    warnings: list[str],
    checkpoint_name: str = "r7_crop48_bce_pairrank_v1_final.pt",
) -> pd.DataFrame | None:
    if not args.score_rescue_with_crop:
        warnings.append(f"crop scoring skipped by flag for {pool.name}")
        return None
    ckpt_path = args.crop_run / "checkpoints" / checkpoint_name
    stats_path = args.crop_run / "normalization_stats.npz"
    if not ckpt_path.exists() or not stats_path.exists():
        warnings.append(f"crop scoring unavailable for {pool.name}: missing {ckpt_path} or {stats_path}")
        return None
    try:
        from train_r7_sep_crop_reranker import (  # noqa: WPS433
            FastBatchCropper,
            PoolSpec,
            build_model_class,
            import_torch,
            score_pool_fast,
        )
        from audit_r7_sep_crop_reranker_inputs import R7CropExtractor
    except Exception as exc:
        warnings.append(f"crop scoring import failed for {pool.name}: {exc}")
        return None
    try:
        pool_dir = run_dir / "candidate_pools_for_crop"
        pool_dir.mkdir(parents=True, exist_ok=True)
        pool_path = pool_dir / f"{pool.name}.csv"
        pd.concat([pool.years[y] for y in sorted(pool.years)], ignore_index=True)[["year", "row_id", "label", "rank", "rank_score", "score"]].to_csv(pool_path, index=False)
        torch, nn, F, _ = import_torch()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Model = build_model_class(torch, nn, F)
        model = Model().to(device)
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        stats = load_stats(stats_path)
        ctx = build_grid_context(args.parent_root, year_data[2019].row_index)
        extractor = R7CropExtractor(args.parent_root, year_data, ctx)
        cropper = FastBatchCropper(extractor)
        scorer_args = argparse.Namespace(score_batch_size=args.score_batch_size, num_workers=args.num_workers, seed=args.seed, log_every_batches=args.log_every_batches)
        spec = PoolSpec(pool.source, pool.m, pool_path)
        print(f"Scoring {pool.name} with saved crop checkpoint {ckpt_path}", flush=True)
        return score_pool_fast(model=model, model_name=checkpoint_name.replace("_final.pt", ""), pool=spec, cropper=cropper, crop_size=48, stats=stats, args=scorer_args, run_dir=run_dir)
    except Exception as exc:
        warnings.append(f"crop scoring failed for {pool.name}: {exc}")
        return None


def save_npz_predictions(run_dir: Path, model_name: str, per_year_scores: dict[int, np.ndarray], year_data: dict[int, Any]) -> Path:
    pred_dir = run_dir / "predictions" / MONTH_VIEW / REGION
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows: list[np.ndarray] = []
    months: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    month_map: dict[str, str] = {}
    for mi, year in enumerate(YEARS):
        yd = year_data[int(year)]
        rows.append(yd.row_index.astype(np.uint32))
        months.append(np.full(yd.row_index.shape[0], mi, dtype=np.uint16))
        labels.append(yd.labels.astype(np.uint8))
        scores.append(per_year_scores[int(year)].astype(np.float32))
        month_map[str(mi)] = f"{year}-09"
    path = pred_dir / f"{model_name}_scores.npz"
    np.savez_compressed(path, row_id=np.concatenate(rows), target_month_index=np.concatenate(months), label=np.concatenate(labels), score=np.concatenate(scores))
    write_json(pred_dir / "target_month_map.json", month_map)
    return path


def full_scores_from_pool(
    scored_df: pd.DataFrame,
    pool_name: str,
    w_crop: float,
    fusion_name: str,
    year_data: dict[int, Any],
) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for year in YEARS:
        yd = year_data[int(year)]
        full = -1_000_000.0 + (np.arange(yd.row_index.shape[0], dtype=np.float64) * -1e-9)
        sub = scored_df[scored_df["year"] == int(year)].copy()
        if sub.empty:
            out[int(year)] = full
            continue
        crop_rank = rank_percentile(sub["crop_score"].to_numpy(np.float64), sub["row_id"].to_numpy(np.uint32))
        prior_rank = sub["rank_score"].to_numpy(np.float64)
        fused = float(w_crop) * crop_rank + (1.0 - float(w_crop)) * prior_rank
        pos = np.searchsorted(yd.row_index, sub["row_id"].to_numpy(np.uint32))
        full[pos] = fused
        out[int(year)] = full
    return out


def plain_fusion_predictions(
    *,
    run_dir: Path,
    scored_frames: dict[str, pd.DataFrame],
    year_data: dict[int, Any],
    fusion_weights: list[float],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    specs = []
    metrics = []
    names = {0.0: "prior_only", 0.1: "crop10_prior90", 0.2: "crop20_prior80", 0.3: "crop30_prior70", 0.5: "crop50_prior50", 0.7: "crop70_prior30", 1.0: "crop_only"}
    for pool_name, df in scored_frames.items():
        for w in fusion_weights:
            fname = names.get(float(w), f"crop{int(round(100*w))}_prior{int(round(100*(1-w)))}")
            model = f"plain__{pool_name}__{fname}"
            scores = full_scores_from_pool(df, pool_name, float(w), fname, year_data)
            path = save_npz_predictions(run_dir, model, scores, year_data)
            specs.append({"model": model, "pool": pool_name, "w_crop": float(w), "prediction_path": str(path)})
            for year in YEARS:
                yd = year_data[int(year)]
                for k in FUSION_KS:
                    row = {"model": model, "pool": pool_name, "w_crop": float(w), "fusion_name": fname, "year": int(year), "K": int(k)}
                    row.update(metric_at_k(yd.labels.astype(bool), scores[int(year)], yd.row_index, int(k)))
                    metrics.append(row)
    return specs, pd.DataFrame(metrics)


def ranking_scores_for_pool(df: pd.DataFrame, method: str) -> np.ndarray:
    if method == "prior_only":
        return df["rank_score"].to_numpy(np.float64)
    if method.endswith("crop30_prior70"):
        crop_rank = rank_percentile(df["crop_score"].to_numpy(np.float64), df["row_id"].to_numpy(np.uint32))
        return 0.3 * crop_rank + 0.7 * df["rank_score"].to_numpy(np.float64)
    if method.endswith("crop50_prior50"):
        crop_rank = rank_percentile(df["crop_score"].to_numpy(np.float64), df["row_id"].to_numpy(np.uint32))
        return 0.5 * crop_rank + 0.5 * df["rank_score"].to_numpy(np.float64)
    raise KeyError(method)


def build_policy_prediction(
    *,
    core_scored: pd.DataFrame,
    rescue_scored: pd.DataFrame,
    year_data: dict[int, Any],
    total_k: int,
    rescue_fraction: float,
    core_method: str,
    rescue_method: str,
    rescue_source: str,
) -> tuple[dict[int, np.ndarray], list[dict[str, Any]]]:
    per_year_scores: dict[int, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    k_rescue = int(round(float(total_k) * float(rescue_fraction)))
    k_core = int(total_k) - k_rescue
    for year in YEARS:
        yd = year_data[int(year)]
        full = -1_000_000.0 + (np.arange(yd.row_index.shape[0], dtype=np.float64) * -1e-9)
        core_y = core_scored[core_scored["year"] == int(year)].copy()
        rescue_y = rescue_scored[rescue_scored["year"] == int(year)].copy()
        core_rows = set(core_y["row_id"].astype(int))
        rescue_only = rescue_y[~rescue_y["row_id"].astype(int).isin(core_rows)].copy()

        cand_rows = pd.concat([core_y.assign(_candidate_rank=core_y["rank_score"]), rescue_only.assign(_candidate_rank=rescue_only["rank_score"])], ignore_index=True)
        if not cand_rows.empty:
            pos = np.searchsorted(yd.row_index, cand_rows["row_id"].to_numpy(np.uint32))
            full[pos] = 1.0 + 1e-6 * cand_rows["_candidate_rank"].to_numpy(np.float64)

        if k_core > 0 and not core_y.empty:
            sc = ranking_scores_for_pool(core_y, core_method)
            order = deterministic_order(sc, core_y["row_id"].to_numpy(np.uint32))[: min(k_core, core_y.shape[0])]
            chosen = core_y.iloc[order]
            pos = np.searchsorted(yd.row_index, chosen["row_id"].to_numpy(np.uint32))
            full[pos] = 3.0 + np.linspace(1.0, 0.0, num=pos.shape[0], endpoint=False, dtype=np.float64)

        if k_rescue > 0 and not rescue_only.empty:
            sc = ranking_scores_for_pool(rescue_only, rescue_method)
            order = deterministic_order(sc, rescue_only["row_id"].to_numpy(np.uint32))[: min(k_rescue, rescue_only.shape[0])]
            chosen = rescue_only.iloc[order]
            pos = np.searchsorted(yd.row_index, chosen["row_id"].to_numpy(np.uint32))
            full[pos] = 2.0 + np.linspace(1.0, 0.0, num=pos.shape[0], endpoint=False, dtype=np.float64)

        per_year_scores[int(year)] = full
        selected = full >= 2.0
        label = yd.labels.astype(bool)
        positives = int(label.sum())
        tp = int(label[selected].sum())
        precision = tp / max(1, int(selected.sum()))
        prevalence = positives / label.shape[0]
        rows.append(
            {
                "year": int(year),
                "K": int(total_k),
                "rescue_fraction": float(rescue_fraction),
                "K_core": int(k_core),
                "K_rescue": int(k_rescue),
                "rescue_source": rescue_source,
                "core_rank_method": core_method,
                "rescue_rank_method": rescue_method,
                "TP": tp,
                "alerts": int(selected.sum()),
                "recall": tp / positives if positives else 0.0,
                "precision": precision,
                "lift": precision / prevalence if prevalence else 0.0,
            }
        )
    return per_year_scores, rows


def component_table_for_scores(
    *,
    model_name: str,
    scores: dict[int, np.ndarray],
    year_data: dict[int, Any],
    component_info: dict[int, dict[str, Any]],
    k: int,
    policy_meta: dict[str, Any] | None = None,
) -> pd.DataFrame:
    rows = []
    for year in YEARS:
        yd = year_data[int(year)]
        score = scores[int(year)]
        order = deterministic_order(score, yd.row_index)
        mask = np.zeros(yd.row_index.shape[0], dtype=bool)
        mask[order[: min(int(k), order.shape[0])]] = True
        rec = selected_component_recall(mask, yd.labels.astype(bool), component_info[int(year)])
        row = {"policy_name": model_name, "year": int(year), "K": int(k), **rec}
        if policy_meta:
            row.update(policy_meta)
        rows.append(row)
    return pd.DataFrame(rows)


def select_best_rescue_source(coverage: pd.DataFrame) -> str | None:
    rescue = coverage[
        (coverage["pool"].str.startswith("rescue_"))
        & (coverage["year"].isin(CAL_YEARS))
    ].copy()
    if rescue.empty:
        return None
    rows = []
    for pool, group in rescue.groupby("pool"):
        by = {int(r.year): r for r in group.itertuples(index=False)}
        if 2019 not in by or 2020 not in by:
            continue
        rows.append(
            {
                "pool": pool,
                "source": str(by[2019].source),
                "min_recall_cal": min(float(by[2019].recall), float(by[2020].recall)),
                "min_lift_cal": min(float(by[2019].precision_lift), float(by[2020].precision_lift)),
            }
        )
    if not rows:
        return None
    return str(pd.DataFrame(rows).sort_values(["min_recall_cal", "min_lift_cal"], ascending=False).iloc[0]["pool"])


def run_locked_eval(args: argparse.Namespace, run_dir: Path) -> tuple[str, Path]:
    out_dir = run_dir / "eval"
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
        str(out_dir),
        "--max-print-rows",
        str(args.max_print_rows),
    ]
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    return " ".join(cmd), out_dir


def source_score_frame(pool: PoolBundle) -> pd.DataFrame:
    return pd.concat([pool.years[y] for y in sorted(pool.years)], ignore_index=True)


def attach_crop_scores(pool_df: pd.DataFrame, crop_df: pd.DataFrame | None, default_prior_only: bool = True) -> pd.DataFrame:
    out = pool_df.copy()
    has_real_crop = bool(crop_df is not None and not crop_df.empty)
    if crop_df is not None and not crop_df.empty:
        c = crop_df[["year", "row_id", "crop_score"]].copy()
        out = out.merge(c, on=["year", "row_id"], how="left")
    if "crop_score" not in out.columns:
        out["crop_score"] = np.nan
    if out["crop_score"].isna().any():
        if default_prior_only:
            out["crop_score"] = out["crop_score"].fillna(out["rank_score"].astype(float))
        else:
            missing = int(out["crop_score"].isna().sum())
            raise ValueError(f"Missing crop_score for {missing} rows")
    out.attrs["has_crop_score"] = has_real_crop
    return out


def build_rescue_policies(
    *,
    args: argparse.Namespace,
    run_dir: Path,
    core_scored: pd.DataFrame,
    rescue_scored_by_pool: dict[str, pd.DataFrame],
    year_data: dict[int, Any],
    component_info: dict[int, dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    pred_specs: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    comp_frames: list[pd.DataFrame] = []
    core_methods = ["prior_only", "P48_crop30_prior70", "P48_crop50_prior50"]
    for k in [int(v) for v in args.policy_ks]:
        for frac in [float(v) for v in args.rescue_fractions]:
            if frac <= 0:
                rescue_items = [("none", core_scored)]
            else:
                rescue_items = sorted(rescue_scored_by_pool.items())
            for rescue_pool_name, rescue_df in rescue_items:
                rescue_methods = ["prior_only"]
                if frac > 0 and bool(rescue_df.attrs.get("has_crop_score", False)):
                    rescue_methods.append("P48_crop30_prior70")
                for core_method in core_methods:
                    for rescue_method in rescue_methods:
                        if rescue_pool_name == "none" and rescue_method != "prior_only":
                            continue
                        if rescue_method != "prior_only" and "crop_score" not in rescue_df.columns:
                            continue
                        model = (
                            f"policy__K{k}__rf{str(frac).replace('.', 'p')}__"
                            f"rescue_{rescue_pool_name}__core_{core_method}__rescue_{rescue_method}"
                        )
                        scores, rows = build_policy_prediction(
                            core_scored=core_scored,
                            rescue_scored=rescue_df,
                            year_data=year_data,
                            total_k=k,
                            rescue_fraction=frac,
                            core_method=core_method,
                            rescue_method=rescue_method,
                            rescue_source=rescue_pool_name,
                        )
                        path = save_npz_predictions(run_dir, model, scores, year_data)
                        pred_specs.append(
                            {
                                "model": model,
                                "K": int(k),
                                "rescue_fraction": float(frac),
                                "rescue_source": rescue_pool_name,
                                "core_rank_method": core_method,
                                "rescue_rank_method": rescue_method,
                                "prediction_path": str(path),
                            }
                        )
                        for row in rows:
                            row.update({"model": model})
                            metric_rows.append(row)
                        if component_info is not None:
                            comp_frames.append(
                                component_table_for_scores(
                                    model_name=model,
                                    scores=scores,
                                    year_data=year_data,
                                    component_info=component_info,
                                    k=k,
                                    policy_meta={
                                        "rescue_fraction": float(frac),
                                        "rescue_source": rescue_pool_name,
                                        "core_rank_method": core_method,
                                        "rescue_rank_method": rescue_method,
                                    },
                                )
                            )
    metric_df = pd.DataFrame(metric_rows)
    comp_df = pd.concat(comp_frames, ignore_index=True) if comp_frames else pd.DataFrame()
    if not metric_df.empty and not comp_df.empty:
        metric_df = metric_df.merge(
            comp_df[["policy_name", "year", "K", "component_recall"]].rename(columns={"policy_name": "model"}),
            on=["model", "year", "K"],
            how="left",
        )
    return pred_specs, metric_df, comp_df


def select_policies(policy_cal: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def choose(rule: str, df: pd.DataFrame, sort_cols: list[str], ascending: list[bool]) -> None:
        if df.empty:
            rows.append({"rule": rule, "selected_policy": "", "K": np.nan, "rescue_fraction": np.nan, "rescue_source": "", "core_rank_method": "", "rescue_rank_method": "", "min_recall_cal": np.nan, "min_lift_cal": np.nan, "recall_2019": np.nan, "recall_2020": np.nan, "lift_2019": np.nan, "lift_2020": np.nan, "min_component_recall_cal": np.nan})
            return
        r = df.sort_values(sort_cols, ascending=ascending).iloc[0]
        rows.append(
            {
                "rule": rule,
                "selected_policy": r["model"],
                "K": int(r["K"]),
                "rescue_fraction": float(r.get("rescue_fraction", 0.0)),
                "rescue_source": str(r.get("rescue_source", "")),
                "core_rank_method": str(r.get("core_rank_method", "")),
                "rescue_rank_method": str(r.get("rescue_rank_method", "")),
                "min_recall_cal": float(r["min_recall_cal"]),
                "min_lift_cal": float(r["min_lift_cal"]),
                "recall_2019": float(r["recall_2019"]),
                "recall_2020": float(r["recall_2020"]),
                "lift_2019": float(r["lift_2019"]),
                "lift_2020": float(r["lift_2020"]),
                "min_component_recall_cal": float(r.get("min_component_recall_cal", np.nan)),
            }
        )

    choose("low_budget_strict", policy_cal[(policy_cal["K"] <= 7500) & (policy_cal["min_lift_cal"] >= 5.5)], ["min_recall_cal", "min_lift_cal", "K"], [False, False, True])
    choose("low_budget_balanced", policy_cal[(policy_cal["K"] <= 10000) & (policy_cal["min_lift_cal"] >= 4.5)], ["min_recall_cal", "min_lift_cal", "K"], [False, False, True])
    choose("mid_budget_balanced", policy_cal[(policy_cal["K"] <= 20000) & (policy_cal["min_lift_cal"] >= 3.0)], ["min_recall_cal", "min_lift_cal", "K"], [False, False, True])
    choose("rescue_specific", policy_cal[(policy_cal["rescue_fraction"] > 0) & (policy_cal["K"] <= 20000) & (policy_cal["min_lift_cal"] >= 3.0)], ["min_recall_cal", "min_lift_cal", "K"], [False, False, True])
    choose("component_aware", policy_cal[(policy_cal["K"] <= 20000) & (policy_cal["min_lift_cal"] >= 3.0)], ["min_component_recall_cal", "min_recall_cal", "min_lift_cal"], [False, False, False])
    choose("2020_protecting", policy_cal[(policy_cal["K"] <= 20000) & (policy_cal["min_lift_cal"] >= 3.0)], ["recall_2020", "recall_2019", "min_lift_cal"], [False, False, False])
    return pd.DataFrame(rows)


def reporting_for_selections(metric_df: pd.DataFrame, selections: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sel in selections.itertuples(index=False):
        model = str(sel.selected_policy)
        if not model:
            continue
        sub = metric_df[(metric_df["model"] == model) & (metric_df["K"] == int(sel.K)) & (metric_df["year"].isin(TEST_YEARS))]
        by = {int(r.year): r for r in sub.itertuples(index=False)}
        row = {"selected_rule": str(sel.rule), "selected_policy": model, "K": int(sel.K)}
        for year in TEST_YEARS:
            r = by.get(year)
            row[f"recall_{year}"] = float(getattr(r, "recall")) if r is not None else np.nan
            row[f"lift_{year}"] = float(getattr(r, "lift")) if r is not None else np.nan
            row[f"TP_{year}"] = int(getattr(r, "TP")) if r is not None else np.nan
            row[f"component_recall_{year}"] = float(getattr(r, "component_recall")) if r is not None and hasattr(r, "component_recall") else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def reference_comparison(policy_cal: pd.DataFrame) -> pd.DataFrame:
    refs = [
        ("previous_R7_P48_crop30_prior70_M20_K10000", 10_000, 0.4295, 5.50),
        ("previous_R7_P48_crop30_prior70_M20_K7500", 7_500, 0.3518, 6.01),
        ("previous_R7_P48_crop30_prior70_M20_K5000", 5_000, 0.2819, 7.22),
        ("baseline_listwise_rankavg_M20_K20000", 20_000, 0.557, 3.566),
        ("high_LightGBM_M60_K60000", 60_000, 0.799, 1.704),
    ]
    rows = []
    for name, k, ref_r, ref_l in refs:
        sub = policy_cal[policy_cal["K"] == int(k)].copy()
        if sub.empty:
            rows.append({"reference": name, "K": k, "reference_min_recall": ref_r, "reference_min_lift": ref_l, "best_policy": "", "best_min_recall": np.nan, "best_min_lift": np.nan, "beats_recall_with_lift_ok": False})
            continue
        b = sub.sort_values(["min_recall_cal", "min_lift_cal"], ascending=False).iloc[0]
        rows.append(
            {
                "reference": name,
                "K": k,
                "reference_min_recall": ref_r,
                "reference_min_lift": ref_l,
                "best_policy": b["model"],
                "best_min_recall": float(b["min_recall_cal"]),
                "best_min_lift": float(b["min_lift_cal"]),
                "beats_recall_with_lift_ok": bool(float(b["min_recall_cal"]) > ref_r and float(b["min_lift_cal"]) >= 0.95 * ref_l),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    if args.feature_root is None:
        args.feature_root = args.parent_root
    run_dir = args.out_root / timestamp_slug()
    for child in ["predictions", "eval", "component_eval", "candidate_scores", "candidate_pools"]:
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
            "crop_run": str(args.crop_run),
            "strong_tabular_run": str(args.strong_tabular_run),
            "git_commit": git_commit(),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "leakage_contract": "no training; 2019-2020 calibration selection; 2021-2022 reporting only",
        },
    )
    write_json(run_dir / "train_config.json", vars(args))
    print(f"Run directory: {run_dir}", flush=True)

    years = [*args.cal_years, *args.test_years]
    year_data = load_years(args.parent_root, years, allow_mismatch=args.allow_mismatch)
    sanity = []
    for year in years:
        yd = year_data[int(year)]
        positives = int(yd.labels.sum())
        sanity.append({"year": int(year), "n_cells": int(yd.row_index.shape[0]), "positives": positives, "expected_positives": EXPECTED_POSITIVES[int(year)], "match_ok": bool(yd.row_index.shape[0] == EXPECTED_R7_CELLS and positives == EXPECTED_POSITIVES[int(year)])})
    sanity_df = pd.DataFrame(sanity)
    sanity_df.to_csv(run_dir / "data_sanity.csv", index=False)
    if not bool(sanity_df["match_ok"].all()):
        raise RuntimeError("R7 data sanity failed")

    component_info = None
    component_summary = pd.DataFrame()
    if args.run_component_eval:
        ctx = build_grid_context(args.parent_root, year_data[2019].row_index)
        component_info, component_summary = label_components(year_data, ctx, years)
        component_summary.to_csv(run_dir / "component_eval" / "component_summary.csv", index=False)

    sources, source_manifest = discover_sources(args, run_dir, years)

    pools: dict[str, PoolBundle] = {}
    if not sources["baseline_listwise_rankavg"].usable:
        raise RuntimeError("baseline_listwise_rankavg is required for the core pool but is unavailable")
    if not sources["listwise_quick"].usable:
        warnings.append("listwise_quick unavailable; low prior pool skipped")
    if not sources["r7_sep_strong_gbdt_binary_hardmix_v2_cap5000_hw0p5"].usable:
        warnings.append("high LightGBM source unavailable; high rescue pool skipped")

    pools["core_baseline_listwise_m20000"] = pool_from_source(sources["baseline_listwise_rankavg"], "core_baseline_listwise_m20000", 20_000, years)
    if sources["listwise_quick"].usable:
        pools["low_listwise_m10000"] = pool_from_source(sources["listwise_quick"], "low_listwise_m10000", 10_000, years)

    rescue_source_names = [
        "r7_sep_strong_gbdt_binary_hardmix_v2_cap5000_hw0p5",
        "dense_convgru_unet",
        "dense_spatial_focal_unet",
        "dense_unet_policy_ensemble",
        "temporal_robust",
        "lowyear_selected",
        "tp_rescue_final_keep",
        "conservative_keep",
    ]
    for source_name in rescue_source_names:
        src = sources.get(source_name)
        if src is not None and src.usable:
            pools[f"rescue_{source_name}_m60000"] = pool_from_source(src, f"rescue_{source_name}_m60000", 60_000, years)
        elif src is not None:
            warnings.append(f"rescue source skipped: {source_name}: {src.notes}")

    if "rescue_r7_sep_strong_gbdt_binary_hardmix_v2_cap5000_hw0p5_m60000" in pools:
        pools["union_core_lgbm"] = union_pool(pools["core_baseline_listwise_m20000"], pools["rescue_r7_sep_strong_gbdt_binary_hardmix_v2_cap5000_hw0p5_m60000"], "union_core_lgbm", years)

    coverage = pd.concat([coverage_for_pool(p) for p in pools.values()], ignore_index=True)
    best_rescue_pool = select_best_rescue_source(coverage)
    if best_rescue_pool and best_rescue_pool in pools:
        pools["union_core_best_rescue"] = union_pool(pools["core_baseline_listwise_m20000"], pools[best_rescue_pool], "union_core_best_rescue", years)
        coverage = pd.concat([coverage, coverage_for_pool(pools["union_core_best_rescue"])], ignore_index=True)
    if "union_core_lgbm" in pools and "union_core_lgbm" not in set(coverage["pool"]):
        coverage = pd.concat([coverage, coverage_for_pool(pools["union_core_lgbm"])], ignore_index=True)

    pool_manifest = save_pool_csvs(run_dir, pools)
    coverage.to_csv(run_dir / "candidate_coverage_table.csv", index=False)

    overlaps = []
    core_pool = pools["core_baseline_listwise_m20000"]
    for name, pool in sorted(pools.items()):
        if name.startswith("rescue_"):
            overlaps.append(pool_overlap(core_pool, pool, year_data))
    overlap_df = pd.concat(overlaps, ignore_index=True) if overlaps else pd.DataFrame()
    overlap_df.to_csv(run_dir / "pool_overlap_table.csv", index=False)

    component_pool_rows = []
    if component_info is not None:
        for name, pool in sorted(pools.items()):
            for year in years:
                mask = pool_mask(pool, year_data, int(year))
                rec = selected_component_recall(mask, year_data[int(year)].labels.astype(bool), component_info[int(year)])
                component_pool_rows.append({"policy_name": name, "year": int(year), "K": int(mask.sum()), **rec})
    component_pool_df = pd.DataFrame(component_pool_rows)
    if not component_pool_df.empty:
        component_pool_df.to_csv(run_dir / "component_eval" / "pool_component_recall.csv", index=False)

    core_crop = load_existing_core_crop_scores(args, run_dir)
    core_scored = attach_crop_scores(source_score_frame(core_pool), core_crop, default_prior_only=False)
    scored_frames = {"core_baseline_listwise_m20000": core_scored}

    rescue_scored_by_pool: dict[str, pd.DataFrame] = {}
    for name, pool in sorted(pools.items()):
        if not name.startswith("rescue_"):
            continue
        crop_df = None
        if "r7_sep_strong_gbdt_binary_hardmix" in name:
            crop_df = crop_score_pool_if_possible(args, run_dir, pool, year_data, warnings)
        rescue_scored = attach_crop_scores(source_score_frame(pool), crop_df, default_prior_only=True)
        rescue_scored_by_pool[name] = rescue_scored
        if crop_df is not None:
            scored_frames[name] = rescue_scored

    if "union_core_lgbm" in pools and "rescue_r7_sep_strong_gbdt_binary_hardmix_v2_cap5000_hw0p5_m60000" in rescue_scored_by_pool:
        union_df = source_score_frame(pools["union_core_lgbm"])
        core_crop_cols = core_scored[["year", "row_id", "crop_score"]]
        rescue_crop_cols = rescue_scored_by_pool["rescue_r7_sep_strong_gbdt_binary_hardmix_v2_cap5000_hw0p5_m60000"][["year", "row_id", "crop_score"]]
        union_df = union_df.merge(core_crop_cols.rename(columns={"crop_score": "core_crop_score"}), on=["year", "row_id"], how="left")
        union_df = union_df.merge(rescue_crop_cols.rename(columns={"crop_score": "rescue_crop_score"}), on=["year", "row_id"], how="left")
        union_df["crop_score"] = union_df["core_crop_score"].fillna(union_df["rescue_crop_score"]).fillna(union_df["rank_score"])
        union_df = union_df.drop(columns=["core_crop_score", "rescue_crop_score"])
        scored_frames["union_core_lgbm"] = union_df

    plain_specs, plain_metrics = plain_fusion_predictions(run_dir=run_dir, scored_frames=scored_frames, year_data=year_data, fusion_weights=[float(v) for v in args.fusion_weights])
    plain_metrics.to_csv(run_dir / "plain_fusion_metrics_by_year_budget.csv", index=False)
    plain_cal = calibration_summary(plain_metrics, model_col="model", k_col="K")
    plain_cal.to_csv(run_dir / "plain_fusion_calibration_table.csv", index=False)

    pred_specs, policy_metrics, policy_component = build_rescue_policies(
        args=args,
        run_dir=run_dir,
        core_scored=core_scored,
        rescue_scored_by_pool=rescue_scored_by_pool,
        year_data=year_data,
        component_info=component_info,
    )
    policy_metrics.to_csv(run_dir / "rescue_policy_metrics_by_year.csv", index=False)
    policy_component.to_csv(run_dir / "component_recall_table.csv", index=False)
    policy_cal = calibration_summary(policy_metrics, model_col="model", k_col="K")
    policy_cal.to_csv(run_dir / "rescue_policy_table.csv", index=False)

    selections = select_policies(policy_cal) if not policy_cal.empty else pd.DataFrame()
    selections.to_csv(run_dir / "policy_selection.csv", index=False)
    reporting = reporting_for_selections(policy_metrics, selections) if not selections.empty else pd.DataFrame()
    reporting.to_csv(run_dir / "reporting_only_selected_policies.csv", index=False)
    refs = reference_comparison(policy_cal) if not policy_cal.empty else pd.DataFrame()
    refs.to_csv(run_dir / "reference_comparison.csv", index=False)

    # Prior-vs-crop deltas for any pool with crop scores.
    delta_rows = []
    if not plain_cal.empty:
        for pool in sorted(plain_cal["pool"].unique()):
            for k in sorted(plain_cal["K"].unique()):
                sub = plain_cal[(plain_cal["pool"] == pool) & (plain_cal["K"] == k)]
                prior = sub[sub["w_crop"] == 0.0]
                if prior.empty:
                    continue
                best = sub.sort_values(["min_recall_cal", "min_lift_cal"], ascending=False).iloc[0]
                p = prior.iloc[0]
                delta_rows.append(
                    {
                        "pool": pool,
                        "K": int(k),
                        "prior_min_recall": float(p["min_recall_cal"]),
                        "best_fusion_min_recall": float(best["min_recall_cal"]),
                        "delta_min_recall": float(best["min_recall_cal"] - p["min_recall_cal"]),
                        "prior_min_lift": float(p["min_lift_cal"]),
                        "best_fusion_min_lift": float(best["min_lift_cal"]),
                        "delta_min_lift": float(best["min_lift_cal"] - p["min_lift_cal"]),
                        "best_checkpoint": "P48_pairrank" if "crop" in str(best["model"]) or float(best["w_crop"]) > 0 else "prior",
                        "best_w_crop": float(best["w_crop"]),
                    }
                )
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(run_dir / "prior_vs_crop_improvement.csv", index=False)

    locked_cmd = "(not run)"
    if args.run_locked_eval:
        locked_cmd, _ = run_locked_eval(args, run_dir)

    (run_dir / "warnings.txt").write_text("\n".join(warnings) + ("\n" if warnings else ""), encoding="utf-8")

    print_table("Source discovery", source_manifest[["source_name", "usable", "path", "years_available", "score_column", "notes"]], args.max_print_rows)
    print_table("Candidate pool upper-bound coverage", coverage[["pool", "year", "pool_size", "positives", "TP_in_pool", "recall", "precision_lift"]], args.max_print_rows)
    print_table("Pool overlap table", overlap_df, args.max_print_rows)
    print_table("Plain fusion calibration table", plain_cal[["model", "pool", "w_crop", "K", "recall_2019", "recall_2020", "min_recall_cal", "lift_2019", "lift_2020", "min_lift_cal"]] if not plain_cal.empty else plain_cal, args.max_print_rows)
    print_table("Prior-vs-crop improvement/degradation", delta_df, args.max_print_rows)
    print_table("Rescue policy calibration table", policy_cal[["K", "rescue_fraction", "rescue_source", "core_rank_method", "rescue_rank_method", "recall_2019", "recall_2020", "min_recall_cal", "lift_2019", "lift_2020", "min_lift_cal", "component_recall_2019", "component_recall_2020", "min_component_recall_cal"]] if not policy_cal.empty and "component_recall_2019" in policy_cal.columns else policy_cal, args.max_print_rows)
    print_table("Candidate selections", selections, args.max_print_rows)
    print_table("REPORTING ONLY test table", reporting, args.max_print_rows)
    if not component_pool_df.empty:
        print_table("Component/event recall", pd.concat([component_pool_df, policy_component], ignore_index=True), args.max_print_rows)
    print_table("Reference comparison", refs, args.max_print_rows)
    print("\n=== Locked evaluator command ===", flush=True)
    print(locked_cmd, flush=True)
    print("\n=== Short diagnosis ===", flush=True)
    if not overlap_df.empty:
        cal_overlap = overlap_df[overlap_df["year"].isin(CAL_YEARS)]
        if not cal_overlap.empty:
            best_inc = cal_overlap.sort_values("incremental_recall_from_rescue_only", ascending=False).iloc[0]
            print(f"- Largest calibration rescue-only increment came from {best_inc.rescue_source} in {int(best_inc.year)}: {best_inc.incremental_recall_from_rescue_only:.4f} recall outside core.", flush=True)
    dense_usable = [s for s in ["dense_convgru_unet", "dense_spatial_focal_unet", "dense_unet_policy_ensemble"] if sources.get(s) and sources[s].usable]
    print(f"- Dense/hybrid usable for all four years: {', '.join(dense_usable) if dense_usable else 'none found'}", flush=True)
    if not delta_df.empty:
        best_delta = delta_df.sort_values(["delta_min_recall", "delta_min_lift"], ascending=False).iloc[0]
        print(f"- Best crop/prior delta among scored pools: {best_delta.pool} K={int(best_delta.K)} delta_min_recall={best_delta.delta_min_recall:.4f}, delta_min_lift={best_delta.delta_min_lift:.3f}.", flush=True)
    if not selections.empty and selections["selected_policy"].astype(bool).any():
        b = selections[selections["selected_policy"].astype(bool)].iloc[0]
        print(f"- First selected calibration policy: {b.rule} -> K={int(b.K)} rescue_fraction={float(b.rescue_fraction):.2f} min_recall={b.min_recall_cal:.4f} min_lift={b.min_lift_cal:.3f}.", flush=True)
    print("- 2021/2022 values above are reporting only and were not used for source or policy selection.", flush=True)
    print(f"\nRun directory: {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
