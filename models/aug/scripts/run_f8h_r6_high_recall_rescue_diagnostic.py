#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import run_f8g_r6_tabular_monthly_history_specialist as f8g  # noqa: E402
import plot_f8d_r5_r6_r7_split_combined_august_region_tinted as f8d_plot  # noqa: E402
import plot_f8b_strict_combined_august_2019_2022 as base_plot  # noqa: E402
from wildfire_pipeline.resource_utils import configure_runtime_environment, default_worker_count  # noqa: E402


DEFAULT_OUTPUT_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F8H_R6_high_recall_rescue_diagnostic")
YEARS = [2019, 2020, 2021, 2022]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="F8H R6-only high-recall diagnostic rescue and combined August plots.")
    parser.add_argument("--source-f4b-root", type=Path, default=f8g.DEFAULT_F4B_ROOT)
    parser.add_argument("--region-mask-path", type=Path, default=f8g.DEFAULT_F8D_MASK)
    parser.add_argument("--model-rd-root", type=Path, default=f8d_plot.DEFAULT_MODEL_RD_ROOT)
    parser.add_argument("--source-f7a-root", type=Path, default=f8d_plot.DEFAULT_F7A_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--fixed-top-k", type=int, default=100)
    parser.add_argument("--seed", type=int, default=52)
    return parser.parse_args(argv)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dirs(root: Path) -> dict[str, Path]:
    names = ["audits", "configs", "models", "maps", "maps_calibration", "metrics", "docs", "per_year", "contact_sheets"]
    paths = {"root": root, **{name: root / name for name in names}}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def robust_scale(train: np.ndarray, *others: np.ndarray) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    med = np.median(train, axis=0)
    iqr = np.percentile(train, 75, axis=0) - np.percentile(train, 25, axis=0)
    scale = np.where(iqr > 1e-6, iqr, np.std(train, axis=0) + 1e-6)
    keep = scale > 1e-6
    out = [(arr[:, keep] - med[keep]) / scale[keep] for arr in (train, *others)]
    return tuple(out), keep


def topk_bool(score: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros(score.shape, dtype=bool)
    if score.size == 0 or k <= 0:
        return out
    kk = min(int(k), int(score.size))
    idx = np.argpartition(score, -kk)[-kk:]
    out[idx] = True
    return out


def metrics(label: str, year: int | str, alert: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    pred = (alert > 0) & mask
    actual = (truth > 0) & mask
    tp = int((pred & actual).sum(dtype=np.uint64))
    fp = int((pred & ~actual).sum(dtype=np.uint64))
    fn = int((~pred & actual).sum(dtype=np.uint64))
    alerts = int(pred.sum(dtype=np.uint64))
    positives = int(actual.sum(dtype=np.uint64))
    precision = tp / alerts if alerts else 0.0
    recall = tp / positives if positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "policy_label": label,
        "season_year": year,
        "alerts": alerts,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "positives": positives,
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "full_domain_recall": recall,
    }


def aggregate(label: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(int(r["TP"]) for r in rows)
    fp = sum(int(r["FP"]) for r in rows)
    fn = sum(int(r["FN"]) for r in rows)
    alerts = sum(int(r["alerts"]) for r in rows)
    positives = sum(int(r["positives"]) for r in rows)
    precision = tp / alerts if alerts else 0.0
    recall = tp / positives if positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "policy_label": label,
        "season_year": "aggregate",
        "alerts": alerts,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "positives": positives,
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "full_domain_recall": recall,
    }


def load_land_mask(f4b_root: Path, domain: np.ndarray, audits_dir: Path) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        land = base_plot.natural_earth_australia_land_mask(
            f8g.f8a.RAW_TARGET_PATH,
            domain.shape,
            audits_dir / "natural_earth_50m_admin_0_countries.geojson",
        )
        return land, {"land_source": "natural_earth_50m_admin_0_australia", "land_error": None}
    except Exception as exc:
        return base_plot.australia_polygon_land_mask(f8g.f8a.RAW_TARGET_PATH, domain.shape), {
            "land_source": "manual_australia_mainland_tasmania_polygon_fallback",
            "land_error": repr(exc),
        }


def render_year(path: Path, year: int, truth: np.ndarray, b4: np.ndarray, combined: np.ndarray, region: np.ndarray, land: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(22, 7), facecolor="white")
    fig.suptitle(f"Aug {year}", fontsize=24, fontweight="bold", y=0.98)
    f8d_plot.draw_region_panel(axs[0], truth, region, land, "Ground Truth", f8d_plot.TRUTH_RED)
    f8d_plot.draw_region_panel(axs[1], b4, region, land, "Original B4 Selected Policy", f8d_plot.ALERT_BLACK)
    f8d_plot.draw_region_panel(axs[2], combined, region, land, "F8H R6 Rescue Combined", f8d_plot.ALERT_BLACK)
    for ax in axs:
        f8d_plot.add_region_labels(ax)
    fig.legend(handles=f8d_plot.legend_handles(), loc="lower center", ncol=9, frameon=True, fontsize=8)
    fig.tight_layout(rect=[0.01, 0.08, 0.99, 0.92], w_pad=1.2)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    configure_runtime_environment()
    args = parse_args(argv)
    f8g.assert_output_isolated(args.output_root)
    paths = ensure_dirs(args.output_root)

    domain = f8g.safe_load_npy(f8g.f8a.d2h_map_dir(args.source_f4b_root, 2019, 8) / "d2h_domain_mask_block4_uint8.npy", np.uint8)
    region = f8g.safe_load_npy(args.region_mask_path, np.uint8)
    r6 = (domain > 0) & (region == 6)
    lon, lat = f8g.block_lon_lat(f8g.f8a.RAW_TARGET_PATH, domain.shape)
    cache = f8g.MapCache(args.source_f4b_root, domain.shape, r6)

    x_train, y_train, _, feature_names = f8g.build_matrix(cache, lon, lat, domain, r6, f8g.TRAIN_YEARS)
    x_cal, y_cal, cal_years, _ = f8g.build_matrix(cache, lon, lat, domain, r6, f8g.CALIBRATION_YEARS)
    x_plot, y_plot, plot_years, _ = f8g.build_matrix(cache, lon, lat, domain, r6, YEARS)
    train_median = np.median(x_train, axis=0)
    train_iqr = np.percentile(x_train, 75, axis=0) - np.percentile(x_train, 25, axis=0)
    train_scale = np.where(train_iqr > 1e-6, train_iqr, np.std(x_train, axis=0) + 1e-6)
    (x_train_s, x_cal_s, x_plot_s), kept_features = robust_scale(x_train, x_cal, x_plot)
    feature_names_kept = [name for name, keep in zip(feature_names, kept_features) if bool(keep)]

    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=5,
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        random_state=int(args.seed),
        n_jobs=default_worker_count("cpu"),
    )
    model.fit(x_train_s, y_train)
    cal_score = model.predict_proba(x_cal_s)[:, 1].astype(np.float32)
    plot_score = model.predict_proba(x_plot_s)[:, 1].astype(np.float32)

    cal_scores_by_year = {year: cal_score[cal_years == year] for year in f8g.CALIBRATION_YEARS}
    cal_labels_by_year = {year: y_cal[cal_years == year] for year in f8g.CALIBRATION_YEARS}
    cal_selected, cal_grid = f8g.select_policy(cal_scores_by_year, cal_labels_by_year, 0.01, 1)
    cal_grid.to_csv(paths["metrics"] / "f8h_r6_rf_policy_grid_calibration.csv", index=False)

    fixed_policy = {
        "policy_type": "fixed_top_k_diagnostic",
        "threshold": np.nan,
        "top_k": int(args.fixed_top_k),
        "region_id": 6,
        "region_name": f8g.REGION_NAME,
        "selection_split": "diagnostic_fixed_budget_not_for_promotion",
    }
    pd.DataFrame([{**fixed_policy, "calibration_safe_selected_policy": cal_selected}]).to_csv(
        paths["metrics"] / "f8b_r6_strict_selected_model_only_policy_calibration.csv",
        index=False,
    )
    joblib.dump(
        {
            "model": model,
            "model_family": "RandomForestClassifier",
            "region_id": 6,
            "region_name": f8g.REGION_NAME,
            "seed": int(args.seed),
            "feature_names": list(feature_names),
            "kept_feature_names": feature_names_kept,
            "kept_mask": kept_features.astype(bool),
            "scaler_median": train_median[kept_features].astype(np.float32),
            "scaler_scale": train_scale[kept_features].astype(np.float32),
            "selected_policy": dict(fixed_policy),
            "calibration_safe_selected_policy": cal_selected,
            "train_years": list(f8g.TRAIN_YEARS),
            "calibration_years": list(f8g.CALIBRATION_YEARS),
            "test_years_reporting_only": list(f8g.TEST_YEARS),
        },
        paths["models"] / "f8h_r6_random_forest_model_bundle.joblib",
    )

    score_maps: dict[int, np.ndarray] = {}
    alert_maps: dict[int, np.ndarray] = {}
    for year in YEARS:
        score_map = np.zeros(domain.shape, dtype=np.float32)
        vals = plot_score[plot_years == year]
        score_map[r6] = vals
        alert = np.zeros(domain.shape, dtype=np.uint8)
        alert[r6] = topk_bool(vals, args.fixed_top_k).astype(np.uint8)
        score_maps[year] = score_map
        alert_maps[year] = alert
        sub = paths["maps_calibration"] if year in f8g.CALIBRATION_YEARS else paths["maps"]
        np.save(sub / f"f8b_r6_strict_probability_{year}.npy", score_map)
        np.save(sub / f"f8b_r6_strict_selected_alerts_{year}.npy", alert)

    r6_rows = []
    for label, fn in [
        ("Original_B4_R6", lambda year: cache.b4_alert(year)),
        ("F8H_R6_RF_fixed_top100", lambda year: alert_maps[year]),
    ]:
        split_rows = []
        for year in YEARS:
            row = metrics(label, year, fn(year), cache.label(year), r6)
            r6_rows.append(row)
            if year in f8g.TEST_YEARS:
                split_rows.append(row)
        r6_rows.append(aggregate(label + "_test_2021_2022", split_rows))
    pd.DataFrame(r6_rows).to_csv(paths["metrics"] / "f8h_r6_b4_vs_rescue_metrics_2019_2022.csv", index=False)
    pd.DataFrame({"feature": feature_names_kept, "importance": model.feature_importances_}).sort_values(
        "importance",
        ascending=False,
    ).to_csv(paths["metrics"] / "f8h_r6_rf_feature_importance.csv", index=False)

    land, land_audit = load_land_mask(args.source_f4b_root, domain, paths["audits"])
    np.save(paths["maps"] / "f8h_reference_region_id_uint8.npy", region.astype(np.uint8, copy=False))
    np.save(paths["maps"] / "f8h_reference_land_mask_uint8.npy", land.astype(np.uint8))

    model_domain = domain > 0
    cache_args = argparse.Namespace(source_f4b_root=args.source_f4b_root, source_f7a_root=args.source_f7a_root, sequence_length=6)
    dense_cache = f8g.f8a.DenseMapCache(cache_args, f8g.f8a.make_paths(args.output_root), domain, region)
    combined_rows: list[dict[str, Any]] = []
    per_year_paths: list[Path] = []
    for year in YEARS:
        truth = dense_cache.label(year, 8).astype(np.uint8)
        b4 = dense_cache.b4_alert(year, 8).astype(np.uint8)
        combined = np.zeros(domain.shape, dtype=np.uint8)
        for rid in range(1, 8):
            allowed = model_domain & (region == rid)
            if rid == 6:
                alert = alert_maps[year]
                root = args.output_root
                policy_type = fixed_policy["policy_type"]
            else:
                root = f8d_plot.expert_root(args.model_rd_root, rid)
                try:
                    policy = f8d_plot.load_policy(root, rid)
                    score = f8d_plot.load_probability(root, rid, year)
                    alert = base_plot.apply_model_only_policy(score, allowed, policy)
                    policy_type = str(policy["policy_type"])
                except FileNotFoundError:
                    alert = b4
                    policy_type = "original_b4_fallback_missing_intermediate_source"
            combined[(alert > 0) & allowed] = 1
            combined_rows.append(
                {
                    "season_year": year,
                    "region_id": rid,
                    "region_name": f8d_plot.REGION_LABELS[rid],
                    "expert_root": str(root),
                    "policy_type": policy_type,
                    **metrics(f"F8H_combined_R{rid}", year, alert, truth, allowed),
                }
            )
        np.save(paths["maps"] / f"f8h_r6_rescue_r1_r7_combined_aug_selected_alerts_{year}.npy", combined)
        combined_rows.append(metrics("Original_B4_Aug", year, b4, truth, model_domain))
        combined_rows.append(metrics("F8H_R6_rescue_R1_R7_combined_Aug", year, combined, truth, model_domain))
        out = paths["per_year"] / f"f8h_r6_rescue_aug_{year}_ground_truth_b4_combined.png"
        render_year(out, year, truth, b4, combined, region, land)
        per_year_paths.append(out)

    contact = paths["contact_sheets"] / "f8h_r6_rescue_aug_2019_2022_ground_truth_b4_combined_contact_sheet.png"
    f8d_plot.render_contact_sheet(contact, per_year_paths)
    ref = paths["contact_sheets"] / "f8h_r6_rescue_region_reference_map.png"
    f8d_plot.render_region_reference(ref, region, land)
    pd.DataFrame(combined_rows).to_csv(paths["metrics"] / "f8h_r6_rescue_metrics_by_year_region_and_aug.csv", index=False)

    audit = {
        "ok": True,
        "created_at_utc": utc_now(),
        "diagnostic_only_not_for_promotion": True,
        "r6_model_training_domain": "R6 pixels only",
        "train_years": f8g.TRAIN_YEARS,
        "calibration_years": f8g.CALIBRATION_YEARS,
        "test_years_reporting_only": f8g.TEST_YEARS,
        "calibration_safe_selected_policy": cal_selected,
        "applied_visual_review_policy": fixed_policy,
        "test_labels_used_inside_script_for_training_or_scoring": False,
        "note": "Fixed top-k rescue budget is for visual diagnostic review and should not be promoted without a calibration-safe selection rule.",
        **land_audit,
    }
    write_json(paths["audits"] / "f8h_r6_rescue_diagnostic_audit.json", audit)
    write_json(paths["audits"] / "production_isolation_audit.json", {"ok": True, "output_root": str(args.output_root), "production_roots_written": False})
    write_json(paths["configs"] / "feature_manifest.json", {"feature_names": feature_names, "kept_feature_names": feature_names_kept, "r6_blocks": int(r6.sum()), "monthly_history_window": cache.history.window_info})

    report = paths["docs"] / "f8h_r6_high_recall_rescue_report.md"
    report.write_text(
        "\n".join(
            [
                "# F8H R6 High-Recall Rescue Diagnostic",
                "",
                f"output_root: {args.output_root}",
                f"fixed_top_k: {args.fixed_top_k}",
                f"contact_sheet: {contact}",
                "",
                "recommendation: diagnostic_only_do_not_promote",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print("F8H R6 high-recall rescue diagnostic completed successfully: yes")
    print(f"Output root: {args.output_root}")
    print(f"Contact sheet: {contact}")
    print(pd.DataFrame(r6_rows).to_string(index=False))
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
