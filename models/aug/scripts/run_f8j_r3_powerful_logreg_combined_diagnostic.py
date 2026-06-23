#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import run_f8g_r6_tabular_monthly_history_specialist as f8g  # noqa: E402
import run_f8h_r6_high_recall_rescue_diagnostic as f8h  # noqa: E402
import plot_f8d_r5_r6_r7_split_combined_august_region_tinted as f8d_plot  # noqa: E402
import plot_f8b_strict_combined_august_2019_2022 as base_plot  # noqa: E402
from wildfire_pipeline.resource_utils import configure_runtime_environment, default_worker_count  # noqa: E402


DEFAULT_OUTPUT_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F8J_R3_powerful_logreg_combined_diagnostic")
DEFAULT_F8H_R6_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F8H_R6_high_recall_rescue_diagnostic")
DEFAULT_F8I_R4_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F8I_R4_powerful_logreg_combined_diagnostic")
YEARS = [2019, 2020, 2021, 2022]
REGION_ID = 3
REGION_NAME = "R3_central_south"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="F8J R3-only balanced-logistic monthly-history diagnostic and combined August plots.")
    parser.add_argument("--source-f4b-root", type=Path, default=f8g.DEFAULT_F4B_ROOT)
    parser.add_argument("--region-mask-path", type=Path, default=f8g.DEFAULT_F8D_MASK)
    parser.add_argument("--model-rd-root", type=Path, default=f8d_plot.DEFAULT_MODEL_RD_ROOT)
    parser.add_argument("--source-f7a-root", type=Path, default=f8d_plot.DEFAULT_F7A_ROOT)
    parser.add_argument("--f8h-r6-root", type=Path, default=DEFAULT_F8H_R6_ROOT)
    parser.add_argument("--f8i-r4-root", type=Path, default=DEFAULT_F8I_R4_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=352)
    parser.add_argument("--min-calibration-precision", type=float, default=0.01)
    parser.add_argument("--min-calibration-tp", type=int, default=1)
    return parser.parse_args(argv)


def render_year(path: Path, year: int, truth: np.ndarray, b4: np.ndarray, combined: np.ndarray, region: np.ndarray, land: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(22, 7), facecolor="white")
    fig.suptitle(f"Aug {year}", fontsize=24, fontweight="bold", y=0.98)
    f8d_plot.draw_region_panel(axs[0], truth, region, land, "Ground Truth", f8d_plot.TRUTH_RED)
    f8d_plot.draw_region_panel(axs[1], b4, region, land, "Original B4 Selected Policy", f8d_plot.ALERT_BLACK)
    f8d_plot.draw_region_panel(axs[2], combined, region, land, "F8J R3 Powerful Combined", f8d_plot.ALERT_BLACK)
    for ax in axs:
        f8d_plot.add_region_labels(ax)
    fig.legend(handles=f8d_plot.legend_handles(), loc="lower center", ncol=9, frameon=True, fontsize=8)
    fig.tight_layout(rect=[0.01, 0.08, 0.99, 0.92], w_pad=1.2)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def selected_alert_path(root: Path, region_id: int, year: int) -> Path:
    sub = "maps_calibration" if year in f8g.CALIBRATION_YEARS else "maps"
    return root / sub / f"f8b_r{region_id}_strict_selected_alerts_{year}.npy"


def load_region_alert(root: Path, region_id: int, year: int) -> np.ndarray:
    path = selected_alert_path(root, region_id, year)
    if not path.exists():
        raise FileNotFoundError(str(path))
    return np.load(path, allow_pickle=False).astype(np.uint8, copy=False)


def main(argv: list[str] | None = None) -> int:
    configure_runtime_environment()
    args = parse_args(argv)
    f8g.assert_output_isolated(args.output_root)
    paths = f8h.ensure_dirs(args.output_root)

    domain = f8g.safe_load_npy(f8g.f8a.d2h_map_dir(args.source_f4b_root, 2019, 8) / "d2h_domain_mask_block4_uint8.npy", np.uint8)
    region = f8g.safe_load_npy(args.region_mask_path, np.uint8)
    r3 = (domain > 0) & (region == REGION_ID)
    lon, lat = f8g.block_lon_lat(f8g.f8a.RAW_TARGET_PATH, domain.shape)
    cache = f8g.MapCache(args.source_f4b_root, domain.shape, r3)

    f8h.write_json(
        paths["audits"] / "no_test_selection_audit.json",
        {
            "ok": True,
            "diagnostic_only_not_for_promotion": True,
            "train_years": f8g.TRAIN_YEARS,
            "calibration_years": f8g.CALIBRATION_YEARS,
            "test_years_reporting_only": f8g.TEST_YEARS,
            "test_labels_used_inside_script_for_model_or_policy_selection": False,
            "note": "F8J uses the same planned R&D pattern as F8I: region-only monthly-history logistic diagnostic, not a promoted policy.",
        },
    )
    f8h.write_json(paths["audits"] / "production_isolation_audit.json", {"ok": True, "output_root": str(args.output_root), "production_roots_written": False})

    x_train, y_train, _, feature_names = f8g.build_matrix(cache, lon, lat, domain, r3, f8g.TRAIN_YEARS)
    x_cal, y_cal, cal_years, _ = f8g.build_matrix(cache, lon, lat, domain, r3, f8g.CALIBRATION_YEARS)
    x_plot, y_plot, plot_years, _ = f8g.build_matrix(cache, lon, lat, domain, r3, YEARS)
    train_median = np.median(x_train, axis=0)
    train_iqr = np.percentile(x_train, 75, axis=0) - np.percentile(x_train, 25, axis=0)
    train_scale = np.where(train_iqr > 1e-6, train_iqr, np.std(x_train, axis=0) + 1e-6)
    (x_train_s, x_cal_s, x_plot_s), kept = f8h.robust_scale(x_train, x_cal, x_plot)
    kept_feature_names = [name for name, keep in zip(feature_names, kept) if bool(keep)]

    model = LogisticRegression(class_weight="balanced", max_iter=3000, n_jobs=default_worker_count("cpu"), random_state=int(args.seed))
    model.fit(x_train_s, y_train)
    cal_score = model.predict_proba(x_cal_s)[:, 1].astype(np.float32)
    plot_score = model.predict_proba(x_plot_s)[:, 1].astype(np.float32)

    scores_by_year = {year: cal_score[cal_years == year] for year in f8g.CALIBRATION_YEARS}
    labels_by_year = {year: y_cal[cal_years == year] for year in f8g.CALIBRATION_YEARS}
    selected_policy, policy_grid = f8g.select_policy(
        scores_by_year,
        labels_by_year,
        min_precision=float(args.min_calibration_precision),
        min_tp=int(args.min_calibration_tp),
    )
    selected_policy.update({"region_id": REGION_ID, "region_name": REGION_NAME, "selection_split": "calibration_2019_2020_only"})
    policy_grid.to_csv(paths["metrics"] / "f8b_r3_strict_model_only_policy_grid_calibration.csv", index=False)
    pd.DataFrame([selected_policy]).to_csv(paths["metrics"] / "f8b_r3_strict_selected_model_only_policy_calibration.csv", index=False)
    joblib.dump(
        {
            "model": model,
            "model_family": "LogisticRegression",
            "region_id": REGION_ID,
            "region_name": REGION_NAME,
            "seed": int(args.seed),
            "feature_names": list(feature_names),
            "kept_feature_names": kept_feature_names,
            "kept_mask": kept.astype(bool),
            "scaler_median": train_median[kept].astype(np.float32),
            "scaler_scale": train_scale[kept].astype(np.float32),
            "selected_policy": dict(selected_policy),
            "train_years": list(f8g.TRAIN_YEARS),
            "calibration_years": list(f8g.CALIBRATION_YEARS),
            "test_years_reporting_only": list(f8g.TEST_YEARS),
        },
        paths["models"] / "f8j_r3_logreg_model_bundle.joblib",
    )

    coef = np.abs(model.coef_[0]).astype(float)
    pd.DataFrame({"feature": kept_feature_names, "abs_coefficient": coef}).sort_values("abs_coefficient", ascending=False).to_csv(
        paths["metrics"] / "f8j_r3_logreg_feature_importance.csv",
        index=False,
    )

    score_maps: dict[int, np.ndarray] = {}
    alert_maps: dict[int, np.ndarray] = {}
    for year in YEARS:
        score_map = np.zeros(domain.shape, dtype=np.float32)
        vals = plot_score[plot_years == year]
        score_map[r3] = vals
        alert = f8g.apply_policy(score_map, r3, selected_policy)
        score_maps[year] = score_map
        alert_maps[year] = alert
        sub = paths["maps_calibration"] if year in f8g.CALIBRATION_YEARS else paths["maps"]
        np.save(sub / f"f8b_r3_strict_probability_{year}.npy", score_map)
        np.save(sub / f"f8b_r3_strict_selected_alerts_{year}.npy", alert)

    r3_rows: list[dict[str, Any]] = []
    for label, fn in [
        ("Original_B4_R3", lambda year: cache.b4_alert(year)),
        ("F8J_R3_logreg_powerful", lambda year: alert_maps[year]),
    ]:
        test_rows = []
        for year in YEARS:
            row = f8h.metrics(label, year, fn(year), cache.label(year), r3)
            r3_rows.append(row)
            if year in f8g.TEST_YEARS:
                test_rows.append(row)
        r3_rows.append(f8h.aggregate(label + "_test_2021_2022", test_rows))
    pd.DataFrame(r3_rows).to_csv(paths["metrics"] / "f8j_r3_b4_vs_powerful_metrics_2019_2022.csv", index=False)

    land, land_audit = f8h.load_land_mask(args.source_f4b_root, domain, paths["audits"])
    np.save(paths["maps"] / "f8j_reference_region_id_uint8.npy", region.astype(np.uint8, copy=False))
    np.save(paths["maps"] / "f8j_reference_land_mask_uint8.npy", land.astype(np.uint8))
    ref = paths["contact_sheets"] / "f8j_r3_powerful_region_reference_map.png"
    f8d_plot.render_region_reference(ref, region, land)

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
            if rid == 3:
                alert = alert_maps[year]
                root = args.output_root
                policy_type = str(selected_policy["policy_type"])
            elif rid == 4:
                alert = load_region_alert(args.f8i_r4_root, 4, year)
                root = args.f8i_r4_root
                policy_type = "f8i_r4_powerful_threshold"
            elif rid == 6:
                alert = load_region_alert(args.f8h_r6_root, 6, year)
                root = args.f8h_r6_root
                policy_type = "f8h_r6_rescue_fixed_top100"
            else:
                root = f8d_plot.expert_root(args.model_rd_root, rid)
                policy = f8d_plot.load_policy(root, rid)
                score = f8d_plot.load_probability(root, rid, year)
                alert = base_plot.apply_model_only_policy(score, allowed, policy)
                policy_type = str(policy["policy_type"])
            combined[(alert > 0) & allowed] = 1
            combined_rows.append(
                {
                    "season_year": year,
                    "region_id": rid,
                    "region_name": f8d_plot.REGION_LABELS[rid],
                    "expert_root": str(root),
                    "policy_type": policy_type,
                    **f8h.metrics(f"F8J_combined_R{rid}", year, alert, truth, allowed),
                }
            )
        np.save(paths["maps"] / f"f8j_r3_powerful_r1_r7_combined_aug_selected_alerts_{year}.npy", combined)
        combined_rows.append(f8h.metrics("Original_B4_Aug", year, b4, truth, model_domain))
        combined_rows.append(f8h.metrics("F8J_R3_powerful_R1_R7_combined_Aug", year, combined, truth, model_domain))
        out = paths["per_year"] / f"f8j_r3_powerful_aug_{year}_ground_truth_b4_combined.png"
        render_year(out, year, truth, b4, combined, region, land)
        per_year_paths.append(out)

    contact = paths["contact_sheets"] / "f8j_r3_powerful_aug_2019_2022_ground_truth_b4_combined_contact_sheet.png"
    f8d_plot.render_contact_sheet(contact, per_year_paths)
    pd.DataFrame(combined_rows).to_csv(paths["metrics"] / "f8j_r3_powerful_metrics_by_year_region_and_aug.csv", index=False)

    f8h.write_json(
        paths["audits"] / "f8j_r3_powerful_diagnostic_audit.json",
        {
            "ok": True,
            "diagnostic_only_not_for_promotion": True,
            "r3_training_domain": "R3 pixels only",
            "selected_policy": selected_policy,
            "train_rows": int(x_train.shape[0]),
            "train_positives": int(y_train.sum()),
            "calibration_rows": int(x_cal.shape[0]),
            "calibration_positives": int(y_cal.sum()),
            "test_labels_used_inside_script_for_model_or_policy_selection": False,
            "uses_f8i_r4_and_f8h_r6_in_combined_plots": True,
            **land_audit,
        },
    )
    f8h.write_json(paths["configs"] / "feature_manifest.json", {"feature_names": feature_names, "kept_feature_names": kept_feature_names, "r3_blocks": int(r3.sum()), "monthly_history_window": cache.history.window_info})

    report = paths["docs"] / "f8j_r3_powerful_logreg_report.md"
    report.write_text(
        "\n".join(
            [
                "# F8J R3 Powerful LogReg Diagnostic",
                "",
                f"output_root: {args.output_root}",
                f"selected_policy: {selected_policy}",
                f"contact_sheet: {contact}",
                "",
                "recommendation: diagnostic_only_review_r3_powerful_model",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print("F8J R3 powerful logreg diagnostic completed successfully: yes")
    print(f"Output root: {args.output_root}")
    print(f"Selected policy: {selected_policy}")
    print(f"Contact sheet: {contact}")
    print(pd.DataFrame(r3_rows).to_string(index=False))
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
