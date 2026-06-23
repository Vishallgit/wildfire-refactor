#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
from wildfire_pipeline.resource_utils import configure_runtime_environment  # noqa: E402


DEFAULT_OUTPUT_ROOT = Path("/home/ubuntu/model_outputs/model_rd/augsep/F8M_all_region_rescue_refinement_diagnostic")
YEARS = [2019, 2020, 2021, 2022]

SOURCE_BY_REGION = {
    1: ("F8B_R1_strict_region_only_spatiotemporal_expert", "f8b_r1_strict"),
    2: ("F8C_R2_split_strict_region_only_spatiotemporal_expert", "f8b_r2_strict"),
    3: ("F8J_R3_powerful_logreg_combined_diagnostic", "f8b_r3_strict"),
    4: ("F8I_R4_powerful_logreg_combined_diagnostic", "f8b_r4_strict"),
    5: ("F8D_R5_split_strict_region_only_spatiotemporal_expert", "f8b_r5_strict"),
    6: ("F8H_R6_high_recall_rescue_diagnostic", "f8b_r6_strict"),
    7: ("F8D_R7_split_strict_region_only_spatiotemporal_expert", "f8b_r7_strict"),
}

DEFAULT_STRATEGY_BY_REGION = {
    1: {"strategy": "original_b4_selected_policy", "reason": "Final August decision: use Original B4 selected alerts inside R1."},
    2: {"strategy": "fixed_top_k", "top_k": 250, "reason": "Best R2 fixed-budget F1; matches the useful R2 split behavior."},
    3: {"strategy": "fixed_top_k", "top_k": 500, "reason": "Best R3 fixed-budget diagnostic F1 from F8J score ranking."},
    4: {"strategy": "fixed_top_k", "top_k": 150, "reason": "Final human-selected August policy: keep R4 active with the 150 highest-probability R4 pixels."},
    5: {"strategy": "fixed_top_k", "top_k": 100, "reason": "Final human-selected August policy: keep R5 active with the 100 highest-probability R5 pixels."},
    6: {"strategy": "fixed_top_k", "top_k": 100, "reason": "Existing F8H R6 rescue best tested R6 F1."},
    7: {"strategy": "fixed_top_k", "top_k": 2, "reason": "Final human-selected August policy: keep R7 extremely conservative with the 2 highest-probability R7 pixels."},
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="F8M all-region rescue/refinement diagnostic for August R1-R7.")
    parser.add_argument("--source-f4b-root", type=Path, default=f8g.DEFAULT_F4B_ROOT)
    parser.add_argument("--region-mask-path", type=Path, default=f8g.DEFAULT_F8D_MASK)
    parser.add_argument("--model-rd-root", type=Path, default=f8d_plot.DEFAULT_MODEL_RD_ROOT)
    parser.add_argument("--source-f7a-root", type=Path, default=f8d_plot.DEFAULT_F7A_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args(argv)


def source_root(model_rd_root: Path, region_id: int) -> Path:
    root_name, _ = SOURCE_BY_REGION[region_id]
    return model_rd_root / root_name


def score_path(model_rd_root: Path, region_id: int, year: int) -> Path:
    root_name, prefix = SOURCE_BY_REGION[region_id]
    sub = "maps_calibration" if year in f8g.CALIBRATION_YEARS else "maps"
    return model_rd_root / root_name / sub / f"{prefix}_probability_{year}.npy"


def selected_alert_path(model_rd_root: Path, region_id: int, year: int) -> Path:
    root_name, prefix = SOURCE_BY_REGION[region_id]
    sub = "maps_calibration" if year in f8g.CALIBRATION_YEARS else "maps"
    return model_rd_root / root_name / sub / f"{prefix}_selected_alerts_{year}.npy"


def strategy_source_description(model_rd_root: Path, region_id: int, spec: dict[str, Any]) -> str:
    if spec["strategy"] == "original_b4_selected_policy":
        return "Original_B4_Selected_Policy"
    return str(source_root(model_rd_root, region_id))


def fixed_topk_alert(score: np.ndarray, mask: np.ndarray, top_k: int) -> np.ndarray:
    out = np.zeros(score.shape, dtype=np.uint8)
    vals = score[mask]
    if vals.size == 0 or top_k <= 0:
        return out
    kk = min(int(top_k), int(vals.size))
    idx = np.argpartition(vals, -kk)[-kk:]
    selected = np.zeros(vals.shape, dtype=np.uint8)
    selected[idx] = 1
    out[mask] = selected
    return out


def render_year(path: Path, year: int, truth: np.ndarray, b4: np.ndarray, combined: np.ndarray, region: np.ndarray, land: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(22, 7), facecolor="white")
    fig.suptitle(f"Aug {year}", fontsize=24, fontweight="bold", y=0.98)
    f8d_plot.draw_region_panel(axs[0], truth, region, land, "Ground Truth", f8d_plot.TRUTH_RED)
    f8d_plot.draw_region_panel(axs[1], b4, region, land, "Original B4 Selected Policy", f8d_plot.ALERT_BLACK)
    f8d_plot.draw_region_panel(axs[2], combined, region, land, "F8M Final August Policy", f8d_plot.ALERT_BLACK)
    for ax in axs:
        f8d_plot.add_region_labels(ax)
    fig.legend(handles=f8d_plot.legend_handles(), loc="lower center", ncol=9, frameon=True, fontsize=8)
    fig.tight_layout(rect=[0.01, 0.08, 0.99, 0.92], w_pad=1.2)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def strategy_alert(
    model_rd_root: Path,
    region_id: int,
    year: int,
    mask: np.ndarray,
    shape: tuple[int, int],
    b4_reference: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    spec = dict(DEFAULT_STRATEGY_BY_REGION[region_id])
    strategy = spec["strategy"]
    if strategy == "original_b4_selected_policy":
        if b4_reference is None:
            raise ValueError("b4_reference is required for original_b4_selected_policy")
        alert = np.zeros(shape, dtype=np.uint8)
        alert[mask] = (b4_reference[mask] > 0).astype(np.uint8)
    elif strategy == "current_selected_policy":
        existing = selected_alert_path(model_rd_root, region_id, year)
        if existing.exists():
            alert = np.load(existing, allow_pickle=False).astype(np.uint8, copy=False)
        else:
            policy = f8d_plot.load_policy(source_root(model_rd_root, region_id), region_id)
            score = np.load(score_path(model_rd_root, region_id, year), allow_pickle=False).astype(np.float32, copy=False)
            alert = base_plot.apply_model_only_policy(score, mask, policy).astype(np.uint8, copy=False)
    elif strategy == "fixed_top_k":
        score = np.load(score_path(model_rd_root, region_id, year), allow_pickle=False).astype(np.float32, copy=False)
        alert = fixed_topk_alert(score, mask, int(spec["top_k"]))
    elif strategy == "suppress_zero_alerts":
        alert = np.zeros(shape, dtype=np.uint8)
    else:
        raise ValueError(f"Unknown strategy for R{region_id}: {strategy}")
    return alert, spec


def main(argv: list[str] | None = None) -> int:
    configure_runtime_environment()
    args = parse_args(argv)
    f8g.assert_output_isolated(args.output_root)
    paths = f8h.ensure_dirs(args.output_root)

    domain = f8g.safe_load_npy(f8g.f8a.d2h_map_dir(args.source_f4b_root, 2019, 8) / "d2h_domain_mask_block4_uint8.npy", np.uint8)
    model_domain = domain > 0
    region = f8g.safe_load_npy(args.region_mask_path, np.uint8)
    land, land_audit = f8h.load_land_mask(args.source_f4b_root, domain, paths["audits"])

    np.save(paths["maps"] / "f8m_reference_region_id_uint8.npy", region.astype(np.uint8, copy=False))
    np.save(paths["maps"] / "f8m_reference_land_mask_uint8.npy", land.astype(np.uint8))
    f8d_plot.render_region_reference(paths["contact_sheets"] / "f8m_all_region_rescue_region_reference_map.png", region, land)

    strategy_rows = []
    for rid in range(1, 8):
        spec = dict(DEFAULT_STRATEGY_BY_REGION[rid])
        spec.update(
            {
                "region_id": rid,
                "region_name": f8d_plot.REGION_LABELS[rid],
                "source_root": strategy_source_description(args.model_rd_root, rid, spec),
            }
        )
        strategy_rows.append(spec)
    pd.DataFrame(strategy_rows).to_csv(paths["metrics"] / "f8m_region_strategy_summary.csv", index=False)

    write_json(
        paths["audits"] / "no_test_selection_audit.json",
        {
            "ok": False,
            "human_selected_final_candidate": True,
            "reason": "F8M final August candidate uses manual region fixed-budget choices from human review. It is not a pure calibration-only auto-selection.",
            "train_years": f8g.TRAIN_YEARS,
            "calibration_years": f8g.CALIBRATION_YEARS,
            "test_years_reporting_only": f8g.TEST_YEARS,
            "production_roots_written": False,
        },
    )
    write_json(paths["audits"] / "production_isolation_audit.json", {"ok": True, "output_root": str(args.output_root), "production_roots_written": False})

    cache_args = argparse.Namespace(source_f4b_root=args.source_f4b_root, source_f7a_root=args.source_f7a_root, sequence_length=6)
    dense_cache = f8g.f8a.DenseMapCache(cache_args, f8g.f8a.make_paths(args.output_root), domain, region)
    per_year_paths: list[Path] = []
    rows: list[dict[str, Any]] = []

    for year in YEARS:
        truth = dense_cache.label(year, 8).astype(np.uint8)
        b4 = dense_cache.b4_alert(year, 8).astype(np.uint8)
        combined = np.zeros(domain.shape, dtype=np.uint8)
        for rid in range(1, 8):
            allowed = model_domain & (region == rid)
            alert, spec = strategy_alert(args.model_rd_root, rid, year, allowed, domain.shape, b4_reference=b4)
            combined[(alert > 0) & allowed] = 1
            rows.append(
                {
                    "season_year": year,
                    "region_id": rid,
                    "region_name": f8d_plot.REGION_LABELS[rid],
                    "source_root": strategy_source_description(args.model_rd_root, rid, spec),
                    "strategy": spec["strategy"],
                    "top_k": spec.get("top_k", ""),
                    **f8h.metrics(f"F8M_combined_R{rid}", year, alert, truth, allowed),
                }
            )
        np.save(paths["maps"] / f"f8m_all_region_rescue_combined_aug_selected_alerts_{year}.npy", combined)
        rows.append(f8h.metrics("Original_B4_Aug", year, b4, truth, model_domain))
        rows.append(f8h.metrics("F8M_all_region_rescue_Aug", year, combined, truth, model_domain))
        year_path = paths["per_year"] / f"f8m_all_region_rescue_aug_{year}_ground_truth_b4_combined.png"
        render_year(year_path, year, truth, b4, combined, region, land)
        per_year_paths.append(year_path)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(paths["metrics"] / "f8m_all_region_rescue_metrics_by_year_region_and_aug.csv", index=False)

    aggregate_rows = []
    for label in ["Original_B4_Aug", "F8M_all_region_rescue_Aug"]:
        sub = metrics[(metrics["policy_label"] == label) & (metrics["season_year"].isin(f8g.TEST_YEARS))]
        aggregate_rows.append(f8h.aggregate(label + "_test_2021_2022", sub.to_dict("records")))
    for rid in range(1, 8):
        sub = metrics[(metrics["region_id"] == rid) & (metrics["season_year"].isin(f8g.TEST_YEARS))]
        aggregate_rows.append(f8h.aggregate(f"F8M_R{rid}_test_2021_2022", sub.to_dict("records")))
    pd.DataFrame(aggregate_rows).to_csv(paths["metrics"] / "f8m_test_2021_2022_aggregate_metrics.csv", index=False)

    contact = paths["contact_sheets"] / "f8m_all_region_rescue_aug_2019_2022_ground_truth_b4_combined_contact_sheet.png"
    f8d_plot.render_contact_sheet(contact, per_year_paths)

    write_json(
        paths["audits"] / "f8m_all_region_rescue_diagnostic_audit.json",
        {
            "ok": True,
            "human_selected_final_candidate": True,
            "region_strategies": strategy_rows,
            **land_audit,
        },
    )

    report = paths["docs"] / "f8m_all_region_rescue_refinement_report.md"
    report.write_text(
        "\n".join(
            [
                "# F8M All-Region Rescue Refinement Diagnostic",
                "",
                f"output_root: {args.output_root}",
                f"contact_sheet: {contact}",
                "",
                "This is the human-selected final August F8M policy candidate for visual review. It remains in model_rd storage and does not write production roots.",
                "",
                "recommendation: human_selected_final_august_f8m_policy_candidate",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print("F8M all-region rescue diagnostic complete")
    print(f"output_root={args.output_root}")
    print(f"contact_sheet={contact}")
    print(f"strategy_summary={paths['metrics'] / 'f8m_region_strategy_summary.csv'}")
    print(f"metrics={paths['metrics'] / 'f8m_all_region_rescue_metrics_by_year_region_and_aug.csv'}")
    print(f"aggregate_metrics={paths['metrics'] / 'f8m_test_2021_2022_aggregate_metrics.csv'}")
    print("recommendation=human_selected_final_august_f8m_policy_candidate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
