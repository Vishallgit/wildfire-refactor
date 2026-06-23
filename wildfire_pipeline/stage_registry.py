from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class StageEntry:
    stage_number: int
    stage_id: str
    description: str
    script_name: str | None
    inspect_script_name: str | None
    validate_script_name: str | None
    default_execute_flags: tuple[str, ...]
    default_dry_run_flags: tuple[str, ...]
    prerequisites: tuple[int, ...]
    heavy_stage: bool
    expected_major_outputs: tuple[str, ...]
    can_run_for_pairs: bool
    can_run_for_months: bool
    can_run_for_season_years: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ["default_execute_flags", "default_dry_run_flags", "prerequisites", "expected_major_outputs"]:
            payload[key] = list(payload[key])
        return payload


STAGE_REGISTRY: dict[int, StageEntry] = {
    1: StageEntry(
        stage_number=1,
        stage_id="source_inventory_contract",
        description="Metadata-only raw source inventory, schema audit, calendar contract, and Stage 1 preflight.",
        script_name="scripts/run_stage1_source_inventory.py",
        inspect_script_name=None,
        validate_script_name="scripts/month_modeling_preflight_check.py",
        default_execute_flags=("--write-doc", "--print-summary"),
        default_dry_run_flags=(),
        prerequisites=(),
        heavy_stage=False,
        expected_major_outputs=(
            "stage1_source_inventory/feature_date_inventory.csv",
            "stage1_source_inventory/schema_resolution_audit.csv",
            "stage1_source_inventory/target_calendar.csv",
            "docs/stage1_data_contract.md",
        ),
        can_run_for_pairs=False,
        can_run_for_months=False,
        can_run_for_season_years=False,
    ),
    2: StageEntry(
        stage_number=2,
        stage_id="feature_schema_contract",
        description="Stage 2A canonical feature schema plus optional Stage 2B tiny smoke build. No heavy parent arrays.",
        script_name="scripts/run_stage2a_feature_schema_contract.py",
        inspect_script_name=None,
        validate_script_name="scripts/run_stage2b_smoke_build.py",
        default_execute_flags=("--write-doc", "--print-summary"),
        default_dry_run_flags=(),
        prerequisites=(1,),
        heavy_stage=False,
        expected_major_outputs=(
            "stage2_feature_schema/feature_definitions.csv",
            "stage2_feature_schema/feature_dependency_calendar.csv",
            "stage2_feature_schema/block_target_rule.json",
            "stage2_feature_schema/drift_profile_plan.json",
            "stage2_feature_schema/canonical_store_layout.json",
            "stage2b_smoke_build/stage2b_smoke_plan.json",
            "docs/stage2_feature_schema_contract.md",
            "docs/stage2b_smoke_build_design.md",
        ),
        can_run_for_pairs=False,
        can_run_for_months=False,
        can_run_for_season_years=False,
    ),
    3: StageEntry(
        stage_number=3,
        stage_id="canonical_target_domain_store",
        description="Calendar-month target labels, block grid, domain mask, orientation audit, and shared R1-R7 region mask.",
        script_name="scripts/run_stage3_target_domain_store.py",
        inspect_script_name=None,
        validate_script_name="scripts/run_stage3_target_domain_store.py",
        default_execute_flags=("--execute-target-domain-build", "--allow-heavy-feature-rebuild", "--write-plan", "--print-summary"),
        default_dry_run_flags=("--write-plan", "--print-summary"),
        prerequisites=(1, 2),
        heavy_stage=True,
        expected_major_outputs=(
            "canonical_monthly_feature_store_v2/metadata/block_id_int64.npy",
            "canonical_monthly_feature_store_v2/targets/monthly/burned_block4_YYYY-MM_uint8.npy",
            "canonical_monthly_feature_store_v2/masks/domain_mask_block4_uint8.npy",
            "canonical_monthly_feature_store_v2/masks/region_id_r1_r7_block4_uint8.npy",
            "canonical_monthly_feature_store_v2/audits/stage3_target_domain_validation_report.json",
        ),
        can_run_for_pairs=False,
        can_run_for_months=False,
        can_run_for_season_years=False,
    ),
    4: StageEntry(
        stage_number=4,
        stage_id="canonical_parent_feature_store",
        description=(
            "Stage 4A/4B/4C canonical parent feature-store flow. Defines, smoke-tests, and "
            "then explicitly builds static, dynamic, lagged burn-history, neighborhood, "
            "region-context, monthly partition, and drift-profile arrays."
        ),
        script_name="scripts/run_stage4a_parent_feature_store_plan.py",
        inspect_script_name=None,
        validate_script_name="scripts/run_stage4c_parent_feature_store_build.py",
        default_execute_flags=("--write-doc", "--print-summary"),
        default_dry_run_flags=("--write-doc", "--print-summary"),
        prerequisites=(1, 2, 3),
        heavy_stage=False,
        expected_major_outputs=(
            "canonical_monthly_feature_store_v2/stage4_parent_feature_plan/stage4a_parent_feature_store_plan.json",
            "canonical_monthly_feature_store_v2/stage4_parent_feature_plan/stage4a_target_month_feature_plan.csv",
            "canonical_monthly_feature_store_v2/stage4_parent_feature_plan/stage4a_feature_group_plan.csv",
            "canonical_monthly_feature_store_v2/stage4_parent_feature_plan/stage4a_validation_report.json",
            "canonical_monthly_feature_store_v2/stage4b_smoke_build/stage4b_smoke_validation_report.json",
            "canonical_monthly_feature_store_v2/stage4c_audits/stage4c_parent_feature_build_plan.json",
            "canonical_monthly_feature_store_v2/parent_arrays/static/x_static_features_float32.npy",
            "canonical_monthly_feature_store_v2/parent_arrays/monthly/target_month_YYYY-MM/x_monthly_features_float32.npy",
            "docs/stage4_parent_feature_store_contract.md",
            "docs/stage4c_parent_feature_store_build_review.md",
        ),
        can_run_for_pairs=False,
        can_run_for_months=True,
        can_run_for_season_years=True,
    ),
    5: StageEntry(
        stage_number=5,
        stage_id="model_ready_month_region_views",
        description=(
            "Stage 5A/5B/5C model-ready month-region views from the Stage 4C parent store. "
            "Stage 5A writes the view contract/plan only; later sub-stages smoke-test and "
            "materialize row-index views without rebuilding parent features."
        ),
        script_name="scripts/run_stage5a_model_view_plan.py",
        inspect_script_name=None,
        validate_script_name="scripts/run_stage5a_model_view_plan.py",
        default_execute_flags=("--write-doc", "--print-summary"),
        default_dry_run_flags=("--write-doc", "--print-summary"),
        prerequisites=(3, 4),
        heavy_stage=False,
        expected_major_outputs=(
            "canonical_monthly_feature_store_v2/stage5_model_view_plan/stage5a_model_view_plan.csv",
            "canonical_monthly_feature_store_v2/stage5_model_view_plan/stage5a_target_month_region_counts.csv",
            "canonical_monthly_feature_store_v2/stage5_model_view_plan/stage5a_region_row_counts.csv",
            "canonical_monthly_feature_store_v2/stage5_model_view_plan/stage5a_feature_assembly_plan.json",
            "canonical_monthly_feature_store_v2/stage5_model_view_plan/stage5a_view_layout.json",
            "canonical_monthly_feature_store_v2/stage5_model_view_plan/stage5a_validation_report.json",
            "canonical_monthly_feature_store_v2/stage5b_smoke_views/stage5b_smoke_view_inventory.csv",
            "canonical_monthly_feature_store_v2/stage5b_smoke_views/stage5b_sample_feature_checks.csv",
            "canonical_monthly_feature_store_v2/stage5b_smoke_views/stage5b_validation_report.json",
            "canonical_monthly_feature_store_v2/stage5c_full_model_views/stage5c_model_view_inventory.csv",
            "canonical_monthly_feature_store_v2/stage5c_full_model_views/stage5c_shared_region_index_inventory.csv",
            "canonical_monthly_feature_store_v2/stage5c_full_model_views/stage5c_split_summary.csv",
            "canonical_monthly_feature_store_v2/stage5c_full_model_views/stage5c_validation_report.json",
            "canonical_monthly_feature_store_v2/model_views/MONTH_ID/REGION_ID/SPLIT/view_manifest.json",
            "canonical_monthly_feature_store_v2/model_views/_shared_region_indexes/REGION_ID/row_index_uint32.npy",
            "docs/stage5_model_view_contract.md",
            "docs/stage5b_smoke_view_report.md",
            "docs/stage5c_full_model_views_report.md",
        ),
        can_run_for_pairs=False,
        can_run_for_months=True,
        can_run_for_season_years=False,
    ),
    6: StageEntry(
        stage_number=6,
        stage_id="model_training_and_prediction",
        description=(
            "Stage 6A/6B/6C/6D model training flow. Stage 6A defines and smoke-tests "
            "the training loader from Stage 5C views; later sub-stages define model "
            "architectures, train controlled smoke models, then train full month-region specialists."
        ),
        script_name="scripts/run_stage6a_training_loader_smoke.py",
        inspect_script_name=None,
        validate_script_name="scripts/run_stage6a_training_loader_smoke.py",
        default_execute_flags=("--write-doc", "--print-summary"),
        default_dry_run_flags=("--write-doc", "--print-summary"),
        prerequisites=(5,),
        heavy_stage=False,
        expected_major_outputs=(
            "canonical_monthly_feature_store_v2/stage6a_training_loader_smoke/stage6a_loader_smoke_plan.json",
            "canonical_monthly_feature_store_v2/stage6a_training_loader_smoke/stage6a_loader_smoke_view_plan.csv",
            "canonical_monthly_feature_store_v2/stage6a_training_loader_smoke/stage6a_loader_sample_checks.csv",
            "canonical_monthly_feature_store_v2/stage6a_training_loader_smoke/stage6a_validation_report.json",
            "canonical_monthly_feature_store_v2/stage6b_model_training_plan/stage6b_month_region_training_plan.csv",
            "canonical_monthly_feature_store_v2/stage6b_model_training_plan/stage6b_architecture_readiness.csv",
            "canonical_monthly_feature_store_v2/stage6b_model_training_plan/stage6b_parallel_execution_plan.csv",
            "canonical_monthly_feature_store_v2/stage6b_model_training_plan/stage6b_validation_report.json",
            "canonical_monthly_feature_store_v2/stage6c_controlled_training_launcher/stage6c_training_command_plan.csv",
            "canonical_monthly_feature_store_v2/stage6c_controlled_training_launcher/stage6c_batch_run_scripts.csv",
            "canonical_monthly_feature_store_v2/stage6c_controlled_training_launcher/stage6c_validation_report.json",
            "models/MONTH_ID/artifacts/REGION_ID/training_manifest.json",
            "models/MONTH_ID/artifacts/REGION_ID/no_test_label_selection_audit.json",
            "models/MONTH_ID/artifacts/REGION_ID/metrics/model_metrics_by_split.csv",
            "models/MONTH_ID/artifacts/REGION_ID/checkpoints/model.pt",
            "canonical_monthly_feature_store_v2/stage6e_smoke_training/stage6e_smoke_command_plan.csv",
            "canonical_monthly_feature_store_v2/stage6e_smoke_training/stage6e_validation_report.json",
            "canonical_monthly_feature_store_v2/stage6e_smoke_training/model_artifacts/MONTH_ID/REGION_ID/checkpoints/model.pt",
            "canonical_monthly_feature_store_v2/stage6e_smoke_training/model_artifacts/MONTH_ID/REGION_ID/metrics/model_metrics_by_split.csv",
            "canonical_monthly_feature_store_v2/stage6f_controlled_full_training/stage6f_full_training_command_plan.csv",
            "canonical_monthly_feature_store_v2/stage6f_controlled_full_training/stage6f_full_training_batch_plan.csv",
            "canonical_monthly_feature_store_v2/stage6f_controlled_full_training/stage6f_validation_report.json",
            "canonical_monthly_feature_store_v2/stage6f_controlled_full_training/model_artifacts/MONTH_ID/REGION_ID/checkpoints/model.pt",
            "canonical_monthly_feature_store_v2/stage6g_august_training_audit/stage6g_model_inventory.csv",
            "canonical_monthly_feature_store_v2/stage6g_august_training_audit/stage6g_metrics_by_region_split.csv",
            "canonical_monthly_feature_store_v2/stage6g_august_training_audit/stage6g_training_audit_report.json",
            "docs/stage6a_training_loader_contract.md",
            "docs/stage6b_model_training_plan.md",
            "docs/stage6c_controlled_training_launcher.md",
            "docs/stage6e_smoke_training_report.md",
            "docs/stage6f_controlled_full_training_report.md",
            "docs/stage6g_august_training_audit_report.md",
        ),
        can_run_for_pairs=False,
        can_run_for_months=True,
        can_run_for_season_years=False,
    ),
    7: StageEntry(
        stage_number=7,
        stage_id="calibration_policy_selection",
        description=(
            "Stage 7A calibration-only month-region policy selection. Scores fixed "
            "Stage 6F checkpoints on calibration rows, then selects regional "
            "threshold/top-K policies without using test labels."
        ),
        script_name="scripts/run_stage7a_score_august_calibration.py",
        inspect_script_name=None,
        validate_script_name="scripts/run_stage7a_select_august_policy.py",
        default_execute_flags=("--execute-scoring", "--write-doc", "--print-summary"),
        default_dry_run_flags=("--write-doc", "--print-summary"),
        prerequisites=(6,),
        heavy_stage=False,
        expected_major_outputs=(
            "canonical_monthly_feature_store_v2/stage7a_august_calibration_scores/stage7a_calibration_score_inventory.csv",
            "canonical_monthly_feature_store_v2/stage7a_august_calibration_scores/scores/MONTH_ID/REGION_ID/calibration_scores.npz",
            "canonical_monthly_feature_store_v2/stage7a_august_policy_selection/stage7a_policy_candidate_metrics_by_region.csv",
            "canonical_monthly_feature_store_v2/stage7a_august_policy_selection/stage7a_selected_policy_by_region.csv",
            "canonical_monthly_feature_store_v2/stage7a_august_policy_selection/stage7a_selected_august_policy.yaml",
            "canonical_monthly_feature_store_v2/stage7a_august_policy_selection/stage7a_no_test_label_selection_audit.json",
            "canonical_monthly_feature_store_v2/stage7b_august_test_scores/stage7b_test_score_inventory.csv",
            "canonical_monthly_feature_store_v2/stage7b_august_test_scores/scores/MONTH_ID/REGION_ID/test_scores.npz",
            "canonical_monthly_feature_store_v2/stage7b_august_fixed_test_reporting/stage7b_fixed_policy_metrics_by_region.csv",
            "canonical_monthly_feature_store_v2/stage7b_august_fixed_test_reporting/stage7b_fixed_policy_metrics_overall.csv",
            "docs/stage7a_august_policy_selection_report.md",
            "docs/stage7b_august_fixed_test_reporting_report.md",
        ),
        can_run_for_pairs=True,
        can_run_for_months=True,
        can_run_for_season_years=True,
    ),
    8: StageEntry(
        stage_number=8,
        stage_id="final_visual_outputs",
        description=(
            "Stage 8A final visual QA/reporting from fixed Stage 7 scores and frozen "
            "policies. Produces final per-year plots, contact sheets, metrics, "
            "coverage audits, and no-test-selection audits without training or "
            "feature rebuilds."
        ),
        script_name="scripts/run_stage8a_august_final_plots.py",
        inspect_script_name=None,
        validate_script_name="scripts/run_stage8a_august_final_plots.py",
        default_execute_flags=("--execute-plots", "--write-doc", "--print-summary"),
        default_dry_run_flags=("--write-doc", "--print-summary"),
        prerequisites=(7,),
        heavy_stage=False,
        expected_major_outputs=("final selected-alert maps", "raw probability maps", "metrics", "plots", "alert packages"),
        can_run_for_pairs=True,
        can_run_for_months=True,
        can_run_for_season_years=True,
    ),
}


def get_stage(stage: int) -> StageEntry:
    try:
        return STAGE_REGISTRY[int(stage)]
    except KeyError as exc:
        raise KeyError(f"Unknown stage {stage}; expected one of {sorted(STAGE_REGISTRY)}") from exc


def list_stages() -> list[StageEntry]:
    return [STAGE_REGISTRY[key] for key in sorted(STAGE_REGISTRY)]


def stage_registry_as_dict() -> list[dict[str, Any]]:
    return [entry.to_dict() for entry in list_stages()]


def validate_stage_registry() -> dict[str, Any]:
    errors: list[str] = []
    numbers = [entry.stage_number for entry in list_stages()]
    if numbers != sorted(numbers) or len(numbers) != len(set(numbers)):
        errors.append("stage order must be strictly increasing")
    for required in range(3, 9):
        if required not in STAGE_REGISTRY:
            errors.append(f"stage {required} missing from registry")
    dependency_expectations = {
        4: {3},
        5: {3, 4},
        6: {5},
        7: {6},
        8: {7},
    }
    for stage, expected in dependency_expectations.items():
        actual = set(STAGE_REGISTRY[stage].prerequisites)
        missing = expected - actual
        if missing:
            errors.append(f"stage {stage} missing prerequisites {sorted(missing)}")
    return {
        "ok": not errors,
        "stages": stage_registry_as_dict(),
        "errors": errors,
        "stage8_optional_stage7_note": "Stage 8A consumes frozen Stage 7 policy and score artifacts.",
    }
