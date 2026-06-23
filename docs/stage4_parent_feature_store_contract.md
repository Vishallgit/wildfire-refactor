# Stage 4A Parent Feature Store Plan

Generated at UTC: `2026-06-20T08:57:51.109896+00:00`
Status: `PASS`

## Scope

Stage 4A defines the canonical parent feature-store build. It does not build heavy arrays.

## Calendar

- Target months: `2008-01` through `2022-12`
- Source/history months: `2006-11` through `2022-09`
- Train/drift baseline: `2008-01` through `2018-12`
- Calibration: `2019-01` through `2020-12`
- Test: `2021-01` through `2022-12`, reporting only

## Feature Groups

- Static spatial block features
- Dynamic monthly window features
- Lagged burn-history block features
- Spatial neighborhood context features
- Region and pyroregion context features

## Storage Estimate

- Domain blocks: `2,042,620`
- Target months: `180`
- Enabled Stage 2 features: `408`
- Dense upper-bound size: `558.83 GiB`

## Validation Checks

- `OK` stage1_passed: /home/ubuntu/model_outputs/stage1_source_inventory/stage1_validation_report.json
- `OK` stage2a_passed: /home/ubuntu/model_outputs/stage2_feature_schema/stage2_validation_report.json
- `OK` stage3_passed: /home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/audits/stage3_target_domain_validation_report.json
- `OK` stage3_target_count_180: target_month_count=180
- `OK` stage3_orientation_passed: /home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/audits/stage3_orientation_audit.json
- `OK` calendar_matches_stage2: Stage 4A calendar equals Stage 2A calendar contract.
- `OK` target_month_split_counts: {"calibration": 24, "outside_contract": 0, "test_reporting_only": 24, "train": 132}
- `OK` all_source_windows_within_contract: target_windows=180, source_dependency_rows=3060
- `OK` all_stage3_labels_exist: missing=0
- `OK` feature_definitions_available: enabled_feature_definitions=408
- `OK` stage4a_no_heavy_writes: Stage 4A writes plan/docs only; parent feature arrays are not built.

## Outputs

- `plan_json`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage4_parent_feature_plan/stage4a_parent_feature_store_plan.json`
- `target_month_plan_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage4_parent_feature_plan/stage4a_target_month_feature_plan.csv`
- `feature_group_plan_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage4_parent_feature_plan/stage4a_feature_group_plan.csv`
- `source_dependency_plan_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage4_parent_feature_plan/stage4a_source_dependency_plan.csv`
- `storage_estimate_json`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage4_parent_feature_plan/stage4a_storage_estimate.json`
- `validation_report_json`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage4_parent_feature_plan/stage4a_validation_report.json`
- `reproducibility_stamp_json`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage4_parent_feature_plan/stage4a_reproducibility_stamp.json`
- `doc`: `/home/ubuntu/wildfire_refactor/docs/stage4_parent_feature_store_contract.md`
