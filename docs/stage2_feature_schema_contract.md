# Stage 2A Feature Schema Contract

Generated at UTC: `2026-06-20T05:55:29.917623+00:00`
Overall status: `PASS`

## Calendar

- Target rows: `2008-01` through `2022-12`
- Feature/source history: `2006-11` through `2022-09`
- Train and drift reference: `2008-01` through `2018-12`
- Calibration: `2019-01` through `2020-12`
- Test/reporting only: `2021-01` through `2022-12`

## Feature Families

- Static spatial features
- Dynamic monthly temporal-window features
- Leakage-safe lagged target/burn-history block features
- Spatial neighborhood context features
- Region and pyroregion context features

## Edge Rules

Neighborhood features treat out-of-grid and ocean/outside-domain blocks safely: count/sum/any use zero, land fractions use valid land denominators, and no NaN/inf may reach final features.

## Checks

- `OK` stage1_passed: Stage 1 validation report is present and passed
- `OK` calendar_contract_matches_stage1: Stage 2A calendar contract matches Stage 1 target/source calendar.
- `OK` enabled_feature_lookbacks_fit_calendar: 0 enabled features exceed current source/history calendar.
- `OK` seven_region_schema: R1-R7 are defined with region-only training scope.
- `OK` drift_baseline_uses_train_months: Drift baseline is Jan 2008-Dec 2018 training rows only.
- `OK` finite_float32_feature_contract: Final feature arrays must be finite float32.
- `OK` feature_definitions_nonempty: 410 feature-definition rows generated.

## Output Files

- `feature_definitions_csv`: `/home/ubuntu/model_outputs/stage2_feature_schema/feature_definitions.csv`
- `feature_dependency_calendar_csv`: `/home/ubuntu/model_outputs/stage2_feature_schema/feature_dependency_calendar.csv`
- `block_target_rule_json`: `/home/ubuntu/model_outputs/stage2_feature_schema/block_target_rule.json`
- `drift_profile_plan_json`: `/home/ubuntu/model_outputs/stage2_feature_schema/drift_profile_plan.json`
- `canonical_store_layout_json`: `/home/ubuntu/model_outputs/stage2_feature_schema/canonical_store_layout.json`
- `stage2_validation_report_json`: `/home/ubuntu/model_outputs/stage2_feature_schema/stage2_validation_report.json`
- `reproducibility_stamp_json`: `/home/ubuntu/model_outputs/stage2_feature_schema/reproducibility_stamp.json`
- `stage2_feature_schema_contract_md`: `/home/ubuntu/wildfire_refactor/docs/stage2_feature_schema_contract.md`
