# Stage 5A Model View Contract

Generated at UTC: `2026-06-20T12:28:21.033618+00:00`
Status: `PASS`

## Purpose

Stage 5A defines model-ready month-region views from the Stage 4C parent feature store.
It does not rebuild features, materialize large matrices, train models, or select policies.

## Calendar

- Target months: `2008-01` through `2022-12`
- Train: `2008-01` through `2018-12`
- Calibration: `2019-01` through `2020-12`
- Test/reporting only: `2021-01` through `2022-12`

## View Rule

Each month-region specialist sees only rows for that calendar month and region.
For example, the August R2 view trains on Aug 2008-Aug 2018 rows inside R2 only.

## Feature Assembly

Training code should concatenate features lazily in this order:

1. shared static features
2. monthly features

Static features are stored once and must not be copied into every month view.

## Outputs

- `region_row_counts`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage5_model_view_plan/stage5a_region_row_counts.csv`
- `target_month_region_counts`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage5_model_view_plan/stage5a_target_month_region_counts.csv`
- `model_view_plan`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage5_model_view_plan/stage5a_model_view_plan.csv`
- `feature_assembly_plan`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage5_model_view_plan/stage5a_feature_assembly_plan.json`
- `view_layout`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage5_model_view_plan/stage5a_view_layout.json`
- `reproducibility_stamp`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage5_model_view_plan/stage5a_reproducibility_stamp.json`
- `doc`: `/home/ubuntu/wildfire_refactor/docs/stage5_model_view_contract.md`

## Validation Checks

- `OK` stage4c_execute_result_ok: /home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage4c_audits/stage4c_execute_result.json
- `OK` static_features_exists: /home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/parent_arrays/static/x_static_features_float32.npy
- `OK` static_feature_names_exists: /home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/parent_arrays/static/static_feature_names.json
- `OK` domain_region_ids_exists: /home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/parent_arrays/static/domain_region_id_uint8.npy
- `OK` static_feature_count_matches: shape=[2042620, 52] names=52 expected=52
- `OK` region_rows_match_static_rows: region_shape=[2042620] static_shape=[2042620, 52]
- `OK` all_monthly_feature_files_exist: missing=[] count=0
- `OK` all_label_files_exist: missing=[] count=0
- `OK` monthly_feature_shapes_match: errors=[] count=0
- `OK` label_shapes_match: errors=[] count=0
- `OK` monthly_feature_name_count_matches: names=356 expected=356
- `OK` domain_rows_have_valid_region_ids: bad_region_rows=0
- `OK` all_selected_regions_nonempty: empty_regions=[]
