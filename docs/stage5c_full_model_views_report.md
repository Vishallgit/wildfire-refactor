# Stage 5C Full Model Views Report

Generated at UTC: `2026-06-20T12:50:00.323946+00:00`
Status: `PASS`

## Purpose

Stage 5C materializes the full lightweight model-view index tree for all
12 months, 7 regions, and 3 splits. It writes shared region row indexes
and per-view manifests only.

It does not rebuild parent features, copy feature matrices, train models,
select policies, or use test labels for selection.

## Summary

- Shared region indexes: `7`
- View manifests: `252`
- Expected view manifests: `252`
- Link mode counts: `{'symlink': 252}`
- Errors: `0`

## Outputs

- `view_inventory`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage5c_full_model_views/stage5c_model_view_inventory.csv`
- `shared_region_index_inventory`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage5c_full_model_views/stage5c_shared_region_index_inventory.csv`
- `split_summary`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage5c_full_model_views/stage5c_split_summary.csv`
- `validation_report`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage5c_full_model_views/stage5c_validation_report.json`
- `reproducibility_stamp`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage5c_full_model_views/stage5c_reproducibility_stamp.json`
- `doc`: `/home/ubuntu/wildfire_refactor/docs/stage5c_full_model_views_report.md`
