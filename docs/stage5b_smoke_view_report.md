# Stage 5B Smoke View Report

Generated at UTC: `2026-06-20T12:37:33.247134+00:00`
Status: `PASS`

## Purpose

Stage 5B materializes a tiny set of row-index smoke views and verifies
lazy loading of shared static features plus monthly features.

It does not rebuild features, train models, select policies, or create full training matrices.

## Summary

- Smoke view manifests: `9`
- Sample checks: `18`
- Errors: `0`

## Outputs

- `smoke_view_inventory`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage5b_smoke_views/stage5b_smoke_view_inventory.csv`
- `sample_feature_checks`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage5b_smoke_views/stage5b_sample_feature_checks.csv`
- `validation_report`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage5b_smoke_views/stage5b_validation_report.json`
- `reproducibility_stamp`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage5b_smoke_views/stage5b_reproducibility_stamp.json`
- `doc`: `/home/ubuntu/wildfire_refactor/docs/stage5b_smoke_view_report.md`
