# Stage 6A Training Loader Contract

Generated at UTC: `2026-06-20T13:21:36.708772+00:00`
Status: `PASS`

## Purpose

Stage 6A defines and smoke-tests the training loader. It reads Stage 5C
model-view manifests and lazily assembles `shared static + monthly`
features into 408-feature batches.

It does not train models, select hyperparameters, select policies, or rebuild features.

## Contract

- Static features: `52`
- Monthly features: `356`
- Full model features: `408`
- X dtype: `float32`
- y dtype: `uint8`
- Test split: reporting only

## Outputs

- `plan_json`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6a_training_loader_smoke/stage6a_loader_smoke_plan.json`
- `view_plan_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6a_training_loader_smoke/stage6a_loader_smoke_view_plan.csv`
- `sample_checks_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6a_training_loader_smoke/stage6a_loader_sample_checks.csv`
- `validation_report`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6a_training_loader_smoke/stage6a_validation_report.json`
- `reproducibility_stamp`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6a_training_loader_smoke/stage6a_reproducibility_stamp.json`
- `doc`: `/home/ubuntu/wildfire_refactor/docs/stage6a_training_loader_contract.md`
