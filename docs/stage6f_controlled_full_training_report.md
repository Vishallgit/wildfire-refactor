# Stage 6F Controlled Full Training Report

Generated at UTC: `2026-06-20T23:09:45.221892+00:00`
Status: `PASS`

## Purpose

Stage 6F prepares or executes full month-region training through the
canonical Stage 6D trainer. It does not rebuild Stage 3, Stage 4, or
Stage 5 features, and it does not select thresholds or policies.

## Summary

- Mode: `execute-full-training`
- Months: `aug`
- Regions: `R1 R2`
- Selected commands: `2`
- Batches: `1`
- Executed batch: `aug_full_train_batch_01`
- Errors: `0`

## Outputs

- `command_plan_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6f_controlled_full_training/stage6f_full_training_command_plan.csv`
- `batch_plan_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6f_controlled_full_training/stage6f_full_training_batch_plan.csv`
- `validation_report`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6f_controlled_full_training/stage6f_validation_report.json`
- `reproducibility_stamp`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6f_controlled_full_training/stage6f_reproducibility_stamp.json`
- `model_artifacts_root`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6f_controlled_full_training/model_artifacts`
- `doc`: `/home/ubuntu/wildfire_refactor/docs/stage6f_controlled_full_training_report.md`
