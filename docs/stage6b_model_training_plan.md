# Stage 6B Model Training Plan

Generated at UTC: `2026-06-20T13:36:03.758864+00:00`
Status: `PASS`

## Purpose

Stage 6B compiles the production month-region training recipe from the
model architecture registry and Stage 5C model views. It is a plan-only
stage: no models are trained, no features are rebuilt, and no policies
are selected.

## Contract

- Training rows are region-only: data outside a region is not part of that specialist.
- Train target months: Jan 2008 through Dec 2018.
- Calibration target months: Jan 2019 through Dec 2020.
- Test target months are reporting-only: Jan 2021 through Dec 2022.
- Known architecture months: Aug, Sep, Oct, Nov, Dec.
- Undecided architecture months: Jan through Jul.

## Summary

- Month-region rows: `84`
- Train-ready rows: `35`
- Undecided rows: `49`
- Parallel batches: `20`
- Expected feature count: `408`
- Errors: `0`
- Warnings: `49`

## Outputs

- `training_plan_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6b_model_training_plan/stage6b_month_region_training_plan.csv`
- `architecture_readiness_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6b_model_training_plan/stage6b_architecture_readiness.csv`
- `parallel_execution_plan_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6b_model_training_plan/stage6b_parallel_execution_plan.csv`
- `training_recipe_plan_json`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6b_model_training_plan/stage6b_training_recipe_plan.json`
- `validation_report`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6b_model_training_plan/stage6b_validation_report.json`
- `reproducibility_stamp`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6b_model_training_plan/stage6b_reproducibility_stamp.json`
- `doc`: `/home/ubuntu/wildfire_refactor/docs/stage6b_model_training_plan.md`

## Warnings

- jan/R1 is planned but architecture is still to_be_decided
- jan/R2 is planned but architecture is still to_be_decided
- jan/R3 is planned but architecture is still to_be_decided
- jan/R4 is planned but architecture is still to_be_decided
- jan/R5 is planned but architecture is still to_be_decided
- jan/R6 is planned but architecture is still to_be_decided
- jan/R7 is planned but architecture is still to_be_decided
- feb/R1 is planned but architecture is still to_be_decided
- feb/R2 is planned but architecture is still to_be_decided
- feb/R3 is planned but architecture is still to_be_decided
- feb/R4 is planned but architecture is still to_be_decided
- feb/R5 is planned but architecture is still to_be_decided
- feb/R6 is planned but architecture is still to_be_decided
- feb/R7 is planned but architecture is still to_be_decided
- mar/R1 is planned but architecture is still to_be_decided
- mar/R2 is planned but architecture is still to_be_decided
- mar/R3 is planned but architecture is still to_be_decided
- mar/R4 is planned but architecture is still to_be_decided
- mar/R5 is planned but architecture is still to_be_decided
- mar/R6 is planned but architecture is still to_be_decided
- mar/R7 is planned but architecture is still to_be_decided
- apr/R1 is planned but architecture is still to_be_decided
- apr/R2 is planned but architecture is still to_be_decided
- apr/R3 is planned but architecture is still to_be_decided
- apr/R4 is planned but architecture is still to_be_decided
- apr/R5 is planned but architecture is still to_be_decided
- apr/R6 is planned but architecture is still to_be_decided
- apr/R7 is planned but architecture is still to_be_decided
- may/R1 is planned but architecture is still to_be_decided
- may/R2 is planned but architecture is still to_be_decided
- may/R3 is planned but architecture is still to_be_decided
- may/R4 is planned but architecture is still to_be_decided
- may/R5 is planned but architecture is still to_be_decided
- may/R6 is planned but architecture is still to_be_decided
- may/R7 is planned but architecture is still to_be_decided
- jun/R1 is planned but architecture is still to_be_decided
- jun/R2 is planned but architecture is still to_be_decided
- jun/R3 is planned but architecture is still to_be_decided
- jun/R4 is planned but architecture is still to_be_decided
- jun/R5 is planned but architecture is still to_be_decided
