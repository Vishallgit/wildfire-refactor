# Stage 6C Controlled Training Launcher

Generated at UTC: `2026-06-20T14:32:10.274247+00:00`
Status: `PASS`

## Purpose

Stage 6C turns the Stage 6B month-region training recipe into guarded
training commands and optional shell run scripts. It does not rebuild
Stage 3, Stage 4, or Stage 5 features.

## Safety

- Dry-run mode never trains models.
- Execute mode requires explicit months and regions.
- Execute mode refuses missing or unadapted canonical trainers.
- Test labels remain reporting-only and are not used for selection.
- Older month scripts must not be called directly unless adapted to Stage 5C views.

## Summary

- Selected command rows: `35`
- Runnable command rows: `35`
- Run scripts written: `35`
- Execute requested: `False`
- Errors: `0`
- Warnings: `0`

## Outputs

- `command_plan_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6c_controlled_training_launcher/stage6c_training_command_plan.csv`
- `batch_run_scripts_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6c_controlled_training_launcher/stage6c_batch_run_scripts.csv`
- `validation_report`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6c_controlled_training_launcher/stage6c_validation_report.json`
- `reproducibility_stamp`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6c_controlled_training_launcher/stage6c_reproducibility_stamp.json`
- `doc`: `/home/ubuntu/wildfire_refactor/docs/stage6c_controlled_training_launcher.md`
