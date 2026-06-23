# Session Handoff - 2026-06-21

## Current State

The clean production rebuild has completed through August Stage 8A.

Completed:

- Stage 1 source inventory/data contract.
- Stage 2 feature schema and smoke design.
- Stage 3 target/domain/region mask.
- Stage 4C canonical parent feature store on Lambda.
- Stage 5A/5B/5C model-ready month-region views.
- Stage 6A-F August model training.
- Stage 6G August training audit.
- Stage 7A August calibration scoring and frozen policy selection.
- Stage 7B August fixed test reporting.
- Stage 8A August final visual review plots.

Stage 8A PASS outputs are local under:

```text
C:\Users\visha\OneDrive\Desktop\Wild_Fire_Prediction\wildfire_refactor\stage8a_august_final_visual_review
```

Main Stage 8A contact sheet:

```text
C:\Users\visha\OneDrive\Desktop\Wild_Fire_Prediction\wildfire_refactor\stage8a_august_final_visual_review\contact_sheets\stage8a_aug_2019_2022_final_visual_review_contact_sheet.png
```

Stage 8A audit results:

- orientation_ok: true
- coverage_ok: true
- missing_in_domain_rows: 0
- covered_outside_domain_rows: 0
- no training: true
- no feature rebuild: true
- no policy selection: true

## Important Guardrail

Do not rebuild Stage 3, Stage 4, or Stage 5 unless explicitly approved.

For September, existing Stage 5 views are present on the current Lambda instance, but final September Stage 6/7 artifacts are missing.

## Next Step

Next stage should be September Stage 6F training from existing Stage 5 model views.

Use existing feature/view artifacts only:

```text
/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/model_views/sep/R1..R7
```

Do not rebuild:

```text
/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/parent_arrays
/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/model_views
```

Missing September artifacts to create next:

- `stage6f_controlled_full_training/model_artifacts/sep/R1..R7/...`
- `stage7a_september_calibration_scores/...`
- `stage7a_september_policy_selection/...`
- `stage7b_september_test_scores/...`
- `stage7b_september_fixed_test_reporting/...`
- Stage 8B September final visual plots.

## Storage Notes

No heavy backup is required or desired.

If the Lambda instance is terminated and `/home/ubuntu/model_outputs` is lost, the heavy Stage 4/5 artifacts must be recreated from the persistent raw data:

```text
/lambda/nfs/operational-seasonal
```

Local machine already has the lightweight code/config/docs needed to resume.
