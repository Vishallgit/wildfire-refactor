# Wildfire Prediction Production Rebuild

## Start here for the 12 monthly models

1. [Prepare the input folders](input_data/README.md) using the shared register of 34 predictors and one separate burned-area target.
2. [Validate the inputs](02_data_validation/README.md) for a single month or the whole year. The guide covers installation, commands, date windows, checks and reports.
3. [Reproduce the final monthly regions](03_spatial_preparation/README.md) as NetCDF maps, region lookup tables and optional 4 × 4 block fragments.
4. [Prepare historical fire targets](04_target_preparation/README.md) for training or evaluation. This step uses only the burned-area file and the final monthly region definitions.
5. [Extract the 34 predictors](05_feature_extraction/README.md) into a shared store with regional activity summaries and 24-month spatial batches. Start with `--plan-only` to estimate storage.
6. [Fit and apply seasonal normalisation](06_feature_preprocessing/README.md) for the regional activity and spatial models. Use the historical Step 5 windows to fit, then transform forecast or training batches with the saved statistics.
7. [Train and run the activity models](07_activity_model/README.md) for one region, one month or all 383 regional fits. The guide covers the Transformer, seasonal baseline, checkpoints and prediction intervals.
8. [Train and run the spatial models](08_spatial_model/README.md) to score every regional block fragment using 24 months of cell histories and nearby blocks. Steps 7 and 8 train independently from Steps 4–6.
9. [Apply the final regional policies](09_regional_policies/README.md) to the paired activity and spatial forecasts. Produce the original, candidate, policy and combined block lists for 383 month–region combinations. All final regional policies, fitted filters and historical settings are included. Supply your local forecast inputs.
10. [Merge regional alerts and apply the national block filters](10_national_forecast/README.md) for one month or all 12. Step 10A deduplicates shared blocks and preserves both sources. Step 10B applies the fixed national rules, including October’s versioned corrections. [Step 10C](10_national_forecast/README.md#8-apply-the-land-and-water-correction) uses the included land and water mask to remove blocks with no eligible land and record the eligible 500 m positions for selection. [Step 10D](10_national_forecast/README.md#9-select-500-m-alert-cells) selects representative 500 m locations, checks 5 km coverage and exports a CSV and optional full grid of fire flags. See the [comparison record](10_national_forecast/VERIFICATION.md).
11. [Evaluate the national forecasts](11_performance_evaluation/README.md) against observed fires at block and 500 m cell scale. Run one month, a year or the complete 2021–2025 comparison. Open the offline report to explore recall at exact locations and within 5, 8, 10, 12 and 15 km. [All 720 historical results matched](11_performance_evaluation/VERIFICATION.md).
12. [Build the forecast maps and offline atlas](12_forecast_atlas/README.md) from Step 10C blocks and Step 10D representative cells. Add Step 11 for observed layers and recall. Export printable maps and alert coordinates, then compare historical counts across Australia, states and pyroregions. See the [63-issue verification](12_forecast_atlas/VERIFICATION.md).

**October update.** Regenerate October Step 9 with this release for Region 3 V2. Step 10 automatically uses historical V6 adjustments through 2025 and V2 for later years. Steps 9 and 10B support `--october-version v1` for inspecting the original historical results. Use the defaults for Step 10C.

**December now has 40 model regions.** Use `10.0` (outer) and `10.1` (middle) as separate labels. If you have outputs from the former combined December region `10`, follow the [December update instructions](03_spatial_preparation/README.md#december-region-10) before running the models. January through November are unchanged.

The current input workflow uses 24 months of predictors per forecast. The earlier rebuild notes below describe a different prototype. Use the guides above for the current input and region requirements.

---

## Earlier rebuild notes

This repository is the cleaned production rebuild skeleton for the operational
seasonal wildfire prediction workflow.

The old legacy pair-model production plan is deprecated. It may still exist as
historical context outside this cleaned repo, but it is not the modeling
direction we are following now.

## Current Modeling Direction

We will build one reusable parent feature store, then train month-specific,
region-specific models.

Every modeled month uses the same seven production regions:

- `R1`: north/top
- `R2`: east/northeast
- `R3`: central/south
- `R4`: west/southwest
- `R5`: lower southeast mainland
- `R6`: upper southeast transition
- `R7`: Tasmania

Regional specialists must train only on data inside their own region. The final
month output is produced by merging the seven regional outputs with
region-specific policies.

## Feature Rebuild Direction

The next parent feature store must include leakage-safe lagged target-block
history features. The old trained checkpoints were removed because they were
trained before this corrected feature logic.

Production target months are `Jan 2008` through `Dec 2022`.

Under the current 12-month input/history window, parent source/history features
start at `Nov 2006`. This comes from the first target month:

```text
Jan 2008 target -> Oct 2007 anchor
Oct 2007 anchor - 11 months = Nov 2006
```

The final target month is `Dec 2022`, whose anchor is `Sep 2022`, so the parent
feature store must cover through `Sep 2022` for source/history inputs.

Block target rule:

- Model grid is based on `4x4` raw-pixel blocks.
- A block is positive if any raw pixel inside that `4x4` block burned in the
  target month.

Lagged target-block history is allowed only when the burned/block labels were
known before the target prediction cutoff. Target-month and post-cutoff labels
must never be used as features.

## Month Model Recipes

The month folders keep architecture recipes and scripts only. They do not store
trained checkpoints.

- `models/aug`: previous best family was F8M seven-region hybrid.
- `models/sep`: previous best family was S10C S10A/S10B regional hybrid.
- `models/oct`: previous best family was O6C regional fine blend.
- `models/nov`: previous best family was N5C regional fine blend.
- `models/dec`: previous best family was D6B regional ConvGRU/U-Net specialists.
- `models/jan` through `models/jul`: not finalized yet; architecture to be
  decided when those months are modeled.

See:

```text
models/model_architecture_registry.yaml
```

## Stage Summary

- Stage 1: source inventory and feature calendar contract.
- Stage 2: parent feature store design, including lagged target-block history.
- Stage 3: target labels, candidate universe, block mapping, and region masks.
- Stage 4: build parent static/dynamic/lagged-history feature store once.
- Stage 5: create lightweight month/region dataset views.
- Stage 6: train month-specific, seven-region specialist models.
- Stage 7: calibrate region-specific policies using calibration years only.
- Stage 8: fixed test reporting and visual review.
- Stage 9: package reviewed final models.
- Stage 10: future drift/profile checks.

Heavy rebuild stages require explicit approval before execution.

## Output Root Policy

Generated outputs use:

```bash
export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs
```

Never write generated outputs into:

```text
/lambda/nfs/operational-seasonal
```

That path is the raw persistent data root and must remain read-only for
generated outputs.
