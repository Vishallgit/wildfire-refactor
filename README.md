# AI-FireCast-S production model

This repository contains the production workflow for monthly fire forecasting across Australia. [Read the technical user manual](docs/Australian_Fire_Forecast_Technical_User_Manual.pdf) or [explore the published forecasts](https://australianfireforecast.com/).

The 12 monthly models cover 383 month–region combinations. Each forecast uses 24 months of predictors aligned on the common 500 m grid. The input folders contain placeholders. Replace them with your data before running the workflow.

The 55-page manual follows all 12 steps with a January 2027 example. It includes setup instructions, commands for training and forecasting, troubleshooting advice and a printable checklist.

## Model development and funding

Researchers at the Hawkesbury Institute for the Environment, Western Sydney University, developed AI-FireCast-S with funding from the Australian Research Council’s Discovery Programme (DP220100795).

The NSW Rural Fire Service funded a subsequent project to operationalise the research model and demonstrate monthly fire forecasting across Australia. The [operationalisation team](https://australianfireforecast.com/about#team) brings together researchers and developers from the Hawkesbury Institute for the Environment and the International Centre for Neuromorphic Systems at Western Sydney University.

## Before you run or reuse a forecast

- **Update the environment.** Run `python -m pip install -r 02_data_validation/requirements.txt` in the project environment. Step 2 uses pyproj to check the geographic WGS 84 grid (EPSG:4326). Investigate any unresolved coordinate reference before continuing.
- **Keep the training history.** Saved weights can support standalone predictions with prepared inputs. Keep the matching [Step 4 target archive](04_target_preparation/README.md) for activity summaries and regional policies that require fire history. Rebuild missing archives from the historical burned-area data.
- **Protect the extracted files.** Step 5 records checksums for 34 NetCDF files and two activity summaries. Step 6 records the files used for fitting. Steps 7 and 8 check the corresponding files before training or resuming. Allow time for a full read of the spatial data. With an older fit that lacks file checksums, you can still run standalone prediction. For training, [refit from a trusted extraction](06_feature_preprocessing/README.md#check-the-training-files) and start a new run.
- **Pair forecasts from one extraction.** Use the same completed Step 5 folder for the activity and spatial forecasts and for Steps 9 and 10B. Use `--mode both` for the worked example. If the files or manifests differ, restore the originals or rebuild the affected stages. Keep the recorded checksums intact.
- **Check the release before sharing.** Review [annual settings and selection limits](09_regional_policies/README.md#when-selection-stops-for-review). If a valid candidate count falls outside an approved rule, stop for review. Extract a transferred atlas into an empty folder and [verify it](12_forecast_atlas/README.md). If a link requests an unavailable date, explicitly select an available forecast before using its map or downloads.

## Run the 12 steps

1. [Prepare the input folders](input_data/README.md) using the shared register of 34 predictors and one separate burned-area target.
2. [Validate the inputs](02_data_validation/README.md) for a single month or the whole year. The guide covers installation, commands, date windows, checks and reports.
3. [Reproduce the final monthly regions](03_spatial_preparation/README.md) as NetCDF maps, region lookup tables and optional 4 × 4 block fragments.
4. [Prepare historical fire targets](04_target_preparation/README.md) for training or evaluation. This step uses only the burned-area file and the final monthly region definitions.
5. [Extract the 34 predictors](05_feature_extraction/README.md) into a shared store with regional activity summaries and 24-month spatial batches. Start with `--plan-only` to estimate storage.
6. [Fit and apply seasonal normalisation](06_feature_preprocessing/README.md) for the regional activity and spatial models. Use the historical Step 5 windows to fit, then transform forecast or training batches with the saved statistics.
7. [Train and run the activity models](07_activity_model/README.md) for one region, one month or all 383 regional fits. The guide covers the Transformer, seasonal baseline, checkpoints and prediction intervals.
8. [Train and run the spatial models](08_spatial_model/README.md) to score every regional block fragment using 24 months of cell histories and nearby blocks. Steps 7 and 8 train independently from Steps 4–6.
9. [Apply the final regional policies](09_regional_policies/README.md) to the paired activity and spatial forecasts. Produce the model-based, candidate, policy and combined block lists for 383 month–region combinations. All final regional policies, fitted filters and historical settings are included. Supply your local forecast inputs.
10. [Merge regional alerts and apply the national block filters](10_national_forecast/README.md) for one month or all 12. Step 10A deduplicates shared blocks and preserves both sources. Step 10B applies the fixed national rules, including October’s versioned corrections. [Step 10C](10_national_forecast/README.md#8-apply-the-land-and-water-correction) uses the included land and water mask to remove blocks with no eligible land and record the eligible 500 m positions for selection. [Step 10D](10_national_forecast/README.md#9-select-500-m-alert-cells) selects representative 500 m locations, checks 5 km coverage and exports a CSV and optional full grid of fire flags. See the [comparison record](10_national_forecast/VERIFICATION.md).
11. [Evaluate the national forecasts](11_performance_evaluation/README.md) against observed fires at block and 500 m cell scale. Run one month, a year or the complete 2021–2025 comparison. Open the offline report to explore recall at exact locations and within 5, 8, 10, 12 and 15 km. [All 720 historical results matched](11_performance_evaluation/VERIFICATION.md).
12. [Build the forecast maps and offline atlas](12_forecast_atlas/README.md) from Step 10C blocks and Step 10D representative cells. Add Step 11 for observed layers and recall. Export printable maps and alert coordinates, then compare historical counts across Australia, states and pyroregions. See the [63-issue verification](12_forecast_atlas/VERIFICATION.md).

**October update.** Regenerate October Step 9 with this release for Region 3 V2. Step 10 automatically uses historical V6 adjustments through 2025 and V2 for later years. Steps 9 and 10B support `--october-version v1` for inspecting the original historical results. Use the defaults for Step 10C.

**December now has 40 model regions.** Use `10.0` (outer) and `10.1` (middle) as separate labels. If you have outputs from the former combined December region `10`, follow the [December update instructions](03_spatial_preparation/README.md#december-region-10) before running the models. January through November are unchanged.

## How the five-year policy window works

Each region’s annual alert policy uses fire observations for the **same calendar month in the preceding five years**. For May 2024, the policy used observations from May 2019, May 2020, May 2021, May 2022 and May 2023. [Step 9](09_regional_policies/README.md#which-years-inform-each-policy) applies the approved settings for the forecast year.

**2021–2025 is the evaluation period.** Step 11 compares each of the 60 monthly forecasts with fires observed in its target month. May 2024 observations first enter the policy window for May 2025.

## What the historical checks establish

The [regional comparison](09_regional_policies/VERIFICATION.md) matched all 1,755 model-based selections and 1,260 final policy selections. The other 495 final selections lack the historical predictors needed for an independent replay. The [national filter](10_national_forecast/VERIFICATION.md) matched 53 of 63 releases in full. January and July 2021–2025 have partial checks because some historical ranks are unavailable.

The [720 evaluation results](11_performance_evaluation/VERIFICATION.md) were reproduced using saved national outputs. This verifies the scoring calculations. Reproducing a forecast from the beginning also requires the original inputs, fitted statistics, weights and applicable policy decisions. The repository supplies code, reference records and input templates. It does not include the environmental predictor maps for September–November 2026.
