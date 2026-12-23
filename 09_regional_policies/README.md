# Step 9 · Apply regional wildfire policies

Run the final decisions for **12 months and 383 month–region combinations** on your own computer. The regional selectors, historical settings, supporting fitted models and geographic calculations are in this repository. The default workflow works offline after installation. It needs neither a Lambda account nor a copy of the original production scripts.

Use the same forecast year and regional layout across [Steps 4](../04_target_preparation/README.md), [5](../05_feature_extraction/README.md), [6](../06_feature_preprocessing/README.md), [7](../07_activity_model/README.md) and [8](../08_spatial_model/README.md). Supply real inputs and forecasts. The input placeholders in this repository contain no observations.

## Which years inform each policy

For each region, the annual alert policy uses fire behaviour in the **same calendar month in the preceding five years**. The forecast year is excluded. Candidate rules are checked against regional alert limits and coverage requirements before approval. Step 9 applies the approved rules and yearly settings without fitting them again.

| Forecast year | Five reference years for the target month |
|---|---|
| 2021 | 2016–2020 |
| 2022 | 2017–2021 |
| 2023 | 2018–2022 |
| 2024 | 2019–2023 |
| 2025 | 2020–2024 |
| 2026 | 2021–2025 |
| 2027 | 2022–2026 |

For example, the May 2024 policy used the five Mays from 2019 to 2023. [Step 11](../11_performance_evaluation/README.md) scores the forecast against May 2024 fires. For May 2025, May 2024 enters the reference window and May 2019 drops out.

The table describes the policy reference period. Model training, predictor history and any additional inputs required by individual rules have their own date ranges. Check the settings below before running a new year. [October’s national adjustments](../10_national_forecast/october/README.md) are applied separately in Step 10B.

## 1. Install and check the package

Run these commands from the repository root. Use Python 3.10–3.12, with assertions enabled. The examples use a Linux shell. Step 9 runs on the CPU. The package includes roughly 163 MB of selectors and fitted parameters.

~~~sh
python -m venv .venv-policy
. .venv-policy/bin/activate
python -m pip install -r 09_regional_policies/requirements.txt
python 09_regional_policies/apply_policies.py --month all --check-assets
~~~

The check compares local file checksums, Step 3 labels, parameter files and resolved yearly decisions. Expect 12 counts totalling 383. No forecast data is needed for this check. A failure here means the package is incomplete or changed.

## 2. Find a final policy

The table links to the settings for every region and year. Each entry identifies the executable rule's parameter file. The runner verifies these records against the implementation before applying the rules. The settings are a record of the approved decisions. Editing an annual record alone will cause the checks to fail.

| Settings | Regions | Years recorded | Code |
|---|---:|---|---|
| [January](policies/yearly/01.json) | 39 | 2021–2025 | [January–March](portable_early.py) |
| [February](policies/yearly/02.json) | 38 | 2021–2025 | [February](portable/early/february.py) |
| [March](policies/yearly/03.json) | 35 | 2021–2025 | [March](portable/early/) |
| [April](policies/yearly/04.json) | 33 | 2021–2025 | [April and May](portable_spring.py) |
| [May](policies/yearly/05.json) | 29 | 2021–2025 | [April and May](portable/spring/README.md) |
| [June](policies/yearly/06.json) | 25 | 2021–2025 | [June](portable/winter/june.py) |
| [July](policies/yearly/07.json) | 26 | 2021–2025 | [July](portable/winter/july.py) |
| [August](policies/yearly/08.json) | 30 | 2021–2025 | [August](portable/winter/august.py) |
| [September](policies/yearly/09.json) | 28 | 2021–2025 | [September](portable/autumn/september.py) |
| [October](policies/yearly/10.json) | 28 | 2021–2025 | [October](portable/autumn/october.py) |
| [November](policies/yearly/11.json) | 32 | 2021–2025 | [November](portable/autumn/november.py) |
| [December](policies/yearly/12.json) | 40 | 2021–2026 | [December](DECEMBER.md) |

Use the external region label exactly as it appears in the table's files. December `10.0` and `10.1` are distinct regions (R10 and R40). The historical record contains 1,955 settings entries. It covers more dates than the retained comparison forecasts. See the [verification record](VERIFICATION.md) for which forecasts were checked.

## 3. Point to your own forecasts

**October handoff to [Step 10](../10_national_forecast/README.md).** The default Region 3 V2 rule uses the revised moisture and heat score and the saved 20%, 15%, 100%, 15% and 100% limits for 2021–2025. The other 27 historical selections retain their earlier neighbourhood context. Later forecasts use the current decisions in regional order. For a complete historical October, Step 9 saves the numeric predictors for Regions 3 and 4 in `october_R03.npz` and `october_R04.npz`, with checksums in the manifest. Keep these files locally for Step 10’s historical adjustments. For an original historical comparison, pass `--october-version v1` at both steps. See the [version guide](../10_national_forecast/october/README.md).

**February 2027 only.** The approved Region 1 issue accepted all 58 survivors from its 332 candidates after the original removal guard ran with its target of 57. Region 30 retained the top 90 of 503 candidates by score, breaking ties by smaller block ID. Other years retain their existing rules.

Replace these paths with the completed run directories containing the corresponding manifests. The example uses 2025, which has recorded settings in every month.

~~~sh
export TARGETS=/data/targets/train_2025_RUN
export FEATURES=/data/features/both_2025_RUN
export FIT=/data/preprocessing/fit_2025_RUN
export ACTIVITY=/data/activity/forecast_2025_RUN
export SPATIAL=/data/spatial/forecast_2025_RUN
export WORK=/data/policy_scratch
mkdir -p "$WORK"
~~~

Use the same completed Step 5 extraction for both forecasts. Step 9 compares the SHA-256 of its `manifest.json` recorded by Step 7 (`input_hashes[0]`) and Step 8 (`inputs[0]`), including for prediction-only and `--candidates-only` runs. If you supply `--features-dir`, its manifest must match too. A copy with an unchanged manifest is fine. Matching dates alone are insufficient. If the hashes differ or are missing, locate the matching runs or regenerate the affected forecasts against a single extraction. Leave the recorded hashes unchanged.

When `--features-dir` points to a Step 5 run with `feature_sha256`, Steps 9 and 10 each verify the 34 registered predictor NetCDF files once per paired command, before processing any regions. Allow time to read the full files. A changed file stops the run even if the manifest still matches. Restore the original files or regenerate the extraction and its dependent forecasts. Older manifests without file checksums support only the extraction identity check.

- Steps 7 and 8 must contain the activity distribution and unfiltered spatial scores for the same region, year and predictor window.
- January–November feature-dependent rules use Step 4 training targets and Step 5 in `both` mode. The [input guide](MASTER.md) describes the temporary regional stores and storage requirements. January and March also use Step 6 seasonal statistics for applicable rules.
- December uses a Step 5 forecast or combined extraction and the Step 6 spatial or combined fit used by Step 8. The 40 ordered rule files are in [policies/december](policies/december).
- For a new October or November forecast supply `--data-dir /data/input_data` for [nine additional months of observed fire history](HISTORY.md). September through November require all regions in the month even with `--region`. A neighbouring region's alerts can change which blocks survive.

## 4. Try a single region

~~~sh
python 09_regional_policies/apply_policies.py --month July --year 2025 --region 12 \
  --activity-dir "$ACTIVITY" --spatial-dir "$SPATIAL" \
  --targets-dir "$TARGETS" --features-dir "$FEATURES" --fit-dir "$FIT" \
  --scratch-dir "$WORK" --output-dir /data/policy_results
~~~

To inspect just the model-based and expanded lists, supply the Step 7 and 8 runs with `--candidates-only`. August region 14 still needs a reviewed multiplier for a new year.

~~~sh
python 09_regional_policies/apply_policies.py --month January --year 2025 \
  --activity-dir "$ACTIVITY" --spatial-dir "$SPATIAL" --candidates-only
~~~

## 5. Run a whole month or all 383 regions

Use `--month all` if the input runs contain all 12 months. Otherwise give the month name and point to that month's completed runs. The example uses the historical settings. For a new year update the paths, year and configuration as described below.

~~~sh
python 09_regional_policies/apply_policies.py --month all --year 2025 \
  --targets-dir "$TARGETS" --features-dir "$FEATURES" --fit-dir "$FIT" \
  --activity-dir "$ACTIVITY" --spatial-dir "$SPATIAL" \
  --scratch-dir "$WORK" --output-dir /data/policy_results
~~~

The runner ranks each region's blocks by descending spatial logit and resolves ties by ascending global block ID. The model-based alert count uses the activity mean rounded half up in January–November and rounded up in December. The candidate budget follows the region's specific multiplier, activity floor, geographic fraction or seeded count. The final filters apply in their released order. The code includes the calculations necessary to apply the rules, including historical risk estimates where required. It contains no policy search workflow.

## 6. Prepare a new year

Use the saved decisions for the years listed above. Later issues need specific reviewed values. Generate a blank form locally and fill only the relevant month's entries. Unconfirmed decisions stop the run.

~~~sh
python 09_regional_policies/issue_settings.py --year 2027 --output /data/issue_2027.json
~~~

Add `--config /data/issue_2027.json` to the Step 9 command for that year. The top-level year must match. The month keys are strings from `"1"` to `"12"`. Each month has a `settings` object.

| Issue | Required inputs |
|---|---|
| June regions 13–17 from 2026 | Locally retained scoring matrices for earlier Junes, starting in 2021. See the instructions below. |
| August region 14 from 2026 | Enter the approved multiplier and retention percentage as one of (30, 100), (1, 10), (1, 100) or (20, 20), plus the approval reference. |
| September–November from 2026 | Complete the 9, 12 and 15 regional limits, respectively, and the [month-specific approvals](portable/autumn/README.md). |
| December region 24 from 2027 | Enter the approved integer `region24_stop` and approval reference. |

**June rolling forecasts.** When running June for each prior year, add `--save-june-run /data/june_history/2025`, substituting that year. Use a fresh directory each time. This writes the ranked predictor matrices needed to update the rolling risk score for regions 13–17. Keep these local and give the corresponding directories in `months["6"].settings.prior_runs` of the new issue form. Forecasts for 2021–2025 use the included fitted trees. Starting a later issue without earlier runs requires recreating those years first. Missing historical observations, forecasts or seasonal fits cannot be recovered from the final policy rules.

### When selection stops for review

Even with complete annual settings, some rules only apply to specific candidate counts.

| Month and region | Approved limits |
|---|---|
| February region 30 | Fewer than 50 candidates except in 2027. The 2027 rule requires 503 candidates and 17 model-based alerts, and keeps the top 90 candidates. |
| August regions 23, 25, 26 and 30 | Fewer than 50 candidates per region. |
| September regions 17 and 25, November region 25 | Fewer than 50 candidates per region. November region 4 applies its removal sequence even below 50. |

If selection stops because a pool is outside these limits or a filter cannot meet its required count, use `--candidates-only` to inspect the model-based and expanded lists. Check the month, year, region, inputs and annual settings. Correct any input error and rerun. If the counts are valid, record them and request a reviewed rule for that issue. Do not truncate the pool or use a partial result.

## 7. Inspect the output and check predictions

The command prints a new directory under `--output-dir`. Only use a run with `status` equal to `COMPLETE` in its top-level `manifest.json`. A failed run stays in a separate `.partial` directory. A complete annual run contains 383 regional entries. The manifest records the shared Step 5 hash as `features_manifest_sha256`. Archive replays use their original input reader and record `null` for this field.

| File under `MM_month/Rnn/` | Contents |
|---|---|
| `original.csv` | Model-based alerts (1×) in rank order before policy filtering |
| `candidates.csv` | Starting list for the policy |
| `policy.csv` | Final regional policy alerts |
| `combined.csv` | Union by block ID with separate model and policy flags |
| `selections.npz` | The same ID arrays for programmatic use |
| `selection_summary.json` | Counts, overlap, settings, file checksums and comparison status |

CSV coordinates are full 4 × 4 block centres. A block spanning two regional boundaries may occur in both regions. Preserve those records for national consolidation. A candidates-only run omits the final two lists.

**Compare a known forecast.** Add `--compare` to a full selection for January–November 2021–2025, December 2026 or February 2027. The runner computes the model-based and final policy selections first, then checks both sets of IDs against the [saved reference hashes](policies/reference.json) or the [original October Region 3 record](policies/october_v1.json). A mismatch stops the run. Use the matching input vintage and model scores. A new training run or revised data may give different results.

**Optional archive replay.** Users with a local copy of the original pre-outcome data can replay a saved issue without rebuilding Steps 4–8. This separate input reader recognises the [original folder layout](policies/archive_layout.json). The code and fitted filters still come from this checkout. Some historical predictors were deleted, so availability differs by region.

~~~sh
python 09_regional_policies/apply_policies.py --month December --year 2026 \
  --archive --model-outputs /data/archived_inputs --compare
~~~

Run the local tests from the repository root.

~~~sh
python -m unittest discover -s 09_regional_policies/tests -v
(cd 09_regional_policies && python -m unittest portable.early.test_early portable.spring.test_spring)
~~~

Next, use the completed run directory with [Steps 10A and 10B](../10_national_forecast/README.md).
