# Applying the January–August policies

Run the [Step 9 command](README.md) with the trusted production tree and its original Python environment. Use a separate worker for each region. Several original releases install process-wide checks that restrict access to outcome files. Keep Python assertions enabled.

## Monthly production tree

The paths below are relative to the model outputs folder. Preserve the original directory layout, selector modules, regional policies and supporting assets.

| Month | Directory | Regions |
| --- | --- | ---: |
| January | January_Model_Production/20261124_v1 | 39 |
| February | February_final_model/production_builds/FEBRUARY_MODEL_C_PRODUCTION_V1/20261126_v1 | 38 |
| March | March_final_model/production_builds/MARCH_MODEL_C_PRODUCTION_V1/20261129_v1 | 35 |
| April | April_final_model/production_builds/APRIL_MODEL_C_PRODUCTION_V1/20261130_v1 | 33 |
| May | May_final_model/production_builds/MAY_MODEL_C_PRODUCTION_V1/20261205_v1 | 29 |
| June | June_final_model/production_builds/JUNE_MODEL_C_PRODUCTION_V1/20261205_v1 | 25 |
| July | July_final_model/releases/JULY_MODEL_C_PRODUCTION_V1/20261213_v1 | 26 |
| August | August_final_model/releases/AUGUST_MODEL_C_PRODUCTION_V1/20261213_v1 | 30 |

The worker verifies the release modules, policy index, regional manifest and forecast receipt. For February, if the packaged policies folder is absent, keep the corresponding release referenced by POLICY_INDEX.json. Its manifest must match the same recorded hash.

Use a [rebuilt master](MASTER.md) or a complete native forecast campaign. A native campaign must include the pre-outcome receipt at `pairs/Rnn_yyyy/C_PREDICTIONS_FROZEN.json`, the corresponding forecast arrays, activity forecast and every feature, geography, seasonal or reference asset required by the selected policy. Preserve declared paths when restoring an archive. Missing required assets stop the run.

## Additional settings for a month

- **Geographic distance calculations.** If the common geodesic module has moved, the worker looks for an identical file in the January, March, August or December release. The optional `geodesic` setting can point to a verified copy of geodesic.py. Its contents must match the production checksum.
- **May.** The default `may_mode` value of `issue` constructs the policy features in temporary storage. Use `replay` only with the corresponding historical 2021–2025 inputs and saved feature assets.
- **August region 14.** For each year after 2025, supply the reviewed decision under `august_r14`. Include integer year, month 8, region 14, multiplier, keep_percent and a nonempty approval_reference. Allowed multiplier and percentage pairs are 30 and 100, 1 and 10, 1 and 100, or 20 and 20. The adapter refuses a missing or mismatched decision.

The selector returns the ordered original and final policy block IDs. It runs the approved regional rules without fitting policies or evaluating the forecast against its target.
