# Step 10A and 10B · National wildfire block forecasts

Start with a complete [Step 9](../09_regional_policies/README.md) run. The same command handles one month or all 12 months and 383 month–region combinations. After installation it runs locally on CPU. All national rules, October amendments and reference checksums are included. No cloud account, original project scripts or fire observations for the target month are required.

**Step 10A** merges the two regional alert lists by global block ID. **Step 10B** selects national alerts from that union. The result is one list per month before land and water correction. Each row is a selected 4 × 4 block with its centre coordinates. Cell selection and geographic masking come later.

## 1. Install and verify

Run from the repository root with Python 3.10–3.12. An existing Step 9 environment is also suitable.

~~~sh
python -m venv .venv-policy
. .venv-policy/bin/activate
python -m pip install -r 10_national_forecast/requirements.txt
python 10_national_forecast/generate_forecast.py --check-assets
~~~

On Windows activate the environment with `.venv-policy\Scripts\Activate.ps1` in PowerShell. The remaining examples use a Linux shell. The asset check verifies the packaged programs and policies and reads all 383 regional definitions. Keep Python assertions enabled.

## 2. Gather the matching runs

Use the directories containing the completed manifests. The examples use 2025. Replace the sample paths with your local run directories.

~~~sh
export POLICIES=/data/regional_policies/policies_2025_RUN
export ACTIVITY=/data/activity/forecast_2025_RUN
export SPATIAL=/data/spatial/forecast_2025_RUN
export FEATURES=/data/features/both_2025_RUN
export NATIONAL=/data/national
~~~

| Input | When to supply it |
| --- | --- |
| `--policies-dir` | Every run. Include every region of each requested month, including regions with no alerts. A candidates-only or partial run is rejected. |
| `--activity-dir` and `--spatial-dir` | Use the exact Step 7 and Step 8 runs that produced the regional selections. The runner checks the forecast fingerprints, rankings and candidate lists. |
| `--features-dir` | January, April, June, July, October and November need the same Step 5 extraction. Supply it for an annual run. A `forecast` or `both` run can provide these fields. See [ranking inputs](FEATURES.md). |
| `--output-dir` | A separate output directory. The default is `outputs/national`. Each run gets a new subdirectory. |

The repository contains input placeholders. Actual predictions require your local data. If the monthly models ran separately, invoke Step 10 once for each month using its own run paths.

## 3. Inspect the national union

~~~sh
python 10_national_forecast/generate_forecast.py --month July --year 2025 \
  --policies-dir "$POLICIES" --union-only --output-dir "$NATIONAL"
~~~

This command needs only Step 9. It reads the original and policy selections, checks the per-region union and emits one record per unique block. A block flagged by the original model in one region and by policy in another has both flags. Both contributing region lists are preserved. Step 10A never adds candidate-only blocks. It treats December `10.0` and `10.1` as distinct strings.

## 4. Produce national selections

Run both stages in one command. For example, run July with its required weather and terrain inputs.

~~~sh
python 10_national_forecast/generate_forecast.py --month July --year 2025 \
  --policies-dir "$POLICIES" --activity-dir "$ACTIVITY" --spatial-dir "$SPATIAL" \
  --features-dir "$FEATURES" --output-dir "$NATIONAL"
~~~

For a full calendar year, supply combined all-month runs. The optional `--save-panels` preserves the January–November ranking inputs for future checks.

~~~sh
python 10_national_forecast/generate_forecast.py --month all --year 2025 \
  --policies-dir "$POLICIES" --activity-dir "$ACTIVITY" --spatial-dir "$SPATIAL" \
  --features-dir "$FEATURES" --save-panels --output-dir "$NATIONAL"
~~~

For a new forecast, change the year and all paths together. Complete the [annual Step 9 decisions](../09_regional_policies/README.md#6-prepare-a-new-year) first. Steps 10A and 10B use the fixed national rules.

## 5. Understand each filter

For January through November, any block flagged by a regional policy enters the policy group, including blocks selected by both sources. Other blocks form the original-only group. Most months divide the policy group into A and B. The table describes A. B contains the remaining policy blocks.

| Month | Regions | Group A or special treatment |
| --- | ---: | --- |
| [January](policies/01.json) | 39 | Top context score in each occupied 3 × 3 tile |
| [February](policies/02.json) | 38 | Top context score in each occupied 5 × 5 tile |
| [March](policies/03.json) | 35 | Top context score in each occupied 5 × 5 tile |
| [April](policies/04.json) | 33 | Activity rate at or above the 50th percentile |
| [May](policies/05.json) | 29 | Both original and policy flags set |
| [June](policies/06.json) | 25 | March dryness at or above the 50th percentile |
| [July](policies/07.json) | 26 | Top context score in each occupied 5 × 5 tile |
| [August](policies/08.json) | 30 | Top context score in each occupied 5 × 5 tile |
| [September](policies/09.json) | 28 | Top context score in each occupied 5 × 5 tile |
| [October](policies/10.json) | 28 | One policy group, plus the [historical amendments](october/README.md) when applicable |
| [November](policies/11.json) | 32 | Top context score in each occupied 5 × 5 tile |
| [December](policies/12.json) | 40 | [Activity, continuity, score reductions and geographic thinning](december/README.md) |

Tile winners maximise twice the activity rate rank plus three times the policy density rank minus the union density rank plus the agreement flag. Then each group has its own ranking weights. Higher scores come first. Equal scores favour smaller global block IDs.

Each group's limit is `min(group size, reference count × keep_bp // 10000)`. The reference may be the group itself, all policy blocks, all original blocks including overlaps, or the full union. Unused places do not transfer to another group. For example, in July 2025 the 19,407-block union produced 519 original-only, 2,076 A and 6,571 B alerts. The resulting 9,166 blocks still need the land check.

### October version selection

| Goal | Step 9 option | Step 10 option |
| --- | --- | --- |
| Published 2021–2025 maps through the national stage | Default V2 | Default `auto`, which applies V6 |
| Forecast a later October | Default V2 | Default `auto`, which applies V2 |
| Inspect the revised quota before historical changes | Default V2 | `--october-version v2` |
| Reproduce the original 2021–2025 version | `--october-version v1` | `--october-version v1` |

Older Step 9 October runs without a version are treated as V1. Regenerate Step 9 for the complete month to use V2 or V6. The revised run records two predictor matrices and their checksums. Keep them beside the manifest. Historical adjustments affect only alerts exclusively sourced from Regions 3 or 4. They never change forward forecasts.

## 6. Read the output

Use only directories whose top-level `manifest.json` says `COMPLETE`. A failed comparison or incomplete month leaves a `.partial` directory. Each monthly directory, for example `07_july/`, contains the following files.

| Files | Contents |
| --- | --- |
| `union.csv`, `union.npy` | Unique, ascending national block IDs before national filtering |
| `filtered.csv`, `filtered.npy` | National alerts after Step 10B. Omitted in union-only mode. |
| `v2.csv`, `v2.npy` | October V2 intermediate selections when applying V6 |
| `panel.npz` | Optional local ranking inputs for January–November |
| `summary.json` | Original, policy and overlap counts, decisions, checksums and comparison status |

The CSV includes the year, month, global block ID, centre latitude and longitude, model and policy flags, and JSON lists of contributing region labels. A flag describes the alert source. It is not a probability. An absent row means the list did not select that block. The NPY files contain the same IDs as signed 64-bit integers.

## 7. Compare with saved predictions

Add `--compare` to require exact ID agreement for a known issue. It checks the union and, unless using `--union-only`, the filtered list. October V6 checks V2 as well. Reference data consists of [hashes only](policies/reference.json). Missing references or mismatches stop the run. Use the same forecast inputs and fitted models. See [verification and limitations](VERIFICATION.md).

For a local archived issue, match Step 9 archive mode with `--model-outputs /path/to/model_outputs` or `--archive-run /path/to/one/run` in place of the two model directories. Use the same Step 5 fields where required. No remote login or production installation is used.

For January–November you can also compare one historical issue with `--panel /path/to/panel.npz --compare` instead of Steps 5, 7 and 8. The matrix must contain ascending `ids`, the boolean `policy` mask and the eight columns of `X` in the [documented order](FEATURES.md). A panel replay checks the selection from these scores. It bypasses predictor extraction. October V6 also requires the Step 9 matrices. December requires its regional forecasts.

~~~sh
python -m unittest discover -s 10_national_forecast/tests -v
python -m unittest discover -s 10_national_forecast/december -v
~~~
