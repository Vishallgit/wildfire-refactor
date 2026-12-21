# Steps 10A, 10B and 10C · National wildfire block forecasts

Start with a complete [Step 9](../09_regional_policies/README.md) run. The same command handles one month or all 12 months and 383 month–region combinations. After installation it runs locally on CPU. All national rules, October amendments and reference checksums are included. No cloud account, original project scripts or fire observations for the target month are required.

**Step 10A** merges the two regional alert lists by global block ID. **Step 10B** selects national alerts from that union. **[Step 10C](#8-apply-the-land-and-water-correction)** applies the common land mask to each 4 × 4 block and saves eligible cell positions. Run Step 10C separately if you already have the filtered national forecasts.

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

## 8. Apply the land and water correction

Run [land_water.py](land_water.py) from the repository root in the same environment. It needs one completed Step 10B directory and the files included in this repository. It reads the forecast year from the manifest. The optional `--year` checks that you selected the intended run. No cloud login, GIS installation, target observations or extra downloads are needed.

### Check the package

~~~sh
python 10_national_forecast/land_water.py --check-assets
~~~

This checks the fixed mask against the original 61,200,000 grid positions, loads all 12 Step 3 maps and checks the 63 reference records against Step 10B. It does not run an accuracy evaluation.

### Correct one month or a full year

Point `--national-dir` at the directory containing the Step 10B `manifest.json`, one level above the monthly folders. Replace the sample run path with the path printed by Step 10B.

~~~sh
python 10_national_forecast/land_water.py --national-dir outputs/national/national_2025_RUN --month July --year 2025 --output-dir outputs/land
~~~

For a complete annual run, use the same command with `--month all` (the default). To verify a historical reproduction, add `--compare` as in this example.

~~~sh
python 10_national_forecast/land_water.py --national-dir outputs/national/national_2025_RUN --month all --year 2025 --output-dir outputs/land --compare
~~~

Use one command per run directory if you ran the months separately. Omit `--compare` for a new forecast. The comparison requires exact matches to the saved Step 10B IDs, retained IDs, removed IDs and eligible cell positions for a [known issue](VERIFICATION.md#step-10c-replay). Unavailable references or mismatches stop the run.

The program checks completion, month, year, region count and checksums down to `filtered.npy` and `filtered.csv`. A Step 10A union is insufficient. For October it requires final V6 through 2025 and V2 from 2026 onward. Use the default Step 10B version for these runs. The V2 intermediate file in a historical V6 run is ignored.

### Which cells qualify?

Each block has 16 possible 500 m cells. For each position, the program checks both the month's [Step 3 region map](../03_spatial_preparation/README.md) and the [shared land mask](masks/mask_metadata.json). The cell must belong to a modelled region and pass both geographical tests at its centre.

1. The containing CSIRO 100 m pixel has more than 50% land.
2. Geoscience Australia's water layer classifies the centre as land (class 2). Mapped ocean, lakes, rivers, unclassified and missing positions are excluded. Water wins boundary ties.

One eligible cell anywhere in the block keeps the alert. This includes eligible cells across a region boundary, even when only the neighbouring region raised the alert. December uses the final whole-block rule across all 40 regions, including `10.0` and `10.1`. A retained block keeps its original ID and centre. A block with no eligible cells is removed without replacement. The map is fixed across years and cannot reflect temporary flooding or seasonal water levels.

### Read the corrected outputs

The command creates a new `land_YEAR_TIMESTAMP/` directory. The input files are unchanged. Use a run only when its manifest says `COMPLETE`. A failed run may leave a `.partial` folder.

| File in each monthly folder | Contents |
| --- | --- |
| `blocks.csv` | Retained Step 10B rows with the original source flags and region lists, plus `modeled_land_slot_bits` and `eligible_cells` |
| `removed.csv` | Dropped Step 10B rows with zero eligible cells |
| `blocks.npz` | Aligned `global_block_id`, `centre_latitude`, `centre_longitude` and `modeled_land_slot_bits` arrays, plus a separate `removed_global_block_id` array |
| `summary.json` | Counts, map and file checksums, input record and optional comparison result |

The 16-bit integer records eligible positions in row order. Bit `4 * row + column` is set for an eligible cell. Rows run south to north, columns west to east, both starting at zero. For example, December 2026 block `1015122` has value `62208`, so positions 8, 9, 12, 13, 14 and 15 are eligible. The centre remains at latitude −34.9725, longitude 117.4475. Step 10D selects individual fire cells from the eligible positions. Eligibility alone does not assign a fire value.

### Mask sources and adaptations

The project sampled both datasets at the centres of its EPSG:4326 grid and combined their classifications into one compressed boolean array. The [metadata](masks/mask_metadata.json) records the source files, versions, original checksums and grid definition.

- Liu, Ning (2024). [Australian Land Fraction and Derived Masks](https://doi.org/10.25919/a9y2-hj91). CSIRO Data Collection. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Geoscience Australia (2011). [1 second SRTM derived water bodies mask](https://data.gov.au/data/dataset/806f5248-9c3e-42e0-9c2d-2d18cf8ff265). [CC BY 3.0 Australia](https://creativecommons.org/licenses/by/3.0/au/).
