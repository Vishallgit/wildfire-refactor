# September, October and November

These 88 regional policies run on local Step 9 inputs. Follow the [Step 9 guide](../../README.md) for the command line and [recent history](../../HISTORY.md) for the extra fire observations used by October and November.

## What ships here

- `month_09.json`, `month_10.json` and `month_11.json` contain the released regional multipliers, historical annual percentages and rule parameters. November's ordered removal stages are in `filters/Rnn.json`.
- `weights/` contains 235 gzip-compressed LightGBM text models. The loader verifies each uncompressed SHA-256 against `models.json` and loads it directly into memory. For releases that only use an initial sequence of trees, the included model ends at the last required tree. The registry records both tree counts and both checksums. September region 23 uses the first 400 trees of its neighbours' models, even where the neighbours' own decisions require fewer trees.
- `neighbours.py` reconstructs the coverage graphs using WGS84 distances and the supplied national block IDs. September and October use prior regions' policy alerts and later regions' model-based alerts, in release order. November applies the fixed filters within each region.
- October region 7 uses three regional means and standard deviations fitted to 2011–2020 conditions. Its approved blend uses the regional temperature, rainfall and shallow soil moisture anomalies. October regions with year-specific fitted models use the matching 2022–2025 model for historical forecasts, and the approved 2025 auxiliary key for later issues.

## Annual decisions

The Step 9 command uses [October Region 3 V2](region3_v2.py) by default. The base `month_10.json` includes the V1 record needed to reproduce the neighbourhood context for later regions in 2021–2025. When calling the Python interface directly, pass `october_v2=True` for revised October results. See [October versions](../../../10_national_forecast/october/README.md) for the national-stage adjustments.

For 2021–2025, pass an empty monthly settings object. To issue a later forecast copy the relevant `approval_MM.json`, set its year, and supply all reviewed fields in the month's settings. Empty fields have no default. The templates contain 9, 12 and 15 regional decisions respectively. October requires explicit approval for region 28. November requires confirmation that the historical rules remain appropriate.

The released small-pool rules differ by region. November region 4 applies its sequence even below 50 candidates. September regions 17 and 25 and November region 25 have no approved removal policy for pools of 50 or more. If a frozen rule cannot satisfy its required cap, selection stops for review.

## Python interface

`portable_autumn.select(month, year, context, settings)` expects all regions in a month. Each integer regional index maps to its Step 9 `ranking` and `master` path. The return value maps each external label to ordered block IDs for the model-based and policy selections. `portable_autumn.yearly(month, label, year)` returns the historical percentage for one region.

The optional `portable_autumn.archived(month, year, rankings, release)` comparison uses a private original pre-outcome predictor archive, with no reference decisions supplied to the selector. The portable forecast path uses the current regional masters. A checkout contains the rules and fitted auxiliary models only. Locally prepared forecasts, observations and predictor files are still required.
