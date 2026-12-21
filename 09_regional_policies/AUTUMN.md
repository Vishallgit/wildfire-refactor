# Regional policies for September, October and November

Each calculation uses the final monthly release and all its regions. For September and October, neighbouring regions influence the result. When processing a region, the selectors use surviving alerts from earlier regions and original model alerts from later ones. Always run a complete month in a fresh Python process. Each release installs its own import paths and observation guards.

## Required files

| Month | Production directory under the existing model store | Regions |
| --- | --- | ---: |
| September | `September_Model_Production/20261213_v1` | 28 |
| October | `October_Model_Production/20261213_v1` | 28 |
| November | `November_Model_Production/20261214_v1` | 32 |

Use the trusted original release tree with its Python modules, manifest, policies, geography, reference forecasts, fitted auxiliary models and regional feature definitions. The adapter checks the original manifest hash, selector code and regional registry. It resolves the former fixed geography path to the identical verified file in the release. Keep the production dependency environment available. The original releases used Python 3.10, NumPy 1.26.4, SciPy 1.15.3 and h5py 3.16.0. September and October require both LightGBM 4.7.0 and Numba. Enable Python assertions.

The September and October historical checks also passed on Linux with Python 3.12.3 and NumPy 1.26.4. To match the additional packages used in those checks, run the following in a dedicated environment with the base dependencies installed.

~~~sh
python -m pip install scipy==1.15.3 h5py==3.16.0 lightgbm==4.7.0 narwhals==2.24.0 numba==0.62.1 llvmlite==0.45.1
~~~

If the environment includes the optional `coverage` package, use version 7.8.2 for compatibility with this Numba release.

The monthly source run must contain a `pairs/Rnn_YYYY/C_PREDICTIONS_FROZEN.json` for each region and the forecast files referenced by each receipt. Preserve paths in the receipts. For new issues also supply the native regional master stores with the required predictor windows, geometry and historical observations, including prior fire recurrence. Forecast cutoffs are June for September, July for October and August for November. The two model score files alone cannot reconstruct the auxiliary policy features. A Git checkout alone does not include these operational inputs.

For a new September issue, regions 12–28 also use `DELIVERED_FEATURE_PARTITIONS/<field>/static.h5` for `elevation`, `slope`, `distance_major_roads`, `distance_railway` and `population`. Preserve each field's `values` and `valid` datasets and the `field` and `region_sha256` attributes. The October stores need `numeric_statics` and `numeric_valid`. November requires `source_contract_sha256` in the runtime receipt.

## Issue settings

For years 2021–2025 pass an empty settings object. The adapter verifies that the forecast records match that year, recalculates the original and policy selections and compares the ordered block IDs against the handoff hashes. September uses the saved annual predictor matrices. October runs the published historical selector for each region in a separate process. November applies the released filters directly to the saved, ordered annual candidate predictors. If any comparison fails the adapter stops.

For a new year, copy the month's `CAP_TEMPLATE_2027.json` to the issue folder, update the year and fill in the actual approval reference and reviewed percentages. Pass the contents of that file as the settings for this month. Never carry historical settings forward by default.

| Month | Required settings for a new issue |
| --- | --- |
| September | 9 reviewed percentages. The release accepts up to two decimal places. |
| October | 12 integer percentages including a separate decision for region 28. Confirm `authorize_region28`, `as_of_reviewed` and `auxiliary_model_key` 2025. |
| November | 15 positive integer percentages. Confirm `as_of_reviewed` and `apply_historical_rules`. |

The native selectors enforce further checks. For example, if November's fixed sequence cannot attain its cap the original code stops for review. Step 9 keeps that behaviour.

## Direct adapter check

The following is a diagnostic for a full November 2025 replay. Run it from the repository root with a complete November handoff, its original campaign and the matching environment. The public command in the [Step 9 guide](README.md) handles output files.

~~~sh
cd 09_regional_policies
python -B - /data/model_outputs/November_Model_Production/20261214_v1 /data/model_outputs/November_final_model/campaigns/C_NOVEMBER32_2021_2025/runs/20261122T025344Z <<'PY'
import json
from pathlib import Path
import sys
from autumn_runtime import select

release, campaign = map(Path, sys.argv[1:])
rows = json.loads((release / "stages/union/INPUT_MANIFEST.json").read_bytes())
pins = {row["region"]: row["frozen_forecast_sha256"] for row in rows if row["year"] == 2025}
pairs = select(release, campaign, 11, 2025, pins, {})
print(len(pairs), "regions verified")
PY
~~~

A successful replay reports 32 verified regions. The two arrays per region contain original and policy block IDs in selection order. These are regional decisions before national filtering.
