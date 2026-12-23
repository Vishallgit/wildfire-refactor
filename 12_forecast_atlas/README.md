# Step 12 · Australian fire forecast atlas

Build a single browser atlas from one forecast, all 12 monthly models or several years. Each month includes **two printable maps and two coordinate CSVs**. The viewer also shows performance for evaluated months and compares alert counts with earlier fires across Australia, nine state and territory categories and 18 pyroregions.

The atlas runs locally on CPU. Once built, it opens directly in a browser without Python, a web server, a cloud account or internet access. Only the optional **Streets** layer uses an online service.

## 1. Set up

Run the commands from the root of a full repository checkout. Use Python 3.12 or your existing Step 11 environment.

~~~sh
python -m venv .venv-atlas
. .venv-atlas/bin/activate
python -m pip install -r 12_forecast_atlas/requirements.txt
python 12_forecast_atlas/generate_atlas.py --check-assets
~~~

On Windows activate the environment with `.venv-atlas\Scripts\Activate.ps1`. The asset check reads the packaged geographic indices, 12 histories, land mask, region maps and comparison records. It does not generate a forecast.

## 2. Choose the forecast dates

Use completed run directories containing `manifest.json`. Replace every example path ending in `RUN` with your own run name. The repository provides the code, geography and aggregate comparison history. Supply your own forecasts and, for scored maps, your own [Step 11 evaluation](../11_performance_evaluation/README.md).

| Input | Contents |
| --- | --- |
| `--land-dir` | Corrected block locations and land footprints from [Step 10C](../10_national_forecast/README.md#8-apply-the-land-and-water-correction). |
| `--cells-dir` | The [Step 10D](../10_national_forecast/README.md#9-select-500-m-alert-cells) run created from that exact Step 10C run. The optional full grid is unnecessary. |
| `--evaluation-dir` | Optional Step 11 run from the same pair. Repeat for separate evaluations. A date without an evaluation appears as forecast only. |
| `--output-dir` | Destination outside completed input runs. Defaults to `outputs/atlas`. |

### Forecast only

For example, create both national maps for January 2027. The command checks the paired inputs and uses the selected alerts as issued. No observed fire data for that date are needed.

~~~sh
python 12_forecast_atlas/generate_atlas.py --year 2027 --month January --land-dir "outputs/land/land_2027_RUN" --cells-dir "outputs/cells/cells_2027_RUN"
~~~

The observed layer and distance control are disabled while observations are pending. To evaluate the forecast later, run Step 11 on the same pair and build a new atlas with its evaluation directory. A completed release stays unchanged.

### One month or one complete year with observations

~~~sh
python 12_forecast_atlas/generate_atlas.py --year 2025 --month November --land-dir "outputs/land/land_2025_RUN" --cells-dir "outputs/cells/cells_2025_RUN" --evaluation-dir "outputs/evaluation/evaluation_RUN"
~~~

Use `--month all` for a full year of paired runs. This is the default. Month names, abbreviations and numbers are accepted. Use `--year` to check the year recorded by Step 10. A single combined evaluation may cover several years.

### Several years or separate monthly runs

Reuse the [Step 11 runs table](../11_performance_evaluation/README.md#4-verify-the-720-historical-results). For example, a mixed `runs.csv` can contain the following rows.

~~~csv
year,month,land_dir,cells_dir
2025,all,outputs/land/land_2025_RUN,outputs/cells/cells_2025_RUN
2026,12,outputs/land/land_2026_RUN,outputs/cells/cells_2026_RUN
2027,1,outputs/land/land_2027_JAN_RUN,outputs/cells/cells_2027_JAN_RUN
2027,2,outputs/land/land_2027_FEB_RUN,outputs/cells/cells_2027_FEB_RUN
~~~

~~~sh
python 12_forecast_atlas/generate_atlas.py --runs-csv "runs.csv" --evaluation-dir "outputs/evaluation/evaluation_2025_RUN" --output-dir "outputs/atlas"
~~~

Paths in the CSV are relative to the CSV directory, or absolute. Include each year and month once. When using `--runs-csv`, specify the dates and run paths only in the file. You can mix evaluated and pending dates. Each evaluation directory must contribute at least one requested date. Duplicate evaluation dates, partial inputs and mismatched forecast fingerprints stop the build.

### Reproduce the release checks

Add `--compare` to check supplied forecasts and evaluations against the archived releases. For the entire historical comparison, supply every month from January 2021 to December 2025 and their matching Step 11 run. You may include December 2026, January 2027 and February 2027 forecasts in the same table.

~~~sh
python 12_forecast_atlas/generate_atlas.py --runs-csv "all_releases.csv" --evaluation-dir "outputs/evaluation/evaluation_HISTORY_RUN" --verify-history
~~~

`--verify-history` requires all 720 historical results to match. It also checks the exact locations of any additional issued forecasts. Omit the comparison flags for new forecasts outside the reference set. See [what was verified](VERIFICATION.md).

## 3. Read and share an atlas

Open the `index.html` printed after **COMPLETE**. Keep all sibling files and folders together. To transfer an atlas to another machine, zip the whole `atlas_<timestamp>` folder, extract it into an empty folder and verify the copy before opening its index. Reusing an old folder can leave stale exports behind. The bundle contains the actual locations you supplied. The generator does not publish it.

1. Choose the month and year. A link without a date opens the latest forecast. A month or year alone opens the latest matching forecast. If a link requests an unavailable or invalid date, the map and downloads stay hidden. Select a month and year under **Available forecasts**, then choose **Open forecast**.
2. Switch between **Blocks** and **500 m cells**. Blue shows alerts and red shows confirmed burns. Blocks display the eligible land cells within each 4 × 4 footprint. The cell map shows the selected native alert locations, including gap helpers. Small marks remain visible at national scale. Zoom in to inspect individual footprints.
3. Toggle the layers or choose **Side by side** for synchronised maps. Drag to pan, scroll or pinch to zoom and use Home to reset. The optional **Streets** control requests visible map tiles from OpenStreetMap. Leave it off for a fully offline view.
4. Choose exact ID or 5, 8, 10, 12 or 15 km. The initial distance is 10 km. This changes the recall readout while the issued locations stay fixed. A dash indicates undefined recall when observed data contain no fires. Pooled percentages use summed matches and observations from evaluated years only.
5. Select **Open PNG** for a print-ready forecast in a new tab. **Alerts CSV** gives the selected month and scale. **Results CSV** includes all months, both scales and all six distances. Blank observation and score fields indicate pending results.
6. Under **Block history**, choose Australia, a state or territory, or a pyroregion. The first chart compares the selected forecast with earlier observations in the same calendar month. The second pairs available forecast and observed counts for 2021–2025. Both charts count blocks even when the map displays cells.

To verify a copied folder, run the following command with its actual directory name.

~~~sh
python 12_forecast_atlas/verify_atlas.py "outputs/atlas/atlas_RUN"
~~~

The verifier rejects extra files, including unlisted CSV exports, and checks recorded file hashes, catalogue dates, PNG metadata and alert table lengths. It does not execute the atlas scripts. A folder ending in `.partial` is incomplete.

## 4. Output files and interpretation

| File | Meaning |
| --- | --- |
| `exports/YYYYMM/blocks.png` and `cells.png` | Forecast-only images at 3,060 × 2,700 pixels and 300 dpi. |
| `exports/YYYYMM/blocks.csv` | One row per positive corrected block. Includes year, month, global ID, centre latitude and longitude, `fire=1` and a 16-bit land membership field. |
| `exports/YYYYMM/cells.csv` | One row per selected 500 m location. Includes native ID, latitude, longitude, `fire=1`, parent block ID and the gap-helper flag. |
| `results.csv` | Predicted, observed, matched, missed, recall percentage and status for each distance. |
| `catalog.js`, `data/`, `history/` and `geography.js` | Local data for the viewer. Only requested dates get map layers. |
| `manifest.json` | Source fingerprints, number of evaluated dates, comparison totals and file checksums. |

The coordinate files are sparse lists of positive alerts. An absent location could be unselected or outside eligible land. For explicit zeros and excluded cells use Step 10D with `--full-grid`. Coordinates are WGS84 decimal degrees. An alert is a binary decision. Its footprint does not estimate burned area.

### Historical coverage

The packaged history contains aggregate fire-positive block counts for each calendar month from 2004 through 2025, with January extending through 2026. It uses a fixed set of blocks where all eligible cells have observations in every reference year. Step 12 applies the same coverage mask to your own forecast. This explains why chart counts may be smaller than map totals. The chart keeps this historical period fixed for new forecasts. The regional policy window moves forward each year.

Each block centre determines its state and pyroregion. Unassigned coastal centres stay in Australia's total. These reporting areas are distinct from the 383 model regions. December uses the split 40-region map.

The atlas shows **2021–2025** as the historical evaluation period. Each [regional policy](../09_regional_policies/README.md#which-years-inform-each-policy) uses fire observations for the same calendar month in the preceding five years. The atlas measures recall against fires observed in the forecast month. The October 2021–2025 maps and scores include the separate V6 national adjustments from Step 10B.

See [geographic data and attribution](geography/README.md) for the source and meaning of each packaged asset.

## 5. Run the tests

~~~sh
python -m unittest discover -s 12_forecast_atlas/tests -v
node --test 12_forecast_atlas/tests/test_map.js 12_forecast_atlas/tests/test_atlas.js
~~~

The optional JavaScript tests use Node.js 22. Generating or opening the atlas does not require Node.js.
