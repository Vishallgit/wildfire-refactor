# Step 2 · Validate the monthly wildfire inputs

Use [validate_inputs.py](validate_inputs.py) for January through December. Select one forecast month or check a whole calendar year in one run. All months share the [file and variable register](../input_data/variables.csv). The target dates determine which slices of each monthly file the validator reads.

The validator reads local NetCDF files and writes diagnostic reports. It leaves the source files unchanged. It does no downloading, resampling, gap filling, feature generation, training or prediction.

## 1. Install and test the template

Use Python 3.10 or newer. Run these commands from the repository root in your Python environment. A GPU is unnecessary.

~~~sh
python -m pip install -r 02_data_validation/requirements.txt
python 02_data_validation/validate_inputs.py --mode template --strict
~~~

The bundled files should give this result.

~~~text
PASS  template  35 files required, 35 value scans completed
Placeholder layout only. Real model inputs are still required.
~~~

Template mode checks all 35 registered paths, variables, dimensions, types and placeholder markers. Each example must have the 2 × 3 sample grid and contain only missing values. The time-varying examples must contain just January 2001. Template mode accepts omitted units and checks any supplied units against the rules below. It takes no year or month.

## 2. Prepare the working data

Follow the [input folder guide](../input_data/README.md). Keep the real files **outside the Git checkout**. Point `--data-dir` at the directory containing the numbered folders. Keep one registered file per variable, with all its required dates in that file. The validator uses the register included with this repository even when the data are elsewhere.

| Directory | Files | Used for |
| --- | ---: | --- |
| `01_target/` | 1 | Observed burned area for training and evaluation |
| `02_static/` | 12 | Nine numeric layers and three categorical layers |
| `03_fuel/` | 10 | Monthly fuel and vegetation predictors |
| `04_ignition/` | 3 | Monthly ignition, time since fire and CAPE predictors |
| `05_climate/` | 9 | Monthly weather predictors |

Forecasting checks the last four folders only. If you omit `--data-dir`, the program checks the repository's `input_data/` directory. Real-data modes reject the bundled examples.

## 3. Choose the run

Replace `/data/wildfire` in the examples with your input directory. On Windows you can use a quoted path such as `"D:\wildfire\input_data"`. Use a target year of 2021 or later. Month names, three-letter abbreviations and numbers work, including `January`, `Jan`, `01` and `1`.

**Start with a quick check of the headers and dates.** This avoids a long raster scan if a file is missing or a coordinate is wrong.

~~~sh
python 02_data_validation/validate_inputs.py --mode forecast --year 2027 --month January --data-dir "/data/wildfire" --headers-only
~~~

**Check all required values for one forecast.** Forecast is the default mode. It never opens the observed fire target.

~~~sh
python 02_data_validation/validate_inputs.py --year 2027 --month January --data-dir "/data/wildfire"
~~~

**Check all 12 forecasts for a calendar year.** Overlapping predictor months are scanned once. A full year requires 35 distinct monthly layers per time-varying predictor plus one copy of each static layer. For 2027 this spans November 2024 through September 2027. Earlier forecasts can be checked individually as data arrive.

~~~sh
python 02_data_validation/validate_inputs.py --mode forecast --year 2027 --month all --data-dir "/data/wildfire"
~~~

**Check training history or evaluation observations.** The year and month always denote the prediction period. Use `--month all` with either mode to cover the year.

~~~sh
python 02_data_validation/validate_inputs.py --mode train --year 2027 --month Jan --data-dir "/data/wildfire"
python 02_data_validation/validate_inputs.py --mode evaluate --year 2027 --month Jan --data-dir "/data/wildfire"
~~~

### How the required months are selected

All ranges include both endpoints. For a forecast in month **T**, the last available predictor month is **T minus 3 months**. The 24-month window starts 23 months before that cutoff. The validator reads the entire time coordinate to check its integrity and only scans raster values in the selected windows.

| Mode | Files | Required coverage | Example for January 2027 |
| --- | ---: | --- | --- |
| `forecast` | 34 | 22 monthly predictors from T−26 through T−3 and 12 static predictors | November 2024 through October 2026 |
| `train` | 35 | Predictor windows for the same calendar month from 2004 through the year before T, plus the 12 statics. Observations cover the first through last historical target, including intervening support months. | Predictors from November 2001 through October 2025. Targets from January 2004 through January 2026. |
| `evaluate` | 1 | Observations for the selected period only | January 2027 burned area |

To check both training and the new forecast, run both commands. Evaluation checks the observed data needed for scoring. It does not calculate performance metrics.

## 4. Understand the checks

### Files and headers

Every selected file gets a header check before a full scan starts. If any required header fails, correct the reported errors and rerun. The validator skips all raster scans in that case.

| Check | Failure | Warning or accepted variation |
| --- | --- | --- |
| File register and identity | Invalid register order, group sizes, duplicate names or paths, missing or unreadable files, two selected entries pointing to the same physical file where detectable, or a change in file identity, size or modification time during validation | Extra `.nc` or `.nc4` files in the selected folders are reported and ignored. The check does not compare file contents for duplicates. |
| Variable and dimensions | Wrong internal name, nonnumeric data, wrong dimension order or placeholder in real mode | A different numeric type triggers a warning and a full scan checks for lossless conversion. The register specifies `band,lat,lon`, `time,lat,lon` or `lat,lon` for each field. |
| Grid | The real grid must have 6,800 latitudes and 9,000 longitudes. Coordinates must be finite, unmasked, one-dimensional and spaced at 0.005° from −44° latitude and 110° longitude. Absolute tolerance is 0.00001° for float32 and 0.00000001° otherwise. | A reversed axis gives a warning. The validator accounts for it when comparing cells. Downstream extraction must handle the same orientation. |
| Spatial metadata | Conflicting coordinate units, a recognised projected or rotated grid or an explicit incompatible EPSG identifier | Missing CRS metadata is allowed on matching coordinates. The validator uses pyproj to check geographic equivalence, including PROJ definitions, numeric EPSG codes and labelled codes. Review warnings for unrecognised declarations before proceeding. The reference is geographic WGS84, EPSG 4326, commonly called the 500 m grid. |
| Calendar | Missing, detached, empty, invalid, masked or duplicate month labels, including duplicate dates outside the requested window. Any gap in the required months fails. | Out-of-order dates give a warning and are matched by label. Accepted forms include numeric CF time with units, `YYYY-MM`, `YYYY_MM` and ISO dates or timestamps. Bare band numbers cannot establish dates. |
| Units | Conflicting units for a field in the list below | Missing units on a listed field give a warning for real data. Other fields have no enforced unit. No conversion is performed. |
| Quality flags | Unreviewed ancillary variables, quality flag variables or flag metadata that require a decoding rule | A category or target legend with values and meanings and no bit masks gives a warning to check its codes. |
| Fire metadata | Fill values, missing values or validity bounds hiding 0 or 1, nonidentity scale or offset, or reinterpretation as unsigned | The labels must retain their original meaning. |

Expected units are millimetres for AWRA and precipitation, degrees Celsius for temperature, metres per second for wind components, pascals for mean sea-level pressure, hectopascals for vapour pressure, joules per kilogram for CAPE, months for time since fire, degrees for slope and aspect, and dimensionless values for aspect sine and cosine. Unit labels alone cannot verify how a source was aggregated.

### Cell values

A full scan reads each required layer in strips or tiles. The three temperature fields are compared at matching geographic cells and month labels. A training scan may read many years of data.

| Check | Rule |
| --- | --- |
| Missing observations | NetCDF masks and nonfinite values are excluded. Unmasked nonfinite values give a warning. Genuine zeros count as observations. An entirely missing layer fails. Partial missingness is measured for each layer. |
| Optional missing limit | `--max-missing-pct 90` fails a layer if **more than** 90% of its cells are missing. Choose a limit from 0 to 100 appropriate for your data. The default has no percentage limit. The denominator is the entire grid, including ocean and other masked cells. |
| Numeric precision | Valid values must round-trip through the registered data type without loss. Ignition counts must also round-trip through float32. Overflow in the weighted statistics fails. |
| Category codes | Vegetation, landform and pyroregion must be integral, fit the registered type and fall strictly between −2⁶³ and 2⁶³. Codes such as 0 and 99 remain valid unless masked. More than 256 distinct codes gives a warning and omits the histogram. |
| Burned area | 0 means observed no fire. 1 means observed fire. −1 and masked cells are unknown. Any other finite, unmasked code fails. |
| Negative values | Values below −0.000001 fail for ignitions, precipitation, mean sea-level pressure, both vapour pressures and time since peak. Signed winds, temperatures, elevation and AWRA ETOT may be negative. |
| Temperature order | Each month must have valid cells in common. A cell violates the rule if minimum exceeds mean or mean exceeds maximum by more than 0.0001 °C. The month fails above 0.01% violations among common cells. See the `tmean` row for counts. |
| Physical ranges | Warnings cover kNDVI outside 0–1, slope outside 0–90°, aspect outside 0° inclusive to 360° exclusive, sine or cosine outside −1 to 1, and negative distances, population or time since fire. |
| Other review flags | Constant predictors and possible unmasked fill codes give warnings. The scan looks for −999 and −9999, +9999 on temperature, wind, vapour pressure, slope, aspect and kNDVI, and the lowest int32 value on vegetation and ignitions. Suspected codes are never silently replaced. |

## 5. Read the result and fix problems

Each run creates a new timestamped folder under `outputs/input_validation/` in the current working directory. Change the parent with `--report-dir`. Keep it outside the input directory. Reports can contain local paths and should stay outside version control.

| File | How to use it |
| --- | --- |
| `report.json` | Start here for the overall result, scan type, requested windows for each target month, file metadata, missing dates, warnings and errors. |
| `summary.csv` | Filter by file status and `values_checked`. A file can pass its header checks while the whole run fails before scanning any values. |
| `layers.csv` | Find the affected month, valid cell count, missing percentage, minimum, maximum, valid area, statistics, code counts and temperature checks. Static layers have a blank month. This file has only a header when no real raster values were scanned. |

The area statistics use WGS84 grid-cell surface areas. Numeric means and population standard deviations weight each valid cell by area. Aspect in degrees uses an ordinary linear mean. Area percentages cover the whole grid. They can differ from cell-count percentages because cell areas vary with latitude.

* **PASS** returns exit code 0 for the selected scope. For real inputs, confirm `scan` is `full` and every required file has `values_checked` set to true.
* **WARNING** returns 0 by default. Review the flagged files. Add `--strict` to return 1 for any warning while preserving the warning label in the report.
* **FAIL** returns 1. Correct the files or select a period with complete coverage, then rerun. Incorrect arguments and report location errors return 2.

For example, if the January 2027 forecast reports missing precipitation for October 2026, check that month's label and the precipitation file in `05_climate/`. A November layer cannot replace the missing October observation. After fixing the source, repeat the header check and the full scan.

A pass covers the selected source files and dates only. It cannot confirm the provenance of observations, availability of trained weights or completeness of later model stages.

## Run the automated tests

~~~sh
python -m unittest discover -s 02_data_validation/tests -v
python 02_data_validation/validate_inputs.py --help
~~~

Tests use the tracked placeholders and temporary synthetic files. They cover all twelve forecast months, training history, evaluation, grid and calendar errors, masks, numeric checks, reports and exit codes. No production observations are bundled.
