# Step 11 · National wildfire recall

Step 11 answers a single question. **What percentage of observed fire locations had an alert within the chosen distance in the same month?** It scores [Step 10C blocks and Step 10D representative 500 m cells](../10_national_forecast/README.md) separately. The same command handles one month, a full year or a batch of years. All 12 month maps and 383 month–region combinations are supported.

The 2021–2025 replay matched **720 of 720 historical results**. At 10 km, 638,559 of 848,871 observed blocks (75.22%) and 5,165,862 of 6,807,780 observed cells (75.88%) had a match. See the [comparison record](VERIFICATION.md) for all distances, inputs and limitations.

## 1. Install and check the package

Use a complete checkout and run commands from the repository root. Python 3.12 is the tested version. The evaluator works on CPU with local files. It needs no Lambda account, GPU, access key, training predictors, model weights or solver. You can also use the environment from Step 10.

~~~sh
python -m venv .venv-evaluation
. .venv-evaluation/bin/activate
python -m pip install -r 11_performance_evaluation/requirements.txt
python 11_performance_evaluation/evaluate.py --check-assets
python -m unittest discover -s 11_performance_evaluation/tests -v
~~~

On Windows use `.venv-evaluation\Scripts\Activate.ps1` for activation. The asset check validates the mask, all 12 maps, the comparison table and its 120 forecast fingerprints against Step 10. The tests exercise the calculation with small examples. **Historical scoring requires your own forecast and observation files.** The repository includes release counts and hashes only.

## 2. Gather three inputs

Keep the run directories intact. Use the folder containing each `manifest.json`, including all its monthly subfolders and files. Replace the example paths and `RUN` with the completed run names on your machine.

| Argument | Required input |
| --- | --- |
| `--land-dir` | Step 10C run with corrected block IDs and eligible land positions. |
| `--cells-dir` | Step 10D run produced from that exact Step 10C manifest. The selected cell file includes gap helpers. The optional full grid is unnecessary. |
| `--data-dir` | Root containing `01_target/MODIS_VNP64A1_BA_005_Aus.nc`. The observed burned-area file must cover the requested months on the aligned 6,800 × 9,000 grid. |
| `--targets-dir` | Alternative to `--data-dir`. Supply one completed [Step 4](../04_target_preparation/README.md) run in `evaluate` or `both` mode with all regions of each requested month in a single year. Training targets cannot substitute for held-out observations. |

Step 11 checks the year, region counts, map, land mask, version, paired manifests, file checksums, cell membership, coordinates, fire flags and Step 10D coverage record. Historical October requires V6 and later October uses V2. December requires the split 40-region map. Keep completed inputs unchanged while evaluating.

## 3. Evaluate one month or one year

This example checks October 2023 against the final historical release. The command is a single line so it also works in PowerShell.

~~~sh
python 11_performance_evaluation/evaluate.py --year 2023 --month October --land-dir "outputs/land/land_2023_RUN" --cells-dir "outputs/cells/cells_2023_RUN" --data-dir "input_data" --compare
~~~

For a complete pair of annual runs, use `--month all` (the default). This example uses the second observation option.

~~~sh
python 11_performance_evaluation/evaluate.py --year 2025 --month all --land-dir "outputs/land/land_2025_RUN" --cells-dir "outputs/cells/cells_2025_RUN" --targets-dir "outputs/targets/evaluate_2025_RUN" --output-dir "outputs/evaluation"
~~~

Each month produces 12 results. An annual run produces 144. Use a number, short name or full name for a single month. The year comes from the manifests and `--year` checks it. Omit `--compare` for new or changed forecasts. Wait for actual observations before evaluating a new forecast.

## 4. Verify the 720 historical results

Create `runs.csv` using this header. Relative paths start in the directory containing the CSV. Absolute paths also work. For example, if each year has a complete pair of runs, save this file in the repository root and replace the sample names.

~~~csv
year,month,land_dir,cells_dir
2021,all,outputs/land/land_2021_RUN,outputs/cells/cells_2021_RUN
2022,all,outputs/land/land_2022_RUN,outputs/cells/cells_2022_RUN
2023,all,outputs/land/land_2023_RUN,outputs/cells/cells_2023_RUN
2024,all,outputs/land/land_2024_RUN,outputs/cells/cells_2024_RUN
2025,all,outputs/land/land_2025_RUN,outputs/cells/cells_2025_RUN
~~~

For separate monthly runs use one row per month, such as `2021,1,archive/jan2021/land_RUN,archive/jan2021/cells_RUN`. Supply all 60 rows for a full monthly replay. A date can appear only once. With a CSV, put the years, months and both forecast paths in the file only.

~~~sh
python 11_performance_evaluation/evaluate.py --runs-csv "runs.csv" --data-dir "input_data" --output-dir "outputs/evaluation" --verify-history
~~~

Expect `60 months, 720 results, 720 verified against release records` followed by the completed output path.

| Mode | What passes |
| --- | --- |
| No comparison flag | Scores any supplied months with available observations. The evaluator works without the reference CSV. |
| `--compare` | Every requested month must match a stored release from 2021–2025. A subset is allowed. |
| `--verify-history` | Exactly January 2021 through December 2025 must pass all comparisons. A missing or extra month fails the run. |

Comparisons use the calculated counts and the exact forecast and observation location hashes. Where the archive provides individual matches, the comparison checks their hashes too. The reference never supplies a prediction or a match.

## 5. How a match is counted

1. Keep only 500 m cells within a model region and the land mask for the forecast month. Use the entire eligible area, including places far from all forecasts. The input reader preserves unknowns. Only a confirmed burn (`1`) is positive.
2. For blocks, count a 4 × 4 block once when any eligible cell burned. Deduplicate blocks shared by regions. Compare the block centres against Step 10C. For cells, compare each burned cell centre against the selected Step 10D locations, including helpers outside the originally selected blocks.
3. Match within the same month and scale across the national map. Exact means identical grid ID. The other checks use inclusive WGS84 centre-to-centre distances of 5, 8, 10, 12 and 15 km. The implementation uses a spatial index and evaluates ambiguous distances on the ellipsoid. A one-micrometre tolerance covers numerical rounding.
4. Count each observed location once per distance even if several alerts reach it. A single alert may match several observed locations. For example, three matched burns out of four give 75% recall regardless of how many alerts cover those three burns.
5. Calculate **recall (%) = 100 × matched / observed**. For pooled results, add the counts first. A month with confirmed observations but no burns has undefined recall, shown as a blank in CSV and N/A in the report. A month with burns and no alerts scores 0%. Missing months or entirely unknown land observations stop the run.

Step 10D checks whether the selected cells cover the forecast areas. Step 11 measures how many observed fires the forecasts reached. Recall alone cannot quantify false alarms.

**2021–2025 is the evaluation period.** Each [regional policy](../09_regional_policies/README.md#which-years-inform-each-policy) uses observations for the same calendar month in the preceding five years. For example, the May 2024 policy used the five Mays from 2019 to 2023. Step 11 compares the resulting forecast with fires observed in May 2024. The October 2021–2025 scores include the separate V6 national adjustments from Step 10B.

## 6. Review the outputs

Open the new `evaluation_<UTC timestamp>` folder under `outputs/evaluation` or the path supplied with `--output-dir`.

| File | Use |
| --- | --- |
| `report.html` | Open locally in a browser. Select blocks or cells, year and distance. The heatmap starts at 10 km. Keep the CSV beside it for the download link. |
| `results.csv` | One row per year, month, scale and distance. Includes predicted, observed, matched, missed and recall percentage. Distance 0 means exact. |
| `pooled.csv` | Results by calendar month across years, by year across months and overall. `all` marks a pooled dimension. A full replay produces 216 rows. |
| `YYYYMM/summary.json` | Modelled land, known and unknown counts, source checksums, forecast version, counts and location hashes. |
| `YYYYMM/blocks_matches.npz` and `YYYYMM/cells_matches.npz` | Sorted `observed_ids` and one `matched_by_radius` byte per observation. Bits 0–5 correspond to exact, 5, 8, 10, 12 and 15 km. These contain real locations. Keep them with your local data. |
| `manifest.json` | Completed month summaries, output hashes and the number of results compared. |

If a check fails, read the first `FAIL` message, check the input date and paired run folders, and rerun with corrected inputs. A folder ending in `.partial` is incomplete. Each run creates a new folder and leaves prior completed results untouched.
