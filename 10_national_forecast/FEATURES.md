# Step 10B · National ranking inputs for January–November

The filter scores the distinct blocks selected by either regional branch in Step 9. It uses the original forecast and the information available at its issue date. Observed fires in the target month never enter these scores.

## What to supply

Use the same completed Step 7 and 8 forecasts that produced Step 9. Keep the original Step 5 extraction for the same issue and input vintage. When needed, pass its completed `forecast` or `both` directory with `--features-dir`. The reader selects the final month of the 24-month predictor window and the static slope layer. It skips the intervening feature history.

| Forecast | Precipitation month | Step 5 requirement for the national filter |
|---|---|---|
| January | October of the previous year | Precipitation |
| February, March | Unused | Neither layer |
| April | January | Precipitation and slope |
| May | February | Both layers optional |
| June | March | Precipitation |
| July | April | Precipitation and slope |
| August | May | Both layers optional |
| September | June | Both layers optional |
| October | July | Precipitation and slope |
| November | August | Precipitation and slope |

These requirements apply only to the national filter. Regional model fitting and Step 9 have their own requirements. Keep a complete extraction when one is available. In January and June, the reader includes slope if present, but the published policies give it zero weight. For May, August and September, omitting the entire Step 5 directory gives both unused columns a neutral value of 0.5. Neither column affects grouping or ranking in those months. The February and March implementations use just activity, the two neighbourhood counts and branch agreement. The four unused columns are zero.

The code checks the activity forecast year, predictor cutoff and training end. It checks the supplied Step 5 calendar, field order, grid, label, region index, map identity, layout checksum, ordered block IDs, field dates and masks. Use the original predictor vintage even if a newer extraction has the same grid. Matching block IDs alone cannot establish that two extracts contain identical rainfall or slope values.

## How one national row is built

1. Combine the original and policy lists by global block ID. Keep the contributing **external** region labels. For example, January label `5.1` uses internal folder `R06`.
2. For each contributing region, compute its first five values below. Each region contributes once to a given block, even if both its branches selected the block. A region sharing the block geographically contributes only if it selected that block.
3. Take the largest available value independently for each of the first five columns. For example, the highest regional activity and the highest spatial score can come from different regions.
4. Count neighbours on the national block grid. Set agreement to one if both branches selected the block anywhere in the country, even if their source regions differ.
5. For columns 1–7, rank the finite values across the **entire** national union, with ascending ranks starting at one. Ties receive their average rank. The percentile is `(rank − 0.5) / number of finite values`. Missing values get 0.5. Agreement remains binary.

The output of [features.py](features.py) is a float64 matrix with one row per distinct ID in ascending ID order. [national.py](national.py) applies the published monthly grouping rules, weights and count limits to this matrix.

| Column | Value before national ranking |
|---|---|
| 1 · Log model intensity | Log of the regional activity mean distributed across all regional blocks by their spatial scores, as defined below |
| 2 · Log activity rate | Natural logarithm of the floored activity mean divided by the full regional block count |
| 3 · Raw logit | Unfiltered Step 8 spatial score for this block in this region |
| 4 · Dryness | Negative area-weighted mean precipitation at the issue cutoff |
| 5 · Slope | Area-weighted mean static slope |
| 6 · Policy neighbours | Count of distinct policy blocks within two block rows and two block columns |
| 7 · Union neighbours | Same count across either branch |
| 8 · Agreement | One for selection by both branches, otherwise zero |

For columns 1 and 2, let `m = max(0.05, regional activity mean)`. For each raw spatial score `zᵢ`, set `dᵢ = 0.65 × (zᵢ − max(z))`. Column 1 is `ln(m) + dᵢ − ln(Σ exp(clip(dⱼ, −50, 0)))`. Both the maximum and the sum cover all regional blocks, including those outside the alert lists. Only the exponent in the sum is clipped.

For columns 4 and 5, use the 16 native positions in each 4 × 4 block. Include only valid observations inside the regional fragment. The weight of each cell is the WGS84 surface area of its 0.005° footprint at its latitude. Divide by the sum of the included areas separately for each field. A fragment with no valid area contributes a missing value.

The neighbourhood for columns 6 and 7 is a centred 5 × 5 window. It includes the centre whenever the block belongs to the counted set. Some policies also use fixed tiles for grouping. Those tiles start at the grid origin and do not move with the centre block.

## Checking a saved issue

Use `--save-panels` to retain the local `panel.npz` file for a future comparison. It contains sorted block IDs, the policy-membership mask and the ranked matrix `X`. Replaying that matrix checks the grouping and selection logic. It bypasses the extraction of the underlying predictors. A complete check of feature construction requires the corresponding regional forecasts and any required Step 5 layers.

Run the feature tests from the repository root with the Step 10 dependencies installed.

```sh
python -m unittest discover -s 10_national_forecast/tests -p test_features.py -v
```

The tests cover all eleven monthly paths, shared blocks, cell-area weighting, missing observations, region masks, predictor cutoffs, empty lists and grid edges.
