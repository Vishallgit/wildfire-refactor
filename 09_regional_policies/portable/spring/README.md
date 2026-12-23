# April and May policy application

Use the [Step 9 runner](../../README.md) to produce forecast files. The regional functions here return the policy branch in selection order. The runner combines it with the model-based selection branch.

## New forecasts

`portable_spring.select(month, label, year, ranking, master, seasonal, settings)` accepts the shared ranking and the corresponding regional master produced from Steps 4 and 5. These two months have no extra seasonal directory or user-entered annual decision. Keep the complete history through the prior target month and predictors through the issue cutoff. Use the same block IDs, order and membership as the forecast.

| Month | Rules | Inputs |
| --- | --- | --- |
| April | 33 regions. A pool below 50 keeps every candidate. Regions 1–4 use their own staged filters. Regions 13, 14 and 17 use distance or footprint rules. The remaining 26 apply 10,626 ordered filters across the region files. | January and earlier predictors, earlier April labels and intervening history, cell membership and area. |
| May | 29 regions. Regions 5 and 24 keep the entire pool. Regions 16 and 22 keep the top 1%. The other selectors apply their published scores, geographic rules or combinations. | February and earlier predictors, May fire history for 2004–2020 and matching historical climate for rules requiring analogues. |

April rebuilds its recurrence and historical risk scores using only earlier observations. Its published feature calculation includes fitting auxiliary models. May reconstructs its historical summaries and analogue inputs from the master. `may_trees.npz` contains only the numeric prediction parameters for two fixed seasonal models and nine sets of three propensity models. No observation arrays or historical selections are packaged.

`portable_spring.yearly(month, label, year)` returns the candidate multiplier and applicable stopping rule. In May region 2, the budget uses 45% of a separate 2× count, clipped to regional size. In May region 11 the final fraction is 1/20 in 2024 and 4/25 otherwise. These settings do not require manual overrides. A stopping threshold can leave fewer or more candidates if a published stage removes a group together or cannot remove further blocks.

## Historical checks

`portable_spring.archived(month, label, year, ranking, release)` is only for the original 2021–2025 issues. It checks the forecast against the corresponding source record and applies the local selectors to saved pre-outcome predictors. It needs the original input archives and manifests. April region 3 uses the recorded weather costs in `climate_priorities.npz` for historical replay. April regions 14 and 17 read the matching area arrays. May regions 17 and 20 use their historical summaries. Preserve the original directory layout when moving the archive.

All 165 April and 145 May historical region-year decisions matched the saved ordered alert IDs using archived predictors. For a new issue, regeneration also depends on the supplied data and installed numerical libraries. The original historical predictor files are required for a complete comparison of rebuilt inputs.

From the Step 9 directory, run the synthetic checks with `python -B -m unittest portable.spring.test_spring`.
