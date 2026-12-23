# October national adjustments

Run the [Step 10 command](../generate_forecast.py) with `--month 10` and the
corresponding Step 9 results. The default `--october-version auto` uses V6 for
2021–2025 and V2 for subsequent issues. Both require Step 9 V2. Use matching
V1 options in both steps only for an earlier historical comparison.

For example, to compare the October 2024 result using a local archived
national predictor panel and a completed Step 9 V2 run, run from the repository
root with your own local paths.

```sh
python 10_national_forecast/generate_forecast.py --month 10 --year 2024 --policies-dir path/to/regional_run --panel path/to/RANKS_2024.npz --compare
```

For a fresh issue, provide the corresponding activity, spatial and feature
directories as described in the [Step 10 guide](../README.md). Historical
amendments have no approved future rule. A new issue uses the V2 regional
decisions and national quota, with the year-specific caps supplied to Step 9.

## How the versions relate

1. [Step 9](../../09_regional_policies/portable/autumn/region3_v2.py) computes
   the revised Region 3 blend of soil moisture loss and heat with the regular
   coverage penalty at weight 90. Its 2021–2025 caps are 20%, 15%, 100%, 15%
   and 100%. Historical replacement leaves the other 27 regional policies
   unchanged by computing their neighbourhoods with the earlier R03 decision.
   Prospective runs propagate the new decision in region order.
2. Step 10A merges model-based and policy alerts from all 28 regions by
   global block ID. Step 10B applies the October [V2 quotas](../policies/10.json).
3. For V6, this module then applies the amendments for that issue year.
   Only blocks contributed by a single region across both branches can
   change. The amendments never create an ID outside the Step 10A union.
   Shared blocks retain their V2 status.

| October | Region 3 first pass | Region 3 groups | Region 4 final pass |
|---|---|---|---|
| 2021 | V3 drying and sparse neighbourhood tests | V5 | V6 |
| 2022 | V4 vegetation, time since fire and soil moisture tests | V5 | V6 |
| 2023 | Unchanged | Unchanged | V6 from the regional policy branch |
| 2024 | V4 vegetation, time since fire and soil moisture tests | V5 | V6 with support from model-based alerts |
| 2025 | Unchanged | Unchanged | V6 with support from model-based alerts |

## Inputs and calculation

The Step 9 run contains `october_R03.npz` and `october_R04.npz` with full
regional block IDs, column names and forecast predictors. Step 10 checks the
file digests in the Step 9 manifest. Keep these local with their run. Scoring
uses no fire observations from the forecast month.

- First compute means over all modelled blocks within 10 km, including the
  centre and counting missing predictor values as zero. Region 3 also retains
  the centre’s own spatial score. Percentiles use the entire single-region
  union, including blocks that missed the national quota. Ties use average ranks.
- V3 and V4 prune low-ranked national survivors. V5 can restore supported
  candidates, then drops low-ranked 5 km connected groups of up to ten blocks.
  Groups near restorations are protected. Each restoration needs another
  retained block within 3.2 km.
- V6 retains 40%, 54%, 31%, 38% and 38% of the eligible Region 4 blocks
  from 2021 through 2025. In 2023 the eligible set is the policy branch.
  Other years use national survivors. In 2024 and 2025 a second pass can
  restore up to 10 and 40 model-based alerts respectively with nearby support.
- Short distances use WGS84 surface measurements. The wider smoothing windows
  use Earth-centred chord distances. Integer quotas round down. Ties favour
  lower block IDs for retention and lower minimum IDs for retained groups.
  The signed predictor combinations and window sizes are in [the implementation](./__init__.py).

## Checking the result

The V6 run saves the intermediate `v2.npy` and final `filtered.npy` alongside
their CSV files. In `summary.json`, `decision.amendments.stages` records each
stage’s removal and restoration counts and SHA-256 digests. The following
pre-land counts were checked against the archived block IDs. The comparison
option verifies the union, V2 and final ID sets using their hashes.

| Year | V2 | After V3 or V4 | After V5 | Final V6 |
|---|---:|---:|---:|---:|
| 2021 | 25,301 | 24,446 | 24,035 | 23,852 |
| 2022 | 23,732 | 23,320 | 22,492 | 22,403 |
| 2023 | 82,759 | — | — | 82,700 |
| 2024 | 39,578 | 39,118 | 38,751 | 38,602 |
| 2025 | 55,983 | — | — | 55,768 |

Step 10B applies year-specific V6 national adjustments to the October
2021–2025 releases. These follow [Step 9](../../09_regional_policies/README.md#which-years-inform-each-policy),
where each region’s October policy uses the five preceding Octobers.
Land correction and cell assignment follow Step 10B.
