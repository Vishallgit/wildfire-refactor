# Step 11 · Verification against the final historical releases

**720 of 720 results matched** across January 2021 to December 2025. Each of the 60 forecast months has two scales and six matching distances. Exact agreement here means the same predicted locations, observed locations and number of hits for every combination. Recall is a ratio of integer counts, so the comparison is independent of display rounding.

## What was replayed

1. Start from the saved [Step 10B national block lists](../10_national_forecast/VERIFICATION.md). Recreate the Step 10 input layout, then run the repository’s land correction and cell selector with their comparison checks enabled. All 60 corrected block sets and all 60 selected cell sets matched their releases. This check begins after the national filter. It does not retrain models or resolve the upstream January and July ranking inputs described in the Step 10 record.
2. Read the original `MODIS_VNP64A1_BA_005_Aus.nc` burned-area file with the Step 4 reader. Apply the monthly model footprint and the Step 10 land mask to the entire observation grid. All 120 sets of observed locations matched their historical counterparts. October uses the revised V6 release and December uses the final corrected R3 sets.
3. Calculate recall with the [full-history command](README.md#4-verify-the-720-historical-results). Check the predicted and observed ID hashes and the six hit counts against [reference.csv](reference.csv). All 720 exported rows also agreed with the separate atlas results table.
4. For January through November, all 110 archived per-observation match arrays agreed byte for byte. The December records provided locations and counts without the original per-location flags. For all 498,908 December block and cell observations, a separate check searched by three-dimensional Earth-centred chord distance, evaluated candidate pairs directly on WGS84 and reproduced every match bit. This independent calculation supplements the December comparisons with saved totals.
5. Reopen the 120 exported match arrays and recount the bits for every distance. Recalculate the predicted, observed, matched and missed counts for all 216 pooled summaries from the monthly CSV. Both full runs produced identical result and pooled CSV checksums.

The 60 forecast months from 2021 to 2025 define the evaluation period. Each [regional policy](../09_regional_policies/README.md#which-years-inform-each-policy) draws on the same calendar month in the preceding five years. The October releases also include the year-specific V6 national adjustments from Step 10B.

Matching the saved results verifies the scoring calculations for these releases. It does not establish how well future forecasts will perform.

## All 60 months pooled

Across the five years there were 1,008,941 predicted blocks and 429,810 representative cell alerts. Counts refer to location-months. A location can appear again in another month. Pooled recall divides total hits by total observed positives, separately for each scale.

| Distance | Blocks matched / 848,871 | Block recall | Cells matched / 6,807,780 | Cell recall |
| --- | ---: | ---: | ---: | ---: |
| Exact ID | 303,060 | 35.70% | 31,457 | 0.46% |
| 5 km | 527,222 | 62.11% | 4,188,068 | 61.52% |
| 8 km | 601,459 | 70.85% | 4,878,121 | 71.66% |
| **10 km** | **638,559** | **75.22%** | **5,165,862** | **75.88%** |
| 12 km | 661,516 | 77.93% | 5,349,347 | 78.58% |
| 15 km | 685,854 | 80.80% | 5,547,495 | 81.49% |

## Each calendar month pooled over 2021–2025

| Month | Results matched | Block recall within 10 km | Cell recall within 10 km |
| --- | ---: | ---: | ---: |
| January | 60 / 60 | 82.09% | 86.67% |
| February | 60 / 60 | 57.25% | 62.46% |
| March | 60 / 60 | 78.70% | 77.45% |
| April | 60 / 60 | 84.82% | 85.96% |
| May | 60 / 60 | 78.85% | 78.34% |
| June | 60 / 60 | 78.04% | 78.60% |
| July | 60 / 60 | 83.21% | 82.01% |
| August | 60 / 60 | 70.79% | 70.22% |
| September | 60 / 60 | 70.98% | 71.94% |
| October V6 | 60 / 60 | 73.65% | 75.78% |
| November | 60 / 60 | 71.24% | 73.25% |
| December | 60 / 60 | 67.45% | 71.10% |

## Repeat the comparison

Follow the [run guide](README.md). Use `--verify-history` to require the complete period. Use `--compare` to verify a subset. The historical replay used Python 3.12.3, NumPy 1.26.4, SciPy 1.15.3, pyproj 3.7.2 and netCDF4 1.7.3 on CPU.

The reference table stores 120 rows, one per month and scale. The ID digests use sorted, unique, little-endian signed 64-bit integers. The match digest uses unsigned bytes ordered by observed ID. Empty December match digest fields mean those original bytes were unavailable. All six December counts and both location digests are required.

| File | SHA-256 from the complete replay |
| --- | --- |
| `reference.csv` | `680927f522eab003513a4e622057b1d27fdc6342f136c46270295e8c091a93df` |
| `results.csv` | `82e3cb638fb8e54a66b37d1a22fb977bda9726ecca424c6f90d77e13820e5ab1` |
| `pooled.csv` | `e95b94a9c3b822d28ef603430bbb139e1e0501881f428a5a0fa0451e00abb660` |
