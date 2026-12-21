# Prediction comparison record

## Update for the national handoff

The historical comparison below describes the original regional release. The revised October Region 3 V2 matched the released ordered IDs for 2021–2025. The V1 neighbourhood context used by the remaining regions also matched. The other 27 regions keep their historical decisions. The February 2027 exception records and all 38 pairs of regional reference hashes are now included. Its national merge was checked from the 37 existing branch files and the approved Region 30 selection. Full regional regeneration for February 2027 remains unverified. See the [national comparison record](../10_national_forecast/VERIFICATION.md).

## Original regional release

The standalone implementation reproduced **1,260 final policy block sets** across **307 distinct month–region combinations**. All 1,755 original 1× model block sets matched. The other 495 final selections lack the historical predictors needed for an independent comparison. They remain unverified.

Each comparison concerns the exact block IDs for one region and one forecast year. Counts alone do not qualify. The package has 1,955 historical settings entries, including the December 2021–2025 rules. The retained December comparison covers 2026 only.

| Month | Years | Regions | Original matches | Final matches | Regions with a final match |
|---|---|---:|---:|---:|---:|
| January | 2021–25 | 39 | 195 | 44 | 15 |
| February | 2021–25 | 38 | 190 | 51 | 18 |
| March | 2021–25 | 35 | 175 | 35 | 15 |
| April | 2021–25 | 33 | 165 | 165 | 33 |
| May | 2021–25 | 29 | 145 | 145 | 29 |
| June | 2021–25 | 25 | 125 | 70 | 15 |
| July | 2021–25 | 26 | 130 | 120 | 24 |
| August | 2021–25 | 30 | 150 | 150 | 30 |
| September | 2021–25 | 28 | 140 | 140 | 28 |
| October | 2021–25 | 28 | 140 | 140 | 28 |
| November | 2021–25 | 32 | 160 | 160 | 32 |
| December | 2026 | 40 | 40 | 40 | 40 |
| **Total** | | **383** | **1,755** | **1,260** | **307** |

## Evidence

- January–March comparisons used surviving pre-outcome activity distributions, scores and regional IDs. Some policies can resolve entirely from rank, geographic coverage, the issue year and the candidate count. The other 430 cases in these months need removed feature inputs.
- April and May matched all 310 historical selections using archived regional predictors. The exported numeric parameters for 29 May models matched the original model scores on 1,024 synthetic rows per model.
- June used original scores, surviving risk signals and prior score matrices where available. June regions 1–7, 9–11 and selected cases in 22–23 still lack the required input arrays. July matched every region except 1 and 2. August matched all 150 decisions, including the separate geographic area rule in region 27.
- All 440 September–November region-years matched the ordered release references. The comparison included cross-region selection order and the fixed annual parameters.
- December 2026 matched the original IDs, filtered IDs and combined regional lists for all 40 regions. Those lists contained 13,994 policy entries and 30,570 regional union entries before resolving cross-region overlaps.

The checks used the surviving forecast-time inputs, with no search for new policies. An additional isolated check on Windows used the packaged code with a local copy of selected pre-outcome input files. All 14 runs matched the bundled reference hashes. They covered February 14, March 35, June 8, July 3, 11 and 12, August 1, 12 and 27, and December 17. The five years for August 27 count separately. These checks are included in the table.

## Limits

The [reference file](policies/reference.json) contains only two SHA-256 hashes per reference case. Each hashes the sorted block IDs encoded as little-endian signed 64-bit integers. The reference lists are never used to select alerts. Step 9 checks the original and policy branches separately. The union is determined by those two sets.

A full historical regeneration from the original raw data remains unverified. Some archived tests start from saved intermediate predictor matrices, so they exercise the final filter without independently regenerating its predictors. Tests with synthetic inputs cover additional calculation paths. Matching the saved alerts measures implementation agreement. Forecast accuracy requires a separate comparison with later fire observations.

[Return to the running instructions](README.md)
