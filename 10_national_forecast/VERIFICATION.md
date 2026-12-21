# Step 10 · Comparison with released forecasts

The comparison covers 63 distinct monthly issues. These are the 60 months of 2021–2025, December 2026, January 2027 and February 2027. Each issue counts once. October uses the revised union and final historical V6 block selection. Earlier October versions are checked separately.

| Stage | Exact set matches | Partially verified |
| --- | ---: | ---: |
| 10A · National union | 63 | 0 |
| 10B · National filter | 53 | 10 |
| [10C · Land and water correction](#step-10c-replay) | 63 | 0 |
| [10D · Representative 500 m cells](#step-10d-replay) | 63 | 0 |

Steps 10A–10C check global block IDs. Step 10C also checks all eligible cell positions. Step 10D checks individual native cell IDs. These comparisons measure agreement with the released implementation. A forecast accuracy evaluation would require observed fires.

## What the checks used

- **Step 10A.** The merger reconstructed the national lists from saved regional branches or from each block’s original and policy source memberships. Reconstructing branches from provenance checks deduplication and membership handling. It does not independently regenerate the upstream forecasts. The December check used all 240 frozen regional decisions across six issues.
- **February, March, May, August and September 2021–2025.** The new code recalculated national inputs from the frozen regional score arrays, activity estimates and alert memberships. Every filtered block ID matched in all 25 issues.
- **April, June and November 2021–2025.** The saved eight-column national ranking matrices supplied the original weather and slope ranks. The national selection matched all 15 releases. Recalculating the non-weather columns from the surviving model forecasts also agreed.
- **October 2021–2025.** Step 9's revised Region 3 outputs and the original neighbour context matched the saved orders for all five years. The V2 national selector matched the five frozen input panels. The 11 applicable historical adjustment stages reproduced the archived IDs, including all five final V6 outputs. We also checked V1 separately. The [October guide](october/README.md) lists the intermediate counts.
- **December 2021–2026.** The filter used regional score arrays and alert lists and matched all six issues through grouping, reductions and geographic thinning. A clean checkout also ran the Step 9 and Step 10 commands together on the archived December 2026 inputs. See [December results](december/README.md).
- **January 2027.** The saved national scoring matrix reproduced all 10,181 filtered IDs. The 18,632 input IDs were also matched to the regional source memberships.
- **February 2027.** The initial branch folder had 37 regions. The approved Region 30 top-90 exception completed the 38th. The resulting union matched all 7,365 IDs and the original provenance. A separate filter replay from final memberships and model forecasts matched all 2,666 national alerts. This comparison does not establish that all 38 policies can be regenerated from the deleted raw inputs.

## Step 10C replay

The packaged [land correction](land_water.py) ran on the archived Step 10B selections for all 63 issues. The replay used the Step 10B file writer to put the saved IDs into the current input format. Source labels were placeholders for this check. The correction reads cell ownership directly from the published Step 3 maps.

We reopened each generated `blocks.npz` and checked the retained IDs, removed IDs and every retained block's 16-bit cell mask against the production arrays. All three comparisons matched in all 63 issues. For October V6, the archive records the input and retained lists, so the removed list is their set difference. December uses the final whole-block R3 release. The mask also matched the combined CSIRO and Geoscience Australia tests at every one of the 61,200,000 grid positions.

These are sums across monthly forecasts. The same location can appear in multiple months. Eligible cells are candidates for Step 10D.

| Forecasts | Step 10B blocks | Removed | Retained | Eligible cells |
| --- | ---: | ---: | ---: | ---: |
| 2021 (12 months) | 150,434 | 1,240 | 149,194 | 2,347,028 |
| 2022 (12 months) | 168,187 | 1,448 | 166,739 | 2,627,824 |
| 2023 (12 months) | 282,084 | 1,621 | 280,463 | 4,430,107 |
| 2024 (12 months) | 211,174 | 1,150 | 210,024 | 3,314,923 |
| 2025 (12 months) | 203,207 | 686 | 202,521 | 3,207,742 |
| December 2026 | 17,161 | 179 | 16,982 | 268,228 |
| January 2027 | 10,181 | 95 | 10,086 | 160,366 |
| February 2027 | 2,666 | 13 | 2,653 | 41,810 |
| **63 issues** | **1,045,094** | **6,432** | **1,038,662** | **16,398,028** |

Use [Step 10C with `--compare`](README.md#8-apply-the-land-and-water-correction) to repeat the checks for a matching Step 10B run. [Reference values](masks/reference.json) are SHA-256 digests of the ascending input, kept and removed IDs (little-endian signed 64-bit), plus the cell masks in kept ID order (little-endian unsigned 16-bit). They are consulted only after correction. This stage can be verified from saved selections even where [Step 10B inputs are missing](#remaining-gaps). It does not establish that those upstream selections can be rebuilt.

## Step 10D replay

All 63 runs matched every selected native cell ID. The comparison used the retained Step 10C blocks, the published monthly region maps and the packaged land mask. For each issue we reran the selection and compared the resulting IDs directly with the saved array. October uses the corrected V6 selections, December the final R3 geometry and February 2027 the final V2 cell release.

| Across 63 monthly forecasts | Count |
| --- | ---: |
| Input alert blocks | 1,038,662 |
| Selected 500 m locations | 447,139 |
| Selected gap helpers, included in that total | 1,472 |
| Protected block centres checked | 4,320,270 |
| Protected 500 m centres checked | 61,522,641 |
| Missed protected centres at either resolution | 0 |

The counts sum monthly forecasts. A location selected in two months counts twice. The [independent verifier](verify_coverage.py) uses a separate spatial search and checks borderline distances on WGS84. It also checks that every selection is unique, on eligible land and in the allowed candidate set.

A second pass exercised the Step 10C and 10D commands on all 63 issues. It used the saved Step 10B IDs with placeholder source labels, as in the land replay. With `--compare --full-grid`, every exported CSV and NPZ matched the released cell positions. Full grids had exactly the same positive IDs, zero on all other eligible cells and −1 outside the modelled land. The original releases provided point locations. The full-grid encoding is a new export convention.

An additional local annual run used a small synthetic 2028 example with the 12 real region maps. This exercised the ordinary time limits without a historical reference. It tests the workflow and supplies no evidence about 2028 fire activity.

### Selected 500 m locations

| Month | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | ---: | ---: | ---: | ---: | ---: |
| January | 2,874 | 3,690 | 4,182 | 6,718 | 6,138 |
| February | 2,490 | 3,251 | 3,338 | 2,964 | 2,383 |
| March | 2,823 | 5,661 | 4,892 | 4,192 | 4,293 |
| April | 6,820 | 9,222 | 11,750 | 10,945 | 9,074 |
| May | 9,136 | 10,189 | 10,260 | 8,309 | 6,963 |
| June | 5,193 | 5,449 | 6,470 | 5,887 | 5,381 |
| July | 3,964 | 3,896 | 4,621 | 5,091 | 4,515 |
| August | 4,519 | 6,019 | 7,752 | 7,067 | 5,989 |
| September | 2,154 | 1,640 | 4,551 | 2,716 | 2,466 |
| October | 11,276 | 11,852 | 23,188 | 16,732 | 19,557 |
| November | 8,394 | 6,399 | 12,397 | 8,930 | 7,952 |
| December | 10,402 | 8,393 | 12,982 | 12,717 | 10,742 |
| **All months** | 70,045 | 75,661 | 106,383 | 92,268 | 85,453 |

| Later forecast | Alert blocks | Selected cells | Selected gap helpers |
| --- | ---: | ---: | ---: |
| December 2026 | 16,982 | 9,128 | 19 |
| January 2027 | 10,086 | 5,478 | 9 |
| February 2027 | 2,653 | 2,723 | 7 |

To repeat the check, use [Step 10D with `--compare`](README.md#9-select-500-m-alert-cells) and a completed Step 10C run. A matching date and block ID checksum activate the recorded search budget. Every selection is calculated again. The reference digest is SHA-256 over ascending signed 64-bit little-endian native IDs. The selected locations and training observations are excluded from the repository.

The command reports coverage and ID equality separately. A different solver build or time limit can change which equally suitable locations are selected. The 63 matches establish reproduction from the retained block lists. The [upstream limitations](#remaining-gaps) still apply when starting from raw inputs.

## Integrated checks

The packaged Step 9 and Step 10 commands also ran together for all five historical Octobers. Step 9 used the original regional forecast inputs and the portable rules, including Region 3 V2. Step 10 used the resulting 28 regional outputs, the saved V2 ranking matrix and the Region 3 and 4 predictors from Step 9. Every run matched the regional references, union, V2 and V6 IDs. The ranking matrix replaces the missing Step 5 weather and terrain inputs for this test.

In the clean local export, 70 tests passed across Steps 9 and 10. Two optional archive tests were skipped locally. The archived December 2026 comparison ran separately on the original forecast data.

## Remaining gaps

**January 2021–2025.** Both policy groups matched exactly in all five years. Rebuilding the original-only ranking needs the missing October rainfall ranks for those issues. No complete historical national scoring matrix was found.

**July 2021–2025.** The original-only and B groups matched exactly for the revised production union in all five years. Group A needs the April dryness and slope ranks for that same union. The earlier release used a different Region 2 selection, so its ranks are unsuitable. Its separate five-case replay succeeded but does not count toward the revised results.

For these ten issues the published totals below serve as reference values. A full run with the matching forecasts and Step 5 inputs can use `--compare` to test the missing cases. No unverified case is counted as a complete match.

## Reference block counts

The left number is the size of the unique national union. The right number is the number of alerts after national filtering, before land and water correction.

| Month | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | ---: | ---: | ---: | ---: | ---: |
| January | 12,339 → 4,318 | 13,145 → 6,463 | 14,999 → 7,283 | 25,111 → 12,322 | 19,666 → 11,261 |
| February | 7,715 → 2,407 | 10,143 → 3,465 | 10,000 → 3,408 | 9,819 → 3,065 | 7,046 → 2,423 |
| March | 13,396 → 4,972 | 25,962 → 11,920 | 25,315 → 9,332 | 21,651 → 7,831 | 19,192 → 7,609 |
| April | 17,110 → 12,161 | 31,312 → 22,881 | 40,812 → 28,612 | 35,829 → 26,149 | 27,050 → 19,845 |
| May | 33,330 → 24,593 | 41,528 → 30,953 | 42,157 → 32,015 | 35,134 → 25,764 | 31,613 → 23,538 |
| June | 25,812 → 14,759 | 23,121 → 13,968 | 30,561 → 17,790 | 26,696 → 15,226 | 24,487 → 15,005 |
| July | 20,449 → 9,276 | 18,091 → 8,016 | 21,036 → 9,676 | 27,220 → 12,251 | 19,407 → 9,166 |
| August | 18,225 → 11,535 | 24,735 → 15,107 | 38,520 → 18,928 | 27,348 → 16,450 | 23,396 → 13,675 |
| September | 23,290 → 4,184 | 18,062 → 2,764 | 47,629 → 14,606 | 47,649 → 4,809 | 17,223 → 4,084 |
| October | 37,476 → 23,852 | 39,159 → 22,403 | 111,606 → 82,700 | 73,417 → 38,602 | 73,241 → 55,768 |
| November | 42,976 → 20,132 | 42,463 → 15,781 | 56,483 → 33,323 | 56,947 → 24,745 | 53,161 → 21,255 |
| December | 26,916 → 18,245 | 26,413 → 14,466 | 39,469 → 24,411 | 44,886 → 23,960 | 33,226 → 19,578 |

| Later issue | Union | Filtered |
| --- | ---: | ---: |
| December 2026 | 30,547 | 17,161 |
| January 2027 | 18,632 | 10,181 |
| February 2027 | 7,365 | 2,666 |

## Repeating the checks

Follow the [run guide](README.md) and add `--compare`. The two values in each [reference record](policies/reference.json) are SHA-256 digests of the union and filtered IDs, respectively. IDs are sorted, unique, signed 64-bit integers in little-endian order. October keys also identify V1, V2 or V6. The selector never reads the reference list to decide which blocks to keep.

The local tests cover all 383 regional handoffs, monthly ranking groups, map and year mismatches, missing regions, tampering, empty groups, spatial ties, October version routing and December coverage. A separate comparison with the original ranking routines on 180 synthetic inputs matched after preserving the monthly floating-point summation order. Synthetic tests do not substitute for the missing historical inputs.
