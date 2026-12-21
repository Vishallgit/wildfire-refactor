# Step 9 verification record

All 383 regional entries matched the final policy identities and Step 3 label sets on the Lambda model store. Original 1× block IDs matched all **1,755** historical comparisons. The final policy IDs also matched in **1,112** comparisons covering **271 distinct month–region combinations**. A match means the same block IDs, including empty selections. Matching only a count does not qualify.

| Month | Years | Registered regions | Original ID matches | Final ID matches | Regions with at least one final match |
|---|---|---:|---:|---:|---:|
| January | 2021–25 | 39 | 195 | 15 | 3 |
| February | 2021–25 | 38 | 190 | 53 | 17 |
| March | 2021–25 | 35 | 175 | 34 | 14 |
| April | 2021–25 | 33 | 165 | 160 | 32 |
| May | 2021–25 | 29 | 145 | 145 | 29 |
| June | 2021–25 | 25 | 125 | 40 | 8 |
| July | 2021–25 | 26 | 130 | 57 | 14 |
| August | 2021–25 | 30 | 150 | 128 | 26 |
| September | 2021–25 | 28 | 140 | 140 | 28 |
| October | 2021–25 | 28 | 140 | 140 | 28 |
| November | 2021–25 | 32 | 160 | 160 | 32 |
| December | 2026 | 40 | 40 | 40 | 40 |
| **Total** | | **383** | **1,755** | **1,112** | **271** |

## Scope of the comparison

- The ranking checks used archived activity forecasts and raw spatial scores. January came from the recovery archive. The three January rules that rely on ranks alone were also checked against the published policy hashes. The original January campaign needs restoring before using the archive command on that month.
- February through August used the regional runner and surviving historical inputs. The reviewed February region 14 runs used PyProj. August used the matching LightGBM runtime. Saved IDs served only as references after the policy calculation.
- September through November matched the ordered release hashes for both branches. The October 2021–2024 checks used the isolated regional selector and independently calculated original rankings. October 2025 used the full monthly adapter.
- December 2026 reproduced all 40 ordered original and policy lists and regional unions. The filtered lists contained 13,994 entries. The regional unions contained 30,570 entries before resolving overlaps across regions.

The **643 remaining historical comparisons** lack a verified final replay. Missing material includes the original January campaign on disk, static predictor partitions, monthly runtime arrays and fitted seasonal arrays. These gaps affect January–April and June–August. The program reports an error when a required asset is unavailable. It does not reconstruct a filtered list from the reference decisions.

## Fresh inputs

Synthetic tests cover the Step 7 and Step 8 interface for all regions, creation of native feature stores, additional October–November fire history, seasonal statistics and selection edge cases. The historical comparisons used surviving forecast-time inputs. A fresh end-to-end run for all 383 regions still requires real input data, matching fitted assets and the reviewed decisions for that issue. The evidence here concerns implementation agreement. It does not measure accuracy against subsequent fires.

[Return to the commands](README.md)
