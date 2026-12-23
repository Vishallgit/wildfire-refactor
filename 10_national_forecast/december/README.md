# Step 10B · December national block filter

The [Step 10 runner](../README.md) calls `december.select(branches, forecasts)` after the regional decisions are ready. It loads and verifies the fixed [December rule](../policies/12.json). It does not use observed fire outcomes, external elevation or weather layers, or a fitted national model.

## Inputs and output

Use all 40 external region labels as strings, including `10.0` and `10.1`. Each entry in `branches` is the pair of Step 9 original IDs and regional policy IDs. Each entry in `forecasts` supplies the full matching Step 9 ranking. Its `ranking.ids` and `ranking.logits` must cover the entire geographic region. The two alert lists alone cannot recover the regional score distribution.

The result is a sorted array of unique national block IDs and a receipt containing the stage counts and SHA-256 digests of the union and retained IDs. The digests cover the little-endian int64 bytes. Keep the original contributor lists for every surviving block when preparing the geographic handoff.

## Selection sequence

1. **Regional scores.** Check that the model-based alerts are the highest scoring blocks, breaking ties by ascending ID. For a region containing `n` blocks and `k` model-based alerts, the rate score is `log((k + 0.5) / n)`. For logit `s`, spatial mass is `log(k + 0.5) + 0.5 × s − logsumexp(0.5 × all regional logits)`.
2. **National union.** Merge each global block once. Record the presence of each branch and take the maximum of each score independently across contributing regions. Percentile ranks use average ranks for ties, subtract 0.5 and divide by the number of national blocks.
3. **Groups.** Count opposite-branch neighbours within a 10 km Earth-centred WGS84 chord distance. A shared block counts policy neighbours, including itself. The support bins are zero, one, two to five, and six or more. Combine origin (model only, policy only, both), support bin and rate quintile into a group ID using `(4 × origin + support) × 5 + quintile`, with all indices starting at zero. Remove the fixed group IDs in `REMOVED_GROUPS`.
4. **Model-only reductions.** Drop the lowest 26 per thousand of the remaining model-only alerts by raw-score percentile. Then drop the lowest 20 per thousand of the survivors using 65% rate percentile and 35% spatial-mass percentile. Round the number removed down after each pass. Smaller IDs win ties.
5. **Geographic thinning.** Add 0.4 to the mass percentile for policy membership and a further 0.2 for shared membership, followed by a deterministic ID tie-break. Visit alerts with priority strictly below `0.3243981276806994` from lowest to highest. Remove an alert only if at most six currently covered block-grid centres lose coverage within 5 km. Update the coverage counts immediately. This footprint includes off-mask grid centres and uses geodesic distances. Land screening and representative cell selection are separate later operations.

## Checks

Run the following from the repository root with the Step 9 dependencies installed.

~~~sh
python -B -m unittest discover -s 10_national_forecast/december -v
~~~

Set `DECEMBER_ARCHIVE_2026` to the original December 2026 forecast folder containing `regions/` and `policy_runs/` for the optional release comparison. The test computes the national IDs before reading the reference result.

During development, the portable filter was checked against six frozen December issues. Inputs for 2021–2025 came from the retained archive, and 2026 used its original run directory. Each input was matched to its recorded checksum. In every year the ordered output IDs, union and final digests, and intermediate counts matched the published release.

| December | Unique union | After groups | After reductions | Final blocks |
| --- | ---: | ---: | ---: | ---: |
| 2021 | 26,916 | 18,523 | 18,268 | 18,245 |
| 2022 | 26,413 | 14,717 | 14,530 | 14,466 |
| 2023 | 39,469 | 24,923 | 24,613 | 24,411 |
| 2024 | 44,886 | 24,577 | 24,227 | 23,960 |
| 2025 | 33,226 | 19,897 | 19,633 | 19,578 |
| 2026 | 30,547 | 17,598 | 17,416 | 17,161 |

The comparison starts with frozen regional forecasts and both regional alert lists. It verifies the national filter independently of upstream model training.
