# Geographic reference assets

These files let the atlas run locally without downloading boundaries or reading the historical fire grids. The two compressed arrays contain geographic classifications and coverage flags only. The comparison table contains historical counts, with issued forecast values removed. Step 12 derives the alert counts from the user’s corrected block lists on each run.

| File | Contents |
| --- | --- |
| `australia.json` | State and territory polygons clipped to the map extent, simplified at 0.004 degrees and rounded for display. Includes eight capital locations. The simplified coast is a visual reference only. |
| `zones.npz` | Two arrays of 3,825,000 block-centre assignments on the national 1,700 × 2,250 grid. The keys are `state` and `pyro`. Positive labels index the corresponding list of areas in `observed.json`, starting at one. Zero is unassigned. |
| `coverage.npz` | One packed comparable-block mask per calendar month under `m1` through `m12`. Bits are in increasing global block ID order, least significant bit first. |
| `observed.json` | Fixed historical counts derived from the project’s monthly block-history tables. Each entry has national, state/territory and pyroregion totals. Separate unassigned counts allow both geographic breakdowns to reconcile to Australia. |

The original project classified the canonical block centres using the unsimplified boundaries. On a shared boundary the lower numbered classification wins. Regional scores and the land mask do not change when the background map changes.

To reproduce the coverage rule, take each month’s Step 3 ownership and Step 10C land mask. Start with blocks containing eligible land. For each target grid from 2004 through 2025 (through 2026 for January), remove a block if any eligible member has unknown burn status. On the remaining blocks count a positive once per year when at least one eligible cell burned. The reference footprint contains 1,736,982 blocks for January through November and 1,719,350 for December.

## Attribution

- State and territory polygons and block assignments adapted from © Commonwealth of Australia (Australian Bureau of Statistics), [Australian Statistical Geography Standard Edition 3, 2021](https://www.abs.gov.au/statistics/standards/australian-statistical-geography-standard-asgs/edition-3-july-2021-june-2026/access-and-downloads/digital-boundary-files/STE_2021_AUST_SHP_GDA2020.zip), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Pyroregion assignments adapted from [Cunningham et al., 2024](https://doi.org/10.6084/m9.figshare.24881856.v1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original polygons were converted to a block-centre index.
- Capital positions from [Natural Earth populated places](https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_50m_populated_places.geojson), public domain.
- Eligible land uses the [Step 10C mask](../../10_national_forecast/README.md#8-apply-the-land-and-water-correction) combining CSIRO land fraction and Geoscience Australia water bodies. Their respective source licences are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and [CC BY 3.0 AU](https://creativecommons.org/licenses/by/3.0/au/).
- The optional street background uses © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). The bundle contains no street tiles.
