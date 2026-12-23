# Step 12 · Comparison with the original atlas

The replay covered all 60 monthly releases in 2021–2025, plus December 2026, January 2027 and February 2027. It began with saved Step 10B national block lists and the original observed burned-area file. This checks the map and reporting path from those lists onward. The earlier training and national ranking stages were outside this replay.

## What matched

| Check | Result |
| --- | ---: |
| National forecast dates checked at both scales | 63 / 63 |
| Predicted map layers | 126 / 126 |
| Observed map layers | 120 / 120 |
| Historical recall results | 720 / 720 |
| Location CSV rows checked against IDs and grid coordinates | 1,485,801 / 1,485,801 |
| Geographic comparisons across 28 reporting areas per issue | 1,764 / 1,764 |
| Reference months with national observed counts checked against the burned-area file | 265 / 265 |

1. Regenerated [Step 10C and Step 10D](../10_national_forecast/VERIFICATION.md) using the saved national selections. All corrected block and representative cell IDs matched, including the October V6, December R3 and February 2027 V2 releases. The original models were unchanged.
2. Replayed [Step 11](../11_performance_evaluation/VERIFICATION.md) from the burned-area NetCDF file. All 720 historical results matched. The atlas results table preserved every historical predicted, observed, matched and missed count and percentage. The other 36 rows have pending observations and empty scores.
3. Compared the Step 12 locations and block footprints with the January–November release data. For December, converted the original display rectangles back to individual land positions and checked both the membership bits and map coordinates. Confirmed the additional January forecast against its saved display export and February against its final block and cell products.
4. Checked every row in the 126 coordinate CSVs for year, month, positive fire flag, ID and reconstructed centre coordinates. Checked dimensions, dates, scale and alert counts in the printable PNGs. The viewer and images use a new design. The comparison concerns geographic data and scores, without requiring pixel-identical styling.
5. Reconstructed comparable coverage using all eligible land observations in the reference period. National observed counts agreed for all 265 calendar months. Issued, comparable and historical counts matched the saved geographic tables for Australia, nine state and territory categories and 18 pyroregions.
6. Opened the generated folder locally in Chrome with networking disabled. Exercised every date at both scales, all historical distance choices, all reporting areas and the six pending layers. Checked mobile layouts, the two map views, PNG opening, CSV downloads and the street-map fallback. No live street tile service was needed for these checks.

| Forecast-only month | Alert blocks | Representative 500 m cells |
| --- | ---: | ---: |
| December 2026 | 16,982 | 9,128 |
| January 2027 | 10,086 | 5,478 |
| February 2027 | 2,653 | 2,723 |

These checks compare the atlas with the saved releases. The 2021–2025 scores measure historical recall. Each [regional policy](../09_regional_policies/README.md#which-years-inform-each-policy) uses the same calendar month in the preceding five years. The October 2021–2025 releases include the separate V6 national adjustments from Step 10B. Future recall remains unknown until observations are available.

## Repeat the checks

Follow the [run guide](README.md) to supply forecasts and evaluations. The `--verify-history` flag checks reference locations and Step 11 evidence for every historical date. `verify_atlas.py` checks output files against a completed manifest. The direct comparison of original atlas files and the browser checks above were separate release checks. The generator does not require the old server or the original website.
