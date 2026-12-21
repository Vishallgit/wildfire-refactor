# Rebuilding the policy inputs for January–November

Use the [Step 9 command](README.md) with the Step 4, 5, 7 and 8 runs and the trusted monthly release. January and March also need the fitted Step 6 directory. The command calls `build_master.build` once per region when you supply the extracted inputs. December has its own [input reader](DECEMBER.md).

## Required inputs

- Prepare Step 4 in train or both mode for the forecast year. Retain the entire regional membership, initial support mask and historical label store.
- Prepare Step 5 in both mode for the same forecast year. Retain the layout, manifest and all 34 NetCDF variables. Policy calculations can use earlier observations as well as the forecast window. A forecast-only extraction lacks that history.
- Retain the monthly release's 2025 FORECAST_SOURCE.json for each region. January uses the external label under models. March to November use the internal R01-style folder. For February keep the original campaign's regional C_PREDICTIONS_FROZEN.json under `February_final_model/campaigns/C_FEBRUARY38_2021_2025/runs/20261024T212128Z/pairs/Rnn_2025/`. These records supply the archived geometry, feature contract and ID checksums. Their 2025 activity forecasts and spatial scores are never used to build new inputs.
- Install h5py and the prerequisites for Steps 4–6. Use fast local scratch space. For 100,000 blocks over 276 months, the uncompressed monthly runtime values and validity masks alone occupy about 40.6 GB. Allow additional space for compressed HDF5 partitions, the seasonal arrays, labels and other regions processed in the same job.

## What is created

1. The builder checks the region, year, map, initial observation support and slot membership. It recomputes the native cell IDs and their area from the Step 3 grid. It compares both ordered global block IDs and fragment IDs with the production file checksums.
2. It copies the required Step 4 historical target files through the prior year's model month, after checking their label shape and values. Evaluation-only folders are excluded.
3. It reads Step 5 through the selected month's forecast cutoff. The HDF5 partitions retain per-field values and validity by time, block and slot. Static partitions have one plane. Monthly ignitions retain their original integer representation.
4. It also writes memory-mapped yearly float32 arrays in block, time, slot and field order. The low 22 bits of each uint32 validity word correspond to the Step 5 monthly input order. Static values keep their float64 and int64 types and separate validity arrays.
5. The ready manifest is written last with the config, runtime receipt and SHA-256 references. Step 9 combines it with the current forecasts and any required seasonal arrays.

The new directory is temporary and scoped to forecast selection. It omits the original training diagnostics, evaluation observations and fitted models. Rebuilding requires the matching input files even when the policy releases and trained weights are available. A correct layout alone cannot recover removed historical data or establish identical results for revised data.
