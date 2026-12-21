# Rebuilding regional inputs

Run the [Step 9 command](README.md) with the completed forecast inputs. The builder uses the verified Step 3 layout, [bundled geometry checksums](policies/geometry.json) and the data supplied locally. It requires no monthly release directory. December uses a separate [feature reader](DECEMBER.md).

## Required inputs

- Supply Step 4 in train or both mode for the requested year. Retain the membership, initial support mask and historical labels. Evaluation-only files are excluded.
- Supply Step 5 in both mode for the same year. Retain the layout and all 34 NetCDF predictor files. January–November calculations can use earlier observations in addition to the forecast window.
- Supply the matching Step 6 spatial or combined fit where seasonal inputs are required. The seasonal adapter checks the fit receipt, region and training dates before exporting mean and scale arrays.
- Keep Step 7 activity and Step 8 spatial forecasts for the requested year together. Their period, layouts, region labels and hashes must agree. The policy runner never trains the underlying activity or spatial networks.

## How the temporary store works

1. The builder checks the region and slot membership. It recovers cell IDs and footprint areas from the Step 3 grid. Ordered block and fragment IDs must match the production geometry.
2. It copies only historical labels from Step 4. October and November can require [additional history](HISTORY.md).
3. It reads Step 5 through the predictor cutoff. The field partitions preserve values and validity by date, block and slot. Static fields have one plane.
4. It writes float32 arrays by year in block, time, slot and field order. The low 22 bits in each validity word correspond to the ordered monthly inputs. Static fields retain their float64 and int64 values and separate masks.
5. The manifest lists the input files and their SHA-256 checksums. The runner applies the released policies, writes results, then discards the temporary store. June scoring history can be saved separately.

Use fast storage for `--scratch-dir`. For 100,000 blocks and 276 months, the uncompressed monthly values and packed validity masks alone occupy about 40.6 GB. Allow extra space for HDF5 files, seasonal arrays and labels. September–November keep an entire month of regional inputs available during selection. Earlier months normally process one region at a time.
