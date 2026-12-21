# Step 3 · Reproduce the final monthly regions

Generate the region map used by each monthly wildfire model on the Australian 0.005° grid. Choose a month or generate all twelve. The twelve [final definitions](regions/) travel with the code, so the same command works offline. Each definition is fixed across forecast years.

## Run from the repository root

Use Python 3.10 or later. If you installed the Step 2 requirements, you already have the required packages.

~~~sh
python -m pip install -r 03_spatial_preparation/requirements.txt
python 03_spatial_preparation/prepare_spatial.py --month January
~~~

For all twelve NetCDF maps and their region lookup tables, run

~~~sh
python 03_spatial_preparation/prepare_spatial.py --month all
~~~

To include the model's 4 × 4 block fragments, add `--blocks`. This takes more time and disk space.

~~~sh
python 03_spatial_preparation/prepare_spatial.py --month Jan --blocks
~~~

Use full month names, three-letter abbreviations, numbers from 1 to 12, or `all`. The example commands create a new timestamped folder in `outputs/spatial/`. Use `--output-dir` to change its parent. Each month is saved in a separate directory such as `01_january/`. Ignore any `.partial` directory left by an interrupted run.

The region maps can be reproduced without predictors, fire observations, model weights, a GPU or a Lambda instance. Before combining these regions with input data, run [Step 2](../02_data_validation/README.md) and align each input's axes with the grid below.

## Final region coverage

| Month | Regions | Assigned cells | Regional block fragments |
| --- | ---: | ---: | ---: |
| January | 39 | 27,825,869 | 1,760,112 |
| February | 38 | 27,825,869 | 1,760,078 |
| March | 35 | 27,825,869 | 1,759,221 |
| April | 33 | 27,825,869 | 1,758,893 |
| May | 29 | 27,825,869 | 1,757,846 |
| June | 25 | 27,825,869 | 1,757,096 |
| July | 26 | 27,825,869 | 1,757,613 |
| August | 30 | 27,825,869 | 1,757,823 |
| September | 28 | 27,825,869 | 1,757,037 |
| October | 28 | 27,825,869 | 1,757,476 |
| November | 32 | 27,825,869 | 1,758,394 |
| December | 40 | 27,546,095 | 1,742,688 |

**December excludes Tasmania.** The other eleven months include 279,774 additional Tasmanian cells. Keep unassigned cells separate from fire or no-fire predictions. A region number is specific to its month, even when two months have the same total number of regions.

## December region 10

The December production model uses two separate areas within the former region 10. The outer area keeps index 10. The middle area uses the new index 40 so that regions 11 through 39 keep their existing numbers. Use the exact string label when selecting a model.

| Model label | Area | Internal index | Block file | Assigned cells | Block fragments |
| --- | --- | ---: | --- | ---: | ---: |
| `10.0` | Outer | 10 | `R10.npz` | 339,561 | 21,761 |
| `10.1` | Middle | 40 | `R40.npz` | 330,518 | 20,956 |

The two areas cover all 670,079 original cells exactly once. They share 257 national blocks along the boundary. Each area has its own membership mask and fragment ID in those blocks. This raises the number of regional fragments by 257 while the number of distinct blocks stays the same. Both production fragment IDs retain the parent code `R10`, with `R10_SPLIT_OUTER` or `R10_SPLIT_MIDDLE` as the prefix.

To regenerate December's map and all 40 regional block files, run

~~~sh
python 03_spatial_preparation/prepare_spatial.py --month December --blocks
~~~

For a previous combined-region run, rebuild December in order using [Step 4 targets](../04_target_preparation/README.md), [Step 5 predictors](../05_feature_extraction/README.md#december-region-10) and [Step 6 normalisation](../06_feature_preprocessing/README.md#december-regions-100-and-101). Choose the same forecast year throughout. Each step reads the current definitions directly. The separate map export is optional. Existing January–November outputs remain compatible.

## Use the outputs

* **`regions.nc`** contains `region_index(lat, lon)`. Positive integers identify a region within the month. Zero means unassigned. Coordinates are WGS84 cell centres. Latitude increases south to north from −44° to −10.005° over 6,800 rows. Longitude increases west to east from 110° to 154.995° over 9,000 columns.
* **`regions.csv`** maps each integer index to the exact model label, cell count, fragment count and assigned area in km². Treat labels as strings. For example, January index 6 has label `5.1`. January also uses `10.1` and `30.1`.
* **`blocks/R01.npz`** and the other regional files appear with `--blocks`. The filename uses the integer index. Each file contains `region_index` and `region_label` and the arrays below. Load it with `numpy.load(path, allow_pickle=False)`.

| Block array | Meaning |
| --- | --- |
| `global_block_id` | Zero-based block ID on the national 1,700 × 2,250 lattice |
| `fragment_id` | Original model identifier for this region's part of the block. Treat the text as an opaque identifier. |
| `native_cell_ids` | Sixteen row-major cell positions per block. A cell at row `r` and column `c` has ID `r * 9000 + c`. |
| `member_mask` | True for the cells belonging to this particular region. **Apply this mask before indexing** because −1 denotes an unused slot. |
| `member_count` | Number of assigned cells in the fragment, from 1 to 16 |
| `effective_area_km2` | Total WGS84 surface area of the member cells |
| `shared_global_block` | True if another region has cells in the same block |

A block straddling two regions appears once in each regional file with different member cells. Use `global_block_id` to count distinct national blocks. The national count is 1,746,448 for January through November and 1,728,458 for December.

## Verify a run

Every export compares the complete cell assignment grid and regional counts with the saved reference, then reopens the NetCDF and checks the stored coordinates and values. With `--blocks` the command also checks the exact native-cell slot order, membership masks, fragment counts, regional areas and saved block arrays.

To check all 383 monthly region entries in memory without writing output files, run

~~~sh
python 03_spatial_preparation/prepare_spatial.py --month all --verify-only
~~~

A successful run prints `PASS` for each selected month and exits with code 0. A missing definition or a failed check returns 1. An invalid command returns 2. Keep the `regions/` folder together with the Python files.

Run the automated tests with

~~~sh
python -m unittest discover -s 03_spatial_preparation/tests -v
~~~
