# Wildfire input data template

Use this directory as a layout for the 12 monthly models. The 35 small NetCDF files contain **missing values only**. They show the filenames, internal variable names, dimensions and data types. Running a forecast requires the real inputs.

| Folder | Files | Contents |
| --- | ---: | --- |
| [01_target](01_target/) | 1 | Observed burned area for training and evaluation |
| [02_static](02_static/) | 12 | Nine numerical and three categorical layers |
| [03_fuel](03_fuel/) | 10 | Monthly water balance and vegetation fields |
| [04_ignition](04_ignition/) | 3 | Ignitions, time since fire and CAPE |
| [05_climate](05_climate/) | 9 | Pressure, wind, rainfall, temperature and vapour pressure |

[Open the file and variable register](variables.csv) to see the 34 predictors in the order used by the models. The target has no predictor number. Keep the spelling and capitalisation of each filename and NetCDF variable, including `kNDVI`, `Vegetation_Type` and `burned_area`.

## Prepare a working copy

1. Copy the five folders into a separate data directory **outside the Git checkout**. These examples are tracked by Git. Replacing them inside this repository could expose real data in a future commit.
2. Replace the placeholders in your working copy with the corresponding full NetCDF files. All months share one set of predictors. Keep the burned-area target separate from forecast predictors.
3. Check that the real data cover the dates for the chosen model year and use the common 6,800 × 9,000 grid with 0.005° spacing. Check coordinates as well as array size.
4. [Run the shared input validator](../02_data_validation/README.md) for the month or year you plan to use. Choose forecast, training or evaluation to check the correct files and dates.

Every placeholder has a global `placeholder` attribute of `true` and a 2 × 3 sample grid. Time-varying examples have one illustrative date in January 2001. The small grid intentionally fails the production grid check. None of these files contain observations, weights or forecasts.
