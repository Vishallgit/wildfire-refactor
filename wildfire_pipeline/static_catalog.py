from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from wildfire_pipeline.netcdf_utils import list_netcdf_variables, validate_grid_shape_from_var


STATIC_SOURCES = [
    ("aspect_cos", "1.Static_data/Aspect_nc_005_Aus.nc", "aspect_cos", False),
    ("aspect_degrees", "1.Static_data/Aspect_nc_005_Aus.nc", "aspect_degrees", False),
    ("aspect_sin", "1.Static_data/Aspect_nc_005_Aus.nc", "aspect_sin", False),
    ("distance_major_roads", "1.Static_data/Distance_to_major_roads_nc_Aus_005.nc", "distance", False),
    ("distance_railway", "1.Static_data/Distance_to_railway_line_nc_Aus_005.nc", "distance", False),
    ("distance_transmission", "1.Static_data/Distance_to_transmission_line_nc_Aus_005.nc", "distance", False),
    ("elevation", "1.Static_data/Elevation_nc_005_Aus.nc", "Elevation", False),
    ("global_landform", "1.Static_data/Global_Landform_nc_Aus_005.nc", "Landform", True),
    ("iwashi_landform", "1.Static_data/Iwashi_nc_Aus_005.nc", "Landform", True),
    ("locations_layer", "1.Static_data/locations_layer.nc", "location", True),
    ("meybeck_landform", "1.Static_data/meybeck_nc_Aus_005.nc", "Landform", True),
    ("population_location", "1.Static_data/Population_nc_Aus_005.nc", "location", False),
    ("population", "1.Static_data/Population_nc_Aus_005.nc", "population", False),
    ("pyroregion", "1.Static_data/pyroregions.nc", "pyroregion", True),
    ("slope", "1.Static_data/Slope_nc_Aus_005.nc", "slope", False),
    ("vegetation_type", "1.Static_data/Vegetation_nc_Aus_005.nc", "Vegetation_Type", True),
]


def _raw_data_root(config: Any) -> Path:
    global_config = getattr(config, "global_config", config)
    return Path(str(global_config["paths"]["raw_data_root"]))


def expected_static_feature_names() -> list[str]:
    return [name for name, _rel, _var, _cat in STATIC_SOURCES]


def expected_static_categorical_feature_names() -> list[str]:
    return [name for name, _rel, _var, categorical in STATIC_SOURCES if categorical]


def expected_static_numeric_feature_names() -> list[str]:
    return [name for name, _rel, _var, categorical in STATIC_SOURCES if not categorical]


def build_static_source_catalog(config: Any) -> pd.DataFrame:
    root = _raw_data_root(config)
    expected_shape = tuple(getattr(config, "global_config", config)["grid"]["raw_grid_shape"])
    rows = []
    for feature_name, relative_file, variable, categorical in STATIC_SOURCES:
        path = root / relative_file
        row = {
            "feature_name": feature_name,
            "relative_file": relative_file,
            "path": str(path),
            "variable": variable,
            "categorical": bool(categorical),
            "file_exists": path.exists(),
            "variable_exists": False,
            "available_variables": "",
            "shape": "",
            "dtype": "",
            "orientation": "missing_file",
            "shape_compatible": False,
            "notes": "",
        }
        if path.exists():
            try:
                variables = list_netcdf_variables(path)
                row["available_variables"] = ",".join(sorted(variables))
                row["variable_exists"] = variable in variables
                if variable in variables:
                    shape_result = validate_grid_shape_from_var(path, variable, expected_shape)
                    row["shape"] = "x".join(str(x) for x in shape_result["shape"])
                    row["orientation"] = shape_result["orientation"]
                    row["shape_compatible"] = bool(shape_result["compatible"])
                    # Avoid reopening for dtype in a costly way; metadata call is lightweight.
                    from wildfire_pipeline.netcdf_utils import inspect_netcdf_variable

                    row["dtype"] = inspect_netcdf_variable(path, variable).get("dtype", "")
            except Exception as exc:
                row["notes"] = f"metadata_error={exc}"
        rows.append(row)
    return pd.DataFrame(rows)


def validate_static_source_catalog(catalog_df: pd.DataFrame, config: Any) -> dict[str, Any]:
    missing_files = catalog_df.loc[~catalog_df["file_exists"], "relative_file"].tolist()
    missing_variables = catalog_df.loc[catalog_df["file_exists"] & ~catalog_df["variable_exists"], "feature_name"].tolist()
    bad_shapes = catalog_df.loc[catalog_df["variable_exists"] & ~catalog_df["shape_compatible"], "feature_name"].tolist()
    transposed = catalog_df.loc[catalog_df["orientation"] == "transposed", "feature_name"].tolist()
    slope_exact = bool((catalog_df["relative_file"] == "1.Static_data/Slope_nc_Aus_005.nc").any()) and bool(
        catalog_df.loc[catalog_df["relative_file"] == "1.Static_data/Slope_nc_Aus_005.nc", "file_exists"].all()
    )
    categorical_count = int(catalog_df["categorical"].sum())
    feature_count = int(len(catalog_df))
    ok = (
        not missing_files
        and not missing_variables
        and not bad_shapes
        and feature_count == 16
        and categorical_count == 6
        and slope_exact
    )
    return {
        "ok": bool(ok),
        "feature_count": feature_count,
        "expected_feature_count": 16,
        "categorical_count": categorical_count,
        "expected_categorical_count": 6,
        "missing_files": missing_files,
        "missing_variables": missing_variables,
        "bad_shapes": bad_shapes,
        "transposed": transposed,
        "slope_filename_exact_ok": slope_exact,
    }
