"""Reproduce the final monthly wildfire regions on the 0.005 degree Australian grid."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys
from zipfile import BadZipFile

try:
    import numpy as np
    from netCDF4 import Dataset
except ImportError as exc:
    sys.exit(f"{exc}\nRun python -m pip install -r 03_spatial_preparation/requirements.txt")

from definitions import GRID, load_map, month_name, select_months, verify_region
from geometry import coordinates, regions


def write_grid(directory, month, owner, info, lat, lon):
    """Write and read back the native map plus its string-label lookup."""
    path = directory / "regions.nc"
    with Dataset(path, "w", format="NETCDF4") as ds:
        ds.Conventions = "CF-1.8"
        ds.title = f"Australian wildfire regions for {month_name(month)[3:].capitalize()}"
        ds.month_number = month
        ds.map_sha256 = str(info["map_sha256"])
        for axis, data, units, standard in (("lat", lat, "degrees_north", "latitude"),
                                             ("lon", lon, "degrees_east", "longitude")):
            ds.createDimension(axis, len(data))
            var = ds.createVariable(axis, "f8", (axis,))
            var.standard_name = standard
            var.units = units
            var.axis = "Y" if axis == "lat" else "X"
            var[:] = data
        crs = ds.createVariable("crs", "i4")
        crs.grid_mapping_name = "latitude_longitude"
        crs.epsg_code = "EPSG:4326"
        crs.semi_major_axis = 6378137.0
        crs.inverse_flattening = 298.257223563
        crs.longitude_of_prime_meridian = 0.0
        crs.assignValue(0)
        index = ds.createVariable("region_index", "u1", ("lat", "lon"),
                                  zlib=True, complevel=4, fill_value=False)
        index.long_name = "Region index for this calendar month"
        index.grid_mapping = "crs"
        index.comment = "Zero is unassigned. Look up positive indices in regions.csv."
        index.flag_values = np.arange(len(info["labels"]) + 1, dtype=np.uint8)
        index.flag_meanings = "unassigned " + " ".join(
            "region_" + label.replace(".", "_") for label in info["labels"])
        index[:] = owner
    with Dataset(path, "r") as ds:
        ds.set_auto_mask(False)
        for name, values in (("region_index", owner), ("lat", lat), ("lon", lon)):
            if not np.array_equal(ds[name][:], values):
                raise ValueError(f"Readback mismatch in {path} for {name}")
    with (directory / "regions.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["region_index", "region_label", "native_cells", "block_fragments", "area_km2"])
        for i, label in enumerate(info["labels"]):
            writer.writerow([i + 1, label, info["cells"][i], info["fragments"][i], info["area_km2"][i]])


def process_month(month, output=None, *, blocks=False):
    """An absent output directory performs all comparisons without writing files."""
    name = month_name(month)
    lat, lon = coordinates(GRID)
    owner, info = load_map(month)
    folder = None
    if output is not None:
        folder = Path(output) / (name + ".partial")
        folder.mkdir(parents=True, exist_ok=False)
        write_grid(folder, month, owner, info, lat, lon)
        if blocks:
            (folder / "blocks").mkdir()
    if blocks or folder is None:
        verified = 0
        for index, arrays in regions(owner, lat, str(info["prefix"])):
            verify_region(index, arrays, info)
            if folder is not None:
                path = folder / "blocks" / f"R{index:02d}.npz"
                np.savez_compressed(path, region_index=index, region_label=info["labels"][index-1], **arrays)
                with np.load(path, allow_pickle=False) as saved:
                    for key, original in arrays.items():
                        if not np.array_equal(saved[key], original):
                            raise ValueError(f"Readback mismatch in {path} for {key}")
            verified += 1
        if verified != len(info["labels"]):
            raise ValueError(f"Missing regions in {name}")
    if folder is not None:
        folder.rename(Path(output) / name)
    scope = "map and blocks" if blocks or folder is None else "map"
    print(f"PASS  {name}  {len(info['labels'])} regions  {info['cells'].sum():,} cells  {scope}",
          flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", required=True, type=select_months,
                        help="January, Jan, 01, 1 or all")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--blocks", action="store_true", help="Also generate the 4 by 4 regional fragments")
    mode.add_argument("--verify-only", action="store_true", help="Verify maps and fragments without writing")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/spatial"),
                        help="Parent for a new timestamped run")
    args = parser.parse_args(argv)
    try:
        directory = None
        if not args.verify_only:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            directory = args.output_dir.expanduser().resolve() / stamp
            directory.mkdir(parents=True, exist_ok=False)
            print(f"Output directory  {directory}", flush=True)
        for month in args.month:
            process_month(month, directory, blocks=args.blocks)
    except (OSError, RuntimeError, ValueError, KeyError, BadZipFile, EOFError) as exc:
        print(f"FAIL  {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
