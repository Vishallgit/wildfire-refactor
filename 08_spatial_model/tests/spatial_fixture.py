"""Tiny real Step 4–6 file formats with synthetic observations and predictors."""

from contextlib import redirect_stdout
from dataclasses import asdict
from io import StringIO
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import netCDF4
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / name) for name in
                ("04_target_preparation", "05_feature_extraction", "06_feature_preprocessing")]
from preprocess_features import fit
from preprocessing_inputs import digest, fields, read_json, source_dates, windows, write_json
from definitions import DEFINITIONS, month_name
from geometry import coordinates, regions
from temporal_checks import required_months
from target_store import RegionStore
from regional_extraction import RegionView, _pack_members, _write_view
from feature_store import _create, _digest


def _predictors(folder, timeline, blocks):
    """Fill the Step 5 per-field NetCDFs, with distinct categorical vocabularies."""
    folder.mkdir()
    records = []
    cells = np.arange(2 * len(blocks)).reshape(-1, 2)
    sizes = dict(vegetation=4, iwashashi=3, pyroregion=2)
    for i, field in enumerate(f for f in fields() if f.role != "target"):
        dates = timeline if field.role == "monthly" else [0]
        path = folder / f"{field.name}.nc"
        with netCDF4.Dataset(str(path), "w") as ds:
            _create(ds, field, dates, blocks)
            dtype = ds["values"].dtype
            missing = np.nan if dtype.kind == "f" else np.iinfo(dtype).min
            values = np.full((len(dates), len(blocks), 16), missing, dtype=dtype)
            bits = np.full(values.shape[:2], 3, dtype=np.uint16)
            if field.role == "categorical_static":
                values[:, :, :2] = cells % sizes[field.name]
            else:
                t = np.arange(len(dates))[:, None, None]
                values[:, :, :2] = (t * (i + 1) + cells) % 29
            if field.name == "precipitation":
                bits[-1, 0] = 1
                values[-1, 0, 1] = missing
            ds["values"][:] = values
            ds["valid_bits"][:] = bits
        layers = [dict(date=d, values_sha256=_digest(v), valid_bits_sha256=_digest(b))
                  for d, v, b in zip(dates, values, bits)]
        records.append(dict(asdict(field), layers=layers, stored_bytes=path.stat().st_size))
    return records


def make_runs(root: Path, month=12, label="10.0", year=2021):
    """Build three contiguous fragments of two cells each and fit spatial statistics."""
    folder = month_name(month)
    with np.load(DEFINITIONS / (folder + ".npz"), allow_pickle=False) as ref:
        index = ref["labels"].tolist().index(label) + 1
        map_hash = str(ref["map_sha256"])
    targets, features = root / "targets", root / "features"
    (targets / folder).mkdir(parents=True)
    grid = np.zeros((4, 12), dtype=np.uint8)
    grid[0, [0, 1, 4, 5, 8, 9]] = 1
    _, geometry = next(regions(grid, coordinates(grid.shape)[0], "fixture"))
    blocks = geometry["global_block_id"]
    dates = required_months(month, year, "train", "target")
    # Skip Step 4's expensive write-time verification of every synthetic month.
    with patch("target_store.save_arrays", np.savez):
        store = RegionStore(targets / folder, index, label, geometry)
        for date in dates:
            plane = np.zeros(grid.shape, dtype=np.int8)
            plane[0, 4 * ((date // 100) % 3)] = 1
            if date == 200400 + month:
                # Known positive and unknown, both with incomplete coverage.
                plane[0, [0, 4, 5, 8, 9]] = [0, 1, -1, 0, -1]
            store.add(date, plane)
        store.finish(dates)
    support = store.support
    summary = dict(fragments=int(support.sum()), eligible_cells=int(store.eligible[support].sum()),
                   area_km2=float(store.area[support].sum()))
    record = dict(index=index, label=label, fragments=len(blocks))
    target_model = dict(model_month=month, target_year=year, map_sha256=map_hash, history=dates,
                        initial_support_months=dates[:61], evaluation=[],
                        regions=[dict(record, initial_support=summary)])
    write_json(targets / "manifest.json", dict(
        status="COMPLETE", mode="train", year=year, models=[target_model],
        finished_utc=f"{year}-01-01T00:00:00+00:00",
        target=dict(name="burned_area", role="target", variable="burned_area", placeholder=False)))

    view = RegionView(month, index, label, np.arange(len(blocks), dtype=np.int32),
                      _pack_members(store.members), None)
    layout = features / "layout" / folder / f"R{index:02d}.npz"
    layout.parent.mkdir(parents=True)
    _write_view(layout, view, blocks)
    plan = windows(month, year, "both")
    timeline = source_dates(plan)
    model = dict(month=month, map_sha256=map_hash, windows=plan,
                 regions=[dict(record, layout_sha256=digest(layout))])
    write_json(features / "manifest.json", dict(
        year=year, mode="both", status="COMPLETE", models=[model], dates=timeline,
        grid=list(grid.shape), initial_support=False, shared_blocks=len(blocks),
        fields=_predictors(features / "features", timeline, blocks)))
    with redirect_stdout(StringIO()):
        fitted = fit(features, root / "fits", [month], region=label, workflow="spatial")
    return targets, features, fitted


def forecast_only(features, output_dir):
    """Retain only the forecast dates in a new Step 5 run with no training windows."""
    manifest = read_json(features / "manifest.json")
    model, = manifest["models"]
    model["windows"] = windows(model["month"], manifest["year"], "forecast")
    dates = source_dates(model["windows"])
    assert dates == manifest["dates"][-24:]
    manifest.update(mode="forecast", dates=dates)
    (output_dir / "features").mkdir(parents=True)
    shutil.copytree(features / "layout", output_dir / "layout")
    register = {f.name: f for f in fields()}
    for record in manifest["fields"]:
        field = register[record["name"]]
        path = features / "features" / f"{field.name}.nc"
        out = output_dir / "features" / path.name
        if field.role != "monthly":
            shutil.copyfile(path, out)
            continue
        with netCDF4.Dataset(str(path)) as src, netCDF4.Dataset(str(out), "w") as dst:
            src.set_auto_maskandscale(False)
            _create(dst, field, dates, src["global_block_id"][:])
            for name in ("values", "valid_bits"):
                dst[name][:] = src[name][-24:]
        record.update(layers=record["layers"][-24:], stored_bytes=out.stat().st_size)
    write_json(output_dir / "manifest.json", manifest)
    return output_dir
