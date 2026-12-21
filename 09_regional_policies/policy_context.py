"""Construct an isolated, pre-outcome input tree for the released selectors."""

import json
from pathlib import Path

import numpy as np

from forecast_inputs import dates
from selection import check_file, digest, read


def write(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, allow_nan=False, indent=2)
        stream.write("\n")


def record(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path))


def fold(month, year, geometry):
    start = dates(month, 2004)[0]
    end = dates(month, year - 1)[-1]
    periods = range(start // 100 * 12 + start % 100 - 1, end // 100 * 12 + end % 100)
    return dict(year=year, forecast_month=100 * year + month, region_sha256=geometry,
                train_targets=[100 * v + month for v in range(2004, year)],
                source_months=[v // 12 * 100 + v % 12 + 1 for v in periods],
                forecast_sources=dates(month, year))


def seasonal(fit_dir, region, year, forecast, directory):
    """Recreate the exact contiguous seasonal arrays from the matching Step 6 fit."""
    import netCDF4

    folder = fit_dir / region.folder
    receipt = read(check_file(folder / "FIT_RECEIPT.json", forecast.fit_sha))
    vintage = receipt["region"]
    sources = fold(region.month, year, None)["source_months"]
    if (vintage["month"] != region.month or vintage["forecast_year"] != year
            or vintage["label"] != region.label or vintage["index"] != region.index
            or vintage["map_sha256"] != region.map_hash or receipt["source_months"] != sources):
        raise ValueError("Step 6 fit uses a different region or training period")
    path = check_file(folder / "seasonal.nc", receipt["files"]["seasonal.nc"])
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    with netCDF4.Dataset(str(path)) as ds:
        ds.set_auto_maskandscale(False)
        for name in ("seasonal_mean", "seasonal_scale"):
            layer = ds[name]
            if layer.shape != (len(forecast.ranking.ids), 12, 16, 22) or layer.dtype != np.float32:
                raise ValueError(f"Invalid seasonal layer {name}")
            dest = directory / (name + ".npy")
            with dest.open("xb") as stream:
                np.lib.format.write_array_header_1_0(stream, dict(
                    descr="<f4", fortran_order=False, shape=layer.shape))
                for i in range(0, layer.shape[0], 512):
                    values = layer[i:i+512]
                    if not np.isfinite(values).all() or (name == "seasonal_scale" and (values <= 0).any()):
                        raise ValueError("Invalid seasonal statistics")
                    stream.write(values.astype("<f4", copy=False).tobytes())
            files.append(record(dest))
    path = directory / "FIT_RECEIPT.json"
    write(path, dict(status="FITTED", forecast_vintage=year, source_months=sources,
                     step6_receipt_sha256=forecast.fit_sha, files=files))
    return files, record(path)


def june_history(region, year, geo, settings):
    """Resolve every earlier issue required by the rolling residual model."""
    refs = {}
    previous_runs = settings.get("prior_runs", {})
    for previous in range(2026, year):
        value = previous_runs.get(str(previous))
        if not value:
            raise ValueError(f"June region {region.label} needs the {previous} issue in prior_runs")
        run = Path(value).expanduser().resolve()
        path = region.pair(run, previous) / "C_PREDICTIONS_FROZEN.json"
        ref = record(path)
        old = read(check_file(path, ref["sha256"]))
        if (old["year"] != previous or old["target_month"] != previous * 100 + 6
                or old["region_id"] != region.index or old["region_label"] != region.label
                or old["region_sha256"] != geo or old["outcomes_joined"] is not False):
            raise ValueError("Incompatible prior June forecast")
        refs[str(previous)] = ref
    return refs


def prepare(run, release, region, year, forecast, *, native=None, features=None, fit=None,
            targets=None, extra=None, settings=None):
    """Use the native regional feature context or stage a new one from Steps 4–6.

    The regional model scores and activity distribution always come from this
    forecast. Old selections, training outcomes for the forecast year and
    stored predicted alert lists are never substituted.
    """
    pair = region.pair(run, year)
    month = region.month
    if native:
        descriptor = read(native / "regions" / (region.folder.name + ".json"))
        master = Path(descriptor["master"]).resolve()
    else:
        if features is None or targets is None:
            raise ValueError("Supply Step 4 and 5 runs or the matching native feature context")
        from build_master import build
        master = run / "masters" / region.folder.name
        build(features, targets, month, region.label, year, forecast.ranking.ids, release, master, extra)
    manifest = master / "MASTER_DATA_MANIFEST.json"
    info = read(manifest)
    geo = info["region_sha256"]
    if int(info["region_id"]) != region.index:
        raise ValueError("Unexpected regional master index")
    rt = info["runtime_receipt"]
    meta = read(check_file(master / rt["path"], rt["sha256"]))
    if meta["region_sha256"] != geo:
        raise ValueError("Regional feature geometry changed")
    grid, = [i for i in meta["files"] if i["path"] == "RUNTIME_MMAP/global_block_ids.npy"]
    path = check_file(master / grid["path"], grid["sha256"])
    if not np.array_equal(np.load(path, allow_pickle=False), forecast.ranking.ids):
        raise ValueError("Regional master block order differs from Step 8")
    config = info["config"]
    cfg = read(check_file(master / config["path"], config["sha256"]))
    contract = meta.get("source_contract_sha256") or cfg.get("source_contract_sha256")
    if month == 5:
        actual = digest(release / "contracts/FEATURE_CONTRACT_34.json")
        if contract and contract != actual:
            raise ValueError("Unrecognised May predictor contract")
        contract = actual
    desc = dict(master=str(master), region_sha256=geo, region_index=region.index,
                region_id=region.index, display_label=region.label)
    write(run / "regions" / (region.folder.name + ".json"), desc)
    base = pair / "C"
    out = base / "forecasts" / str(year)
    out.mkdir(parents=True)
    files = []
    for name, a in (("global_block_ids", forecast.ranking.ids), ("raw_logits", forecast.ranking.logits)):
        dest = out / (name + ".npy")
        np.save(dest, a, allow_pickle=False)
        files.append(record(dest))
    fit_folder = base / "fits" / str(year)
    act = fit_folder / "activity/FORECAST.json"
    write(act, forecast.activity)
    prep = []
    additions = {}
    if month in (1, 3):
        if fit is None:
            raise ValueError("January and March require the matching Step 6 --fit-dir")
        prep, additions["preprocessing"] = seasonal(fit, region, year, forecast, fit_folder / "preprocessing")
    if month == 6 and region.index in range(13, 18):
        additions["prior_forecast_freezes"] = june_history(region, year, geo, settings or {})
    frozen = pair / "C_PREDICTIONS_FROZEN.json"
    write(frozen, dict(year=year, target_month=year * 100 + month,
                       region_id=region.index, region_label=region.label,
                       prediction_files=files, activity_prediction=forecast.activity,
                       activity_file=record(act), outcomes_joined=False, region_sha256=geo,
                       fold=fold(month, year, geo), source_identity=record(manifest),
                       preprocessing_files=prep, source_contract_sha256=contract, **additions))
    return digest(frozen)
