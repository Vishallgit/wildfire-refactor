"""Construct a temporary pre-outcome January–November master for one forecast."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for step in (
    "02_data_validation",
    "03_spatial_preparation",
    "04_target_preparation",
    "05_feature_extraction",
    "06_feature_preprocessing",
):
    sys.path.insert(0, str(ROOT / step))
from feature_validation import SupportRun
from geometry import cell_area, coordinates
from preprocessing_inputs import FeatureRun, digest, read_json, write_json

CONTRACT = "4825f211780e25f73fb85ee191e82f3787353699284dbcb3125c5bbdfeda3da2"
BATCH = 4096


def _reference(release, r):
    """Only take geometry and schema identities from the archived forecast metadata."""
    if release is None:
        ref = read_json(Path(__file__).resolve().parent / "policies/geometry.json")[
            str(r.month)
        ][r.label]
    else:
        # Tests may supply a synthetic geometry record.
        path = Path(release) / "models" / r.folder.name / "2025/FORECAST_SOURCE.json"
        ref = read_json(path)
    if (
        ref["region_id"] != r.index
        or ref["region_label"] != r.label
        or ref["target_month"] != 202500 + r.month
        or ref["year"] != 2025
        or ref["source_contract_sha256"] != CONTRACT
        or len(ref["region_sha256"]) != 64
    ):
        raise ValueError("Production geometry reference or field contract mismatch")
    return ref


def _geometry(targets, r, source, ids):
    with np.load(
        targets._file(targets.directory / r.folder / "membership.npz"),
        allow_pickle=False,
    ) as membership:
        fragments = membership["fragment_id"]
    _, blocks, member = source._selection(0, r.size)
    h, w = r.identity["grid"]
    if h % 4 or w % 4 or blocks[-1] >= h * w // 16 or not np.array_equal(blocks, ids):
        raise ValueError("Step 5 blocks differ from the forecast domain")
    row, col = np.divmod(blocks[:, None], w // 4)
    slot = np.arange(16)
    rows = row * 4 + slot // 4
    native = np.where(member, rows * w + col * 4 + slot % 4, -1)
    area = np.where(member, cell_area(coordinates((h, w))[0])[rows], 0.0)
    targets.load(
        r.month,
        r.index,
        r.label,
        r.identity["map_sha256"],
        dict(
            global_block_id=blocks,
            fragment_id=fragments,
            member_mask=member,
            member_count=member.sum(axis=1, dtype=np.uint8),
            effective_area_km2=area.sum(axis=1),
        ),
    )
    return dict(
        fragment_ids=fragments,
        global_block_ids=blocks,
        member_mask=member,
        native_cell_ids=native,
        area_km2=area,
    )


def _partition(base, field, dates, identity, source, values, mask, column):
    """Read one field/period in bounded regional batches into HDF5 and mmap views."""
    import h5py

    monthly = field.role == "monthly"
    if monthly:
        start = source._manifest["dates"].index(dates[0])
        span = (slice(start, start + len(dates)), dates)
        part = str(dates[0] // 100)
    else:
        span, part = None, "static"
    path = base / "DELIVERED_FEATURE_PARTITIONS" / field.name / (part + ".h5")
    path.parent.mkdir(parents=True, exist_ok=True)
    count = source.block_count
    shape = len(dates), count, 16
    storage = dict(
        chunks=(1, min(1024, count), 16),
        compression="gzip",
        compression_opts=1,
        shuffle=True,
    )
    dtype = np.dtype(np.int32 if field.name == "ignitions" else values.dtype)
    with h5py.File(path, "x") as out:
        out.attrs.update(
            field=field.name,
            schema="custom39_master_delivered_v1",
            months=json.dumps(dates if monthly else []),
            **identity,
        )
        raw = out.create_dataset("values", shape, dtype, **storage)
        valid = out.create_dataset("valid", shape, bool, **storage)
        for a in range(0, count, BATCH):
            b = min(a + BATCH, count)
            fill = np.iinfo(dtype).min if dtype.kind == "i" else np.nan
            x = np.full((b - a, len(dates), 16), fill, dtype)
            ok = np.empty(x.shape, bool)
            source._read(field, *source._selection(a, b), x, ok, history=span)
            raw[:, a:b] = x.swapaxes(0, 1)
            valid[:, a:b] = ok.swapaxes(0, 1)
            if monthly:
                values[a:b, ..., column] = np.where(ok, x.astype(np.float32), np.nan)
                mask[a:b] |= ok.astype(np.uint32) << column
            else:
                values[a:b, ..., column] = x[:, 0]
                mask[a:b, ..., column] = ok[:, 0]
    return path


def _features(master, src, identity, years):
    runtime = master / "RUNTIME_MMAP"

    def mapped(name, shape, dtype):
        return np.lib.format.open_memmap(runtime / (name + ".npy"), "w+", dtype, shape)

    for key, dtype in (("numeric", np.float64), ("categorical", np.int64)):
        fields = [f for f in src._fields if f.role == key + "_static"]
        shape = src.block_count, 16, len(fields)
        values = mapped(key + "_statics", shape, dtype)
        mask = mapped(key + "_valid", shape, bool)
        for j, field in enumerate(fields):
            yield _partition(master, field, [0], identity, src, values, mask, j)
        del values, mask
    fields = [f for f in src._fields if f.role == "monthly"]
    for y, dates in years.items():
        shape = src.block_count, len(dates), 16
        values = mapped("values_" + y, (*shape, len(fields)), np.float32)
        mask = mapped("validity_" + y, shape, np.uint32)
        mask[:] = 0
        for j, field in enumerate(fields):
            yield _partition(master, field, dates, identity, src, values, mask, j)
        del values, mask


def build(
    features_dir, targets_dir, month, label, year, ids, release, master, extra=None
):
    """Build only the policy reader's inputs. A partial tree has no ready manifest."""
    features = FeatureRun(features_dir)
    targets = SupportRun(targets_dir, year)
    if month not in range(1, 12) or features.year != year or features.mode != "both":
        raise ValueError(
            "January–November policies require matching Step 5 --mode both"
        )
    (r,) = features.select([month], label, "spatial")
    ref = _reference(Path(release) if release is not None else None, r)
    identity = dict(
        region_id=r.index,
        region_sha256=ref["region_sha256"],
        source_contract_sha256=CONTRACT,
    )
    dates = sorted(set(features.training(month)) | set(features.window(month, year)))
    years = {}
    for stamp in dates:
        years.setdefault(str(stamp // 100), []).append(stamp)
    master = Path(master)
    runtime = master / "RUNTIME_MMAP"

    def record(path):
        return dict(
            path=path.relative_to(master).as_posix(),
            bytes=path.stat().st_size,
            sha256=digest(path),
        )

    with features.reader(r, year) as src:
        geometry = _geometry(targets, r, src, ids)
        master.mkdir(parents=True)
        runtime.mkdir()
        for key, array in geometry.items():
            np.save(runtime / (key + ".npy"), array, allow_pickle=False)
        for key in ("global_block_ids.npy", "fragment_ids.npy"):
            (expected,) = [
                p["sha256"]
                for p in ref["prediction_files"]
                if Path(p["path"]).name == key
            ]
            if digest(runtime / key) != expected:
                raise ValueError(f"Step 4/5 geometry differs from production {key}")
        history = targets.models[month]["history"]
        target_files = []
        sub = Path("HISTORICAL_TARGET_STORE/monthly")
        (master / sub).mkdir(parents=True)
        for date in history:
            rel = sub / f"{date}.npz"
            src_path = targets._file(targets.directory / r.folder / rel)
            with np.load(src_path, allow_pickle=False) as labels:
                y = labels["strict_label"]
                if y.shape != (r.size,) or not np.isin(y, (-1, 0, 1)).all():
                    raise ValueError(f"Invalid historical target labels for {date}")
            shutil.copyfile(src_path, master / rel)
            target_files.append(record(master / rel))
        if month in (10, 11):
            from additional_history import append

            history = append(
                extra, r, year, geometry, master, history, target_files, record
            )
        parts = [record(p) for p in _features(master, src, identity, years)]

    config = master / "MASTER_DATA_CONFIG.json"
    receipt = runtime / "RUNTIME_RECEIPT.json"
    write_json(
        config,
        dict(
            **identity,
            predictor_months=dates,
            training_target_months=targets.models[month]["history"],
            evaluation_only_target_months=[],
            monthly_fields=features.names["monthly"],
            numeric_statics="float64",
            categorical_statics="int64 with int64.min and validity",
            runtime_values="float32",
            runtime_validity="uint32 bits 0..21",
        ),
    )
    write_json(
        receipt,
        dict(
            **identity,
            schema="region03_master_year_mmap_v1",
            block_count=r.size,
            logical_shape=[r.size, len(dates), 16, 22],
            year_months=years,
            files=[record(p) for p in sorted(runtime.glob("*.npy"))],
            target_files=target_files,
        ),
    )
    write_json(
        master / "MASTER_DATA_MANIFEST.json",
        dict(
            **identity,
            status="MASTER_DATA_READY",
            config=record(config),
            runtime_receipt=record(receipt),
            authoritative_files=parts + target_files,
            all34_fields=True,
            complete_field_months=len(dates) * 22,
            historical_target_months=len(history),
            evaluation_only=[],
        ),
    )
