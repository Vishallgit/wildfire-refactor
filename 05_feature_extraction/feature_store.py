"""Extract once per field and date. The physical block axis is shared by all models."""

from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import sys

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_data_validation"))
from data_checks import Layer
from file_checks import TEMPERATURES, fields, identity, inspect_header


BITS = np.left_shift(np.uint16(1), np.arange(16, dtype=np.uint16))


def inspect_inputs(root, dates, shape):
    """Validate every predictor before allocating outputs. Never open the target."""
    inventory, seen, failures = [], {}, []
    for field in fields():
        if field.role == "target":
            continue
        path = root / field.path
        info = dict(name=field.name, role=field.role, path=field.path, warnings=[])
        try:
            stamp = identity(path)
            if stamp[1] and stamp[:2] in seen:
                raise ValueError(f"Same physical file as {seen[stamp[:2]]}")
            seen[stamp[:2]] = field.name
            requested = dates if field.role == "monthly" else []
            lookup = inspect_header(path, field, requested, info, False, shape)
            info.update(bytes=stamp[2], modified_ns=stamp[3])
            inventory.append((field, path, stamp, info, lookup))
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, IndexError) as exc:
            failures.append(f"{field.path}  {exc}")
    if failures:
        raise ValueError("Input check failed\n" + "\n".join(failures))
    return inventory


def check_sources(inventory):
    for field, path, stamp, _, _ in inventory:
        if identity(path) != stamp:
            raise ValueError(f"{field.name} changed during extraction. Repeat with stable inputs.")


def _strips(blocks, shape):
    """Read rectangles bounded by the selected blocks, in canonical coordinates."""
    rows, cols = np.divmod(blocks, shape[1] // 4)
    for start in range(0, shape[0] // 4, 64):
        a, b = np.searchsorted(rows, [start, start + 64])
        if a == b:
            continue
        left = int(cols[a:b].min())
        right = int(cols[a:b].max()) + 1
        y0, y1 = int(rows[a]), int(rows[b-1]) + 1
        yield (slice(a, b), rows[a:b] - y0, cols[a:b] - left,
               4*y0, 4*y1, 4*left, 4*right)


def _cache(var):
    chunks = var.chunking()
    if isinstance(chunks, (list, tuple)):
        # Some monthly deliveries consist of a single, country-wide chunk.
        size = int(np.prod(chunks)) * np.dtype(var.dtype).itemsize
        var.set_var_chunk_cache(size=min(256 << 20, max(16 << 20, size)), nelems=2053)


def _tile(var, index, y0, y1, x0, x1, header):
    h, w = var.shape[-2:]
    yr, xr = header["reverse_lat"], header["reverse_lon"]
    ys = slice(h-y1, h-y0) if yr else slice(y0, y1)
    xs = slice(w-x1, w-x0) if xr else slice(x0, x1)
    result = var[ys, xs] if index is None else var[index, ys, xs]
    return result[::-1 if yr else 1, ::-1 if xr else 1]


def extract_layer(var, index, field, header, strips, active):
    """Gather native cells and preserve valid zeros, signed values and original precision."""
    category = field.role == "categorical_static"
    dtype = np.dtype("int64" if category else "float64" if field.role == "numeric_static"
                     else "int32" if field.name == "ignitions" else "float32")
    missing = np.nan if dtype.kind == "f" else np.iinfo(dtype).min
    values = np.full((len(active), 16), missing, dtype=dtype)
    masks = np.zeros(len(active), dtype=np.uint16)
    checks = Layer(field)
    nonfinite = valid_count = 0
    for subset, rows, cols, y0, y1, x0, x1 in strips:
        if not active[subset].any():
            continue
        tile = _tile(var, index, y0, y1, x0, x1, header)
        grouped = tile.reshape((y1-y0)//4, 4, (x1-x0)//4, 4).transpose(0, 2, 1, 3)
        slots = grouped[rows, cols].reshape(-1, 16)
        data = np.ma.getdata(slots)
        used = (active[subset, None] & BITS) != 0
        present = used & ~np.ma.getmaskarray(slots)
        finite = np.isfinite(data)
        nonfinite += int(np.count_nonzero(present & ~finite))
        valid = present & finite
        z = data[valid]
        if not z.size:
            continue
        checks.check_values(z, float(z.min()), float(z.max()))
        if checks.errors:
            raise ValueError(", ".join(sorted(checks.errors)))
        cast = z.astype(dtype)
        if not np.array_equal(cast.astype(z.dtype), z):
            raise ValueError(f"Lossy conversion to {dtype}")
        values[subset][valid] = cast
        masks[subset] = np.sum(valid * BITS, axis=1, dtype=np.uint16)
        valid_count += int(z.size)
    if nonfinite:
        checks.warnings.add("Unmasked nonfinite observations excluded")
    if not valid_count:
        checks.warnings.add("No valid observations in the selected regions")
    return values, masks, valid_count, sorted(checks.warnings)


def _create(out, field, dates, blocks):
    out.createDimension("time", len(dates))
    out.createDimension("block", len(blocks))
    out.createDimension("slot", 16)
    out.field = field.name
    out.role = field.role
    out.createVariable("date", "i4", ("time",), fill_value=False)[:] = dates
    out.createVariable("global_block_id", "i8", ("block",), zlib=True, fill_value=False)[:] = blocks
    dtype = "i8" if field.role == "categorical_static" else "f8" if field.role == "numeric_static" else field.dtype
    chunk = (1, min(2048, len(blocks)))
    opts = dict(zlib=True, complevel=1, shuffle=True, fill_value=False, fletcher32=True)
    out.createVariable("values", dtype, ("time", "block", "slot"), chunksizes=chunk+(16,), **opts)
    out.createVariable("valid_bits", "u2", ("time", "block"), chunksizes=chunk, **opts)
    out.set_auto_maskandscale(False)


def _digest(array):
    return sha256(np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))).hexdigest()


def _verify(path, blocks, dates, layers):
    """Read both payloads back in bounded pieces after closing the writer."""
    with netCDF4.Dataset(str(path)) as ds:
        ds.set_auto_maskandscale(False)
        if not np.array_equal(ds["global_block_id"][:], blocks) or not np.array_equal(ds["date"][:], dates):
            raise ValueError(f"Index readback failed in {path.name}")
        for i, layer in enumerate(layers):
            for key in ("values", "valid_bits"):
                digest = sha256()
                var = ds[key]
                for a in range(0, len(blocks), 65536):
                    tile = var[i, a:a+65536]
                    digest.update(np.ascontiguousarray(tile, dtype=tile.dtype.newbyteorder("<")))
                if digest.hexdigest() != layer[key + "_sha256"]:
                    raise ValueError(f"Readback failed for {key} in {path.name} at {dates[i]}")


def write_field(folder, entry, dates, blocks, shape, selection, activity):
    field, path, stamp, info, lookup = entry
    if identity(path) != stamp:
        raise ValueError(f"{field.name} changed after validation")
    timeline = dates if field.role == "monthly" else [0]
    output = folder / f"{field.name}.nc"
    strips = list(_strips(blocks, shape))
    layers = []
    with netCDF4.Dataset(str(path)) as src, netCDF4.Dataset(str(output), "w") as out:
        var = src[field.key]
        _cache(var)
        _create(out, field, timeline, blocks)
        for i, date in enumerate(timeline):
            try:
                active, views = selection.for_date(date)
                data, valid, count, notes = extract_layer(var, lookup[date] if date else None,
                                                          field, info, strips, active)
                out["values"][i] = data
                out["valid_bits"][i] = valid
                activity.add(field, date or None, data, valid, views)
                layers.append(dict(date=date, valid_cells=count, warnings=notes,
                                   values_sha256=_digest(data), valid_bits_sha256=_digest(valid)))
                del data, valid
            except (ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"{field.name} at {date or 'static'}: {exc}") from exc
    _verify(output, blocks, timeline, layers)
    info.update(layers=layers, stored_bytes=output.stat().st_size)
    return info


def check_temperatures(folder, dates, size):
    """Check order only at cells where all three temperature fields were observed."""
    results = []
    with ExitStack() as stack:
        sources = [stack.enter_context(netCDF4.Dataset(str(folder / f"{name}.nc")))
                   for name in TEMPERATURES]
        for ds in sources:
            ds.set_auto_maskandscale(False)
        for i, date in enumerate(dates):
            common = wrong = 0
            for a in range(0, size, 65536):
                low, mid, high = (ds["values"][i, a:a+65536] for ds in sources)
                valid = np.isfinite(low) & np.isfinite(mid) & np.isfinite(high)
                common += int(valid.sum())
                mean = mid.astype(np.float64)
                wrong += int(np.count_nonzero(valid & ((low > mean + 1e-4) | (high < mean - 1e-4))))
            if not common or wrong * 10000 > common:
                raise ValueError(f"Temperature order failed in {date}: {wrong} violations, {common} common cells")
            results.append(dict(date=date, common_cells=common, violations=wrong))
    return results
