"""Read approved burned-area months on the canonical native grid."""

from pathlib import Path
import sys

import netCDF4
import numpy as np

from labels import decode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_data_validation"))
from file_checks import GRID, fields, identity, inspect_header
from temporal_checks import format_month


def _month(value):
    if not isinstance(value, (int, np.integer)) or not 100001 <= value <= 999912:
        raise ValueError(f"Expected an integer target month YYYYMM, found {value!r}")
    format_month(int(value))  # Check the month number using the Step 2 calendar.
    return int(value)


class TargetSource:
    """Target-only reader. Each returned plane is int8, with unknown cells set to -1."""

    def __init__(self, data_dir, dates, *, shape=GRID):
        self.dates = tuple(_month(m) for m in dates)
        if not self.dates or len(set(self.dates)) != len(self.dates):
            raise ValueError("Request at least one target month and no duplicate months")
        self._spec = next(field for field in fields() if field.role == "target")
        self.path = Path(data_dir).expanduser().resolve() / self._spec.path
        self.shape = tuple(shape)
        self.warnings = []
        self.header = {}
        self._ds = None
        self._cache = {}

    def _unchanged(self):
        try:
            if identity(self.path) == self._stamp:
                return
        except OSError as exc:
            raise ValueError(f"Cannot recheck burned_area file {self.path}") from exc
        raise ValueError(f"Burned-area file changed during preparation: {self.path}")

    def __enter__(self):
        if self._ds is not None:
            raise RuntimeError("TargetSource is already open")
        if not self.path.is_file():
            raise ValueError(f"Missing burned_area file: {self.path}")
        self._stamp = identity(self.path)
        self.warnings = []
        spec = self._spec
        self.header = dict(name=spec.name, role=spec.role, path=spec.path, warnings=self.warnings,
                           bytes=self._stamp[2], modified_ns=self._stamp[3])
        lookup = inspect_header(self.path, spec, self.dates, self.header, False, self.shape)
        self._indices = {m: lookup[m] for m in self.dates}
        self._unchanged()
        ds = netCDF4.Dataset(str(self.path), "r")
        try:
            self._unchanged()
            var = ds[spec.key]
            chunks = var.chunking()
            if isinstance(chunks, (list, tuple)):
                var.set_var_chunk_cache(size=24 * 1024**2, nelems=1009, preemption=0.75)
                self._chunks = tuple(chunks)
            else:
                self._chunks = (1, *self.shape)
        except BaseException:
            ds.close()
            raise
        self._ds = ds
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._cache.clear()
        ds, self._ds = self._ds, None
        ds.close()
        if exc_type is None:
            self._unchanged()

    def _load(self, month):
        """Decode only requested bands, reusing compressed tiles for nearby dates."""
        self._cache.clear()
        var = self._ds[self._spec.key]
        height, width = self.shape
        depth, rows, cols = self._chunks
        # At most three national int8 planes (175 MiB) plus the chunk cache
        # and a small decoding buffer. Never select an intervening time band.
        group = self._indices[month] // depth
        # Keep each calendar year separate, including any held-out year.
        dates = [m for m, i in self._indices.items()
                 if i // depth == group and m // 100 == month // 100]
        start = dates.index(month) // 3 * 3
        batch = dates[start:start + 3]
        dy = -1 if self.header["reverse_lat"] else 1
        dx = -1 if self.header["reverse_lon"] else 1
        # Publish the batch only after all reads succeed. A failed I/O must
        # never leave a partially filled plane available to a later caller.
        pending = {m: np.empty(self.shape, dtype=np.int8) for m in batch}

        strip = max(1, 512_000 // cols)
        for y in range(0, height, rows):
            end = min(y + rows, height)
            for x in range(0, width, cols):
                c = slice(x, min(x + cols, width))
                for r in range(y, end, strip):
                    s = slice(r, min(r + strip, end))
                    for m in batch:
                        data = pending[m]
                        if isinstance(data, str):
                            continue
                        payload = var[self._indices[m], s, c]
                        try:
                            data[::dy, ::dx][s, c] = decode(payload)
                        except ValueError as exc:
                            # Report a prefetched band's error only on its own read.
                            pending[m] = str(exc)
        self._cache = pending

    def read(self, yyyymm):
        if self._ds is None:
            raise RuntimeError("Open TargetSource with a with statement before reading")
        month = _month(yyyymm)
        if month not in self._indices:
            raise ValueError(f"Target month {format_month(month)} was not requested")
        self._unchanged()
        if month not in self._cache:
            self._load(month)
        data = self._cache.pop(month)
        self._unchanged()
        if isinstance(data, str):
            raise ValueError(f"Invalid burned_area in {format_month(month)}: {data}")
        if data.max() < 0:
            raise ValueError(f"All burned_area cells are unknown in {format_month(month)}")
        return data
