"""Stage one regional predictor store on local scratch for concurrent tile reads."""

from contextlib import contextmanager, ExitStack
from math import prod
import mmap
import os
import shutil
import tempfile

import numpy as np


class TileCache:
    """Gather all requested years from a single copy of each regional observation.

    Step 5 stores valid measurements as finite numbers. Missing observations
    become NaN in scratch, so the original masks can be recovered exactly.
    No NetCDF handles are accessed by the concurrent training workers.
    """

    def __init__(self, blocks, members, windows):
        self.blocks, self.members = blocks, members
        self.dates = sorted({date for dates in windows.values() for date in dates})
        self.slices = {}
        for year, dates in windows.items():
            start = self.dates.index(dates[0])
            span = slice(start, start + 24)
            if self.dates[span] != dates:
                raise ValueError(f"Discontinuous spatial window for {year}")
            self.slices[year] = span
        n = len(blocks)
        self.static = {
            "numeric_static": (np.float64, (n, 16, 9)),
            "numeric_valid": (bool, (n, 16, 9)),
            "categorical_static": (np.int64, (n, 16, 3)),
            "categorical_valid": (bool, (n, 16, 3)),
        }
        self.schema = dict(self.static, monthly=(np.float32, (n, len(self.dates), 16, 22)),
                           seasonal_mean=(np.float32, (n, 12, 16, 22)),
                           seasonal_scale=(np.float32, (n, 12, 16, 22)))
        self.size = sum(np.dtype(dtype).itemsize * prod(shape) for dtype, shape in self.schema.values())
        self.ready = False

    @contextmanager
    def open(self, reader, scratch_dir):
        """Allocate temporary arrays on disk and close them even on a failed read."""
        if self.ready:
            raise ValueError("This region's spatial cache is already open")
        directory = scratch_dir if scratch_dir is not None else tempfile.gettempdir()
        if shutil.disk_usage(directory).free < self.size:
            raise OSError(f"Spatial cache needs {self.size / 1e9:.3f} GB free in {directory}")
        with ExitStack() as stack:
            self.arrays = {}
            try:
                for name, (dtype, shape) in self.schema.items():
                    f = stack.enter_context(tempfile.TemporaryFile(dir=directory))
                    length = np.dtype(dtype).itemsize * prod(shape)
                    if hasattr(os, "posix_fallocate"):
                        os.posix_fallocate(f.fileno(), 0, length)
                    else:
                        f.truncate(length)
                    memory = stack.enter_context(mmap.mmap(f.fileno(), length, access=mmap.ACCESS_WRITE))
                    self.arrays[name] = np.ndarray(shape, dtype=dtype, buffer=memory)
                self._fill(reader)
                for a in self.arrays.values():
                    a.flags.writeable = False
                self.transform = reader.transform_batch
                self.ready = True
                yield self
            finally:
                self.ready = False
                self.transform = None
                self.arrays.clear()

    def _fill(self, reader):
        source = reader.source
        timeline = source._manifest["dates"]
        first = timeline.index(self.dates[0])
        span = slice(first, first + len(self.dates))
        if timeline[span] != self.dates:
            raise ValueError("Shared predictor calendar is incomplete")
        fields = [f for f in source._fields if f.role == "monthly"]
        if len(fields) != 22:
            raise ValueError("Expected 22 monthly spatial predictors")
        # Match the Step 5 compression chunk for ordinary histories, while
        # bounding one predictor's in-memory buffer to at most 64 MiB.
        chunk = max(1, min(2048, (64 << 20) // (len(self.dates) * 16 * 4)))
        for start in range(0, len(self.blocks), chunk):
            stop = min(start + chunk, len(self.blocks))
            part = slice(start, stop)
            statics = source.batch(start, stop, static_only=True)
            for name in self.static:
                self.arrays[name][part] = statics[name]
            for key in ("seasonal_mean", "seasonal_scale"):
                self.arrays[key][part] = reader.ds[key][part]
            spans, ids, members = source._selection(start, stop)
            if (not np.array_equal(ids, self.blocks[part]) or
                    not np.array_equal(members, self.members[part])):
                raise ValueError("Spatial layout changed during cache preparation")
            raw = np.empty((len(ids), len(self.dates), 16), np.float32)
            valid = np.empty(raw.shape, bool)
            for j, field in enumerate(fields):
                raw.fill(np.nan)
                source._read(field, spans, ids, members, raw, valid, history=(span, self.dates))
                if not np.array_equal(np.isfinite(raw), valid):
                    raise ValueError(f"Invalid cached predictor mask for {field.name}")
                self.arrays["monthly"][part, ..., j] = raw

    def batch(self, year, indices):
        indices = np.asarray(indices)
        if (indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu" or
                np.any(indices < 0) or np.any(indices >= len(self.blocks))):
            raise ValueError("Invalid graph indices in spatial batch")
        span = self.slices[year]
        x = self.arrays["monthly"][indices, span]
        batch = dict(months=np.array(self.dates[span], np.int32), monthly=x,
                     monthly_valid=np.isfinite(x), member_mask=self.members[indices],
                     global_block_id=self.blocks[indices])
        for name in self.static:
            batch[name] = self.arrays[name][indices]
        return self.transform(batch, self.arrays["seasonal_mean"][indices],
                              self.arrays["seasonal_scale"][indices])
