"""Area-weighted issue-time climate on the frozen regional grid."""

import re
from pathlib import Path

import h5py
import numpy as np

from .archive import check, read

FIELDS = ["precipitation", "awra_sd", "kndvi", "tmax", "awra_etot", "tsf"]
NAMES = [v for f in FIELDS for v in (f, f + "_change")]


class Archive:
    def __init__(self, record):
        manifest = Path(record["path"])
        self.master = manifest.parent
        self.mf = read(check(manifest, record))
        rr = self.mf["runtime_receipt"]
        self.rt = read(check(self.master / rr["path"], rr))
        self.records = {
            r["path"]: r for r in self.mf["authoritative_files"] + self.rt["files"]
        }
        self.verified = {}
        self.ids = self.array("global_block_ids")
        self.area = self.array("area_km2")
        self.members = self.array("member_mask")

    def file(self, n):
        if n not in self.verified:
            self.verified[n] = check(self.master / n, self.records[n])
        return self.verified[n]

    def array(self, n):
        return np.load(
            self.file("RUNTIME_MMAP/" + n + ".npy"), mmap_mode="r", allow_pickle=False
        )

    def weather(self, y):
        cols = []
        for f in FIELDS:
            months = []
            for yy, ms in ((y, [1, 2]), (y - 1, [12])):
                rel = f"DELIVERED_FEATURE_PARTITIONS/{f}/{yy}.h5"
                with h5py.File(self.file(rel), "r") as ds:
                    stamps = [
                        int(i) for i in re.findall(r"\d{6}", str(ds.attrs["months"]))
                    ]
                    for month in ms:
                        i = stamps.index(yy * 100 + month)
                        v = ds["values"][i]
                        ok = (
                            ds["valid"][i].astype(bool)
                            & self.members
                            & np.isfinite(v)
                            & (self.area > 0)
                        )
                        w = np.where(ok, self.area, 0.0)
                        den = w.sum(1)
                        months.append(
                            np.divide(
                                (np.where(ok, v, 0) * w).sum(1),
                                den,
                                out=np.full(len(v), np.nan),
                                where=den > 0,
                            )
                        )
            jan, feb, dec = months
            cols.extend([feb, feb - (jan + dec) / 2])
        return np.column_stack(cols)
