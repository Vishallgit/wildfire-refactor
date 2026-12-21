"""Same-calendar-month block counts on a fixed observation footprint."""

from pathlib import Path

import numpy as np
from prepare_map_data import check_file, read

ASSETS = Path(__file__).resolve().parent / "geography"
DIGESTS = {
    "australia.json": "70ccea411862d24d8b609d242494c73f0f02d1d7dff4095c0d055a33c29712f9",
    "coverage.npz": "d0f702b1eee48ebcae5ca4d551c30819ddf8435f4103e97452f0bb1de0f63754",
    "observed.json": "cfb260225d038ab8d743adc1158d4533f3bcfd92adbfadd2de73e01d9bf44a7b",
    "zones.npz": "a1b491c1e29c654503f870874767b0cd311331b94e7760c9c66ca361a7d1db67",
}
GROUPS = {"states": "state", "pyroregions": "pyro"}
SIZE = 1700 * 2250


def asset(name):
    return check_file(ASSETS / name, DIGESTS[name])


def totals(values, ids, selected, count):
    """Label zero stays in the national total as geographically unassigned."""
    labels = values[ids]
    return (
        np.bincount(labels, minlength=count).tolist(),
        np.bincount(labels[selected], minlength=count).tolist(),
    )


class History:
    def __init__(self):
        self.geography = read(asset("australia.json"))
        self.months = read(asset("observed.json"))
        with np.load(asset("zones.npz"), allow_pickle=False) as z:
            self.zones = dict(z)
        with np.load(asset("coverage.npz"), allow_pickle=False) as z:
            self.coverage = {
                m: np.unpackbits(z[f"m{m}"], bitorder="little", count=SIZE).astype(bool)
                for m in range(1, 13)
            }
        for m, valid in self.coverage.items():
            data = self.months[str(m)]
            au = data["geographies"]["australia"][0]
            if valid.sum() != au["comparableBlockCount"]:
                raise ValueError("Invalid national coverage")
            for group, key in GROUPS.items():
                labels = self.zones[key]
                areas = self.areas(data, group)
                if labels.shape != (SIZE,) or np.bincount(
                    labels[valid], minlength=len(areas)
                ).tolist() != [a["comparableBlockCount"] for a in areas]:
                    raise ValueError(f"Incorrect {group} assignment")
                for y, n in au["observed"].items():
                    if sum(a["observed"][y] for a in areas) != n:
                        raise ValueError(f"Unbalanced {group} history for {m}/{y}")

    @staticmethod
    def areas(data, group):
        return [data["unassigned"][group], *data["geographies"][group]]

    def update(self, date, blocks):
        year, m = divmod(date, 100)
        data = self.months[str(m)]
        selected = self.coverage[m][blocks]

        def record(area, total, comparable):
            area.setdefault("forecast", {})[str(year)] = comparable
            area.setdefault("releasedForecast", {})[str(year)] = total

        record(data["geographies"]["australia"][0], len(blocks), int(selected.sum()))
        for group, key in GROUPS.items():
            areas = self.areas(data, group)
            issued, counts = totals(self.zones[key], blocks, selected, len(areas))
            if sum(issued) != len(blocks) or sum(counts) != int(selected.sum()):
                raise ValueError(f"Unbalanced {group} forecast for {date}")
            for area, total, comparable in zip(areas, issued, counts, strict=True):
                record(area, total, comparable)
