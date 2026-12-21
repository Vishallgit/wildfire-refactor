"""Persist one region's fire labels and fixed observation coverage."""

import csv
from pathlib import Path

import numpy as np

from activity import InitialSupport, activity_counts
from labels import aggregate


def save_arrays(path, **arrays):
    """Write a new file and compare every array with its in-memory source."""
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        for key, original in arrays.items():
            if not np.array_equal(saved[key], original):
                raise ValueError(f"Readback mismatch for {path.name} / {key}")


def write_rows(path, rows):
    if rows:
        with path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def summary(month, values):
    label = values["strict_label"]
    full = values["complete_observation_loss_mask"]
    return dict(
        month=month,
        native_observed=int(values["observed_count"].sum()),
        native_burned=int(values["burned_count"].sum()),
        strict_positive=int((label == 1).sum()),
        strict_negative=int((label == 0).sum()),
        strict_unknown=int((label == -1).sum()),
        complete_blocks=int(full.sum()),
        incomplete_known_positives=int(((label == 1) & ~full).sum()),
    )


class RegionStore:
    """Keep the same geographical fragments for every observation in one model."""

    def __init__(self, directory, index, label, geometry):
        self.root = Path(directory) / f"R{index:02d}"
        self.root.mkdir()
        ids = geometry["native_cell_ids"]
        self.members = geometry["member_mask"]
        self.eligible = geometry["member_count"]
        self.area = geometry["effective_area_km2"]
        if (np.any(ids[~self.members] != -1) or np.any(ids[self.members] < 0)
                or not np.array_equal(self.members.sum(axis=1), self.eligible)):
            raise ValueError(f"Inconsistent membership in region {index}")
        # A padding slot must never index the last cell of the national grid.
        self.lookup = np.where(self.members, ids, 0).astype(np.int32)
        self.initial = InitialSupport(len(ids))
        self.support = None
        self.history = []
        self.activity = []
        save_arrays(self.root / "membership.npz", region_index=index, region_label=label,
                    global_block_id=geometry["global_block_id"], fragment_id=geometry["fragment_id"],
                    member_mask=self.members, eligible_count=self.eligible, area_km2=self.area)

    def _counts(self, month, values):
        return activity_counts(month, self.eligible, values["observed_count"],
                               values["strict_label"], self.support)

    def _freeze(self):
        self.support = self.initial.freeze()
        folder = self.root / "ACTIVITY_DATA"
        folder.mkdir()
        path = folder / "S_initial_block_mask.npy"
        np.save(path, self.support, allow_pickle=False)
        if not np.array_equal(np.load(path, allow_pickle=False), self.support):
            raise ValueError("Observation support readback mismatch")
        # Summarise the first 61 months only after the fixed set is known.
        for row in self.history:
            month = row["month"]
            with np.load(self._historical_file(month), allow_pickle=False) as past:
                self.activity.append(self._counts(month, past))

    def _historical_file(self, month):
        return self.root / "HISTORICAL_TARGET_STORE" / "monthly" / f"{month}.npz"

    def add(self, month, plane, *, evaluation=False):
        """Use geographic members only, including both sides of a split block separately."""
        slots = plane.reshape(-1)[self.lookup]
        slots[~self.members] = -1
        values = aggregate(slots, self.members)
        if not np.array_equal(values.pop("eligible_count"), self.eligible):
            raise ValueError("Eligible cell count changed")
        values.pop("membership_mask")  # Stored once as a boolean array in membership.npz.
        observed = values["observed_count"]
        if (np.any(values["burned_mask"] & ~values["observed_mask"])
                or np.any(values["burned_count"] > observed) or np.any(observed > self.eligible)
                or not np.array_equal(self.eligible - observed, values["unknown_count"])):
            raise ValueError(f"Inconsistent observation counts for {month}")

        row = summary(month, values)
        if evaluation:
            folder = self.root / "EVALUATION_ONLY_TARGETS" / str(month)
            folder.mkdir(parents=True)
            save_arrays(folder / f"{month}.npz", **values)
            write_rows(folder / "summary.csv", [row])
            if self.support is not None:
                counts = self._counts(month, values)
                counts["purpose"] = "EVALUATION_ONLY"
                write_rows(folder / "activity_counts.csv", [counts])
            return

        path = self._historical_file(month)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_arrays(path, **values)
        self.history.append(row)
        if self.support is None:
            self.initial.update(values["complete_observation_loss_mask"])
            if len(self.history) == InitialSupport.MONTHS:
                self._freeze()
        else:
            self.activity.append(self._counts(month, values))

    def finish(self, dates):
        if not dates:
            return
        if ([row["month"] for row in self.history] != dates or
                [row["month"] for row in self.activity] != dates):
            raise ValueError("Incomplete historical target sequence")
        write_rows(self.root / "HISTORICAL_TARGET_STORE" / "monthly_summary.csv", self.history)
        write_rows(self.root / "ACTIVITY_DATA" / "target_counts.csv", self.activity)
