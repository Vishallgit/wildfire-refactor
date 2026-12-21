"""Match historical fire counts to the fitted activity model's fixed population."""

import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "05_feature_extraction"))
from feature_validation import SupportRun
from activity import activity_counts
from labels import _slot_mask


@dataclass(frozen=True)
class CountData:
    """One equally weighted example for each fully observed target year."""

    N: int
    targets: list[int]
    counts: list[int]
    excluded: list[int]
    support_sha256: str
    rows: list[dict]


def _geometry(path, region):
    """Reuse Step 5's verified layout identity without rebuilding the national map."""
    with np.load(path, allow_pickle=False) as saved:
        ids, members = saved["global_block_id"], saved["member_mask"]
        if (ids.shape != (region.size,) or ids.dtype != np.int64 or np.any(ids < 0)
                or np.any(ids[1:] <= ids[:-1]) or members.shape != (region.size, 16)
                or members.dtype != np.bool_ or not members.any(axis=1).all()):
            raise ValueError(f"Invalid Step 4 geometry for {region.folder}")
        bits = _slot_mask(members)
        for key, values in (("global_block_id", ids), ("member_bits", bits)):
            if sha256(values.tobytes()).hexdigest() != region.identity.get(key + "_sha256"):
                raise ValueError(f"Step 4 {key} differs from the fitted layout for {region.folder}")
        arrays = dict(global_block_id=ids, member_mask=members, fragment_id=saved["fragment_id"],
                      member_count=members.sum(axis=1, dtype=np.uint8),
                      effective_area_km2=saved["area_km2"])
    return arrays, bits


# NumPy 1.23 has no bitwise_count. Count the two bytes of a 16-slot mask separately.
_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1, dtype=np.uint8)


def _counts(bits):
    return _POPCOUNT[bits & 255] + _POPCOUNT[bits >> 8]


def _recount(path, date, eligible, members, support):
    """Check annual targets against the original packed slot observations."""
    with np.load(path, allow_pickle=False) as saved:
        def vector(key, dtype):
            if saved.files.count(key) != 1:
                raise ValueError(f"Expected one {key} array for {date}")
            v = saved[key]
            if v.dtype != dtype or v.shape != support.shape:
                raise ValueError(f"Invalid {key} for {date}")
            return v

        observed = vector("observed_mask", np.uint16)
        burned = vector("burned_mask", np.uint16)
        if np.any(observed & ~members) or np.any(burned & ~observed):
            raise ValueError(f"Inconsistent observation or burn mask for {date}")
        count = _counts(observed)
        complete = count == eligible
        labels = np.where(burned != 0, 1, np.where(complete, 0, -1)).astype(np.int8)
        for key, expected in (("observed_count", count), ("burned_count", _counts(burned)),
                              ("unknown_count", eligible - count), ("strict_label", labels),
                              ("complete_observation_loss_mask", complete)):
            if not np.array_equal(vector(key, expected.dtype), expected):
                raise ValueError(f"Inconsistent Step 4 {key} for {date}")
    return activity_counts(date, eligible, count, labels, support)


def _summaries(path, history):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Expected unique columns in target_counts.csv")
        rows = list(reader)
    if [row.get("month") for row in rows] != [str(d) for d in history]:
        raise ValueError("Step 4 target_counts.csv dates differ from the historical calendar")
    if any(row.get("purpose") != "HISTORICAL_TARGET" or row.get("support") != "S_initial"
           for row in rows):
        raise ValueError("Expected historical S_initial activity counts")
    return dict(zip(history, rows))


class TargetIndex:
    """Read Step 4 historical data, excluding the evaluation store entirely."""

    def __init__(self, targets_dir, year: int):
        self.support = SupportRun(targets_dir, year)
        self.year = year

    def counts(self, region):
        """Verify membership, reconstruct fixed coverage and admit annual counts."""
        identity = region.identity
        if (identity.get("forecast_year") != self.year or identity.get("month") != region.month
                or identity.get("label") != region.label or identity.get("index") != region.index
                or identity.get("fragments") != region.size):
            raise ValueError("Region or forecast year differs from the preprocessing fit")
        root = self.support.directory / region.folder
        geometry, members = _geometry(self.support._file(root / "membership.npz"), region)
        support = self.support.load(region.month, region.index, region.label,
                                    identity["map_sha256"], geometry)
        checksum = sha256(support.tobytes()).hexdigest()
        if checksum != identity.get("initial_sha256"):
            raise ValueError(f"Step 4 S_initial differs from the fitted support for {region.folder}")
        n = int(support.sum())
        if not n:
            raise ValueError(f"Empty activity support for {region.folder}")

        history = self.support.models[region.month]["history"]
        summaries = _summaries(self.support._file(root / "ACTIVITY_DATA" / "target_counts.csv"), history)
        monthly = root / "HISTORICAL_TARGET_STORE" / "monthly"
        targets, counts, excluded, rows = [], [], [], []
        for year in range(2004, self.year):
            date = year * 100 + region.month
            summary = _recount(self.support._file(monthly / f"{date}.npz"), date,
                               geometry["member_count"], members, support)
            for key, expected in summary.items():
                value = "" if expected is None else str(expected)
                if summaries[date].get(key) != value:
                    raise ValueError(f"Step 4 target_counts.csv {key} disagrees with blocks for {date}")

            # A known positive can still have unobserved cells. The production
            # activity loss requires every member on the fixed support to be observed.
            complete = summary["complete_observation_blocks"]
            admitted = summary["exact_count_available"] and complete == n
            if admitted:
                targets.append(date)
                counts.append(summary["exact_count"])
            else:
                excluded.append(date)
            rows.append(dict(month=date, support_blocks=n, exact_count_available=admitted,
                             exact_count=summary["exact_count"] if admitted else None,
                             lower_bound=summary["lower_count"], upper_bound=summary["upper_count"],
                             unknown_count=summary["unknown_blocks"], complete_observation_blocks=complete,
                             step4_exact_count_available=summary["exact_count_available"]))
        if not targets:
            raise ValueError(f"No fully observed target years for {region.folder}")
        return CountData(n, targets, counts, excluded, checksum, rows)
