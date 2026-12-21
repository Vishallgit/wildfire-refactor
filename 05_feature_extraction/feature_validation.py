"""Verify a Step 4 training support mask against the selected Step 3 fragments."""

from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
from zipfile import BadZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in
                ("02_data_validation", "03_spatial_preparation", "04_target_preparation")]
from activity import InitialSupport
from definitions import REGION_COUNTS, month_name
from temporal_checks import required_months


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate Step 4 manifest key: {key}")
        result[key] = value
    return result


def _records(value, name):
    if not isinstance(value, list) or not value or not all(isinstance(r, dict) for r in value):
        raise ValueError(f"Missing or invalid Step 4 {name}")
    return value


def _dates(record, key, expected):
    values = record.get(key)
    if values != expected or any(type(m) is not int for m in values):
        raise ValueError(f"Step 4 {key} does not match the required training calendar")


def _summary(region):
    count = region.get("fragments")
    support = region.get("initial_support")
    if type(count) is not int or count < 1 or not isinstance(support, dict):
        raise ValueError("Missing Step 4 fragment count or initial_support")
    blocks = support.get("fragments")
    cells = support.get("eligible_cells")
    area = support.get("area_km2")
    if (type(blocks) is not int or not 0 <= blocks <= count or
            type(cells) is not int or not blocks <= cells <= 16 * blocks or
            type(area) not in (float, int) or not math.isfinite(area) or area < 0 or
            (area == 0) != (blocks == 0)):
        raise ValueError("Invalid Step 4 initial_support counts or area")


def _check_membership(path, index, label, arrays):
    expected = dict(region_index=index, region_label=label,
                    global_block_id=arrays["global_block_id"], fragment_id=arrays["fragment_id"],
                    member_mask=arrays["member_mask"], eligible_count=arrays["member_count"],
                    area_km2=arrays["effective_area_km2"])
    with np.load(path, allow_pickle=False) as saved:
        if sorted(saved.files) != sorted(expected):
            raise ValueError(f"Incorrect membership fields in {path}")
        for key, reference in expected.items():
            actual = saved[key]
            reference = np.asarray(reference)
            wrong_size = (key not in ("region_index", "region_label", "fragment_id")
                          and actual.dtype.itemsize != reference.dtype.itemsize)
            if wrong_size or actual.shape != reference.shape or actual.dtype.kind != reference.dtype.kind:
                raise ValueError(f"Invalid shape or type for Step 4 {key}")
            if key == "area_km2":
                matches = np.allclose(actual, reference, rtol=1e-12, atol=1e-12)
            else:
                matches = np.array_equal(actual, reference)
            if not matches:
                raise ValueError(f"Step 4 {key} differs from Step 3 geometry for R{index:02d}")


class SupportRun:
    """Read only registered regions, without opening fire labels or evaluation data."""

    def __init__(self, directory, year):
        self.directory = Path(directory).expanduser().resolve()
        if (Path(directory).name.lower().endswith(".partial") or self.directory.name.lower().endswith(".partial")
                or not self.directory.is_dir()):
            raise ValueError("Choose a completed Step 4 run directory, not a partial run")
        manifest = self._file(self.directory / "manifest.json")
        with manifest.open(encoding="utf-8") as stream:
            report = json.load(stream, object_pairs_hook=_unique_keys)
        if not isinstance(report, dict) or report.get("status") != "COMPLETE":
            raise ValueError("Step 4 run must have status COMPLETE")
        if report.get("mode") not in ("train", "both"):
            raise ValueError("Use a Step 4 train or both run for historical support")
        if type(year) is not int or type(report.get("year")) is not int or report["year"] != year:
            raise ValueError("Step 4 forecast year mismatch")
        try:
            datetime.fromisoformat(report["finished_utc"].replace("Z", "+00:00"))
        except (KeyError, AttributeError, ValueError) as exc:
            raise ValueError("Missing or invalid Step 4 completion date") from exc
        target = report.get("target")
        if (not isinstance(target, dict) or target.get("placeholder") is not False
                or target.get("role") != "target" or target.get("name") != "burned_area"
                or target.get("variable") != "burned_area"):
            raise ValueError("Expected real Step 4 burned_area metadata")

        self.year = year
        self.models = {}
        self._regions = {}
        for model in _records(report.get("models"), "models"):
            month = model.get("model_month")
            history = required_months(month, year, "train", "target")
            if month in self.models:
                raise ValueError(f"Duplicate Step 4 model month {month}")
            if type(model.get("target_year")) is not int or model["target_year"] != year:
                raise ValueError("Step 4 model target year mismatch")
            _dates(model, "history", history)
            _dates(model, "initial_support_months", history[:InitialSupport.MONTHS])
            digest = model.get("map_sha256")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Missing or invalid Step 4 map SHA-256")
            self.models[month] = model
            labels = set()
            for record in _records(model.get("regions"), "regions"):
                index, label = record.get("index"), record.get("label")
                if type(index) is not int or not 1 <= index <= REGION_COUNTS[month - 1]:
                    raise ValueError("Invalid Step 4 regional index")
                if not isinstance(label, str) or not re.fullmatch(r"[1-9][0-9]*(?:\.[0-9]+)?", label):
                    raise ValueError("Invalid Step 4 region label")
                if (month, index) in self._regions or label in labels:
                    raise ValueError(f"Duplicate Step 4 region index or label in month {month}")
                _summary(record)
                labels.add(label)
                self._regions[month, index] = record

    def _file(self, path):
        if not path.is_relative_to(self.directory) or path.resolve() != path or not path.is_file():
            raise ValueError(f"Missing or redirected Step 4 file: {path}")
        return path

    def load(self, month, index, label, map_sha256, arrays):
        """Return verified, immutable support in the supplied fragment order."""
        if type(month) is not int or month not in self.models:
            raise ValueError(f"Step 4 run does not include model month {month!r}")
        model = self.models[month]
        if not isinstance(map_sha256, str) or model["map_sha256"] != map_sha256:
            if month == 12:
                raise ValueError("Step 4 December map SHA-256 differs from Step 3. Regenerate December "
                                 "targets with separate regions 10.0 and 10.1")
            raise ValueError("Step 4 map SHA-256 differs from Step 3")
        if type(index) is not int or (month, index) not in self._regions:
            raise ValueError(f"Step 4 region index {index!r} is absent for month {month}")
        record = self._regions[month, index]
        if not isinstance(label, str) or record["label"] != label:
            raise ValueError(f"Step 4 label mismatch for region {index}, month {month}")
        size = len(arrays["global_block_id"])
        if record["fragments"] != size:
            raise ValueError("Step 4 fragment count differs from Step 3")
        root = self.directory / month_name(month) / f"R{index:02d}"
        try:
            _check_membership(self._file(root / "membership.npz"), index, label, arrays)
            path = self._file(root / "ACTIVITY_DATA" / "S_initial_block_mask.npy")
            mask = np.load(path, allow_pickle=False)
            if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != (size,):
                raise ValueError("Expected a one-dimensional boolean S_initial mask per fragment")
            # NPZ members load lazily. Read only completeness for the fixed 61 months.
            support = InitialSupport(size)
            for date in model["initial_support_months"]:
                path = self._file(root / "HISTORICAL_TARGET_STORE" / "monthly" / f"{date}.npz")
                with np.load(path, allow_pickle=False) as archive:
                    key = "complete_observation_loss_mask"
                    if archive.files.count(key) != 1:
                        raise ValueError(f"Missing or duplicate completeness mask for {date}")
                    support.update(archive[key])
        except (BadZipFile, OSError, EOFError, TypeError, KeyError) as exc:
            raise ValueError(f"Cannot read Step 4 support in {root}: {exc}") from exc
        frozen = support.freeze()
        if not np.array_equal(mask, frozen):
            raise ValueError("S_initial differs from the first 61 complete-observation masks")
        summary = record["initial_support"]
        if (summary["fragments"] != int(mask.sum())
                or summary["eligible_cells"] != int(arrays["member_count"][mask].sum())
                or not math.isclose(summary["area_km2"], float(arrays["effective_area_km2"][mask].sum()),
                                    rel_tol=1e-12, abs_tol=1e-10)):
            raise ValueError("Step 4 initial_support population or area mismatch")
        return frozen
