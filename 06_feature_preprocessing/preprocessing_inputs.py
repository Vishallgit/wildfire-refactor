"""Bind a regional fit to a specific predictor order, map, mask and annual calendar."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "05_feature_extraction"))
from spatial_features import SpatialFeatures, _select, _unique
from definitions import month_name, select_months, verify_december_model
from file_checks import fields
from temporal_windows import source_dates, windows


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=_unique)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


def completed(directory):
    root = Path(directory).expanduser().resolve()
    if root.suffix == ".partial" or Path(directory).suffix == ".partial":
        raise ValueError("A partial run cannot supply inputs")
    info = read_json(root / "manifest.json")
    if not isinstance(info, dict) or info.get("status") != "COMPLETE":
        raise ValueError(f"Expected a completed run in {root}")
    return root, info


@dataclass(frozen=True)
class Region:
    month: int
    label: str
    index: int
    size: int
    identity: dict

    @property
    def folder(self):
        return Path(month_name(self.month)) / f"R{self.index:02d}"


class FeatureRun:
    """Check model windows independently of the shared physical store's date span."""

    def __init__(self, directory):
        self.root, info = completed(directory)
        self.manifest = info
        self.year = info["year"]
        self.mode = info["mode"]
        if self.mode not in ("train", "forecast", "both"):
            raise ValueError("Expected a Step 5 train, forecast or both run")
        if type(self.year) is not int or not 2021 <= self.year <= 9999:
            raise ValueError("Invalid Step 5 forecast year")
        register = [f for f in fields() if f.role != "target"]
        self.names = {role: [f.name for f in register if f.role == role]
                      for role in ("monthly", "numeric_static", "categorical_static")}
        if [(f["name"], f["role"], f["path"]) for f in info["fields"]] != [
                (f.name, f.role, f.path) for f in register]:
            raise ValueError("Feature order or source names differ from the input register")
        # Resolve the same register to the same identity on Windows and Linux.
        text = (ROOT / "input_data" / "variables.csv").read_text(encoding="utf-8-sig")
        self.schema = sha256(text.encode("utf-8")).hexdigest()
        self.source_hash = digest(self.root / "manifest.json")
        self.plans = {}
        union = set()
        for model in info["models"]:
            month = model["month"]
            if month in self.plans:
                raise ValueError("Duplicate model month")
            expected = windows(month, self.year, self.mode)
            if {str(k): v for k, v in expected.items()} != model["windows"]:
                raise ValueError(f"Unexpected predictor windows for month {month}")
            union.update(source_dates(expected))
            self.plans[month] = expected
        if sorted(union) != info["dates"]:
            raise ValueError("Incorrect shared predictor calendar")

    def select(self, months, label, workflow):
        if not months or len(months) != len(set(months)) or (label is not None and len(months) != 1):
            raise ValueError("Select one model month when specifying a region")
        if workflow not in ("spatial", "activity", "both"):
            raise ValueError("Invalid preprocessing workflow")
        activity = workflow != "spatial"
        if activity and self.manifest["initial_support"] is not True:
            raise ValueError("Activity requires both Step 5 coverage sets. Supply Step 4 support "
                             "during extraction or fit with --workflow spatial")
        result = []
        for month in months:
            model = _select(self.manifest["models"], "month", month)
            # Activity-only fits read summaries and never open the spatial reader.
            # Check selections here so older multi-month stores still serve January–November.
            if month == 12:
                verify_december_model(model)
            records = model["regions"]
            if not records:
                raise ValueError("No regions in the selected month")
            selected = records if label is None else [_select(records, "label", label)]
            for row in selected:
                idx, name, n = row["index"], row["label"], row["fragments"]
                _select(records, "label", name)
                _select(records, "index", idx)
                if (type(idx) is not int or idx < 1 or type(n) is not int or n < 1
                        or not isinstance(name, str) or not name):
                    raise ValueError("Invalid regional layout metadata")
                path = self.root / "layout" / month_name(month) / f"R{idx:02d}.npz"
                if digest(path) != row["layout_sha256"]:
                    raise ValueError("Step 5 layout hash mismatch")
                identity = dict(month=month, label=name, index=idx, fragments=n,
                                grid=self.manifest["grid"], map_sha256=model["map_sha256"],
                                forecast_year=self.year, register_sha256=self.schema)
                # Positions in a shared store can change across independent extractions.
                # Global block IDs and membership must remain identical and in order.
                keys = {"global_block_id": "<i8", "member_bits": "<u2"}
                if activity:
                    keys["initial"] = "?"
                with np.load(path, allow_pickle=False) as layout:
                    for key, dtype in keys.items():
                        a = layout[key]
                        if a.shape != (n,) or a.dtype != np.dtype(dtype):
                            raise ValueError(f"Invalid {key} for {name}")
                        identity[key + "_sha256"] = sha256(a.tobytes()).hexdigest()
                result.append(Region(month, name, idx, n, identity))
        return result

    def training(self, month):
        if self.mode == "forecast":
            raise ValueError("Fit needs Step 5 --mode train or both, never a forecast-only run")
        dates = source_dates(windows(month, self.year, "train"))
        if len(dates) > 12 * 255:
            raise ValueError("Support counts allow at most 255 years")
        return dates

    def window(self, month, target_year):
        if type(target_year) is not int or type(month) is not int or month not in self.plans:
            raise ValueError("Select a model month and target year present in Step 5")
        target = target_year * 100 + month
        if target not in self.plans[month]:
            raise ValueError(f"No Step 5 window for {target}. Check --target-year and Step 5 mode")
        return self.plans[month][target]

    def reader(self, region, target_year):
        return SpatialFeatures(self.root, region.month, region.label, target_year)
