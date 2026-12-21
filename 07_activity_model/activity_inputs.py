"""Join the Step 4 training counts to Step 6 activity windows for one forecast year."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "06_feature_preprocessing"))
from preprocess_features import FrozenFit
from preprocessing_inputs import FeatureRun, digest, read_json, select_months
from activity_preprocessing import ActivityIndex
from definitions import DEFINITIONS, REGION_COUNTS, month_name
from training_dataset import CountData, TargetIndex


def region_registry():
    """Use external labels, including trailing zeroes, directly from Step 3."""
    registry = {}
    for month, count in enumerate(REGION_COUNTS, 1):
        with np.load(DEFINITIONS / (month_name(month) + ".npz"), allow_pickle=False) as ref:
            labels = ref["labels"].tolist()
            if len(labels) != count or len(set(labels)) != count:
                raise ValueError("Inconsistent monthly region definitions")
            for i, label in enumerate(labels, 1):
                registry[month, label] = (i, str(ref["map_sha256"]))
    return registry


def static_order(names, month, label):
    """Reconstruct the production context order using the frozen column names."""
    # The two December subregions used a different order in their original archive.
    fields = (["vegetation", "iwashashi", "pyroregion"]
              if month == 12 and label in ("10.0", "10.1")
              else ["iwashashi", "pyroregion", "vegetation"])
    if len(names) != len(set(names)) or len(names) < 56:
        raise ValueError("Invalid activity context names")
    keys = [(field, support) for field in fields for support in ("full_region", "S_initial")]
    order = list(range(56))
    for field, support in keys:
        prefix = f"{support}:{field}:code"
        order.extend(i for i, name in enumerate(names[56:], 56) if name.startswith(prefix))
    if len(order) != len(names):
        raise ValueError("Unexpected category names in Step 6")
    return order


@dataclass
class TrainingBatch:
    labels: CountData
    x: np.ndarray
    calendar: np.ndarray
    static: np.ndarray

    def identity(self):
        return dict(targets=self.labels.targets, counts=self.labels.counts, N=self.labels.N,
                    excluded=self.labels.excluded, support_sha256=self.labels.support_sha256,
                    activity_sha256=sha256(self.x.tobytes()).hexdigest(),
                    static_sha256=sha256(self.static.tobytes()).hexdigest(),
                    calendar_sha256=sha256(self.calendar.tobytes()).hexdigest())


class Inputs:
    """Open shared summaries once. Never open evaluation outcomes or spatial features."""

    def __init__(self, features_dir, fit_dir, months, label=None, targets_dir=None):
        self.run = FeatureRun(features_dir)
        self.fit = FrozenFit(fit_dir, self.run)
        if self.fit.workflow not in ("activity", "both"):
            raise ValueError("Use Step 6 --workflow activity or both")
        self.year = self.run.year
        self.targets = None
        if targets_dir is None:
            if self.run.mode == "train":
                raise ValueError("Prediction requires a forecast or combined Step 5 run")
        else:
            if self.run.mode == "forecast":
                raise ValueError("Training requires a train or combined Step 5 run")
            if read_json(self.fit.root / "manifest.json")["features_manifest_sha256"] != self.run.source_hash:
                raise ValueError("Train with the same Step 5 extraction used to fit Step 6")
            self.targets = TargetIndex(targets_dir, self.year)

        self.regions = self.run.select(months, label, "activity")
        known = region_registry()
        selected = set()
        for r in self.regions:
            if known.get((r.month, r.label)) != (r.index, r.identity["map_sha256"]):
                raise ValueError(f"Unknown or outdated map for {r.folder}")
            selected.add((r.month, r.label))
        if len(months) == 12 and selected != set(known):
            raise ValueError("--month all requires all 383 Step 3 regions")
        self.paths = [self.run.root, self.fit.root]
        if self.targets:
            self.paths.append(self.targets.support.directory)
        self.hashes = {str(p): digest(p) for root in self.paths for p in [root / "manifest.json"]}
        for name in ("numeric.csv.gz", "categories.jsonl"):
            path = self.run.root / "activity" / name
            self.hashes[str(path)] = digest(path)
        self.source = list(self.hashes.values())
        self.summaries = ActivityIndex(self.run.root, selected, self.run.names["monthly"],
                                       self.run.names["numeric_static"], self.run.names["categorical_static"])

    def check_unchanged(self):
        if any(digest(Path(path)) != h for path, h in self.hashes.items()):
            raise ValueError("An input manifest or summary changed during the run")

    def region(self, r):
        return RegionalInputs(self, r)


class RegionalInputs:
    def __init__(self, parent, region):
        self.parent = parent
        self.region = region
        self.folder = parent.fit.root / region.folder
        receipt = parent.fit.verify(region, activity_only=True)
        details = read_json(self.folder / "PREPROCESSING_RECEIPT.json")
        if details["source_months"] != receipt["source_months"]:
            raise ValueError("Step 6 activity fit has unexpected training dates")
        names = details["static_context_names"]
        self.order = static_order(names, region.month, region.label)
        self.context_names = [names[i] for i in self.order]
        self.binding = dict(region=region.identity,
                            fit_receipt_sha256=parent.fit.regions[region.folder.as_posix()],
                            static_context_names=self.context_names)

    def window(self, year):
        r = self.region
        dates = self.parent.run.window(r.month, year)
        data = self.parent.summaries.transform(r.month, r.label, dates, self.folder)
        return data["activity"], np.array(dates, dtype=np.int64) % 100 - 1, data["static_context"][self.order]

    def training(self):
        labels = self.parent.targets.counts(self.region)
        values, calendar = [], []
        static = None
        for date in labels.targets:
            x, cm, context = self.window(date // 100)
            if static is not None and not np.array_equal(static, context):
                raise ValueError("Static context changed between annual examples")
            static = context
            values.append(x)
            calendar.append(cm)
        return TrainingBatch(labels, np.stack(values), np.stack(calendar), static)
