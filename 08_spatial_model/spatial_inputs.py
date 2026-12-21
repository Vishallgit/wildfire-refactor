"""Bind each spatial model to its geography, predictor calendar and frozen fit."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "06_feature_preprocessing"))
from preprocess_features import FrozenFit
from preprocessing_inputs import FeatureRun, digest, read_json, select_months
from definitions import DEFINITIONS, REGION_COUNTS, month_name
from spatial_preprocessing import spatial_transform
from feature_validation import SupportRun
from labels import aggregate
from spatial_dataset import TileCache


def region_registry():
    """Resolve exact external labels to the corresponding monthly map and index."""
    registry = {}
    for month, count in enumerate(REGION_COUNTS, 1):
        with np.load(DEFINITIONS / (month_name(month) + ".npz"), allow_pickle=False) as ref:
            labels = ref["labels"].tolist()
            if len(labels) != count or len(set(labels)) != count:
                raise ValueError("Inconsistent monthly region definitions")
            for i, label in enumerate(labels, 1):
                registry[month, label] = (i, str(ref["map_sha256"]))
    return registry


def _target(path, members):
    """Rebuild the Step 4 labels and independent completeness mask from slot evidence."""
    with np.load(path, allow_pickle=False) as z:
        def get(key, dtype):
            if z.files.count(key) != 1:
                raise ValueError(f"Expected one Step 4 {key} array in {path}")
            v = z[key]
            if v.dtype != dtype or v.shape != (len(members),):
                raise ValueError(f"Invalid Step 4 {key} in {path}")
            return v

        slots = np.left_shift(np.uint16(1), np.arange(16, dtype=np.uint16))
        observed = (get("observed_mask", np.uint16)[:, None] & slots) != 0
        burned = (get("burned_mask", np.uint16)[:, None] & slots) != 0
        if np.any(burned & ~observed) or np.any(observed & ~members):
            raise ValueError(f"Inconsistent observation or fire mask in {path}")
        values = aggregate(np.where(observed, burned, -1).astype(np.int8), members)
        for key in ("observed_count", "burned_count", "unknown_count", "strict_label",
                    "complete_observation_loss_mask"):
            if not np.array_equal(get(key, values[key].dtype), values[key]):
                raise ValueError(f"Inconsistent Step 4 {key} in {path}")
        return values["strict_label"], values["complete_observation_loss_mask"]


class Inputs:
    """Open a matching training triple or a forecast extraction and its existing fit."""

    def __init__(self, features_dir, fit_dir, months, label=None, targets_dir=None):
        self.run = FeatureRun(features_dir)
        self.fit = FrozenFit(fit_dir, self.run)
        if self.fit.workflow not in ("spatial", "both"):
            raise ValueError("Use Step 6 --workflow spatial or both")
        self.year = self.run.year
        self.paths = [self.run.root, self.fit.root]
        self.targets = None
        if targets_dir is None:
            if self.run.mode == "train":
                raise ValueError("Prediction requires a forecast or combined Step 5 run")
        else:
            if self.run.mode == "forecast":
                raise ValueError("Training requires a train or combined Step 5 run")
            if read_json(self.fit.root / "manifest.json")["features_manifest_sha256"] != self.run.source_hash:
                raise ValueError("Train with the same Step 5 extraction used to fit Step 6")
            self.targets = SupportRun(targets_dir, self.year)
            self.paths.append(self.targets.directory)

        self.regions = self.run.select(months, label, "spatial")
        registry = region_registry()
        for r in self.regions:
            if registry.get((r.month, r.label)) != (r.index, r.identity["map_sha256"]):
                raise ValueError(f"Unknown or outdated map for {r.folder}")
        if len(months) == 12 and {(r.month, r.label) for r in self.regions} != set(registry):
            raise ValueError("--month all requires all 383 Step 3 regions")
        self.fields = [(self.run.root / "features" / (f["name"] + ".nc"), f["stored_bytes"])
                       for f in self.run.manifest["fields"]]
        self.source = self._identity()

    def _identity(self):
        # Step 5 field files can span hundreds of GB. Detect replacement on
        # restart without rereading the national archive for each region.
        stamps = []
        for path, size in self.fields:
            info = path.stat()
            if info.st_size != size:
                raise ValueError(f"Step 5 file size changed for {path.name}")
            stamps.append((path.name, info.st_size, info.st_mtime_ns))
        return [digest(p / "manifest.json") for p in self.paths] + [sha256(repr(stamps).encode()).hexdigest()]

    def check_unchanged(self):
        if self._identity() != self.source:
            raise ValueError("Input manifests or predictor files changed during the run")

    def region(self, r):
        return RegionalInputs(self, r)


class RegionalInputs:
    """Read the entire spatial population, independently of the activity support."""

    def __init__(self, parent, region):
        self.parent = parent
        self.region = region
        self.receipt = parent.fit.verify(region, spatial_only=True)
        self.folder = parent.fit.root / region.folder
        names = parent.run.names["categorical_static"]
        vocab = self.receipt["spatial"]["vocabularies"]
        if names != ["vegetation", "iwashashi", "pyroregion"] or set(vocab) != set(names):
            raise ValueError("Unexpected spatial category order or vocabulary")
        self.vocab_sizes = [len(vocab[k]) + 2 for k in names]
        self.binding = dict(region=region.identity,
                            fit_receipt_sha256=parent.fit.regions[region.folder.as_posix()],
                            vocab_sizes=self.vocab_sizes)
        first = 2004 if parent.targets else parent.year
        last = parent.year - int(parent.run.mode == "train")
        self.windows = {year: parent.run.window(region.month, year) for year in range(first, last + 1)}
        with parent.run.reader(region, first) as source:
            self.blocks = source._ids.copy()
            self.members = (source._bits[:, None] & (1 << np.arange(16))) != 0
        self.tiles = TileCache(self.blocks, self.members, self.windows)
        self.cache_bytes = self.tiles.size

    def training(self):
        """Use one label per fully observed fragment for each matching historical month."""
        source, r = self.parent.targets, self.region
        if source is None:
            raise ValueError("Training requires Step 4 historical targets")
        model = source.models.get(r.month)
        if model is None or model["map_sha256"] != r.identity["map_sha256"]:
            raise ValueError("Step 4 map differs from the selected region")
        row = source._regions.get((r.month, r.index))
        if not row or row["label"] != r.label or row["fragments"] != r.size:
            raise ValueError("Step 4 region differs from the fitted layout")
        root = source.directory / r.folder
        with np.load(source._file(root / "membership.npz"), allow_pickle=False) as z:
            checks = dict(global_block_id=self.blocks, member_mask=self.members,
                          eligible_count=self.members.sum(1, dtype=np.uint8),
                          region_label=np.asarray(r.label), region_index=np.asarray(r.index))
            for key, expected in checks.items():
                if (z.files.count(key) != 1 or z[key].dtype.kind != expected.dtype.kind
                        or not np.array_equal(z[key], expected)):
                    raise ValueError(f"Step 4 {key} differs from the fitted layout")
        years = list(range(2004, self.parent.year))
        y = np.empty((len(years), r.size), np.int8)
        mask = np.empty(y.shape, bool)
        for i, year in enumerate(years):
            date = year * 100 + r.month
            path = root / "HISTORICAL_TARGET_STORE" / "monthly" / f"{date}.npz"
            y[i], mask[i] = _target(source._file(path), self.members)
            if not mask[i].any():
                raise ValueError(f"No fully observed fragments in {r.folder} for {date}")
        return years, y, mask

    @contextmanager
    def cache(self, scratch_dir=None):
        """Stage only this region's requested history before starting loader threads."""
        with spatial_transform(self.parent.run, self.region, min(self.windows),
                               self.folder, self.receipt) as reader:
            with self.tiles.open(reader, scratch_dir):
                yield self

    def batch(self, year, indices):
        """Gather a sampled tile and its neighbours in the supplied graph order."""
        if year not in self.windows:
            raise ValueError("Year is outside the permitted spatial windows")
        if self.tiles.ready:
            return self.tiles.batch(year, indices)
        # One-off inspections use the same code path. Training and scoring hold
        # a single open cache across every batch for this region.
        with self.cache():
            return self.tiles.batch(year, indices)
