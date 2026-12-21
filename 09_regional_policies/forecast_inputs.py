"""Read completed Step 7/8 results or a pre-outcome production forecast."""

import re
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from selection import check_file, digest, rank, read, registry

STEP = Path(__file__).resolve().parent
sys.path.insert(0, str(STEP.parent / "03_spatial_preparation"))
from definitions import DEFINITIONS, REGION_COUNTS, month_name
from definitions import select_months as select_months

# These are the input campaigns associated with the frozen policy releases.
CAMPAIGNS = (
    "20261018T014600Z",
    "20261024T212128Z",
    "20261025T043348Z",
    "20261101T061825Z",
    "20261103T212309Z",
    "20261107T031853Z",
    "20261110T013347Z",
    "20261113T005638Z",
    "20261116T073824Z",
    "20261119T060529Z",
    "20261122T025344Z",
)


def dates(month, year):
    end = 12 * year + month - 1 - 3
    return [v // 12 * 100 + v % 12 + 1 for v in range(end - 23, end + 1)]


@dataclass(frozen=True)
class Region:
    month: int
    index: int
    label: str
    map_hash: str

    @property
    def folder(self):
        return Path(month_name(self.month)) / f"R{self.index:02}"

    @property
    def policy(self):
        return registry()[str(self.month)]["entries"][self.label]

    def pair(self, run, year):
        return run / "pairs" / f"R{self.index:02}_{year}"


def regions(month, label=None):
    with np.load(DEFINITIONS / (month_name(month) + ".npz"), allow_pickle=False) as ref:
        labels = ref["labels"].tolist()
        sha = str(ref["map_sha256"])
    registered = registry()[str(month)]["entries"]
    if len(labels) != REGION_COUNTS[month - 1] or set(labels) != set(registered):
        raise ValueError("Policy registry differs from the final monthly definitions")
    if label is not None and label not in labels:
        raise ValueError(f"Unknown region {label} for {month_name(month)}")
    return [
        Region(month, i, key, sha)
        for i, key in enumerate(labels, 1)
        if label is None or label == key
    ]


def production(models, month):
    if models is None:
        raise ValueError("Supply the archived forecast data with --model-outputs")
    return models / read(STEP / "policies/archive_layout.json")[str(month)]


def campaign(models, month, year):
    if month == 12 and year == 2026:
        return production(models, month) / "forecasts/2026/20261030T120100Z"
    if month == 12 or year not in range(2021, 2026):
        raise ValueError("Specify the actual annual run directory for this issue")
    name = month_name(month)[3:].capitalize()
    count = REGION_COUNTS[month - 1]
    return (
        models
        / f"{name}_final_model/campaigns/C_{name.upper()}{count}_2021_2025/runs"
        / CAMPAIGNS[month - 1]
    )


@dataclass
class Forecast:
    ranking: object
    activity: dict
    fingerprint: str
    fit_sha: str | None = None


def _main_manifest(directory, year):
    data = read(directory / "manifest.json")
    if (
        directory.name.endswith(".partial")
        or data["status"] != "COMPLETE"
        or data["forecast_year"] != year
    ):
        raise ValueError(f"Expected a completed forecast for {year} in {directory}")
    return data


def _receipt(directory, manifest, r, filename):
    record = manifest["regions"].get(r.folder.as_posix(), {})
    if record.get("label") != r.label or not record.get("forecast_sha256"):
        raise ValueError(f"No forecast for {r.folder} in {directory}")
    return read(check_file(directory / r.folder / filename, record["forecast_sha256"]))


def _rank(r, year, activity, ids, scores, settings):
    if (
        activity["year"] != year
        or activity["input_cutoff"] != dates(r.month, year)[-1]
        or activity["training_end"] != (year - 1) * 100 + r.month
    ):
        raise ValueError(f"Incompatible activity forecast dates for {r.folder}")
    value = activity["distribution"]["mean"]
    if type(value) not in (int, float):
        raise ValueError("Activity forecast mean must be numeric")
    return rank(r.month, r.label, year, value, ids, scores, settings)


def _features_hash(manifest, field, step):
    # Combined and prediction-only runs both record the extraction first.
    hashes = manifest.get(field)
    if (
        not isinstance(hashes, list)
        or not hashes
        or not isinstance(hashes[0], str)
        or not re.fullmatch(r"[0-9a-f]{64}", hashes[0])
    ):
        raise ValueError(f"Step {step} forecast lacks a valid Step 5 manifest hash")
    return hashes[0]


def _check_features(directory, expected):
    path = directory / "manifest.json"
    if directory.name.endswith(".partial") or digest(path) != expected:
        raise ValueError(
            "--features-dir does not match the Step 5 extraction used by Steps 7 and 8"
        )
    if "feature_sha256" not in read(path):
        return  # Legacy manifests only identify the extraction.
    step6 = str(STEP.parent / "06_feature_preprocessing")
    if step6 not in sys.path:
        sys.path.insert(0, step6)
    from preprocessing_inputs import FeatureRun
    from feature_integrity import feature_hashes

    # Validate the register before opening any NetCDF file. This is one pass
    # per paired command, shared by all months and all regions.
    run = FeatureRun(directory)
    if run.source_hash != expected:
        raise ValueError("Step 5 manifest changed while checking the forecasts")
    feature_hashes(run.root, run.manifest, "spatial")


class ForecastRuns:
    def __init__(self, activity, spatial, year, features_dir=None):
        self.a, self.s, self.year = activity, spatial, year
        self.am = _main_manifest(activity, year)
        self.sm = _main_manifest(spatial, year)
        self.features_manifest_sha256 = _features_hash(self.am, "input_hashes", 7)
        if self.features_manifest_sha256 != _features_hash(self.sm, "inputs", 8):
            raise ValueError("Step 7 and Step 8 forecasts use different Step 5 extractions")
        if features_dir is not None:
            _check_features(features_dir, self.features_manifest_sha256)

    def load(self, r, settings):
        a = _receipt(self.a, self.am, r, "FORECAST.json")
        s = _receipt(self.s, self.sm, r, "RAW_FORECAST_FROZEN.json")
        target = self.year * 100 + r.month
        window = dates(r.month, self.year)
        if (
            a["region_label"] != r.label
            or a["region_index"] != r.index
            or s["region"] != r.label
            or a["target_month"] != target
            or s["target_month"] != target
            or s["year"] != self.year
            or s["input_cutoff"] != window[-1]
            or s["target_outcomes_accessed"] is not False
            or s["policies_applied"] is not False
            or a["source_months"] != window
            or s["source_months"] != window
        ):
            raise ValueError(
                f"Forecast scope or predictor window mismatch for {r.folder}"
            )
        identity = s["binding"]["region"]
        if (
            identity["map_sha256"] != r.map_hash
            or identity["label"] != r.label
            or identity["index"] != r.index
            or identity["forecast_year"] != self.year
            or identity["month"] != r.month
        ):
            raise ValueError("Spatial forecast geometry or vintage differs from Step 3")
        folder = self.s / r.folder

        def load(name):
            return np.load(
                check_file(folder / name, s["files"][name]), allow_pickle=False
            )

        ids, score = load("global_block_id.npy"), load("raw_logits.npy")
        if (
            s["all_fragments"] != len(ids)
            or identity["fragments"] != len(ids)
            or ids.dtype != np.dtype("int64")
            or score.dtype != np.dtype("float32")
            or sha256(ids.tobytes()).hexdigest() != identity["global_block_id_sha256"]
            or not 0 < a["distribution"]["N"] <= len(ids)
        ):
            raise ValueError(
                "Incompatible spatial fragment list or activity population"
            )
        ranked = _rank(r, self.year, a, ids, score, settings)
        combined = digest(folder / "RAW_FORECAST_FROZEN.json") + digest(
            self.a / r.folder / "FORECAST.json"
        )
        return Forecast(
            ranked,
            a,
            sha256(combined.encode()).hexdigest(),
            s["binding"]["fit_receipt_sha256"],
        )


def frozen(run, year, r, settings):
    """Load the two raw branches before any reference selections are read."""
    if r.month == 12:
        folder = run / "regions" / r.label / "forecasts" / str(year)
        path = folder / "PREDICTIONS_FROZEN.json"
        record = read(path)
        if str(record["domain"]) != r.label or record["policies_applied"] is not False:
            raise ValueError("Wrong December domain or already-filtered inputs")
        files = record["files"]
    else:
        pair = r.pair(run, year)
        path = pair / "C_PREDICTIONS_FROZEN.json"
        folder = pair / "C/forecasts" / str(year)
        record = read(path)
        if record["region_id"] != r.index or record["region_label"] != r.label:
            raise ValueError("Wrong regional forecast")
        files = record["prediction_files"]
    if (
        record["year"] != year
        or record["target_month"] != year * 100 + r.month
        or record["outcomes_joined"] is not False
    ):
        raise ValueError("Expected a pre-outcome forecast for the requested target")
    refs = {Path(item["path"]).name: item["sha256"] for item in files}
    ids, scores = (
        np.load(check_file(folder / name, refs[name]), allow_pickle=False)
        for name in ("global_block_ids.npy", "raw_logits.npy")
    )
    if r.month == 12:
        a = read(
            check_file(
                folder / "ACTIVITY_FORECAST.json", refs["ACTIVITY_FORECAST.json"]
            )
        )
    else:
        a = record["activity_prediction"]
        check_file(
            pair / "C/fits" / str(year) / "activity/FORECAST.json",
            record["activity_file"]["sha256"],
        )
    return Forecast(_rank(r, year, a, ids, scores, settings), a, digest(path))
