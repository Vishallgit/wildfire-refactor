"""National feature tests with synthetic pre-outcome forecasts and Step 5 files."""

import json
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import netCDF4
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / name)
    for name in (
        "10_national_forecast",
        "09_regional_policies",
        "06_feature_preprocessing",
        "05_feature_extraction",
    )
]
from feature_store import _create
from features import build, percentiles
from forecast_inputs import Forecast, dates, regions
from preprocessing_inputs import digest, fields, windows


def forecast(month, ids, mean, logits=None):
    ids = np.asarray(ids, dtype=np.int64)
    ranking = SimpleNamespace(
        ids=ids,
        mean=mean,
        logits=np.zeros(len(ids)) if logits is None else np.array(logits),
    )
    activity = {
        "year": 2025,
        "input_cutoff": dates(month, 2025)[-1],
        "training_end": 202400 + month,
        "distribution": {"mean": mean},
    }
    return Forecast(ranking, activity, "fixture")


def small_run(folder, month, label):
    """Step 5 forecast layout and two NetCDF layers, with three regional fragments."""
    (r,) = regions(month, label)
    dates_out = dates(month, 2025)
    blocks = np.arange(3, dtype=np.int64)
    path = folder / "layout" / r.folder.with_suffix(".npz")
    path.parent.mkdir(parents=True)
    np.savez(
        path,
        global_block_id=blocks,
        positions=blocks.astype(np.int32),
        member_bits=np.array([32769, 1, 1], np.uint16),
    )
    layout = {
        "index": r.index,
        "label": label,
        "fragments": 3,
        "layout_sha256": digest(path),
    }
    model = {
        "month": month,
        "map_sha256": r.map_hash,
        "windows": windows(month, 2025, "forecast"),
        "regions": [layout],
    }
    register = [f for f in fields() if f.role != "target"]
    data = {
        "status": "COMPLETE",
        "mode": "forecast",
        "year": 2025,
        "grid": [6800, 9000],
        "models": [model],
        "dates": dates_out,
        "fields": [asdict(f) for f in register],
    }
    (folder / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    (folder / "features").mkdir()
    for f in register:
        if f.name not in ("precipitation", "slope"):
            continue
        time = dates_out if f.name == "precipitation" else [0]
        with netCDF4.Dataset(str(folder / "features" / (f.name + ".nc")), "w") as ds:
            _create(ds, f, time, blocks)
            ds["values"][:] = 5.0
            ds["valid_bits"][:] = 1
            if f.name == "precipitation":
                # Block 0 has valid cells at different latitudes. Slot 1 has data
                # but belongs to another region. Block 2 has no observed rainfall.
                ds["valid_bits"][-1, :] = np.array([32771, 1, 0], np.uint16)
                ds["values"][-1, 0, 0] = 0
                ds["values"][-1, 0, 1] = 0
                ds["values"][-1, 0, 15] = 10
            else:
                ds["values"][0, :, 0] = [7, 2, 0]


class NationalFeatures(unittest.TestCase):
    def test_average_ranks_per_finite_column(self):
        data = np.full((4, 8), np.nan)
        data[:, 0] = [3, 6, 3, np.nan]
        data[:, 1] = [4, np.inf, np.nan, 2]
        data[:, 7] = [1, 0, 1, 1]
        ranked = percentiles(data)
        np.testing.assert_allclose(ranked[:, 0], [1 / 3, 5 / 6, 1 / 3, 0.5])
        np.testing.assert_equal(ranked[:, 1], [0.75, 0.5, 0.5, 0.25])
        np.testing.assert_equal(ranked[:, 2:7], 0.5)
        np.testing.assert_equal(ranked[:, 7], data[:, 7])
        data[0, 7] = 0.75
        with self.assertRaises(ValueError):
            percentiles(data)

    def test_cross_region_provenance_and_neighbours(self):
        for month in (2, 3, 5, 8, 9):
            with self.subTest(month=month):
                forecasts = {
                    "1": forecast(month, [0, 1, 2, 5, 20], 0.5, [1, 0, 4, 20, 0]),
                    "2": forecast(month, [0, 1, 5, 6], 2, [4, 3, 1, -80]),
                }
                branches = {"1": ([2, 0], [1, 2]), "2": ([5, 1], [0, 6])}
                x = build(month, 2025, branches, forecasts)
                self.assertEqual(x.dtype, np.float64)
                self.assertEqual(x.shape, (5, 8))
                # 0 and 1 have agreement across regions. 2 appears in both lists of region 1.
                np.testing.assert_equal(x[:, 7], [1, 1, 1, 0, 0])
                np.testing.assert_allclose(x[:, 1], [0.6, 0.6, 0.1, 0.6, 0.6])
                np.testing.assert_allclose(x[:, 5], [0.7, 0.7, 0.7, 0.2, 0.2])
                np.testing.assert_allclose(x[:, 6], [0.7, 0.7, 0.7, 0.2, 0.2])
                if month in (2, 3):
                    np.testing.assert_equal(x[:, [0, 2, 3, 4]], 0.0)
                else:
                    # Region 1 never selected 5, so its 20 cannot replace region 2's 1.
                    # That unselected 20 still affects the regional normalisation.
                    np.testing.assert_allclose(x[:, 2], [0.8, 0.5, 0.8, 0.3, 0.1])
                    np.testing.assert_allclose(x[:, 0], [0.9, 0.7, 0.3, 0.5, 0.1])
                    np.testing.assert_equal(x[:, 3:5], 0.5)

    def test_closed_window_does_not_wrap_rows(self):
        ids = [2249, 2250, 6752]
        x = build(2, 2025, {"1": (ids, ids[1:])}, {"1": forecast(2, ids, 1)})
        # The last two blocks are separated by exactly two rows and two columns.
        np.testing.assert_allclose(x[:, 5], [1 / 6, 2 / 3, 2 / 3])
        np.testing.assert_allclose(x[:, 6], [1 / 6, 2 / 3, 2 / 3])

    def test_step5_weights_masks_and_cutoff(self):
        for month, label in (
            (1, "5.1"),
            (4, "1"),
            (6, "1"),
            (7, "1"),
            (10, "1"),
            (11, "1"),
        ):
            with self.subTest(month=month), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                small_run(folder, month, label)
                branches = {label: ([0, 2], [1])}
                forecasts = {label: forecast(month, [0, 1, 2], 0)}
                with self.assertRaisesRegex(ValueError, "Step 5"):
                    build(month, 2025, branches, forecasts)
                x = build(month, 2025, branches, forecasts, folder)
                # The northern slot weighs more. The weighted rain in block 0 exceeds 5.
                np.testing.assert_allclose(x[:, 3], [0.25, 0.75, 0.5])
                np.testing.assert_allclose(x[:, 4], [5 / 6, 0.5, 1 / 6])
                self.assertTrue(np.isfinite(x).all())
                forecasts[label] = forecast(month, [0, 2, 1], 0)
                with self.assertRaisesRegex(ValueError, "Step 5 block IDs"):
                    build(month, 2025, branches, forecasts, folder)

    def test_empty_groups_and_rejections(self):
        forecasts = {"1": forecast(2, [1, 2], 0)}
        self.assertEqual(build(2, 2025, {"1": ([], [])}, forecasts).shape, (0, 8))
        x = build(2, 2025, {"1": ([1, 2], [])}, forecasts)
        np.testing.assert_equal(x[:, 5], 0.5)
        for branches in ({"2": ([1], [])}, {"1": ([3], [])}, {"1": ([1, 1], [])}):
            with self.assertRaises(ValueError):
                build(2, 2025, branches, forecasts)
        forecasts["1"].activity["input_cutoff"] = 202412
        with self.assertRaisesRegex(ValueError, "activity forecast"):
            build(2, 2025, {"1": ([1], [])}, forecasts)
