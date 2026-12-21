"""Regional activity normalisation against hand-calculated synthetic histories."""

import csv
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from activity_preprocessing import ActivityIndex


DATES = [y * 100 + m for y in (2001, 2002, 2003) for m in range(1, 13)]
FIELDS = [f"field{i}" for i in range(22)]
STATIC = [f"numeric{i}" for i in range(8)] + ["aspect_degrees"]
CATEGORIES = ["vegetation", "iwashashi", "pyroregion"]
SUPPORTS = ["full_region", "S_initial"]


def write_summaries(root, *, skip=(), duplicate=False, supports=SUPPORTS,
                    month=1, labels=("5.1",)):
    (root / "manifest.json").write_text(json.dumps(dict(dates=DATES)), encoding="utf-8")
    folder = root / "activity"
    folder.mkdir(exist_ok=True)
    with gzip.open(folder / "numeric.csv.gz", "wt", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model_month", "region_label", "month", "support", "field", "mean", "std",
                         "valid_area_fraction", "availability", "circular_mean_degrees",
                         "circular_resultant_length"])
        for k, support in enumerate(supports):
            for field in STATIC:
                for label in labels:
                    writer.writerow([month, label, "", support, field, -2, 3, 1, "OBSERVED", 90, 0.4])
            for t, date in enumerate(DATES):
                for j, field in enumerate(FIELDS):
                    if (date, j, k) == skip:
                        continue
                    # A calendar-month gap and a column with no observations in the fit.
                    missing = (j == 1 and date in (200104, 200204)) or (j == 2 and date < 200301)
                    for i, label in enumerate(labels):
                        mean = 100 * i + 1000 * k + date % 100 + t // 12
                        data = (None, None, 0, "UNAVAILABLE") if missing else (mean, 2, 1, "OBSERVED")
                        row = [month, label, date, support, field, *data, "", ""]
                        writer.writerow(row)
                        if duplicate and (t, j, k) == (0, 0, 0):
                            writer.writerow(row)
    with (folder / "categories.jsonl").open("w", encoding="utf-8") as stream:
        for field in CATEGORIES:
            for support in supports:
                for label in labels:
                    record = dict(model_month=month, region_label=label, month=None, field=field,
                                  support=support, codes=[0, 2], counts=[1, 3], valid_native_count=4,
                                  area_km2=[0.5, 0.5])
                    stream.write(json.dumps(record) + "\n")


class ActivityTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.fit = self.root / "fit"
        self.fit.mkdir()

    def index(self, **kwargs):
        write_summaries(self.root, **kwargs)
        return ActivityIndex(self.root, {(1, "5.1")}, FIELDS, STATIC, CATEGORIES)

    def test_december_subregions_use_independent_fits(self):
        labels = ("10.0", "10.1")
        write_summaries(self.root, month=12, labels=labels)
        with ActivityIndex(self.root, {(12, s) for s in labels}, FIELDS, STATIC, CATEGORIES) as activity:
            for label, expected in (("10.0", 7), ("10.1", 107)):
                folder = self.fit / label
                folder.mkdir()
                activity.fit(12, label, DATES[:24], folder)
                with np.load(folder / "preprocessing.npz", allow_pickle=False) as fit:
                    self.assertEqual(fit["absolute_mean"][0], expected)
                    self.assertEqual(fit["absolute_mean"][66], 1000 + expected)
            with self.assertRaisesRegex(ValueError, "does not match"):
                activity.transform(12, "10.1", DATES[-24:], self.fit / "10.0")
            with self.assertRaisesRegex(ValueError, "Unknown activity region"):
                activity.fit(12, "10", DATES[:24], self.fit)

    def test_frozen_means_population_scales_and_order(self):
        with self.index() as activity:
            activity.fit(1, "5.1", DATES[:24], self.fit)
            data = activity.transform(1, "5.1", DATES[-24:], self.fit)
        x = data["activity"]
        self.assertEqual(x.shape, (24, 396))
        self.assertEqual(x.dtype, np.float32)
        expected = np.arange(1, 13) + np.array([[0], [1]])
        # 2003 is in the extraction but must never change the fitted statistics.
        np.testing.assert_allclose(x[:, 0], ((expected + 1 - 7) / expected.std()).ravel(), rtol=1e-6)
        np.testing.assert_array_equal(x[:, 132], np.repeat([1, 3], 12))
        np.testing.assert_array_equal(x[:, 264], 1)
        with np.load(self.fit / "preprocessing.npz", allow_pickle=False) as stats:
            self.assertEqual(stats["absolute_mean"][0], 7)
            self.assertEqual(stats["absolute_mean"][66], 1007)
            np.testing.assert_allclose(stats["seasonal_scale"][:, 0], 0.5)
            # A constant statistic gets the minimum permitted absolute and seasonal scales.
            self.assertAlmostEqual(stats["absolute_scale"][1], 2e-6)
            self.assertAlmostEqual(stats["seasonal_scale"][0, 1], 1.2e-6)
            self.assertEqual(stats["seasonal_mean"][3, 3], stats["absolute_mean"][3])
            self.assertEqual(stats["seasonal_scale"][3, 3], stats["absolute_scale"][3])
            self.assertEqual(stats["absolute_mean"][6], 0)
            self.assertEqual(stats["absolute_scale"][6], 1)
        # Missing mean and spread are zero-filled with the validity bit off.
        # Coverage is an observed zero, so its validity bit remains on.
        np.testing.assert_array_equal(x[3, [3, 4, 135, 136, 267, 268, 269]], [0, 0, 0, 0, 0, 0, 1])
        self.assertTrue(np.isfinite(x).all())

    def test_static_context_and_category_proportions(self):
        with self.index() as activity:
            activity.fit(1, "5.1", DATES[:24], self.fit)
            result = activity.transform(1, "5.1", DATES[:24], self.fit)
        receipt = json.loads((self.fit / "PREPROCESSING_RECEIPT.json").read_text(encoding="utf-8"))
        self.assertEqual(receipt["source_months"], DATES[:24])
        self.assertEqual(receipt["feature_names"][0], "full_region:field0:mean")
        self.assertEqual(receipt["feature_names"][66], "S_initial:field0:mean")
        self.assertEqual(receipt["static_context_names"][58], "S_initial:vegetation:code0")
        context = result["static_context"]
        self.assertEqual(context.dtype, np.float32)
        np.testing.assert_allclose(context[:3], [-np.log(3), np.log(4), 1])
        np.testing.assert_allclose(context[24:28], [1, 0, 0.4, 1], atol=1e-6)
        np.testing.assert_allclose(context[56:], [0.25, 0.75] * 6)

    def test_missing_summaries_are_not_observations(self):
        with self.index(skip=(200201, 3, 1)) as activity:
            with self.assertRaisesRegex(ValueError, "Missing activity summary"):
                activity.fit(1, "5.1", DATES[:24], self.fit)
        with self.index(supports=["full_region"]) as activity:
            with self.assertRaisesRegex(ValueError, "S_initial"):
                activity.fit(1, "5.1", DATES[:24], self.fit)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.index(duplicate=True)

    def test_date_and_frozen_register_guards(self):
        with self.index() as activity:
            with self.assertRaisesRegex(ValueError, "ordered"):
                activity.fit(1, "5.1", DATES[:24] + [DATES[0]], self.fit)
            activity.fit(1, "5.1", DATES[:24], self.fit)
            with self.assertRaisesRegex(ValueError, "24 source months"):
                activity.transform(1, "5.1", DATES[:23], self.fit)
        with self.assertRaisesRegex(ValueError, "closed"):
            activity.transform(1, "5.1", DATES[:24], self.fit)
        with ActivityIndex(self.root, {(1, "5.1")}, FIELDS[::-1], STATIC, CATEGORIES) as other:
            with self.assertRaisesRegex(ValueError, "feature order"):
                other.transform(1, "5.1", DATES[:24], self.fit)


if __name__ == "__main__":
    unittest.main()
