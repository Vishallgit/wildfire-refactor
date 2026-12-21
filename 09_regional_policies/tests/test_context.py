"""Check the time bounds, seasonal fits and outstanding issue decisions."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import netCDF4
import numpy as np

STEP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STEP))
from forecast_inputs import Forecast, regions
from issue_settings import template, validate
from policy_context import fold, june_history, seasonal, write
from selection import digest, read, rank


class ContextTests(unittest.TestCase):
    def test_calendar_and_seasonal_receipt(self):
        january = fold(1, 2027, "geo")
        self.assertEqual((january["source_months"][0], january["source_months"][-1]), (200111, 202510))
        self.assertEqual(january["forecast_sources"][-1], 202610)
        region, = regions(3, "1")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / region.folder
            folder.mkdir(parents=True)
            data = folder / "seasonal.nc"
            with netCDF4.Dataset(str(data), "w") as ds:
                for name, n in zip("abcd", (3, 12, 16, 22)):
                    ds.createDimension(name, n)
                for name in ("seasonal_mean", "seasonal_scale"):
                    ds.createVariable(name, "f4", tuple("abcd"))[:] = 1.
            receipt = folder / "FIT_RECEIPT.json"
            write(receipt, dict(region=dict(month=3, forecast_year=2027, label="1", index=1,
                  map_sha256=region.map_hash), source_months=fold(3, 2027, "geo")["source_months"],
                  files={data.name: digest(data)}))
            ranking = rank(3, "1", 2027, 1., np.arange(3), np.ones(3))
            f = Forecast(ranking, {}, "id", digest(receipt))
            files, fit = seasonal(root, region, 2027, f, root / "dest")
            self.assertEqual(read(fit["path"])["source_months"][-1], 202512)
            self.assertEqual(len(files), 2)
            self.assertEqual(np.load(files[0]["path"]).shape, (3, 12, 16, 22))
            with self.assertRaises(ValueError):
                seasonal(root, region, 2026, f, root / "bad")

    def test_june_rolling_forecasts(self):
        region, = regions(6, "15")
        with TemporaryDirectory() as tmp:
            issue = region.pair(Path(tmp), 2026) / "C_PREDICTIONS_FROZEN.json"
            write(issue, dict(year=2026, target_month=202606, region_id=15, region_label="15",
                              region_sha256="geo", outcomes_joined=False))
            settings = {"prior_runs": {"2026": tmp}}
            refs = june_history(region, 2027, "geo", settings)
            self.assertEqual(refs["2026"]["sha256"], digest(issue))
            with self.assertRaises(ValueError):
                june_history(region, 2028, "geo", settings)
            with self.assertRaises(ValueError):
                june_history(region, 2027, "other", settings)

    def test_unfilled_template_cannot_be_used(self):
        docs = [dict(region=3, future_cap_review=True)]
        with patch("issue_settings.verify_release"), patch("autumn_runtime._release", return_value=({}, docs)):
            config = template(Path("."), 2027)
            for month in (6, 8, 9, 10, 11, 12):
                with self.subTest(month=month), self.assertRaises(ValueError):
                    validate(month, None, 2027, Path("."), config["months"][str(month)], False)
            good = dict(year=2027, region24_stop=9, approval_reference="synthetic")
            validate(12, "24", 2027, None, {"settings": good}, False)
