"""Check the production adapter boundary without copying the original private releases."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import monthly_runtime as runtime


class MonthlyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_early_forecast_checks_scope_and_pin(self):
        folder = self.root / "pairs/R12_2027"
        folder.mkdir(parents=True)
        f = folder / "C_PREDICTIONS_FROZEN.json"
        row = dict(region_id=12, region_label="10.1", target_month=202701,
                   year=2027, outcomes_joined=False)
        f.write_text(json.dumps(row))
        pin = sha256(f.read_bytes()).hexdigest()
        verify = runtime._forecast
        self.assertEqual(verify(self.root, 1, 2027, 12, "10.1", pin), row)
        with self.assertRaisesRegex(ValueError, "pre-outcome"):
            verify(self.root, 1, 2027, 12, "12", pin)
        f.write_text(json.dumps(dict(row, outcomes_joined=True)))
        with self.assertRaisesRegex(ValueError, "Changed"):
            verify(self.root, 1, 2027, 12, "10.1", pin)
        with self.assertRaisesRegex(ValueError, "pre-outcome"):
            verify(self.root, 1, 2027, 12, "10.1", sha256(f.read_bytes()).hexdigest())

    def test_incompatible_engine_is_rejected(self):
        for name in ("POLICY_INDEX.json", "regional.py", "package.py"):
            (self.root / name).write_text("{}")
        with self.assertRaisesRegex(ValueError, "Unexpected production selector"):
            runtime._verified_release(self.root, 2)

    def test_february_policy_fallback_is_manifest_bound(self):
        folder = self.root / "releases" / "R18" / "final"
        folder.mkdir(parents=True)
        f = folder / "FILE_MANIFEST.json"
        f.write_text("{}")
        index = {"18": dict(manifest=sha256(f.read_bytes()).hexdigest(),
                            package="policies/R18", release=str(folder))}
        self.assertEqual(runtime._policy_folder(self.root, index, 2, 18, "18"), folder)
        base = runtime._FebruaryRoot(("policies", "R18"), folder)
        self.assertEqual(base / "policies" / "R18", folder)
        with self.assertRaises(ValueError):
            base / "policies" / "R15"
        f.write_text("changed")
        with self.assertRaisesRegex(ValueError, "Changed regional policy"):
            runtime._policy_folder(self.root, index, 2, 18, "18")

    def test_no_unverified_geometry(self):
        file = self.root / "geodesic.py"
        file.write_text("raise RuntimeError('unverified')")
        with self.assertRaisesRegex(ValueError, "verified production"):
            runtime._geometry(self.root, {"geodesic": str(file)})

    def test_august_approval(self):
        with patch.dict(os.environ, {"AUGUST_R14_APPROVED": "old"}):
            runtime._august(2025, 14, {})
            self.assertNotIn("AUGUST_R14_APPROVED", os.environ)
            decision = dict(year=2027, month=8, region=14, multiplier=20,
                            keep_percent=20, approval_reference="synthetic")
            for wrong in ({}, dict(decision, year=2026), dict(decision, keep_percent=10),
                          dict(decision, approval_reference="")):
                with self.assertRaises(ValueError):
                    runtime._august(2027, 14, {"august_r14": wrong})
            runtime._august(2027, 14, {"august_r14": decision})
            self.assertEqual(json.loads(os.environ["AUGUST_R14_APPROVED"]), decision)
            runtime._august(2027, 13, {})
            self.assertNotIn("AUGUST_R14_APPROVED", os.environ)

    def test_two_branches_preserve_order(self):
        with patch.object(runtime, "_verified_release", return_value={}), \
                patch.object(runtime, "_forecast"), patch.object(runtime, "_policy_folder", return_value=self.root), \
                patch.object(runtime, "_load") as load, patch.object(sys, "path", sys.path.copy()), \
                patch.object(sys, "dont_write_bytecode", True):
            release = load.return_value
            release.apply.return_value = [np.array([7, 5]), np.array([5, 9])]
            selection = (self.root, self.root, 4, 2025, 2, "2", "test", {})
            a, b = runtime.select(*selection)
            self.assertEqual(a.tolist(), [7, 5])
            self.assertEqual(b.tolist(), [5, 9])
            release.outcome_guard.assert_called_once_with(self.root.resolve(), 2025)
            release.apply.return_value = [np.array([7, 5]), np.array([5, 5])]
            with self.assertRaisesRegex(ValueError, "unique"):
                runtime.select(*selection)


if __name__ == "__main__":
    unittest.main()
