"""Check the September–November release contract without private source data."""

from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import autumn_runtime as runner


class RegistryTests(unittest.TestCase):
    docs = [dict(region=1, future_cap_review=True), dict(region=2, future_cap_review=False)]

    def caps(self, month, value, **extra):
        settings = dict(month=month, year=2027, approval_reference="fixture", cap_percent={"1": value})
        return runner._caps(month, 2027, self.docs, dict(**settings, **extra))

    def test_saved_years_reject_overrides(self):
        self.assertEqual(runner._caps(9, 2025, self.docs, {}), {})
        with self.assertRaises(ValueError):
            runner._caps(11, 2025, self.docs, {"cap_percent": {"1": 30}})

    def test_annual_approvals(self):
        self.assertEqual(self.caps(9, 2.25), {"1": 2.25})
        for value in (None, True, -1, 101):
            with self.assertRaises(ValueError):
                self.caps(9, value)
        with self.assertRaises(ValueError):
            self.caps(10, 12, as_of_reviewed=True)
        self.assertEqual(self.caps(10, 12, as_of_reviewed=True, auxiliary_model_key=2025,
                                   authorize_region28=True), {"1": 12})
        with self.assertRaises(ValueError):
            self.caps(11, 10, as_of_reviewed=True)
        self.assertEqual(self.caps(11, 10, as_of_reviewed=True, apply_historical_rules=True), {"1": 10})

    def test_reject_modified_asset_and_reordered_ids(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.json"
            path.write_bytes(b"original")
            sha = sha256(path.read_bytes()).hexdigest()
            self.assertEqual(runner._verified(path, sha), path)
            path.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                runner._verified(path, sha)
        self.assertNotEqual(runner._id_hash([10, 11]), runner._id_hash([11, 10]))

    def test_october_uses_prior_survivors_and_later_originals(self):
        ids = {1: [21, 22], 2: [40, 42], 3: [60, 63]}

        class Engine:
            @staticmethod
            def arrays(run, region, year, pin):
                return np.array(ids[region]), None, 1.6, np.arange(2), {}

            @staticmethod
            def cap_for(doc, year, caps):
                return 50

        contexts = []

        def worker(args, input, **kwargs):
            contexts.append(np.frombuffer(input, dtype="<i8").tolist())
            picked = ids[len(contexts)][:1]
            return runner.subprocess.CompletedProcess(args, 0, stdout=np.array(picked, dtype="<i8").tobytes())

        with patch.object(runner.subprocess, "run", side_effect=worker):
            runner._october(Engine, Path("root"), Path("run"), 2027,
                            [dict(region=i) for i in ids], {i: "fixture" for i in ids}, {})
        self.assertEqual(contexts, [[40, 42, 60, 63], [21, 60, 63], [21, 40]])


if __name__ == "__main__":
    unittest.main()
