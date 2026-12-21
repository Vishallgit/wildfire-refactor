"""Check the September–November release contract without private source data."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import portable_autumn as runner


class RegistryTests(unittest.TestCase):
    docs = [
        dict(region=1, future_cap_review=True),
        dict(region=2, future_cap_review=False),
    ]

    def caps(self, month, value, **extra):
        settings = dict(
            month=month,
            year=2027,
            approval_reference="fixture",
            cap_percent={"1": value},
        )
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
        self.assertEqual(
            self.caps(
                10,
                12,
                as_of_reviewed=True,
                auxiliary_model_key=2025,
                authorize_region28=True,
            ),
            {"1": 12},
        )
        with self.assertRaises(ValueError):
            self.caps(11, 10, as_of_reviewed=True)
        self.assertEqual(
            self.caps(11, 10, as_of_reviewed=True, apply_historical_rules=True),
            {"1": 10},
        )
