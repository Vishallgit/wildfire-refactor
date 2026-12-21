"""Check the calendar plans against Step 2 and independent month offsets."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporal_windows import source_dates, windows
from temporal_checks import required_months


def ordinal(yyyymm):
    year, month = divmod(yyyymm, 100)
    if not 1 <= month <= 12:
        raise AssertionError(f"Invalid date {yyyymm}")
    return year * 12 + month - 1


class TemporalWindowTests(unittest.TestCase):
    def test_january_rollover(self):
        plan = windows(1, 2027, "forecast")
        self.assertEqual(list(plan), [202701])
        self.assertEqual(plan[202701][:3], [202411, 202412, 202501])
        self.assertEqual(plan[202701][-3:], [202608, 202609, 202610])
        training = windows(1, 2027, "train")
        self.assertEqual(training[200401][0], 200111)
        self.assertEqual(training[200401][-1], 200310)
        self.assertEqual(training[202601][-1], 202510)
        self.assertNotIn(202701, training)

    def test_all_months_match_step_two_coverage(self):
        for month in range(1, 13):
            with self.subTest(month=month):
                training = windows(month, 2027, "train")
                forecast = windows(month, 2027, "forecast")
                both = windows(month, 2027, "both")
                train_dates = required_months(month, 2027, "train", "monthly")
                forecast_dates = required_months(month, 2027, "forecast", "monthly")
                self.assertEqual(source_dates(training), train_dates)
                self.assertEqual(source_dates(forecast), forecast_dates)
                self.assertEqual(source_dates(both), sorted(set(train_dates + forecast_dates)))
                self.assertEqual(both, training | forecast)
                self.assertEqual(list(both), [y * 100 + month for y in range(2004, 2028)])

    def test_each_historical_target_has_its_own_cutoff(self):
        for month in range(1, 13):
            for target, dates in windows(month, 2027, "both").items():
                with self.subTest(target=target):
                    t = ordinal(target)
                    # T-2, T-1, T and later months must never enter this sample.
                    self.assertEqual([ordinal(d) for d in dates], list(range(t - 26, t - 2)))

    def test_overlapping_windows_share_dates_but_keep_separate_lists(self):
        plan = windows(12, 2021, "both")
        self.assertEqual(plan[202012][12:], plan[202112][:12])
        self.assertEqual(plan[202112][-1], 202109)
        self.assertEqual(len(source_dates(plan)), 24 + 12 * (len(plan) - 1))
        self.assertEqual(source_dates({}), [])

    def test_invalid_requests_and_upper_bound(self):
        for request in ((0, 2027, "forecast"), (13, 2027, "train"),
                        (1, 2020, "both"), (1, 10000, "forecast"),
                        (1, 2027, "evaluate"), (1, 2027, "template"),
                        (True, 2027, "train")):
            with self.subTest(request=request), self.assertRaises(ValueError):
                windows(*request)
        self.assertEqual(windows(12, 9999, "forecast")[999912][-1], 999909)


if __name__ == "__main__":
    unittest.main()
