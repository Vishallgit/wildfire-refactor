"""Assign each annual target its own ordered 24-month predictor window."""

from pathlib import Path
import sys

_VALIDATION = str(Path(__file__).resolve().parents[1] / "02_data_validation")
if _VALIDATION not in sys.path:
    sys.path.insert(0, _VALIDATION)

from temporal_checks import required_months


def windows(month: int, year: int, mode: str) -> dict[int, list[int]]:
    """Map YYYYMM targets to months T-26 through T-3 inclusive.

    The requested year is the forecast year. Training contains only earlier
    occurrences of the same calendar month, beginning in 2004.
    """
    if mode not in ("train", "forecast", "both"):
        raise ValueError("Feature extraction mode must be train, forecast or both")

    plan = {}
    if mode in ("train", "both"):
        # Step 2 validates the request and supplies continuous monthly coverage.
        # Annual targets advance by 12 months, so adjacent windows overlap by 12.
        history = required_months(month, year, "train", "monthly")
        for target_year in range(2004, year):
            offset = (target_year - 2004) * 12
            plan[target_year * 100 + month] = history[offset:offset + 24]
    if mode in ("forecast", "both"):
        forecast = required_months(month, year, "forecast", "monthly")
        plan[year * 100 + month] = forecast
    return plan


def source_dates(plan: dict[int, list[int]]) -> list[int]:
    """Return the ordered union of source months so shared data can be read once."""
    return sorted({date for window in plan.values() for date in window})
