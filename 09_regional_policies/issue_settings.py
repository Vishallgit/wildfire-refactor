"""Prepare blank annual decisions and validate them before reading large model inputs."""

import argparse
from pathlib import Path

from policy_context import write
from selection import august_setting


def template(year):
    """Identify the required regions from the verified production registries."""
    from portable_autumn import plans

    if not 2026 <= year <= 9999:
        raise ValueError("Use a forecast year after the 2021–2025 historical releases")
    months = {}
    months["6"] = {
        "settings": {"prior_runs": {str(y): None for y in range(2021, year)}}
    }
    months["8"] = {
        "settings": {
            "august_r14": dict(
                year=year,
                month=8,
                region=14,
                multiplier=None,
                keep_percent=None,
                approval_reference="",
            )
        }
    }
    for m in (9, 10, 11):
        docs = plans(m)
        data = dict(
            year=year,
            month=m,
            approval_reference="",
            cap_percent={
                str(d["region"]): None for d in docs if d["future_cap_review"]
            },
        )
        if m in (10, 11):
            data["as_of_reviewed"] = False
        if m == 10:
            data.update(auxiliary_model_key=2025, authorize_region28=False)
        if m == 11:
            data.update(apply_historical_rules=False)
        months[str(m)] = dict(settings=data)
    if year > 2026:
        months["12"] = {
            "settings": dict(year=year, region24_stop=None, approval_reference="")
        }
    return dict(year=year, months=months)


def validate(m, region, year, options, candidates):
    if set(options) - {"settings", "run"}:
        raise ValueError(f"Expected run or settings under month {m}")
    settings = options.get("settings", {})
    if year <= 2025 and settings:
        raise ValueError("Historical runs use only bundled annual decisions")
    if "save_context" in settings:
        raise ValueError("Use --save-june-run to retain local scoring history")
    if not isinstance(settings, dict):
        raise ValueError("Expected monthly settings as an object")
    if m == 8 and year > 2025 and region in (None, "14"):
        august_setting(year, settings)
    if candidates:
        return
    if (
        m == 6
        and year >= 2026
        and (region is None or region in ("13", "14", "15", "16", "17"))
    ):
        for previous in range(2021, year):
            if not settings.get("prior_runs", {}).get(str(previous)):
                raise ValueError(f"Supply the June {previous} campaign in prior_runs")
    if m in (9, 10, 11):
        from portable_autumn import _caps, plans

        docs = plans(m)
        _caps(m, year, docs, settings)
    if m == 12 and year > 2026 and region in (None, "24"):
        stop = settings.get("region24_stop")
        if (
            settings.get("year") != year
            or type(stop) is not int
            or stop < 0
            or not str(settings.get("approval_reference") or "").strip()
        ):
            raise ValueError("Supply an approved December 24 stop for this issue")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--year", required=True, type=int)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    write(args.output, template(args.year))
    print(f"Fill in the annual decisions in {args.output} before running Step 9.")
