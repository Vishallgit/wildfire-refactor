from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from wildfire_pipeline.config import MonthSpec, PipelineConfig, load_pipeline_config


@dataclass(frozen=True, order=True)
class YearMonth:
    year: int
    month: int

    def __post_init__(self) -> None:
        if not 1 <= int(self.month) <= 12:
            raise ValueError(f"Month must be in 1..12, got {self.month}")

    @property
    def yyyymm(self) -> str:
        return f"{int(self.year)}-{int(self.month):02d}"

    def to_dict(self) -> dict[str, int | str]:
        return {"year": int(self.year), "month": int(self.month), "yyyymm": self.yyyymm}


def season_year_to_target_date(season_year: int, month_spec: MonthSpec) -> YearMonth:
    return YearMonth(
        year=int(season_year) + int(month_spec.target_calendar_year_offset_from_season_year),
        month=int(month_spec.target_month_number),
    )


def season_year_to_anchor_date(season_year: int, month_spec: MonthSpec) -> YearMonth:
    return YearMonth(
        year=int(season_year) + int(month_spec.anchor_calendar_year_offset_from_season_year),
        month=int(month_spec.anchor_month),
    )


def validate_no_leakage(month_spec: MonthSpec, season_year: int = 2021) -> dict[str, object]:
    target_date = season_year_to_target_date(season_year, month_spec)
    anchor_date = season_year_to_anchor_date(season_year, month_spec)
    ok = anchor_date < target_date
    return {
        "month_id": month_spec.month_id,
        "season_year": int(season_year),
        "target_yyyymm": target_date.yyyymm,
        "anchor_yyyymm": anchor_date.yyyymm,
        "ok": bool(ok),
        "message": "anchor is strictly earlier than target"
        if ok
        else "anchor is not strictly earlier than target",
    }


def make_month_plan(
    requested_months: Iterable[str | int],
    season_years: Iterable[int],
    cfg: PipelineConfig | None = None,
) -> list[dict[str, object]]:
    pipeline_config = cfg or load_pipeline_config()
    month_specs = pipeline_config.resolve_requested_months(requested_months)
    rows: list[dict[str, object]] = []
    for month in month_specs:
        for season_year in season_years:
            target = season_year_to_target_date(int(season_year), month)
            anchor = season_year_to_anchor_date(int(season_year), month)
            leakage = validate_no_leakage(month, int(season_year))
            rows.append(
                {
                    "month_id": month.month_id,
                    "month_name": month.month_name,
                    "pair_id": month.pair_id,
                    "month_category": month.month_category,
                    "season_year": int(season_year),
                    "target_yyyymm": target.yyyymm,
                    "anchor_yyyymm": anchor.yyyymm,
                    "no_leakage_ok": leakage["ok"],
                    "no_leakage_message": leakage["message"],
                }
            )
    return rows
