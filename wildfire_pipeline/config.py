from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml


EXPECTED_MONTH_IDS = {
    "aug",
    "sep",
    "oct",
    "nov",
    "dec",
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
}

EXPECTED_PAIR_IDS = {"augsep", "octnov", "decjan", "febmar", "aprmay", "junjul"}
CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@dataclass(frozen=True)
class MonthSpec:
    month_id: str
    month_name: str
    target_month_number: int
    target_calendar_year_offset_from_season_year: int
    anchor_month: int
    anchor_calendar_year_offset_from_season_year: int
    pair_id: str
    month_category: float

    @classmethod
    def from_dict(cls, month_id: str, payload: dict[str, Any]) -> "MonthSpec":
        data = dict(payload)
        data.setdefault("month_id", month_id)
        return cls(
            month_id=str(data["month_id"]).lower(),
            month_name=str(data["month_name"]),
            target_month_number=int(data["target_month_number"]),
            target_calendar_year_offset_from_season_year=int(
                data["target_calendar_year_offset_from_season_year"]
            ),
            anchor_month=int(data["anchor_month"]),
            anchor_calendar_year_offset_from_season_year=int(
                data["anchor_calendar_year_offset_from_season_year"]
            ),
            pair_id=str(data["pair_id"]).lower(),
            month_category=float(data["month_category"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "month_id": self.month_id,
            "month_name": self.month_name,
            "target_month_number": self.target_month_number,
            "target_calendar_year_offset_from_season_year": self.target_calendar_year_offset_from_season_year,
            "anchor_month": self.anchor_month,
            "anchor_calendar_year_offset_from_season_year": self.anchor_calendar_year_offset_from_season_year,
            "pair_id": self.pair_id,
            "month_category": self.month_category,
        }


@dataclass(frozen=True)
class PairSpec:
    pair_id: str
    months: tuple[str, str]
    legacy_notebook: str
    roots: dict[str, str]

    @classmethod
    def from_dict(cls, pair_id: str, payload: dict[str, Any]) -> "PairSpec":
        months = tuple(str(m).lower() for m in payload["months"])
        if len(months) != 2:
            raise ValueError(f"Pair {pair_id} must have exactly two months, got {months!r}")
        return cls(
            pair_id=str(payload.get("pair_id", pair_id)).lower(),
            months=(months[0], months[1]),
            legacy_notebook=str(payload["legacy_notebook"]),
            roots={str(k): str(v) for k, v in payload["roots"].items()},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "months": list(self.months),
            "legacy_notebook": self.legacy_notebook,
            "roots": dict(self.roots),
        }


@dataclass(frozen=True)
class PipelineConfig:
    config_dir: Path
    global_config: dict[str, Any]
    months: dict[str, MonthSpec]
    pairs: dict[str, PairSpec]

    def get_month_spec(self, month_id_or_number: str | int) -> MonthSpec:
        return _get_month_spec_from_map(self.months, month_id_or_number)

    def get_pair_spec(self, pair_id: str) -> PairSpec:
        key = str(pair_id).lower()
        try:
            return self.pairs[key]
        except KeyError as exc:
            raise KeyError(f"Unknown pair_id {pair_id!r}; expected one of {sorted(self.pairs)}") from exc

    def resolve_requested_months(self, requested_months: Iterable[str | int]) -> list[MonthSpec]:
        return [self.get_month_spec(m) for m in requested_months]

    def group_months_by_pair(self, requested_months: Iterable[str | int]) -> dict[str, list[MonthSpec]]:
        grouped: dict[str, list[MonthSpec]] = {}
        for month in self.resolve_requested_months(requested_months):
            grouped.setdefault(month.pair_id, []).append(month)
        return grouped


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing config file: {path}")
    with path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Config file must contain a mapping: {path}")
    return payload


def load_pipeline_config(config_dir: str | Path | None = None) -> PipelineConfig:
    cfg_dir = Path(config_dir) if config_dir is not None else CONFIG_DIR
    global_config = _read_yaml(cfg_dir / "global.yaml")
    months_payload = _read_yaml(cfg_dir / "months.yaml")
    pairs_payload = _read_yaml(cfg_dir / "month_pairs.yaml")

    months = {
        str(month_id).lower(): MonthSpec.from_dict(str(month_id).lower(), payload)
        for month_id, payload in (months_payload.get("months") or {}).items()
    }
    pairs = {
        str(pair_id).lower(): PairSpec.from_dict(str(pair_id).lower(), payload)
        for pair_id, payload in (pairs_payload.get("pairs") or {}).items()
    }

    cfg = PipelineConfig(config_dir=cfg_dir, global_config=global_config, months=months, pairs=pairs)
    validate_pipeline_config(cfg)
    return cfg


def validate_pipeline_config(cfg: PipelineConfig) -> None:
    missing_global = [
        key
        for key in ["paths", "grid", "years", "candidate_policy", "feature_contract", "lightgbm_defaults"]
        if key not in cfg.global_config
    ]
    if missing_global:
        raise ValueError(f"global.yaml missing required sections: {missing_global}")

    if set(cfg.months) != EXPECTED_MONTH_IDS:
        raise ValueError(
            f"months.yaml must define exactly the 12 expected months. "
            f"missing={sorted(EXPECTED_MONTH_IDS - set(cfg.months))}, extra={sorted(set(cfg.months) - EXPECTED_MONTH_IDS)}"
        )

    if set(cfg.pairs) != EXPECTED_PAIR_IDS:
        raise ValueError(
            f"month_pairs.yaml must define exactly the six expected pairs. "
            f"missing={sorted(EXPECTED_PAIR_IDS - set(cfg.pairs))}, extra={sorted(set(cfg.pairs) - EXPECTED_PAIR_IDS)}"
        )

    by_number = {m.target_month_number for m in cfg.months.values()}
    if by_number != set(range(1, 13)):
        raise ValueError(f"Target month numbers must cover 1..12 exactly, got {sorted(by_number)}")

    final_features = int(cfg.global_config["feature_contract"]["final_model_features"])
    if final_features != 1281:
        raise ValueError(f"final_model_features must be 1281, got {final_features}")

    month_to_pair: dict[str, str] = {}
    for pair_id, pair in cfg.pairs.items():
        if len(pair.months) != 2:
            raise ValueError(f"Pair {pair_id} must have exactly two months")
        for month_id in pair.months:
            if month_id not in cfg.months:
                raise ValueError(f"Pair {pair_id} references unknown month {month_id}")
            if month_id in month_to_pair:
                raise ValueError(f"Month {month_id} appears in both {month_to_pair[month_id]} and {pair_id}")
            month_to_pair[month_id] = pair_id
            if cfg.months[month_id].pair_id != pair_id:
                raise ValueError(
                    f"Month {month_id} says pair_id={cfg.months[month_id].pair_id}, "
                    f"but pair {pair_id} includes it"
                )

        required_roots = {
            "target_root",
            "raw_universe_root",
            "raw_static_history_root",
            "raw_dynamic_anchor_root",
            "block4_feature_root",
            "model_root",
            "prediction_root",
            "threshold_audit_root",
            "final_output_root",
            "block_schema_path",
            "model_schema_path",
            "model_txt_path",
        }
        missing_roots = required_roots - set(pair.roots)
        if missing_roots:
            raise ValueError(f"Pair {pair_id} missing root/path config keys: {sorted(missing_roots)}")

    if set(month_to_pair) != EXPECTED_MONTH_IDS:
        raise ValueError(f"Pair coverage did not include all months: {sorted(EXPECTED_MONTH_IDS - set(month_to_pair))}")

    for month_id, month in cfg.months.items():
        if month.month_id != month_id:
            raise ValueError(f"Month key {month_id} has mismatched month_id {month.month_id}")
        if month.month_category not in {0.0, 1.0}:
            raise ValueError(f"Month {month_id} month_category must be 0.0 or 1.0, got {month.month_category}")
        if not 1 <= month.target_month_number <= 12:
            raise ValueError(f"Month {month_id} target_month_number is invalid: {month.target_month_number}")
        if not 1 <= month.anchor_month <= 12:
            raise ValueError(f"Month {month_id} anchor_month is invalid: {month.anchor_month}")


def _get_month_spec_from_map(months: dict[str, MonthSpec], month_id_or_number: str | int) -> MonthSpec:
    if isinstance(month_id_or_number, int):
        matches = [m for m in months.values() if m.target_month_number == month_id_or_number]
        if len(matches) == 1:
            return matches[0]
        raise KeyError(f"Unknown target month number {month_id_or_number!r}")

    text = str(month_id_or_number).strip().lower()
    if text.isdigit():
        return _get_month_spec_from_map(months, int(text))

    try:
        return months[text]
    except KeyError as exc:
        raise KeyError(f"Unknown month {month_id_or_number!r}; expected one of {sorted(months)}") from exc


def get_month_spec(month_id_or_number: str | int, cfg: PipelineConfig | None = None) -> MonthSpec:
    return (cfg or load_pipeline_config()).get_month_spec(month_id_or_number)


def get_pair_spec(pair_id: str, cfg: PipelineConfig | None = None) -> PairSpec:
    return (cfg or load_pipeline_config()).get_pair_spec(pair_id)


def resolve_requested_months(
    requested_months: Iterable[str | int], cfg: PipelineConfig | None = None
) -> list[MonthSpec]:
    return (cfg or load_pipeline_config()).resolve_requested_months(requested_months)


def group_months_by_pair(
    requested_months: Iterable[str | int], cfg: PipelineConfig | None = None
) -> dict[str, list[MonthSpec]]:
    return (cfg or load_pipeline_config()).group_months_by_pair(requested_months)
