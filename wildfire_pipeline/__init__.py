"""Configuration-driven wildfire pipeline refactor skeleton."""

from wildfire_pipeline.config import (
    PipelineConfig,
    get_month_spec,
    get_pair_spec,
    group_months_by_pair,
    load_pipeline_config,
    resolve_requested_months,
)

__all__ = [
    "PipelineConfig",
    "get_month_spec",
    "get_pair_spec",
    "group_months_by_pair",
    "load_pipeline_config",
    "resolve_requested_months",
]

__version__ = "0.1.0-stage1"
