from __future__ import annotations

from typing import Any


CHANGE_RERUN_RULES: dict[str, dict[str, Any]] = {
    "target_or_candidate_policy": {"from_stage": 3, "reason": "Targets or candidate policy change the universe used by every downstream stage."},
    "static_feature_engineering": {"from_stage": 4, "reason": "Static feature changes require rebuilding raw features and every downstream derived artifact."},
    "dynamic_feature_engineering": {"from_stage": 4, "reason": "Dynamic feature changes require rebuilding anchor features and downstream artifacts."},
    "block_aggregation_logic": {"from_stage": 5, "reason": "Block aggregation changes block4 features, labels, model inputs, and downstream outputs."},
    "model_params": {"from_stage": 6, "reason": "Model parameter changes require retraining, reprediction, threshold audits, and final outputs."},
    "model_only_for_pair": {"from_stage": 6, "pair_scoped": True, "reason": "Only the selected pair model and downstream pair outputs need rerun."},
    "threshold_policy": {"from_stage": 7, "reason": "Threshold audit policy changes require Stage 7 and downstream final context refresh."},
    "final_selected_alert_policy": {"from_stage": 8, "reason": "The final selected-alert policy is applied only in Stage 8."},
    "plotting_only": {"from_stage": 8, "reason": "Plotting changes affect Stage 8 rendering and contact sheets only."},
    "new_month_request": {"from_stage": None, "reason": "Required stages depend on which requested-month artifacts already exist."},
}


def infer_required_rerun_stages(change_type: str) -> dict[str, Any]:
    key = str(change_type).strip().lower()
    if key not in CHANGE_RERUN_RULES:
        raise KeyError(f"Unknown change_type {change_type!r}; expected one of {sorted(CHANGE_RERUN_RULES)}")
    rule = dict(CHANGE_RERUN_RULES[key])
    if rule.get("from_stage") is None:
        stages = []
    else:
        stages = list(range(int(rule["from_stage"]), 9))
    return {"change_type": key, "stages": stages, **rule}


def validate_force_flags_against_stage_range(
    force_flags: dict[str, Any] | None,
    stage_range: list[int] | tuple[int, ...],
) -> dict[str, Any]:
    flags = {key: bool(value) for key, value in (force_flags or {}).items() if bool(value)}
    stage_set = {int(stage) for stage in stage_range}
    flag_stage = {
        "force_targets": 3,
        "force_candidate_universe": 3,
        "force_labels": 3,
        "force_static": 4,
        "force_dynamic": 4,
        "force_grouping": 5,
        "force_static_block": 5,
        "force_dynamic_block": 5,
        "force_block_labels": 5,
        "force_pair_views": 5,
        "force_monthly_store": 6,
        "force_train_matrices": 6,
        "force_retrain": 6,
        "force_repredict": 6,
        "force_threshold_audit": 7,
        "force_final_outputs": 8,
    }
    warnings = []
    for flag in flags:
        stage = flag_stage.get(flag)
        if stage is not None and stage not in stage_set:
            warnings.append(f"{flag} targets Stage {stage}, which is outside requested stage range {sorted(stage_set)}")
    return {"ok": True, "active_force_flags": flags, "warnings": warnings, "errors": []}


def explain_rerun_strategy(
    change_type: str,
    requested_pairs: list[str] | None = None,
    requested_months: list[str] | None = None,
) -> dict[str, Any]:
    inferred = infer_required_rerun_stages(change_type)
    scope = "all requested scope"
    if inferred.get("pair_scoped") and requested_pairs:
        scope = "pair scoped: " + ", ".join(requested_pairs)
    elif requested_months:
        scope = "month scoped: " + ", ".join(requested_months)
    return {
        **inferred,
        "scope": scope,
        "stage_range_text": "artifact-existence dependent" if not inferred["stages"] else f"{min(inferred['stages'])}..{max(inferred['stages'])}",
    }


def rerun_strategy_table() -> list[dict[str, Any]]:
    rows = []
    for change_type in CHANGE_RERUN_RULES:
        rows.append(explain_rerun_strategy(change_type))
    return rows
