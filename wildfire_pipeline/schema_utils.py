from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable


EXPECTED_FEATURE_CONTRACT = {
    "raw_static_history_features": 37,
    "kept_static_history_features": 36,
    "raw_dynamic_features": 288,
    "static_block_features": 128,
    "dynamic_block_features": 1152,
    "month_category_features": 1,
    "final_model_features": 1281,
}


def require_equal(name: str, observed: Any, expected: Any) -> None:
    if observed != expected:
        raise ValueError(f"{name}: observed={observed!r}, expected={expected!r}")


def require_dtype(name: str, observed: Any, expected: Any) -> None:
    require_equal(f"{name}.dtype", str(observed), str(expected))


def require_shape(name: str, observed: Any, expected: Any) -> None:
    require_equal(f"{name}.shape", tuple(observed), tuple(expected))


def validate_month_category(value: float) -> None:
    if float(value) not in {0.0, 1.0}:
        raise ValueError(f"month_category must be 0.0 or 1.0, got {value!r}")


def validate_model_feature_count(
    static_block_features: int,
    dynamic_block_features: int,
    month_category_features: int,
    expected: int,
) -> int:
    observed = int(static_block_features) + int(dynamic_block_features) + int(month_category_features)
    if observed != int(expected):
        raise ValueError(f"Model feature count mismatch: observed={observed}, expected={expected}")
    return observed


def validate_feature_contract(config: Any) -> dict[str, int]:
    global_config = getattr(config, "global_config", config)
    contract = global_config["feature_contract"]
    for key, expected in EXPECTED_FEATURE_CONTRACT.items():
        require_equal(key, int(contract[key]), expected)
    validate_model_feature_count(
        contract["static_block_features"],
        contract["dynamic_block_features"],
        contract["month_category_features"],
        contract["final_model_features"],
    )
    return {key: int(contract[key]) for key in EXPECTED_FEATURE_CONTRACT}


def schema_hash_from_feature_names(feature_names: Iterable[str]) -> str:
    normalized = [str(name) for name in feature_names]
    payload = json.dumps(normalized, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compare_feature_name_lists(expected: Iterable[str], observed: Iterable[str]) -> dict[str, object]:
    expected_list = [str(x) for x in expected]
    observed_list = [str(x) for x in observed]
    max_len = max(len(expected_list), len(observed_list))
    first_mismatch = None
    for idx in range(max_len):
        exp = expected_list[idx] if idx < len(expected_list) else None
        obs = observed_list[idx] if idx < len(observed_list) else None
        if exp != obs:
            first_mismatch = {"index": idx, "expected": exp, "observed": obs}
            break
    return {
        "matches": expected_list == observed_list,
        "expected_count": len(expected_list),
        "observed_count": len(observed_list),
        "first_mismatch": first_mismatch,
        "expected_hash": schema_hash_from_feature_names(expected_list),
        "observed_hash": schema_hash_from_feature_names(observed_list),
    }
