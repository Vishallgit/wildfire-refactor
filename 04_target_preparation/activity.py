"""Freeze historical block support and count regional activity from strict labels."""

import numpy as np


def _vector(name, values, dtype, size=None):
    array = np.asarray(values)
    if array.ndim != 1 or (size is not None and array.size != size):
        raise ValueError(f"{name} must be a one-dimensional vector of the expected length")
    if array.dtype != dtype or np.ma.is_masked(values):
        raise ValueError(f"{name} must contain unmasked {np.dtype(dtype).name} values")
    return array


class InitialSupport:
    """Intersect complete-observation masks over the first 61 historical months.

    The caller supplies consecutive months in chronological order. An incomplete
    block stays excluded even if later months are complete.
    """

    MONTHS = 61

    def __init__(self, size: int):
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 0:
            raise ValueError("The number of blocks must be a nonnegative integer")
        self._mask = np.ones(int(size), dtype=bool)
        self._months = 0

    def update(self, complete):
        if self._months >= self.MONTHS:
            raise ValueError("Initial support already contains 61 historical months")
        complete = _vector("complete", complete, np.bool_, self._mask.size)
        self._mask &= complete
        self._months += 1

    def freeze(self) -> np.ndarray:
        """Return an immutable mask aligned to the original regional block order."""
        if self._months != self.MONTHS:
            raise ValueError(f"Expected 61 historical months, received {self._months}")
        # A bytes-backed array cannot be made writable again via setflags.
        return np.frombuffer(self._mask.tobytes(), dtype=np.bool_)


def activity_counts(month, eligible, observed, labels, support):
    """Bound the number of burned blocks on the fixed initial support.

    An observed burn settles a block even when some members are missing.
    Only the unresolved blocks contribute to the gap between the bounds.
    """
    if isinstance(month, bool) or not isinstance(month, (int, np.integer)):
        raise ValueError("Month must be an integer in YYYYMM format")
    month = int(month)
    year, number = divmod(month, 100)
    if not (1000 <= year <= 9999 and 1 <= number <= 12):
        raise ValueError("Invalid YYYYMM month")

    support = _vector("support", support, np.bool_)
    eligible = _vector("eligible", eligible, np.uint8, support.size)[support]
    observed = _vector("observed", observed, np.uint8, support.size)[support]
    labels = _vector("labels", labels, np.int8, support.size)[support]

    if np.any(eligible == 0) or np.any(eligible > 16) or np.any(observed > eligible):
        raise ValueError("Supported blocks require 1–16 eligible members and at most that many observed")
    if np.any(labels < -1) or np.any(labels > 1):
        raise ValueError("Strict labels must be -1, 0 or 1")
    complete = observed == eligible
    if np.any((labels == 1) & (observed == 0)):
        raise ValueError("A positive block needs at least one observation")
    if np.any((labels == 0) & ~complete) or np.any((labels == -1) & complete):
        raise ValueError("Strict negative and unknown labels disagree with observation counts")

    blocks = int(labels.size)
    positive = int(np.count_nonzero(labels == 1))
    unknown = int(np.count_nonzero(labels == -1))
    exact = blocks > 0 and unknown == 0
    return {
        "month": month,
        "purpose": "HISTORICAL_TARGET",
        "support": "S_initial",
        "support_blocks": blocks,
        "positive_blocks": positive,
        "known_blocks": blocks - unknown,
        "unknown_blocks": unknown,
        "exact_count_available": exact,
        "exact_count": positive if exact else None,
        "lower_count": positive,
        "upper_count": positive + unknown,
        "observed_members": int(observed.sum(dtype=np.uint64)),
        "eligible_members": int(eligible.sum(dtype=np.uint64)),
        "complete_observation_blocks": int(np.count_nonzero(complete)),
    }
