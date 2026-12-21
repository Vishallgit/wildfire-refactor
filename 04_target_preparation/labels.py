"""Decode native fire observations and summarise 16-slot regional fragments."""

import numpy as np


def decode(values) -> np.ndarray:
    """Return int8 fire codes, preserving unknown observations as -1.

    Validate the original values before converting to int8. Narrowing first
    could turn a fractional or out-of-range observation into a valid code.
    """
    raw = np.asarray(np.ma.getdata(values))
    if raw.dtype.kind not in "iuf":
        raise ValueError("Fire observations must be real numeric values")

    known = np.isfinite(raw) & (raw != -1)
    if np.ma.is_masked(values):
        known &= ~np.ma.getmaskarray(values)
    if np.any(known & (raw != 0) & (raw != 1)):
        raise ValueError("Expected unmasked finite burned_area codes -1, 0 or 1")

    result = np.full(raw.shape, -1, dtype=np.int8)
    np.copyto(result, raw, where=known, casting="unsafe")
    return result


def _slot_mask(flags: np.ndarray) -> np.ndarray:
    """Store slot 0 in the least significant bit and slot 15 in the highest."""
    packed = np.packbits(flags, axis=1, bitorder="little")
    # Each row contains two bytes, low byte first, even on a big-endian host.
    words = np.ascontiguousarray(packed).view("<u2").reshape(-1)
    return words.astype(np.uint16, copy=False)


def aggregate(slots: np.ndarray, members: np.ndarray) -> dict[str, np.ndarray]:
    """Count eligible native observations and assign one strict label per row.

    A burn is conclusive even with unknown members. A negative label requires
    complete observation. Only completely observed rows enter the loss mask.
    """
    if np.ma.is_masked(members):
        raise ValueError("Membership must be known for every slot")
    eligible = np.asarray(members)
    cells = np.asarray(slots)
    if cells.ndim != 2 or cells.shape[1] != 16 or eligible.shape != cells.shape:
        raise ValueError("Expected matching (B, 16) cells and membership arrays")
    if cells.dtype != np.int8 or eligible.dtype != np.bool_:
        raise ValueError("Expected decoded int8 cells and boolean membership")
    if np.ma.is_masked(slots) and np.any(np.ma.getmaskarray(slots) & eligible):
        raise ValueError("Decode masked observations before aggregation")

    eligible_count = eligible.sum(axis=1, dtype=np.uint8)
    if np.any(eligible_count == 0):
        raise ValueError("Every fragment must have at least one eligible member")
    if np.any(cells < -1, where=eligible) or np.any(cells > 1, where=eligible):
        raise ValueError("Eligible slots must contain only -1, 0 or 1")

    # Reuse a single boolean work array. Nonmembers remain false for both tests.
    flags = np.zeros(cells.shape, dtype=bool)
    np.greater_equal(cells, 0, out=flags, where=eligible)
    observed_count = flags.sum(axis=1, dtype=np.uint8)
    observed_mask = _slot_mask(flags)
    np.equal(cells, 1, out=flags, where=eligible)
    burned_count = flags.sum(axis=1, dtype=np.uint8)

    complete = observed_count == eligible_count
    label = np.full(len(cells), -1, dtype=np.int8)
    label[complete] = 0
    label[burned_count > 0] = 1
    return {
        "eligible_count": eligible_count,
        "observed_count": observed_count,
        "burned_count": burned_count,
        "unknown_count": eligible_count - observed_count,
        "membership_mask": _slot_mask(eligible),
        "observed_mask": observed_mask,
        "burned_mask": _slot_mask(flags),
        "strict_label": label,
        "complete_observation_loss_mask": complete,
    }
