"""Optional, post-selection comparisons against reference alert lists, never outcomes."""

from hashlib import sha256

import numpy as np
from selection import read


def _hash(ids):
    return sha256(np.sort(np.asarray(ids, dtype="<i8")).tobytes()).hexdigest()


def reference_hashes(month, year, *, october_v2=True):
    from pathlib import Path

    table = read(Path(__file__).resolve().parent / "policies/reference.json")[
        str(month)
    ]
    if month == 10 and not october_v2:
        table["3"] = read(Path(__file__).resolve().parent / "policies/october_v1.json")[
            "references"
        ]
    if not all(str(year) in row for row in table.values()):
        raise ValueError("No saved comparison for this month and year")
    return {k: tuple(row[str(year)]) for k, row in table.items()}


def verify(reference, label, original, policy):
    if reference.get(label) != (_hash(original), _hash(policy)):
        raise ValueError(
            f"Selection differs from released block IDs for region {label}"
        )
