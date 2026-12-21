"""Build one row per geographic block without discarding any regional contribution."""

from dataclasses import dataclass
from hashlib import sha256
import csv
import json

import numpy as np


@dataclass(frozen=True)
class Union:
    ids: np.ndarray
    model: np.ndarray
    policy: np.ndarray
    sources: dict

    def counts(self):
        return dict(
            original=int(self.model.sum()),
            policy=int(self.policy.sum()),
            overlap=int((self.model & self.policy).sum()),
            unique=len(self.ids),
            regional_entries=sum(
                len(set(a) | set(b)) for a, b in self.sources.values()
            ),
        )

    def csv(self, path, month, year, ids):
        """Export alert centres. The source lists use exact external string labels."""
        with path.open("x", encoding="utf-8", newline="") as f:
            out = csv.writer(f)
            out.writerow(
                [
                    "year",
                    "month",
                    "global_block_id",
                    "latitude",
                    "longitude",
                    "original_model",
                    "regional_policy",
                    "original_model_regions",
                    "regional_policy_regions",
                ]
            )
            for bid in ids:
                row, col = divmod(int(bid), 2250)
                original, policy = self.sources[int(bid)]
                out.writerow(
                    [
                        year,
                        month,
                        int(bid),
                        f"{-44 + (row * 4 + 1.5) * 0.005:.4f}",
                        f"{110 + (col * 4 + 1.5) * 0.005:.4f}",
                        int(bool(original)),
                        int(bool(policy)),
                        json.dumps(original),
                        json.dumps(policy),
                    ]
                )


def merge(branches):
    """Merge both alert streams by global ID, including shared boundary blocks."""
    sources = {}
    for label, pair in branches.items():
        if not isinstance(label, str) or not label or len(pair) != 2:
            raise ValueError(
                "Expected a string label and two alert lists for each region"
            )
        for index, branch in enumerate(pair):
            ids = np.asarray(branch)
            if (
                ids.ndim != 1
                or (ids.size and ids.dtype.kind not in "iu")
                or np.any(ids < 0)
                or np.any(ids >= 1700 * 2250)
                or np.unique(ids).size != ids.size
            ):
                raise ValueError(f"Invalid or duplicate block ID in region {label}")
            for bid in ids.tolist():
                sources.setdefault(bid, ([], []))[index].append(label)
    ids = np.asarray(sorted(sources), dtype=np.int64)
    masks = [
        np.fromiter((bool(sources[b][j]) for b in ids.tolist()), dtype=bool)
        for j in (0, 1)
    ]
    return Union(ids, *masks, sources)


def id_hash(ids):
    """Canonical comparison for unique integer sets, independent of CSV order."""
    return sha256(np.sort(np.asarray(ids, dtype="<i8")).tobytes()).hexdigest()
