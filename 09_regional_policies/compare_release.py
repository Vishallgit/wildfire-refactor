"""Optional, post-selection comparisons against reference alert lists, never outcomes."""

from collections import defaultdict
import csv
from hashlib import sha256
import json

import numpy as np

from forecast_inputs import production
from selection import read


def _hash(ids):
    return sha256(np.sort(np.asarray(ids, dtype="<i8")).tobytes()).hexdigest()


def reference_hashes(models, run, month, year):
    if month == 12:
        from december_policy import archive_directory, LABELS
        if year != 2026:
            raise ValueError("The bundled December comparison expects the 2026 release")
        result = {}
        for label in LABELS:
            row = read(archive_directory(run, label) / "SELECTION_FREEZE.json")
            result[label] = tuple(_hash(row[k]) for k in ("model_block_ids", "policy_block_ids"))
        return result
    if year not in range(2021, 2026):
        raise ValueError("Historical comparisons for January–November require 2021 through 2025")
    base = production(models, month)
    if month == 1:
        records = read(base / "policies/index.json")["region_years"]
        return {r["region"]: (r["original_sorted_sha256"], r["policy_sorted_sha256"])
                for r in records if r["year"] == year}
    location = (models / "February_final_model/releases/AUSTRALIA_ORIGINAL_MODEL_POLICY_UNION_V1/20261125_v1"
                if month == 2 else base / "stages/union")
    path, = location.glob(f"*{year}_UNION_PROVENANCE.csv")
    assets = defaultdict(lambda: [[], []])
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["target_month"]) != year * 100 + month:
                raise ValueError("Unexpected date in reference provenance")
            for i, key in enumerate(("original_model_regions", "regional_policy_regions")):
                for label in json.loads(row[key]):
                    assets[str(label)][i].append(int(row["global_block_id"]))
    # Regions with zero alerts in both branches have no rows in the union.
    from forecast_inputs import regions
    return {r.label: tuple(_hash(v) for v in assets[r.label]) for r in regions(month)}


def verify(reference, label, original, policy):
    if reference.get(label) != (_hash(original), _hash(policy)):
        raise ValueError(f"Selection differs from released block IDs for region {label}")
