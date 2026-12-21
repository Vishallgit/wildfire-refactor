"""Validate Step 9 selections and the identity of their paired forecasts."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "09_regional_policies"))

from forecast_inputs import frozen, regions
from selection import block_ids, check_file, combine, read


def manifest(path, year):
    record = read(path / "manifest.json")
    if (
        path.name.endswith(".partial")
        or record["status"] != "COMPLETE"
        or record["format"] != "wildfire-regional-v1"
        or record["stage"] != "policies"
        or record["year"] != year
    ):
        raise ValueError(f"Expected completed Step 9 policies for {year}")
    return record


def regional(path, doc, month, year, *, runs=None, archive=None):
    """Read every region, including valid empty selections and both December 10s."""
    branches, forecasts = {}, {}
    required = regions(month)
    expected = {r.folder.as_posix() for r in required}
    prefix = required[0].folder.parent.as_posix() + "/"
    actual = {key for key in doc["regions"] if key.startswith(prefix)}
    if expected != actual:
        raise ValueError(f"Incomplete or unexpected regional coverage for {prefix}")
    for r in required:
        folder = path / r.folder
        ref = doc["regions"][r.folder.as_posix()]
        summary = read(
            check_file(folder / "selection_summary.json", ref["summary_sha256"])
        )
        if (
            summary["year"],
            summary["month"],
            summary["region"],
            summary["region_index"],
            summary["map_sha256"],
        ) != (year, month, r.label, r.index, r.map_hash):
            raise ValueError(f"Wrong month, map or label for {r.folder}")
        if ref["label"] != r.label or ref["counts"] != summary["counts"]:
            raise ValueError(f"Wrong regional manifest for {r.folder}")
        file = check_file(folder / "selections.npz", summary["files"]["selections.npz"])
        with np.load(file, allow_pickle=False) as source:
            orig, pool, policy, combined = (
                block_ids(source[key])
                for key in ("original", "candidates", "policy", "combined")
            )
        counts = dict(
            original=len(orig),
            candidates=len(pool),
            policy=len(policy),
            combined=len(combined),
            overlap=len(orig) + len(policy) - len(combined),
        )
        if counts != ref["counts"] or not np.array_equal(
            combined, np.union1d(orig, policy)
        ):
            raise ValueError(f"Step 9 branch union or counts differ in {r.folder}")
        branches[r.label] = (orig, policy)
        if runs is None and archive is None:
            continue
        settings = summary["settings"]
        forecast = (
            runs.load(r, settings)
            if runs is not None
            else frozen(archive, year, r, settings)
        )
        if (
            forecast.fingerprint != summary["forecast_sha256"]
            or not np.array_equal(forecast.ranking.candidates, pool)
            or forecast.ranking.mean != summary["activity_mean"]
        ):
            raise ValueError(f"Step 7/8 inputs differ from Step 9 for {r.folder}")
        combine(forecast.ranking, orig, policy, month, r.label)
        forecasts[r.label] = forecast
    return branches, forecasts


def october_mode(doc, year, requested):
    """V1 is historical only. V2 and V6 share the revised regional forecasts."""
    source = doc.get("october_version") or "v1"
    if source not in ("v1", "v2"):
        raise ValueError("Unknown Step 9 October version")
    version = requested if requested != "auto" else ("v6" if year <= 2025 else "v2")
    if year > 2025 and version != "v2":
        raise ValueError("Only V2 is a forward October policy")
    if source != ("v1" if version == "v1" else "v2"):
        raise ValueError(
            f"October {version} cannot use Step 9 {source}. Regenerate October "
            "with the matching regional version."
        )
    return version


def october_matrices(path, doc):
    inputs = doc.get("october_inputs", {})
    result = {}
    for index in (3, 4):
        name = f"october_R{index:02}.npz"
        if name not in inputs:
            raise ValueError("October V6 needs a complete revised Step 9 October run")
        with np.load(check_file(path / name, inputs[name]), allow_pickle=False) as data:
            result[index] = {key: data[key] for key in ("ids", "names", "X")}
    return result


def saved_panel(file, union, month=None, year=None):
    """Load only pre-selection columns, never an archived order or selected list."""
    with np.load(file, allow_pickle=False) as data:
        for key, expected in (("year", year), ("month", month)):
            if key in data and expected is not None and data[key].item() != expected:
                raise ValueError(f"Wrong {key} in saved panel")
        x = data["X"]
        if (
            not np.array_equal(data["ids"], union.ids)
            or not np.array_equal(data["policy"], union.policy)
            or x.shape != (len(union.ids), 8)
            or not np.array_equal(x[:, 7], union.model & union.policy)
        ):
            raise ValueError("Saved panel does not match the Step 9 national union")
        return x
