"""Run one national cell selection and verify its geographic coverage."""

from pathlib import Path

import highspy
import land_water
import numpy as np
from cell_geometry import build_problem
from initial_cover import initial_cover
from merge import id_hash
from optimisation import coverage_graph, improve
from selection import check_file, read
from verify_coverage import verify

CONFIGS = Path(__file__).resolve().parent / "configs"
RULES = "3cf0210e7f0189fe052624e0f75209dca459c49363c453d40f2fe5d8c64922a1"
REFERENCE = "c4e185cf6f67de0e20827ca64139e4242f08a8461b7b5e35c318d64d061453c0"


def check_assets():
    rules = read(check_file(CONFIGS / "cell_selection.json", RULES))
    table = read(check_file(CONFIGS / "cell_reference.json", REFERENCE))
    if highspy.Highs().version() != rules["highs_version"]:
        raise RuntimeError("Install the Step 10 requirements for HiGHS 1.12.0")
    expected = {key.removesuffix("-v6") for key in land_water.references()}
    if set(table) != expected or any(
        not 0 <= row["patches"] <= rules["max_patches"] for row in table.values()
    ):
        raise ValueError("Invalid historical comparison records")
    return rules, table


def select_cells(month, year, block_ids, eligible):
    """Solve from Step 10C IDs. Only an exact input match enables historical budgets."""
    cfg, table = check_assets()
    if month not in range(1, 13) or not 2021 <= year <= 9999:
        raise ValueError("Invalid issue date")
    key = f"{month:02}-{year}"
    release = key + ("-v6" if month == 10 and year <= 2025 else "")
    tolerance = 0.0 if month in cfg["strict_months"] else cfg["other_tolerance_m"]
    problem = build_problem(block_ids, eligible, tolerance)
    ref = table.get(key)
    if ref and id_hash(block_ids) != land_water.references()[release]["kept"]:
        ref = None

    # For known inputs replace the machine-dependent clock deadline by the
    # recorded number of patch solves. No chosen locations are supplied.
    patches = ref["patches"] if ref else None
    candidates = problem.candidate_native_ids
    if len(candidates):
        graph = coverage_graph(problem, tolerance)
        chosen, initial = initial_cover(
            *graph, seconds=None if ref else cfg["initial_seconds"]
        )
        search = improve(
            candidates, graph, chosen, year, cfg, patches, month in cfg["prune_months"]
        )
        selected = candidates[chosen]
        del graph
    else:
        initial = {"selected": 0}
        search = {"patches": 0, "improvements": 0, "pruned": 0}
        selected = np.empty(0, np.int64)

    qa = verify(problem, selected, eligible, tolerance)
    selected_hash = id_hash(selected)
    exact = None if not ref else selected_hash == ref["selected_sha256"]
    if ref and any(qa[k] != ref[k] for k in ("protected_blocks", "protected_native")):
        raise ValueError(f"Protected coverage counts differ from the release for {key}")
    if exact and (
        qa["selected"] != ref["selected"]
        or qa["selected_gap_helpers"] != ref["helpers"]
    ):
        raise ValueError(f"Selection counts differ from the release for {key}")
    return selected, {
        "month": month,
        "year": year,
        "radius_m": cfg["radius_m"],
        "tolerance_m": tolerance,
        "settings_sha256": RULES,
        "original_candidates": len(problem.original_native_candidates),
        "additional_candidates": len(problem.additional_native_ids),
        "initial": initial,
        "search": search,
        **qa,
        "replay_patches": patches,
        "exact_match": exact,
        "selected_ids_sha256": selected_hash,
        "global_minimum_proven": False,
    }
