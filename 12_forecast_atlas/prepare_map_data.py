"""Join completed Step 10C/10D runs to optional, matching Step 11 observations."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "11_performance_evaluation"))
import metrics
import predictions
from definitions import REGION_COUNTS
from merge import id_hash
from predictions import land_water
from selection import check_file, digest, read

SCALES = metrics.SCALES
RADII = metrics.RADII


def evaluations(paths, dates):
    """Index only the requested dates. An ambiguous observation source is an error."""
    sources = {}
    for folder in paths:
        folder = folder.resolve()
        doc = read(folder / "manifest.json")
        if (
            folder.name.endswith(".partial")
            or doc["status"] != "COMPLETE"
            or doc["format"] != "wildfire-evaluation-v1"
            or doc["stage"] != "11"
            or doc["radii_km"] != list(RADII)
            or doc["mask_metadata_sha256"] != land_water.METADATA_SHA
            or doc["results"] != 12 * len(doc["months"])
        ):
            raise ValueError(f"Expected a completed Step 11 run in {folder}")
        selected = set(dates).intersection(map(int, doc["months"]))
        if not selected:
            raise ValueError(f"No requested forecast date in {folder}")
        check_file(folder / "results.csv", doc["files"]["results.csv"])
        for date in selected:
            if date in sources:
                raise ValueError(f"More than one evaluation for {date}")
            p = folder / str(date)
            sources[date] = (
                p,
                read(check_file(p / "summary.json", doc["months"][str(date)])),
            )
    return sources


def membership(blocks, eligible):
    """Return a footprint bit for every modelled land member, including unburned members."""
    r, c = np.divmod(blocks, 2250)
    bits = np.zeros(len(blocks), np.uint16)
    for slot in range(16):
        bits |= eligible[r * 4 + slot // 4, c * 4 + slot % 4].astype(np.uint16) << slot
    if not bits.all():
        raise ValueError("Block without any eligible land")
    return bits


def observation(folder, summary, scale, ids, eligible):
    info = summary[scale]
    f = check_file(folder / f"{scale}_matches.npz", info["file_sha256"])
    with np.load(f, allow_pickle=False) as z:
        obs = z["observed_ids"]
        flags = z["matched_by_radius"]
    if (
        obs.dtype != np.int64
        or obs.ndim != 1
        or np.any(obs[1:] <= obs[:-1])
        or np.any(obs < 0)
        or np.any(obs >= (3825000 if scale == "blocks" else 61200000))
        or flags.dtype != np.uint8
        or flags.shape != obs.shape
        or np.any(~np.isin(flags, [0, 32, 48, 56, 60, 62, 63]))
        or (scale == "cells" and not eligible.ravel()[obs].all())
    ):
        raise ValueError(f"Invalid observed IDs or match flags in {f}")
    hits = [int(np.count_nonzero(flags & (1 << i))) for i in range(len(RADII))]
    hashes = metrics.fingerprints(ids, obs, flags)
    if (
        info["observed"] != len(obs)
        or info["predicted"] != len(ids)
        or hits != info["matched"]
        or any(v != info[k] for k, v in hashes.items())
        or not np.array_equal(flags & 1, np.isin(obs, ids))
    ):
        raise ValueError(f"Step 11 locations or scores differ in {f}")
    return obs, hits, hashes


def compare_forecast(date, blocks, cells):
    m, y = date % 100, date // 100
    key = f"{m:02}-{y}"
    saved = land_water.references().get(key + ("-v6" if m == 10 and y <= 2025 else ""))
    native = read(predictions.STEP10 / "configs" / "cell_reference.json").get(key)
    if (
        not saved
        or not native
        or saved["kept"] != id_hash(blocks)
        or native["selected_sha256"] != id_hash(cells)
    ):
        raise ValueError(f"No matching final Step 10 release for {date}")


def prepare(date, pair, evaluation, mask, reference=None):
    month = date % 100
    blocks, cells, eligible, land = predictions.locations(pair, month, mask)
    if reference is not None:
        compare_forecast(date, blocks, cells)
    if evaluation:
        folder, summary = evaluation
        if (
            summary["year"] * 100 + summary["month"] != date
            or any(summary[k] != land[k] for k in ("regions", "version", "map_sha256"))
            or summary["land_manifest_sha256"] != pair.cells_doc["land_manifest_sha256"]
            or summary["cells_manifest_sha256"] != pair.cells_hash
            or not 0 < summary["known_cells"] <= summary["modelled_land_cells"]
            or summary["known_cells"] + summary["unknown_cells"] != int(eligible.sum())
            or summary["modelled_land_cells"]
            != summary["known_cells"] + summary["unknown_cells"]
        ):
            raise ValueError(
                f"Step 11 does not belong to the supplied Step 10 runs for {date}"
            )
    issue = {
        "date": date,
        "regions": REGION_COUNTS[month - 1],
        "history": True,
        "version": land["version"],
    }
    payload = {}
    for scale, ids in [("blocks", blocks), ("cells", cells)]:
        obs = hits = None
        if evaluation:
            obs, hits, hashes = observation(folder, summary, scale, ids, eligible)
            if reference is not None:
                metrics.compare(
                    reference,
                    date,
                    scale,
                    [
                        {
                            "predicted": len(ids),
                            "observed": len(obs),
                            "matched": n,
                            "distance_km": km,
                        }
                        for n, km in zip(hits, RADII, strict=True)
                    ],
                    hashes,
                )
        issue[scale] = {
            "predicted": len(ids),
            "observed": len(obs) if obs is not None else None,
            "hits": hits,
        }
        payload[scale] = {"predicted": ids, "observed": obs}
        if scale == "blocks":
            payload[scale].update(
                predicted_bits=membership(ids, eligible),
                observed_bits=membership(obs, eligible) if obs is not None else None,
            )
    if evaluation and not np.array_equal(
        metrics.parent_blocks(payload["cells"]["observed"]),
        payload["blocks"]["observed"],
    ):
        raise ValueError(f"Observed cells and blocks disagree for {date}")
    return issue, payload, digest(folder / "summary.json") if evaluation else None
