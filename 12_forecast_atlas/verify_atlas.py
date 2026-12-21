"""Verify a completed atlas before distribution. Never execute the generated scripts."""

import argparse
import json
import os
import sys
from pathlib import Path

from historical_comparison import DIGESTS
from PIL import Image
from prepare_map_data import RADII, SCALES, digest, read


def inventory(root):
    """List all files, including hidden exports. Fail on unreadable directories."""
    def fail(error):
        raise error

    files = set()
    for directory, folders, names in os.walk(root, onerror=fail):
        for name in folders + names:
            path = Path(directory) / name
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Unexpected atlas link {path.relative_to(root)}")
        for name in names:
            path = Path(directory) / name
            if not path.is_file():
                raise ValueError(f"Unexpected atlas entry {path.relative_to(root)}")
            if path != root / "manifest.json":
                files.add(path.relative_to(root).as_posix())
    return files


def file_hashes(root):
    return {name: digest(root / name) for name in sorted(inventory(root))}


def script_data(path, prefix):
    s = path.read_text(encoding="utf8").rstrip()
    if not s.startswith(prefix + "=") or not s.endswith(";"):
        raise ValueError(f"Unexpected script format in {path.name}")
    return json.loads(s[len(prefix) + 1 : -1])


def verify(root, record=None):
    if record is None:
        if root.name.endswith(".partial"):
            raise ValueError("Atlas is incomplete")
        record = read(root / "manifest.json")
    if (
        record["format"] != "wildfire-atlas-v1"
        or record["stage"] != "12"
        or record["status"] != "COMPLETE"
        or record["assets"] != DIGESTS
    ):
        raise ValueError("Unexpected atlas version or assets")
    files = record["files"]
    actual = inventory(root)
    if extra := actual.difference(files):
        raise ValueError(f"Unexpected atlas file {min(extra)}. Copy into an empty folder.")
    if missing := set(files) - actual:
        raise ValueError(f"Missing atlas file {min(missing)}")
    for name, sha in files.items():
        p = root / name
        if (
            not p.resolve().is_relative_to(root.resolve())
            or p.is_symlink()
            or digest(p) != sha
        ):
            raise ValueError(f"Changed atlas file {name}")
    catalog = script_data(
        root / "catalog.js",
        "window.ATLAS_DATA={};window.ATLAS_HISTORY={};window.CATALOG",
    )
    dates = [row["date"] for row in catalog["issues"]]
    if (
        not dates
        or dates != sorted(set(dates))
        or catalog["radii"] != list(RADII)
        or len(dates) != record["months"]
        or set(map(str, dates)) != set(record["sources"])
    ):
        raise ValueError("Atlas dates or radii differ")
    required = {
        "index.html",
        "style.css",
        "atlas.js",
        "map.js",
        "geography.js",
        "catalog.js",
        "results.csv",
    }
    evaluated = 0
    for row in catalog["issues"]:
        date = row["date"]
        evaluated += row["blocks"]["observed"] is not None
        required.update([f"history/{date % 100:02}.js", f"data/{date}.js"])
        for scale in SCALES:
            stem = f"exports/{date}/{scale}"
            required.update([stem + ".png", stem + ".csv"])
            n = row[scale]["predicted"]
            with Image.open(root / (stem + ".png")) as im:
                if (
                    im.format != "PNG"
                    or im.info.get("ForecastDate") != str(date)
                    or im.info.get("Scale") != scale
                    or im.info.get("AlertCount") != str(n)
                ):
                    raise ValueError(f"Inconsistent PNG metadata for {stem}")
                im.verify()
            with (root / (stem + ".csv")).open("rb") as f:
                if sum(1 for _ in f) != 1 + n:
                    raise ValueError(f"Inconsistent CSV length for {stem}")
    if required != set(files) or evaluated != record["evaluated"]:
        raise ValueError("Incomplete atlas file list or inconsistent evaluation status")
    return len(dates)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    try:
        print(f"Verified {verify(p.parse_args().directory)} forecast dates")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"FAIL  {exc}")
