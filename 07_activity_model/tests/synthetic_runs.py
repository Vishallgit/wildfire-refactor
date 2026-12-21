"""Small synthetic monthly activity runs for Step 7 command-line tests."""

from contextlib import redirect_stdout
from dataclasses import asdict
import gzip
from io import StringIO
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / name) for name in
                ("04_target_preparation", "05_feature_extraction", "06_feature_preprocessing")]
from preprocess_features import fit
from preprocessing_inputs import digest, fields, source_dates, windows, write_json
from definitions import DEFINITIONS, month_name
from geometry import coordinates, regions
from temporal_checks import required_months
from target_store import RegionStore
from regional_extraction import RegionView, _pack_members, _write_view
from extract_features import ActivityWriter


def make_runs(root: Path, month: int = 12, label: str = "10.0", year: int = 2021):
    """Return matching target, feature and fit directories for one tiny model.

    Region metadata follows Step 3. All observations, predictor values and the
    twelve test fragments are synthetic. Spatial predictor files are unnecessary.
    """
    folder = month_name(month)
    with np.load(DEFINITIONS / (folder + ".npz"), allow_pickle=False) as ref:
        index = ref["labels"].tolist().index(label) + 1
        map_hash = str(ref["map_sha256"])
    targets, features = root / "targets", root / "features"
    (targets / folder).mkdir(parents=True)
    grid = np.ones((4, 48), dtype=np.uint8)
    _, geometry = next(regions(grid, coordinates(grid.shape)[0], "fixture"))
    blocks = geometry["global_block_id"]
    n = len(blocks)
    dates = required_months(month, year, "train", "target")

    # Skip the production read-back of each new file to keep this fixture fast.
    with patch("target_store.save_arrays", np.savez):
        store = RegionStore(targets / folder, index, label, geometry)
        for t, date in enumerate(dates):
            plane = np.zeros(grid.shape, dtype=np.int8)
            fires = (date // 100 * 5 + date % 100) % 7
            plane[0, :4 * fires:4] = 1
            if t == 1:
                plane[-1, -1] = -1  # One fragment is outside the fixed coverage.
            store.add(date, plane)
        store.finish(dates)

    support = store.support
    summary = dict(fragments=int(support.sum()), eligible_cells=int(store.eligible[support].sum()),
                   area_km2=float(store.area[support].sum()))
    record = dict(index=index, label=label, fragments=n)
    target_model = dict(model_month=month, target_year=year, map_sha256=map_hash, history=dates,
                        initial_support_months=dates[:61], evaluation=[],
                        regions=[dict(record, initial_support=summary)])
    write_json(targets / "manifest.json", dict(
        status="COMPLETE", mode="train", year=year, models=[target_model],
        finished_utc=f"{year}-01-01T00:00:00+00:00",
        target=dict(name="burned_area", role="target", variable="burned_area", placeholder=False)))

    view = RegionView(month, index, label, np.arange(n, dtype=np.int32),
                      _pack_members(store.members), support)
    layout = features / "layout" / folder / f"R{index:02d}.npz"
    layout.parent.mkdir(parents=True)
    _write_view(layout, view, blocks)
    plan = windows(month, year, "both")
    timeline = source_dates(plan)
    register = [f for f in fields() if f.role != "target"]
    activity = features / "activity"
    activity.mkdir()
    slots = np.arange(n * 16).reshape(n, 16)
    with gzip.open(activity / "numeric.csv.gz", "wt", encoding="utf-8", newline="") as stream, (
            activity / "categories.jsonl").open("w", encoding="utf-8") as categories:
        writer = ActivityWriter(stream, categories, blocks, grid.shape)
        for j, field in enumerate(register):
            for t, date in enumerate(timeline if field.role == "monthly" else [None]):
                if field.role == "categorical_static":
                    values = (slots + j) % 3
                else:
                    values = (j + 1) * 0.25 + ((slots + t * (1 + j)) % 17) / 20 + t / 100
                writer.add(field, date, values, view.member_bits, [view])
    feature_model = dict(month=month, map_sha256=map_hash, windows=plan,
                         regions=[dict(record, layout_sha256=digest(layout))])
    write_json(features / "manifest.json", dict(
        year=year, mode="both", status="COMPLETE", models=[feature_model],
        dates=timeline, grid=list(grid.shape), initial_support=True, shared_blocks=n,
        activity_rows=writer.counts, fields=[asdict(f) for f in register]))
    with redirect_stdout(StringIO()):
        fitted = fit(features, root / "fits", [month], region=label, workflow="activity")
    return targets, features, fitted
