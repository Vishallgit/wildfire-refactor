"""Extend the October and November policy histories only through the issue cutoff."""

from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "04_target_preparation"))
from prepare_targets import stores_for_month
from target_source import TargetSource
from temporal_checks import required_months


def dates(month, year):
    """The nine months after the training archive and up to the predictor cutoff."""
    if month not in (10, 11) or not 2021 <= year <= 9999:
        raise ValueError("Recent policy history is only for October and November from 2021")
    # The last nine months of the predictor window end three months before the target.
    return required_months(month, year, "forecast", "monthly")[-9:]


def prepare(data_dir, run, month, year):
    """Read each national plane once. Apply the forecast month's map on every date."""
    recent = dates(month, year)
    if data_dir is None:
        if year <= 2025:
            # The historical selectors explicitly mark missing pre-issue labels as unknown.
            return None
        raise ValueError("New October and November issues need --data-dir for recent burned_area")
    directory = Path(run) / f"recent_{year}_{month:02}"
    with TargetSource(data_dir, recent) as source:
        for warning in source.warnings:
            print(f"WARNING  {warning}", file=sys.stderr)
        directory.mkdir()
        stores, _ = stores_for_month(month, directory, None)
        for stamp in recent:
            plane = source.read(stamp)
            for store in stores:
                store.add(stamp, plane)
            del plane
    return directory


def append(extra, r, year, geometry, master, history, target_files, record):
    """Attach only the reviewed period after checking the fragment order and boundaries."""
    recent = dates(r.month, year)
    if history != required_months(r.month, year, "train", "target"):
        raise ValueError("Missing recent observations or unexpected training calendar")
    if extra is None:
        if year <= 2025:
            return history
        raise ValueError("New issues need recent observations")
    folder = Path(extra) / f"R{r.index:02}"
    with np.load(folder / "membership.npz", allow_pickle=False) as saved:
        if (saved["region_index"].item() != r.index or saved["region_label"].item() != r.label
                or not np.array_equal(saved["global_block_id"], geometry["global_block_ids"])
                or not np.array_equal(saved["fragment_id"], geometry["fragment_ids"])
                or not np.array_equal(saved["member_mask"], geometry["member_mask"])):
            raise ValueError("Recent observations have different regional geometry")
    for stamp in recent:
        rel = Path("HISTORICAL_TARGET_STORE/monthly") / f"{stamp}.npz"
        with np.load(folder / rel, allow_pickle=False) as labels:
            y = labels["strict_label"]
            if y.shape != (r.size,) or not np.isin(y, (-1, 0, 1)).all():
                raise ValueError(f"Invalid recent target labels for {stamp}")
        with (folder / rel).open("rb") as src, (master / rel).open("xb") as dest:
            shutil.copyfileobj(src, dest)
        target_files.append(record(master / rel))
    return history + recent
