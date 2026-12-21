"""Verified reads from the Step 4 and Step 5 policy master."""

import json
from pathlib import Path

from selection import check_file, digest


def read(path):
    return json.loads(Path(path).read_bytes())


def need(test, message):
    if not test:
        raise ValueError(message)


def check(path, record):
    return check_file(path, record["sha256"])


def identity(master):
    path = Path(master) / "MASTER_DATA_MANIFEST.json"
    return dict(path=str(path), sha256=digest(path))
