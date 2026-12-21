"""Verified fitted boosters and the auxiliary feature store."""

import gzip
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from selection import check_file, read

ROOT = Path(__file__).resolve().parent


def need(condition, msg):
    if not condition:
        raise ValueError(msg)


def asset(root, record):
    path = root / record["path"]
    need(path.resolve().is_relative_to(root.resolve()), "Unexpected path in policy master")
    return check_file(path, record["sha256"])


def inputs(path, region):
    root = Path(path)
    master = read(root / "MASTER_DATA_MANIFEST.json")
    runtime = read(asset(root, master["runtime_receipt"]))
    config = read(asset(root, master["config"]))
    need(runtime["region_sha256"] == master["region_sha256"], "Regional geometry mismatch")
    need(runtime["source_contract_sha256"] == master["source_contract_sha256"], "Field order mismatch")
    need(int(master["region_id"]) == region, "Unexpected regional index")
    return master, runtime, config


@lru_cache(1)
def models():
    return read(ROOT / "models.json")


def booster(month, region, name):
    import lightgbm

    key = f"{month:02}/R{region:02}/{name}"
    rec = models()[key]
    raw = gzip.decompress((ROOT / "weights" / (key + ".txt.gz")).read_bytes())
    need(sha256(raw).hexdigest() == rec["sha256"], "Unexpected fitted model " + key)
    return lightgbm.Booster(model_str=raw.decode("utf-8"))
