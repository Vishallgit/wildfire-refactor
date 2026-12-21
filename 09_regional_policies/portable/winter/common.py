"""Read-only helpers for final regional selectors."""

import lzma
from pathlib import Path

from selection import check_file, read
from selection import digest as sha

STORE = Path(__file__).resolve().parent


def need(ok, message):
    if not ok:
        raise ValueError(message)


def check(path, ref):
    return check_file(path, ref["sha256"] if isinstance(ref, dict) else ref)


def booster(folder, name):
    import lightgbm as lgb

    payload = lzma.decompress((folder / (name + ".xz")).read_bytes())
    return lgb.Booster(model_str=payload.decode("utf8"))


def receipt(master, month, year):
    from forecast_inputs import dates

    p = Path(master) / "MASTER_DATA_MANIFEST.json"
    rec = read(p)
    need(rec["status"] == "MASTER_DATA_READY", "Invalid policy inputs")
    return dict(
        source_identity=dict(path=str(p), sha256=sha(p)),
        region_sha256=rec["region_sha256"],
        fold=dict(forecast_sources=dates(month, year)),
    )
