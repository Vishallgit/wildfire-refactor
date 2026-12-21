"""Apply released September–November selectors in an isolated monthly process.

The stored release manifest identifies each selector, fitted auxiliary model
and historical feature matrix. Historical comparisons use reference hashes
only after the selector has returned its own IDs.
"""

from contextlib import contextmanager, redirect_stdout
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


MANIFESTS = {
    9: "17d58bd304c56c8c925e5a09828ec1ccd85aa4572a597c876e0932b06aad5d41",
    10: "c07d3c6301e69e298f9ba291470a6994093e569ab9314a3b55a4b3ea78bd828c",
    11: "10e2af05d12dde47574074f524eca1c6f6a09e352efc795d7ed61f5d7346d5d9",
}
GEO_SHA = "311f6f0bd8b0361eddfe72ea29f130f929b2182a09d1ca4a3e7e8185ad34a513"


def _verified(path, expected):
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(4194304), b""):
            h.update(data)
    if h.hexdigest() != expected:
        raise ValueError(f"Changed policy asset {path.name}")
    return path


def _release(root, month):
    manifest = json.loads(_verified(root / "FILE_MANIFEST.json", MANIFESTS[month]).read_bytes())
    for key, info in manifest.items():
        if (key.endswith(".py") or key in ("POLICY_MASTER_REGISTRY.json",
                                            "stages/union/INPUT_MANIFEST.json")):
            _verified(root / key, info["sha256"])
    docs = json.loads((root / "POLICY_MASTER_REGISTRY.json").read_bytes())
    if [d["region"] for d in docs] != list(range(1, 33 if month == 11 else 29)):
        raise ValueError("Unexpected policy registry order")
    return manifest, docs


def _caps(month, year, docs, settings):
    if year in range(2021, 2026):
        if settings:
            raise ValueError("For historical replay use saved annual settings without overrides")
        return {}
    if year < 2026 or settings.get("year") != year or settings.get("month") != month:
        raise ValueError("Supply the cap approval for this year and month")
    if not isinstance(settings.get("approval_reference"), str) or not settings["approval_reference"].strip():
        raise ValueError("Missing annual approval reference")
    if month in (10, 11) and settings.get("as_of_reviewed") is not True:
        raise ValueError("Review source vintages for the issue date")
    if month == 10 and (settings.get("authorize_region28") is not True or
                        settings.get("auxiliary_model_key") != 2025):
        raise ValueError("October needs authorization for region 28 and the 2025 auxiliary models")
    if month == 11 and settings.get("apply_historical_rules") is not True:
        raise ValueError("November needs approval to reuse its historical rules")
    expected = {str(doc["region"]) for doc in docs if doc["future_cap_review"]}
    caps = settings.get("cap_percent")
    if not isinstance(caps, dict) or set(caps) != expected:
        raise ValueError(f"Supply annual caps only for regions {sorted(expected, key=int)}")
    for label, pct in caps.items():
        if (type(pct) not in ((int, float) if month == 9 else (int,))
                or not 0 <= pct <= 100 or (month == 11 and pct == 0)
                or (month == 9 and round(pct, 2) != pct)):
            raise ValueError(f"Invalid annual cap for region {label}")
    return caps


@contextmanager
def _geometry(root, month, manifest):
    """Resolve only the release's old reference/geodesic.py to its verified packaged copy."""
    if month == 11:
        yield
        return
    key, = [k for k in manifest if k.startswith("shared/") and k.endswith("/reference/geodesic.py")]
    local = _verified(root / key, GEO_SHA)
    old = Path("/") / Path(key).relative_to("shared")
    from unittest.mock import patch
    import package
    original_check = package.check
    original_spec = importlib.util.spec_from_file_location

    def check(path, rec):
        return original_check(local if Path(path) == old else path, rec)

    def spec(name, location=None, **kwargs):
        return original_spec(name, local if location and Path(location) == old else location, **kwargs)

    with patch.object(package, "check", check), patch.object(importlib.util, "spec_from_file_location", spec):
        yield


def _id_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def _historical_november(engine, root, run, year, docs, pins, manifest):
    """Reapply the approved filter to the exact annual candidate predictors."""
    import issue_features
    issue_features.guard(year)
    original, policy = {}, {}
    for doc in docs:
        r = doc["region"]
        ids, _, mean, order, _ = issue_features.arrays(run, r, year, pins[r])
        original[r] = ids[order[:int(np.floor(mean + 0.5))]]
        pool = ids[order[:int(np.ceil(doc["multiplier"] * mean))]]
        key = f"{doc['path']}/pool_{year}.npz"
        with np.load(_verified(root / key, manifest[key]["sha256"]), allow_pickle=False) as src:
            np.testing.assert_array_equal(pool, src["ids"])
            features = dict(zip(src["names"].tolist(), src["X"], strict=True)) if "X" in src else {}
        policy[r], _ = engine.apply(doc, year, pool, features, engine.cap_for(doc, year, {}))
    return original, policy


def _october_region(root, run, year, region, pin, pct, nearby):
    """Each October implementation imports different modules under identical names."""
    if year > 2025:
        import issue_policy
        return issue_policy.process(year, region, run, pin, pct, nearby)[1]
    from predict_region import outcome_guard
    outcome_guard()
    folder = root / "policies" / f"R{region:02}"
    sys.path.insert(0, str(folder))
    import select_alerts
    if region != 28:
        return select_alerts.select(year)
    import runtime
    locked = json.loads((folder / "locked.json").read_bytes())
    if runtime.inputs() != locked["inputs"]:
        raise ValueError("October region 28 inputs changed")
    data, design = runtime.design(year, runtime.graph())
    ids = data["ids"][data["pool"]]
    if _id_hash(ids) != locked["original"][str(year)]:
        raise ValueError("October region 28 candidate order changed")
    return ids[runtime.execute(data, design, locked["recipe"])[-1]]


def _october(engine, root, run, year, docs, pins, caps):
    """Keep prior survivors and later original alerts as the regional context."""
    original, policy = {}, {}
    for doc in docs:
        r = doc["region"]
        ids, _, mean, order, _ = engine.arrays(run, r, year, pins[r])
        original[r] = ids[order[:int(np.floor(mean + 0.5))]]
    for doc in docs:
        r = doc["region"]
        nearby = np.unique(np.concatenate([policy[i] if i < r else original[i]
                                           for i in original if i != r]))
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), str(root), str(run),
               str(year), str(r), pins[r], str(engine.cap_for(doc, year, caps))]
        result = subprocess.run(cmd, input=nearby.astype("<i8").tobytes(),
                                stdout=subprocess.PIPE, check=True)
        policy[r] = np.frombuffer(result.stdout, dtype="<i8").copy()
    return original, policy


def select(root, run, month, year, pins, settings):
    """Return both sets of unsorted-by-ID alerts from the production monthly handoff."""
    root, run = Path(root).resolve(), Path(run).resolve()
    if not __debug__ or month not in MANIFESTS:
        raise ValueError("Run September to November with Python assertions enabled")
    manifest, docs = _release(root, month)
    regions = [d["region"] for d in docs]
    if set(pins) != set(regions):
        raise ValueError("A frozen forecast is required for every region")
    caps = _caps(month, year, docs, settings)
    historical = year <= 2025
    if historical:
        refs = json.loads((root / "stages/union/INPUT_MANIFEST.json").read_bytes())
        rows = {v["region"]: v for v in refs if v["year"] == year}
        for r in regions:
            if rows[r]["frozen_forecast_sha256"] != pins[r]:
                raise ValueError(f"Historical forecast mismatch for region {r}")
    sys.path.insert(0, str(root))
    with _geometry(root, month, manifest):
        engine = importlib.import_module("issue_policy")
        if Path(engine.ROOT).resolve() != root:
            raise ValueError("Run each monthly release in a fresh process")
        for doc in docs:
            engine.cap_for(doc, year, caps)
        if month == 9:
            a, b, _ = engine.execute(run, year, pins, caps, historical=historical)
        elif month == 10:
            a, b = _october(engine, root, run, year, docs, pins, caps)
        elif historical:
            a, b = _historical_november(engine, root, run, year, docs, pins, manifest)
        else:
            a, b, _ = engine.execute(run, year, pins, caps)
    if historical:
        model_key = "model_ids_sha256" if month == 11 else "ranked_model_ids_sha256"
        for r in regions:
            if (_id_hash(a[r]) != rows[r][model_key] or
                    _id_hash(b[r]) != rows[r]["policy_ids_sha256"]):
                raise ValueError(f"Historical alert IDs differ in region {r}")
    return {str(r): (a[r], b[r]) for r in regions}


if __name__ == "__main__":
    # Private subprocess target for the otherwise conflicting October import trees.
    _, base, run_path, year_text, index, digest, cap = sys.argv
    release = Path(base)
    data = json.loads(_verified(release / "FILE_MANIFEST.json", MANIFESTS[10]).read_bytes())
    sys.path.insert(0, str(release))
    with redirect_stdout(sys.stderr), _geometry(release, 10, data):
        alerts = _october_region(release, Path(run_path), int(year_text), int(index), digest,
                                 int(cap), np.frombuffer(sys.stdin.buffer.read(), dtype="<i8"))
    sys.stdout.buffer.write(np.asarray(alerts, dtype="<i8").tobytes())
