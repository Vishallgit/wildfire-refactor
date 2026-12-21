"""Execute a single January–August selector in an isolated, trusted production environment."""

from contextlib import contextmanager
from hashlib import sha256
from importlib.machinery import SourceFileLoader
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np


# Each digest covers the ordered file names and content hashes of the selector,
# its release-specific helpers and the final policy index, independent of location.
_HELPERS = {
    1: ("release.py", "pipeline.py"),
    2: ("package.py",),
    3: ("package.py",),
    4: ("package.py", "policy_features.py", "run_april.py", "verify_history.py"),
    5: ("package.py", "issue_features.py", "profiles.py", "climate.py", "feature_math.py"),
    6: ("package.py", "apply_region.py", "policy_features.py", "policy_scores.py"),
    7: ("package.py", "apply_region.py", "features.py", "run_july.py"),
    8: ("package.py", "apply_region.py", "features.py", "run_august.py"),
}
_RELEASE = {
    1: "e5dd47572dd51d6f8e88de00f5c63cb22c7e03bc817cf21459a54770d202c09a",
    2: "fd329ced58addad3a4e6c9e15d3824a139d90887bcbbdffb74171516e6b754e1",
    3: "d16b4e304a5db163900f66bfe59767e51fb72739807b703c3a74f610bbe08579",
    4: "1c371c3015aec9a4e9f8654cd9ba3a4774d7b2222f9601e242962938222c519c",
    5: "191b6fd04b34a22cdbcbd60de909ad4d7141993e94c279bae51b55ba79e8a882",
    6: "818a20daf13906236b080fc75a9f7d5de448f46aa16a3dca4beeb90d0e8c7f81",
    7: "9a6441f8a8e47a7bee7adcd85f7eeca2d414fa2fc3de7648c4670afc4248192e",
    8: "b35c4e1379fc9530024e2e9d31f51b6c8fff1891901ebef1f63368a22e741720",
}
_GEO_SHA = "311f6f0bd8b0361eddfe72ea29f130f929b2182a09d1ca4a3e7e8185ad34a513"


def _verified_release(root, month):
    index = "policies/index.json" if month == 1 else "POLICY_INDEX.json"
    h = sha256()
    for name in (*_HELPERS[month], "regional.py", index):
        h.update(name.encode() + b"\0" + sha256((root / name).read_bytes()).digest())
    if h.hexdigest() != _RELEASE[month]:
        raise ValueError(f"Unexpected production selector or index for month {month}")
    return json.loads((root / index).read_bytes())


def _policy_folder(root, index, month, region, label):
    if month == 1:
        record = index["policy_releases"][label]
        folder = root / "policies" / "regions" / label
        expected = record["manifest_sha256"]
    else:
        record = index[str(region)]
        folder = root / record["package"]
        expected = record["manifest"]
        if month == 2 and not folder.exists():
            # The immutable release and its original publication have the same manifest.
            folder = Path(record["release"])
            if not folder.is_dir():
                relative = Path(*folder.parts[-3:])
                folder = root.parents[2] / relative
    name = "FILE_MANIFEST.json"
    if month == 4:
        name = "RELEASE_MANIFEST.json"
    if month == 6:
        name = "PUBLISHED_FILE_MANIFEST.json" if region == 1 else "MANIFEST.json"
    if sha256((folder / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Changed regional policy manifest for {month}/{label}")
    return folder


class _FebruaryRoot:
    """Resolve just the original selector's policies/Rnn lookup without server writes."""

    def __init__(self, remaining, folder):
        self.remaining, self.folder = remaining, folder

    def __truediv__(self, name):
        if name != self.remaining[0]:
            raise ValueError("Unexpected February policy path")
        return self.folder if len(self.remaining) == 1 else _FebruaryRoot(self.remaining[1:], self.folder)


def _geometry(root, settings):
    """Locate a byte-identical copy of the original geodesic distance library."""
    if "geodesic" in settings:
        candidates = [Path(settings["geodesic"]).expanduser().resolve()]
    else:
        models = root.parents[1] if root.parent.name == "January_Model_Production" else root.parents[3]
        candidates = [
            models / "January_Model_Production/20261124_v1/policies/regions/1/geodesic.py",
            models / "March_final_model/production_builds/MARCH_MODEL_C_PRODUCTION_V1/20261129_v1/policies/R02/geodesic.py",
            models / "August_final_model/releases/AUGUST_MODEL_C_PRODUCTION_V1/20261213_v1/policies/R27/geodesic.py",
            models / "December_final_model/releases/AC_MEAN_RANK_V1/implementation/reference/geodesic.py",
        ]
    for path in candidates:
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == _GEO_SHA:
            return path
    raise ValueError("Supply the verified production geodesic.py with the geodesic setting")


@contextmanager
def _relocated(root, folder, settings):
    """Resolve the same single geographic library inside nested release imports.

    This is scoped to a single private worker and the two trusted directories.
    Python imports outside those directories use their original loader.
    """
    import ast
    from unittest.mock import patch
    original = SourceFileLoader.get_code
    suffix = "/AC_MEAN_RANK_V1/implementation/reference/geodesic.py"

    def get_code(loader, name):
        path = Path(loader.path).resolve()
        if path.is_relative_to(root) or path.is_relative_to(folder):
            source = path.read_bytes()
            if suffix.encode() in source:
                tree = ast.parse(source, filename=str(path))
                for node in ast.walk(tree):
                    if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                            and node.value.endswith(suffix) and Path(node.value).is_absolute()):
                        node.value = str(_geometry(root, settings))
                return compile(tree, str(path), "exec")
        return original(loader, name)

    with patch.object(SourceFileLoader, "get_code", get_code):
        yield


def _load(root, name, settings):
    """Load a verified module within the scoped selector environment."""
    path = root / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def _forecast(run, month, year, region, label, pin):
    path = run / "pairs" / f"R{region:02}_{year}" / "C_PREDICTIONS_FROZEN.json"
    data = path.read_bytes()
    if sha256(data).hexdigest() != pin:
        raise ValueError(f"Changed frozen forecast for {month}/{label}/{year}")
    fr = json.loads(data)
    if (fr["year"] != year or fr["target_month"] != year * 100 + month
            or fr["region_id"] != region or fr["region_label"] != label
            or fr["outcomes_joined"] is not False):
        raise ValueError("Expected a pre-outcome forecast for the requested month, region and year")
    return fr


def _august(year, region, settings):
    os.environ.pop("AUGUST_R14_APPROVED", None)
    if region == 14 and year > 2025:
        decision = settings.get("august_r14")
        if (not isinstance(decision, dict) or decision.get("year") != year
                or decision.get("month") != 8 or decision.get("region") != 14
                or not str(decision.get("approval_reference") or "").strip()
                or (decision.get("multiplier"), decision.get("keep_percent"))
                not in {(30, 100), (1, 10), (1, 100), (20, 20)}):
            raise ValueError("Supply an approved annual august_r14 decision for this year")
        os.environ["AUGUST_R14_APPROVED"] = json.dumps(decision, allow_nan=False)


def select(root, run, month, year, region, label, pin, settings):
    """Run once per worker. The original engines install process-wide audit hooks."""
    if month not in _RELEASE or year < 2021 or (month != 1 and str(region) != label):
        raise ValueError("Invalid January–August selection")
    root, run = Path(root).resolve(), Path(run).resolve()
    fr = _forecast(run, month, year, region, label, pin)
    index = _verified_release(root, month)
    folder = _policy_folder(root, index, month, region, label)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    with _relocated(root, folder, settings):
        return _run(root, run, month, year, region, label, pin, settings, fr, folder)


def _run(root, run, month, year, region, label, pin, settings, fr, folder):
    regional = _load(root, "regional", settings)
    args = root, run, region, year, pin
    if month == 1:
        from pipeline import pair_freeze
        meta = {"region_id": label, "internal_index": region}
        if pair_freeze(root, run, meta, year) != fr:
            raise ValueError("January input changed during selection")
        result = regional.select(root, fr)
    elif month == 2:
        base = _FebruaryRoot(("policies", f"R{region:02}"), folder)
        result = regional.select(base, run, region, year, pin)
    elif month in (3, 4):
        regional.outcome_guard(run, year)
        result = regional.apply(*args)
    elif month == 5:
        mode = settings.get("may_mode", "issue")
        if mode == "replay" and year <= 2025:
            result = regional.run_one(*args)
        elif mode == "issue":
            with TemporaryDirectory(prefix="wildfire_may_") as temp:
                result = regional.run_one(*args, Path(temp) / "features")
        else:
            raise ValueError("Use may_mode issue for a new forecast or replay for 2021–2025")
    else:
        if month == 7:
            _load(root, "features", settings)
        if month == 8:
            _august(year, region, settings)
        engine = _load(root, "apply_region", settings)
        regional.outcome_guard(run, year)
        result = engine.apply(*args)
    out = []
    for branch in result:
        a = np.asarray(branch)
        if a.ndim != 1 or a.dtype.kind not in "iu" or len(np.unique(a)) != len(a) or (a < 0).any():
            raise ValueError("Expected unique regional integer block IDs")
        out.append(a.astype(np.int64, copy=False))
    if len(out) != 2:
        raise ValueError("Expected original and policy selections")
    return tuple(out)
