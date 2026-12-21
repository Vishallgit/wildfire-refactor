"""Identify the exact Step 5 files used by a preprocessing or model run."""

from hashlib import sha256


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def feature_files(manifest, workflow):
    """Use the validated register for paths, never keys from a checksum table."""
    if workflow not in ("activity", "spatial", "both"):
        raise ValueError("Unknown feature workflow")
    if workflow != "spatial":
        yield "activity/numeric.csv.gz"
        yield "activity/categories.jsonl"
    if workflow != "activity":
        for field in manifest["fields"]:
            yield f"features/{field['name']}.nc"


def file_state(root, manifest, workflow):
    """Detect changes during a long fit without a second scan of the entire store."""
    result = {}
    for name in feature_files(manifest, workflow):
        info = (root / name).stat()
        result[name] = (info.st_size, info.st_mtime_ns)
    return result


def feature_hashes(root, manifest, workflow, *, fitted=None):
    """Read each selected file once and check any available independent records."""
    recorded = manifest.get("feature_sha256")
    if "feature_sha256" in manifest and not isinstance(recorded, dict):
        raise ValueError("Invalid Step 5 feature checksums")
    result = {}
    for name in feature_files(manifest, workflow):
        value = digest(root / name)
        if recorded is not None and recorded.get(name) != value:
            raise ValueError(f"Step 5 checksum mismatch for {name}. Restore the original extraction")
        if fitted is not None and fitted.get(name) != value:
            raise ValueError(f"Step 6 checksum mismatch for {name}. Restore the original files or refit")
        result[name] = value
    return result
