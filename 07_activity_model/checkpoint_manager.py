"""Atomic records and CPU checkpoints for a single regional activity run."""

import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def fingerprint(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")).hexdigest()


def tensor_hash(model):
    """Fingerprint state in registration order, including the parameter names."""
    stream = sha256()
    for name, value in model.state_dict().items():
        stream.update(name.encode("utf-8"))
        stream.update(value.detach().cpu().contiguous().numpy().tobytes())
    return stream.hexdigest()


def _replace(path, write, *, binary=False):
    """Keep the previous completed checkpoint available until the new one is flushed."""
    options = dict(mode="wb") if binary else dict(mode="w", newline="", encoding="utf-8")
    tmp = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False, **options)
    try:
        with tmp:
            write(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def save_json(path, data):
    def write(stream):
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    _replace(path, write)


def save_rows(path, rows):
    def write(stream):
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _replace(path, write)


def save_checkpoint(path, state):
    _replace(path, lambda stream: torch.save(state, stream), binary=True)


def load_checkpoint(path, identity):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("identity") != identity:
        raise ValueError(f"Checkpoint does not match this run, region or training data: {path}")
    return state
