from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    if target.exists() and not target.is_dir():
        raise NotADirectoryError(f"Path exists but is not a directory: {target}")
    target.mkdir(parents=True, exist_ok=True)
    return target


def temp_path_for(path: str | Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    return Path(tmp)


def _replace_temp(tmp: Path, target: Path) -> None:
    if target.exists() and target.is_dir():
        tmp.unlink(missing_ok=True)
        raise IsADirectoryError(f"Refusing to overwrite directory: {target}")
    os.replace(tmp, target)


def atomic_write_json(path: str | Path, obj: Any) -> Path:
    target = Path(path)
    tmp = temp_path_for(target)
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.write("\n")
        _replace_temp(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


def atomic_write_csv(df: pd.DataFrame, path: str | Path) -> Path:
    target = Path(path)
    tmp = temp_path_for(target)
    try:
        df.to_csv(tmp, index=False)
        _replace_temp(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


def atomic_save_npy(path: str | Path, arr: np.ndarray) -> Path:
    target = Path(path)
    tmp = temp_path_for(target)
    try:
        with tmp.open("wb") as f:
            np.save(f, arr, allow_pickle=False)
        _replace_temp(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


def atomic_save_npz(path: str | Path, **arrays: np.ndarray) -> Path:
    target = Path(path)
    tmp = temp_path_for(target)
    try:
        with tmp.open("wb") as f:
            np.savez(f, **arrays)
        _replace_temp(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


def file_exists(path: str | Path) -> bool:
    return Path(path).exists()


def file_size_bytes(path: str | Path) -> int | None:
    target = Path(path)
    try:
        return target.stat().st_size if target.exists() and target.is_file() else None
    except OSError:
        return None


def safe_symlink_or_copy(src: str | Path, dst: str | Path) -> str:
    source = Path(src)
    target = Path(dst)
    if not source.exists():
        raise FileNotFoundError(f"Source does not exist: {source}")
    if target.exists() or target.is_symlink():
        if target.is_dir() and not target.is_symlink():
            raise IsADirectoryError(f"Refusing to overwrite directory: {target}")
        target.unlink()
    ensure_dir(target.parent)
    try:
        target.symlink_to(source)
        return "symlink"
    except OSError:
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)
        return "copy"


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def read_csv_if_exists(path: str | Path) -> pd.DataFrame | None:
    target = Path(path)
    if not target.exists():
        return None
    return pd.read_csv(target)


def list_existing(paths: Iterable[str | Path]) -> list[Path]:
    return [Path(p) for p in paths if Path(p).exists()]
