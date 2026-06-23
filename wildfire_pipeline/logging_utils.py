from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Mapping, Any


def timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def banner(title: str, width: int = 112) -> str:
    text = f" {title.strip()} "
    if len(text) >= width:
        return text
    pad = width - len(text)
    left = pad // 2
    right = pad - left
    return "=" * left + text + "=" * right


def print_section(title: str) -> None:
    print("")
    print(banner(title))


def log_kv(mapping_or_pairs: Mapping[str, Any] | Iterable[tuple[str, Any]]) -> None:
    items = mapping_or_pairs.items() if isinstance(mapping_or_pairs, Mapping) else mapping_or_pairs
    for key, value in items:
        print(f"{key}: {value}")


def format_seconds(seconds: float | int | None) -> str:
    if seconds is None:
        return "n/a"
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {sec:.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes)}m {sec:.0f}s"


def format_bytes(num_bytes: int | float | None) -> str:
    if num_bytes is None:
        return "n/a"
    size = float(num_bytes)
    for unit in ["B", "KiB", "MiB", "GiB", "TiB", "PiB"]:
        if abs(size) < 1024 or unit == "PiB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{num_bytes} B"
