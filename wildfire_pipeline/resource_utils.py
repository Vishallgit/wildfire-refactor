from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Iterable

from wildfire_pipeline.logging_utils import format_bytes

try:
    import psutil
except Exception:  # pragma: no cover - fallback for lean environments.
    psutil = None


def cpu_count() -> int:
    return os.cpu_count() or 1


def parse_int_env(name: str, default: int, minimum: int = 1, maximum: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        value = int(default)
    else:
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    value = max(int(minimum), int(value))
    if maximum is not None:
        value = min(int(maximum), value)
    return value


def default_worker_count(kind: str = "cpu", cap: int | None = None) -> int:
    """Return a conservative worker default for Lambda rebuild scripts.

    The final rebuild uses both process-level parallelism and libraries that
    create their own thread pools. These defaults leave room for BLAS, NFS, and
    a single GPU training process while still using the larger Lambda machines.
    """
    n_cpu = cpu_count()
    if kind == "io":
        default = min(32, max(4, n_cpu // 2))
        env_name = "WILDFIRE_IO_WORKERS"
    elif kind == "torch":
        default = min(12, max(2, n_cpu // 4))
        env_name = "WILDFIRE_TORCH_WORKERS"
    else:
        default = min(24, max(2, n_cpu // 2))
        env_name = "WILDFIRE_NUM_WORKERS"
    return parse_int_env(env_name, default, minimum=1, maximum=cap)


def default_blas_threads() -> int:
    return parse_int_env("WILDFIRE_BLAS_THREADS", 1, minimum=1, maximum=max(1, cpu_count()))


def configure_runtime_environment(
    *,
    default_parallel_workers: int | None = None,
    default_io_workers: int | None = None,
    default_torch_workers: int | None = None,
    default_blas_thread_count: int | None = None,
) -> dict[str, str]:
    """Set process-wide environment defaults for fast, stable rebuilds.

    This is intentionally safe to call at process start before NumPy, sklearn,
    LightGBM, h5py, or torch do heavy work. Existing user-provided environment
    variables win over these defaults.
    """
    parallel_workers = int(default_parallel_workers or default_worker_count("cpu"))
    io_workers = int(default_io_workers or default_worker_count("io"))
    torch_workers = int(default_torch_workers or default_worker_count("torch"))
    blas_threads = int(default_blas_thread_count or default_blas_threads())

    defaults = {
        "PYTHONUNBUFFERED": "1",
        "HDF5_USE_FILE_LOCKING": "FALSE",
        "WILDFIRE_NUM_WORKERS": str(parallel_workers),
        "WILDFIRE_IO_WORKERS": str(io_workers),
        "WILDFIRE_TORCH_WORKERS": str(torch_workers),
        "WILDFIRE_BLAS_THREADS": str(blas_threads),
        "OMP_NUM_THREADS": str(blas_threads),
        "OPENBLAS_NUM_THREADS": str(blas_threads),
        "MKL_NUM_THREADS": str(blas_threads),
        "NUMEXPR_NUM_THREADS": str(blas_threads),
        "VECLIB_MAXIMUM_THREADS": str(blas_threads),
        "TOKENIZERS_PARALLELISM": "false",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
    return {key: os.environ[key] for key in defaults}

def dataloader_kwargs(torch: Any | None = None, *, shuffle: bool, batch_size: int, drop_last: bool = False) -> dict[str, Any]:
    workers = parse_int_env("WILDFIRE_TORCH_WORKERS", default_worker_count("torch"), minimum=0)
    cuda_available = bool(torch is not None and getattr(torch, "cuda", None) is not None and torch.cuda.is_available())
    kwargs: dict[str, Any] = {
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle),
        "drop_last": bool(drop_last),
        "num_workers": int(workers),
        "pin_memory": cuda_available,
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = parse_int_env("WILDFIRE_TORCH_PREFETCH_FACTOR", 2, minimum=1, maximum=8)
    return kwargs


def configure_torch_runtime(torch: Any, *, deterministic: bool = False) -> dict[str, Any]:
    torch_threads = parse_int_env("WILDFIRE_TORCH_CPU_THREADS", default_blas_threads(), minimum=1, maximum=max(1, cpu_count()))
    try:
        torch.set_num_threads(torch_threads)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(parse_int_env("WILDFIRE_TORCH_INTEROP_THREADS", 1, minimum=1, maximum=max(1, cpu_count())))
    except Exception:
        pass
    try:
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision(os.environ.get("WILDFIRE_TORCH_MATMUL_PRECISION", "high"))
    except Exception:
        pass
    cuda_available = bool(getattr(torch, "cuda", None) is not None and torch.cuda.is_available())
    if cuda_available:
        try:
            torch.backends.cudnn.benchmark = not deterministic
        except Exception:
            pass
        try:
            torch.backends.cudnn.deterministic = bool(deterministic)
        except Exception:
            pass
    return {
        "cuda_available": cuda_available,
        "torch_cpu_threads": torch_threads,
        "torch_workers": parse_int_env("WILDFIRE_TORCH_WORKERS", default_worker_count("torch"), minimum=0),
        "pin_memory": cuda_available,
        "cudnn_benchmark": bool(cuda_available and not deterministic),
    }


def memory_summary() -> dict[str, object]:
    if psutil is None:
        return {"available": None, "total": None, "percent": None, "source": "fallback"}
    vm = psutil.virtual_memory()
    return {
        "available": int(vm.available),
        "available_human": format_bytes(vm.available),
        "total": int(vm.total),
        "total_human": format_bytes(vm.total),
        "percent": float(vm.percent),
        "source": "psutil",
    }


def disk_usage_for(path: str | Path) -> dict[str, object]:
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return {
        "path": str(path),
        "probe_path": str(probe),
        "total": int(usage.total),
        "used": int(usage.used),
        "free": int(usage.free),
        "total_human": format_bytes(usage.total),
        "used_human": format_bytes(usage.used),
        "free_human": format_bytes(usage.free),
    }


def get_resource_snapshot(paths: Iterable[str | Path] | None = None) -> dict[str, object]:
    path_list = list(paths or [])
    return {
        "cpu_count": cpu_count(),
        "memory": memory_summary(),
        "disk": [disk_usage_for(p) for p in path_list],
    }


def print_resource_status(label: str, paths: Iterable[str | Path] | None = None) -> None:
    snap = get_resource_snapshot(paths)
    print(f"Resource Status: {label}")
    print(f"cpu_count: {snap['cpu_count']}")
    mem = snap["memory"]
    print(f"memory_total: {mem.get('total_human')}")
    print(f"memory_available: {mem.get('available_human')}")
    for disk in snap["disk"]:
        print(f"disk {disk['path']}: free={disk['free_human']} total={disk['total_human']}")
