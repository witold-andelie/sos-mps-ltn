"""Shared helpers: seeding, device, logging, memory, JSON."""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Hard limits from the brief.
GPU_MEM_LIMIT_BYTES = int(1.5 * 1024**3)
HOST_RAM_LIMIT_BYTES = int(2.0 * 1024**3)
N_THREADS = 4


class Tee:
    """Duplicate stdout (and stderr) to a log file."""

    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "w", encoding="utf-8")
        self._stdout = sys.stdout
        self._stderr = sys.stderr
        sys.stdout = self
        sys.stderr = self

    def write(self, data: str) -> int:
        self._stdout.write(data)
        self._file.write(data)
        self._file.flush()
        return len(data)

    def flush(self) -> None:
        self._stdout.flush()
        self._file.flush()

    def close(self) -> None:
        sys.stdout = self._stdout
        sys.stderr = self._stderr
        self._file.close()

    def __enter__(self) -> "Tee":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def set_threads() -> None:
    torch.set_num_threads(N_THREADS)
    os.environ.setdefault("OMP_NUM_THREADS", str(N_THREADS))
    os.environ.setdefault("MKL_NUM_THREADS", str(N_THREADS))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_device() -> torch.device:
    set_threads()
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        frac = min(0.99, GPU_MEM_LIMIT_BYTES / float(total))
        torch.cuda.set_per_process_memory_fraction(frac, 0)
        print(
            f"CUDA device: {torch.cuda.get_device_name(0)}  "
            f"total={total/1024**3:.2f} GiB  fraction={frac:.4f} "
            f"(cap {GPU_MEM_LIMIT_BYTES/1024**3:.2f} GiB)"
        )
        return torch.device("cuda")
    print("CUDA not available; using CPU")
    return torch.device("cpu")


def _process_memory_counters():
    """Working set and peak working set in bytes, or (0, 0) on failure."""
    import ctypes
    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    GetCurrentProcess = ctypes.windll.kernel32.GetCurrentProcess
    GetCurrentProcess.restype = ctypes.c_void_p
    GetProcessMemoryInfo = ctypes.windll.psapi.GetProcessMemoryInfo
    GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    GetProcessMemoryInfo.restype = wintypes.BOOL
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    ok = GetProcessMemoryInfo(GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    if not ok:
        return 0, 0
    return int(pmc.WorkingSetSize), int(pmc.PeakWorkingSetSize)


def rss_bytes() -> int:
    return _process_memory_counters()[0]


def peak_rss_bytes() -> int:
    return _process_memory_counters()[1]


def print_resource_end() -> dict:
    gpu_max = 0
    if torch.cuda.is_available():
        gpu_max = int(torch.cuda.max_memory_allocated())
        print(f"torch.cuda.max_memory_allocated() = {gpu_max} "
              f"({gpu_max/1024**3:.4f} GiB)")
    else:
        print("torch.cuda.max_memory_allocated() = 0 (no CUDA)")
    rss = rss_bytes()
    peak = peak_rss_bytes()
    print(f"host RSS = {rss} ({rss/1024**3:.4f} GiB)  "
          f"peak working set = {peak} ({peak/1024**3:.4f} GiB)")
    if gpu_max > GPU_MEM_LIMIT_BYTES:
        print("WARNING: GPU memory exceeded 1.5 GiB cap")
    if peak > HOST_RAM_LIMIT_BYTES:
        print("WARNING: host RAM peak exceeded 2 GiB cap")
    return {"gpu_max_allocated": gpu_max, "rss_bytes": rss, "peak_rss_bytes": peak}


def save_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class WallClock:
    def __init__(self, max_seconds: float = 28 * 60):
        self.t0 = time.perf_counter()
        self.max_seconds = max_seconds

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def remaining(self) -> float:
        return self.max_seconds - self.elapsed()

    def expired(self) -> bool:
        return self.elapsed() >= self.max_seconds
