"""Machine-derived process and accelerator memory guards with OS pressure handling."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import json
import math
import os
import signal
import sys
import time

import torch

from .._machine_budget import (
    _cuda_device_capabilities,
    _cuda_device_ordinal,
    _linux_available_memory_bytes,
    interp_host_budget_bytes,
    interp_memory_budget_bytes,
)
from .. import _memory_pressure
from .._memory_pressure import (
    PressureLevel,
    parse_pressure_level,
    sample_pressure,
    shrink_caches_for_pressure,
)

try:
    import resource
except ImportError:
    resource = None


class CleanStop(RuntimeError):
    """A resource limit or signal requests a checkpoint and exit."""


@lru_cache(maxsize=1)
def _autorelease_functions():
    import ctypes
    library = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    push, pop = library.objc_autoreleasePoolPush, library.objc_autoreleasePoolPop
    push.argtypes, push.restype = [], ctypes.c_void_p
    pop.argtypes, pop.restype = [ctypes.c_void_p], None
    return push, pop


@contextmanager
def autorelease_scope(device):
    """Release temporary Objective-C objects after one MPS work unit."""
    if torch.device(device).type != "mps":
        yield
        return
    if sys.platform != "darwin":
        raise ValueError("MPS autorelease scopes require macOS")
    push, pop = _autorelease_functions()
    pool = push()
    try:
        yield
    finally:
        pop(pool)


@contextmanager
def mps_batch_pool_scope(device):
    """Drain per-batch Objective-C Metal allocations during multi-batch attribution."""
    if torch.device(device).type != "mps" or sys.platform != "darwin" or sys.getprofile() is not None:
        yield
        return
    push, pop = _autorelease_functions()
    pools: dict[int, object] = {}
    tracked = {
        "compute_batch",
        "compute_partial_influences",
        "cache_activations",
        "calculate_delta_hook",
        "_get_decoder_vectors",
    }

    def _profiler(frame, event, _arg):
        if event not in ("call", "return"):
            return
        fn = frame.f_code.co_name
        if fn not in tracked or "circuit_tracer/" not in frame.f_code.co_filename:
            return
        key = id(frame)
        if event == "call":
            pools[key] = push()
        elif key in pools:
            pop(pools.pop(key))
            if fn == "compute_batch" and torch.backends.mps.is_available():
                torch.mps.synchronize()

    sys.setprofile(_profiler)
    try:
        yield
    finally:
        sys.setprofile(None)
        for pool in reversed(list(pools.values())):
            pop(pool)


def resident_bytes():
    import psutil
    return int(psutil.Process().memory_info().rss)


def physical_footprint():
    """Read the macOS physical footprint, which includes unified device memory."""
    if sys.platform == "darwin":
        import ctypes

        class Usage(ctypes.Structure):
            _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
                (name, ctypes.c_uint64) for name in (
                    "user", "system", "idle", "interrupt", "pageins", "wired",
                    "resident", "physical", "start", "exit",
                )]

        usage = Usage()
        try:
            library = ctypes.CDLL("/usr/lib/libproc.dylib")
            library.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            library.proc_pid_rusage.restype = ctypes.c_int
            if library.proc_pid_rusage(os.getpid(), 0, ctypes.byref(usage)) == 0:
                return int(usage.physical)
        except (OSError, AttributeError):
            pass
    return None


def peak_resident_bytes():
    if resource:
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    import psutil
    info = psutil.Process().memory_info()
    return int(getattr(info, "peak_wset", info.rss))


def _coerce_pressure(value) -> PressureLevel:
    if isinstance(value, PressureLevel):
        return value
    if isinstance(value, str):
        return parse_pressure_level(value)
    if isinstance(value, int) and not isinstance(value, bool) and value in (0, 1, 2):
        return PressureLevel(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
        # Backward compatibility for existing unit test stubs passing a positive numeric value.
        return PressureLevel.NORMAL
    raise ValueError(f"invalid memory pressure value: {value!r}")


class MemoryGuard:
    """Enforce machine-derived memory budgets and OS memory-pressure reactions."""

    def __init__(self, limit_gb: float | None = None, device="cpu", *, interval=15,
                 pressure=None, resident=resident_bytes, footprint=physical_footprint,
                 peak=peak_resident_bytes, driver=None, cuda_memory=None,
                 ram_bytes: int | None = None, gpu_bytes: int | None = None,
                 clock=time.monotonic):
        if limit_gb is not None and (
            isinstance(limit_gb, bool)
            or not isinstance(limit_gb, (int, float))
            or not math.isfinite(limit_gb)
            or limit_gb <= 0
        ):
            raise ValueError("memory limit must be positive and finite")

        self.device = torch.device(device)
        self.interval = interval
        self.pressure = sample_pressure if pressure is None else pressure
        self.resident = resident
        self.footprint = footprint
        self.peak_reader = peak
        self.driver_reader = driver
        self.clock = clock
        self.cuda_memory_reader = None
        self._cuda_shared_physical_memory = False
        self.recommended_working_set_bytes: int | None = None
        self.mps_memory_fraction: float | None = None

        budget_gpu_bytes = gpu_bytes
        live_mps = False
        mps_recommended = 0
        cuda_total = 0

        if self.device.type == "mps":
            live_mps = torch.backends.mps.is_available()
            if not live_mps and (gpu_bytes is None or driver is None):
                raise ValueError("MPS is unavailable")
            mps_recommended = (
                int(gpu_bytes)
                if gpu_bytes is not None
                else (int(torch.mps.recommended_max_memory()) if live_mps else 0)
            )
            self.recommended_working_set_bytes = mps_recommended
        elif self.device.type == "cuda":
            live_cuda = torch.cuda.is_available()
            if not live_cuda and cuda_memory is None:
                raise ValueError("CUDA is unavailable")
            # Only a shared Linux pool keeps the ordinal of its decision.
            probe_device = self.device
            if sys.platform.startswith("linux") and self.device.index is None and live_cuda:
                ordinal = _cuda_device_ordinal(self.device)
                if ordinal is not None:
                    probe_device = torch.device("cuda", ordinal)
            self._cuda_shared_physical_memory = _cuda_device_capabilities(probe_device)[1]
            if self._cuda_shared_physical_memory:
                self.device = probe_device
            if cuda_memory is None:
                def _default_cuda_memory():
                    reserved = int(torch.cuda.memory_reserved(self.device))
                    if self._cuda_shared_physical_memory:
                        return reserved, None, None
                    reserved = max(reserved, int(torch.cuda.memory_allocated(self.device)))
                    free_dev, total_dev = torch.cuda.mem_get_info(self.device)
                    return reserved, int(free_dev), int(total_dev)

                self.cuda_memory_reader = _default_cuda_memory
            else:
                self.cuda_memory_reader = cuda_memory

            if not self._cuda_shared_physical_memory:
                if gpu_bytes is not None:
                    cuda_total = int(gpu_bytes)
                elif live_cuda:
                    cuda_total = int(torch.cuda.get_device_properties(self.device).total_memory)
                else:
                    cuda_total = int(self.cuda_memory_reader()[2])
                    budget_gpu_bytes = cuda_total

        if limit_gb is not None:
            self.limit = int(limit_gb * 1_000_000_000)
        else:
            self.limit = interp_memory_budget_bytes(
                self.device,
                ram_bytes=ram_bytes,
                gpu_bytes=budget_gpu_bytes,
                _cuda_shared_physical_memory=self._cuda_shared_physical_memory,
            )

        if self.device.type == "mps":
            if mps_recommended > 0:
                self.mps_memory_fraction = min(1.0, self.limit / mps_recommended)
                if live_mps:
                    torch.mps.set_per_process_memory_fraction(self.mps_memory_fraction)
            self.host_limit = self.limit
            self.device_limit = self.limit
        elif self.device.type == "cuda" and not self._cuda_shared_physical_memory:
            self.host_limit = interp_host_budget_bytes(ram_bytes) if limit_gb is None else self.limit
            self.device_limit = min(self.limit, cuda_total) if cuda_total > 0 else self.limit
        else:
            self.host_limit = self.limit
            self.device_limit = self.limit

        self.last = -float("inf")
        self._pressure_time = -float("inf")
        self._pressure_level: PressureLevel | None = None
        self.pressure_level: PressureLevel = PressureLevel.NORMAL
        self.warnings = 0
        self.peak = 0
        self.current = 0

    def check(self, stage, *, force=True):
        now = self.clock()
        if not force and now - self.last < self.interval:
            return self.current
        self.last = now

        rss = int(self.resident())
        footprint = self.footprint()
        cuda_reserved = None
        cuda_free = None

        if self.device.type == "cuda":
            reserved, free, total = self.cuda_memory_reader()
            cuda_reserved = int(reserved)
            driver = cuda_reserved
            if self._cuda_shared_physical_memory:
                self.current = process = rss + cuda_reserved
                measurement = "rss_plus_cuda_reserved"
            else:
                cuda_free = int(free)
                cuda_total = int(total)
                if cuda_total > 0:
                    self.device_limit = min(self.limit, cuda_total)
                process = footprint if footprint is not None else rss
                self.current = cuda_reserved
                measurement = "cuda_and_host_rss"
            self.peak = max(self.peak, self.current)
        else:
            driver = (
                int(self.driver_reader())
                if self.driver_reader
                else (int(torch.mps.driver_allocated_memory()) if self.device.type == "mps" else 0)
            )
            process = footprint if footprint is not None else rss + driver
            self.current = max(process, rss, driver)
            self.peak = max(self.peak, self.current, int(self.peak_reader()))
            measurement = "physical_footprint" if footprint is not None else "rss_plus_driver_fallback"

        need_pressure = (
            self._pressure_level is None
            or self._pressure_level >= PressureLevel.WARNING
            or now - self._pressure_time >= self.interval
        )
        if need_pressure:
            before_shrink = _memory_pressure.shrink_count()
            level = _coerce_pressure(self.pressure())
            self._pressure_level = level
            self._pressure_time = now
            self.pressure_level = level
            if level == PressureLevel.WARNING:
                self.warnings += 1
                if _memory_pressure.shrink_count() == before_shrink:
                    shrink_caches_for_pressure()
            elif level >= PressureLevel.CRITICAL:
                if _memory_pressure.shrink_count() == before_shrink:
                    shrink_caches_for_pressure()
        else:
            level = self._pressure_level

        record = {
            "stage": stage,
            "process_bytes": process,
            "rss_bytes": rss,
            "physical_footprint_bytes": footprint,
            "peak_memory_bytes": self.peak,
            "driver_bytes": driver,
            "memory_limit_bytes": self.limit,
            "pressure_level": level.label,
            "measurement": measurement,
        }
        if self.device.type == "cuda":
            record["cuda_reserved_bytes"] = cuda_reserved
            if not self._cuda_shared_physical_memory:
                record["host_memory_limit_bytes"] = self.host_limit
                record["device_memory_limit_bytes"] = self.device_limit
                record["cuda_free_bytes"] = cuda_free
        print(json.dumps(record), file=sys.stderr, flush=True)

        if self._cuda_shared_physical_memory:
            if self.current > self.limit:
                raise CleanStop("process and CUDA allocations exceed the shared memory budget")
        elif self.device.type == "cuda":
            if cuda_reserved > self.device_limit:
                raise CleanStop("CUDA allocation exceeds the device memory budget")
            if rss > self.host_limit:
                raise CleanStop("process allocation exceeds host memory budget")
        elif self.peak > self.limit:
            raise CleanStop("process or MPS allocation exceeds the memory limit")

        if level >= PressureLevel.CRITICAL:
            raise CleanStop("critical system memory pressure: stopping job cleanly")
        return self.current

    def reserve(self, stage, size):
        self.check(stage)
        budget = self.device_limit if self.device.type == "cuda" else self.limit
        requested = int(size)
        if self.current + requested > budget:
            raise CleanStop(f"{stage} exceeds the process memory limit")
        self._check_shared_memory_room(stage, requested)

    def _check_shared_memory_room(self, stage, requested):
        if self._cuda_shared_physical_memory and requested > 0:
            available = _linux_available_memory_bytes()
            if available is not None and requested > available:
                raise CleanStop(f"{stage} exceeds available shared memory")


class BudgetMemory:
    """Narrower budget wrapper around an existing ``MemoryGuard``."""

    def __init__(self, guard: MemoryGuard, limit_gb: float, *, extra: MemoryGuard | None = None):
        if (isinstance(limit_gb, bool) or not isinstance(limit_gb, (int, float))
                or not math.isfinite(limit_gb) or limit_gb <= 0):
            raise ValueError("budget limit must be positive and finite")
        self._guard = guard
        self.extra = extra
        self.limit = min(int(limit_gb * 1_000_000_000), guard.limit)
        self.device = guard.device

    @property
    def peak(self) -> int:
        return max(self._guard.peak, getattr(self.extra, "peak", 0))

    @property
    def current(self) -> int:
        return max(self._guard.current, getattr(self.extra, "current", 0))

    def check(self, stage, *, force=True):
        val = self._guard.check(stage, force=force)
        if self.extra is not None:
            self.extra.check(stage, force=force)
        if self.peak > self.limit:
            raise CleanStop("allocation exceeds the scoped memory budget")
        return val

    def reserve(self, stage, size):
        self.check(stage)
        requested = int(size)
        if self.current + requested > self.limit:
            raise CleanStop(f"{stage} exceeds the scoped memory budget")
        self._guard._check_shared_memory_room(stage, requested)
        if self.extra is not None:
            self.extra._check_shared_memory_room(stage, requested)


class StopControl:
    """Signals set a flag for clean boundary termination."""

    def __init__(self):
        self.reason = None
        self.previous = {}

    def __enter__(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            self.previous[sig] = signal.getsignal(sig)
            signal.signal(sig, self._signal)
        return self

    def _signal(self, number, frame):
        self.reason = f"signal {number}"

    def check(self):
        if self.reason:
            raise CleanStop(self.reason)

    def __exit__(self, *_):
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)
