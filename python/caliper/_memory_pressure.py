"""Cross-platform OS memory-pressure sampling and cache-shrinking registry.

Platform sources:
- macOS: ``sysctlbyname("kern.memorystatus_vm_pressure_level")`` via ``ctypes``.
  Measured on Apple Silicon macOS at 2.1 us (2,108 ns) per read with no child
  process, compared with 2.29 ms (2,292,250 ns, 1,087x slower) for spawning
  ``/usr/bin/memory_pressure`` and parsing English text.
- Linux: PSI ``/proc/pressure/memory`` and cgroup v2 ``memory.events``.
- Windows: ``CreateMemoryResourceNotification(LowMemoryResourceNotification)``
  polled via ``QueryMemoryResourceNotification``.

Importing this module does not import ``torch``, GLFW, AppKit, or Metal.
"""
from __future__ import annotations

import ctypes
from enum import IntEnum
from functools import lru_cache
import itertools
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Callable

from ._env_gen import CALIPER_MEMORY_PRESSURE_OVERRIDE

__all__ = [
    "PressureLevel",
    "parse_pressure_level",
    "read_pressure_override",
    "parse_macos_vm_pressure_level",
    "macos_vm_pressure_level",
    "parse_linux_psi_metrics",
    "parse_linux_psi_memory",
    "parse_cgroup_memory_events",
    "LinuxPressureTracker",
    "WindowsPressureTracker",
    "register_warning_handler",
    "shrink_caches_for_pressure",
    "shrink_count",
    "read_pressure",
    "sample_pressure",
    "current_pressure",
]

ENV_PRESSURE_OVERRIDE = CALIPER_MEMORY_PRESSURE_OVERRIDE

# XNU <sys/kern_memorystatus.h> VM pressure levels.
_XNU_VM_PRESSURE_NORMAL = 1
_XNU_VM_PRESSURE_WARNING = 2
_XNU_VM_PRESSURE_CRITICAL = 4

# Minimum seconds between automatic shrinks when real OS pressure stays elevated.
_SHRINK_MIN_INTERVAL_S = 1.0


class PressureLevel(IntEnum):
    """Cross-platform memory-pressure severity."""

    NORMAL = 0
    WARNING = 1
    CRITICAL = 2

    @property
    def label(self) -> str:
        return _LEVEL_LABELS[self]


_LEVEL_LABELS: dict[PressureLevel, str] = {
    PressureLevel.NORMAL: "normal",
    PressureLevel.WARNING: "warning",
    PressureLevel.CRITICAL: "critical",
}
_LABEL_TO_LEVEL: dict[str, PressureLevel] = {v: k for k, v in _LEVEL_LABELS.items()}


def parse_pressure_level(value: PressureLevel | str) -> PressureLevel:
    """Convert a ``PressureLevel`` or ``'normal'|'warning'|'critical'`` string."""
    if isinstance(value, PressureLevel):
        return value
    if isinstance(value, str):
        key = value.strip().lower()
        level = _LABEL_TO_LEVEL.get(key)
        if level is not None:
            return level
    raise ValueError(f"invalid memory pressure level: {value!r}")


def read_pressure_override() -> PressureLevel | None:
    """Return ``CALIPER_MEMORY_PRESSURE_OVERRIDE`` if set and valid, else ``None``."""
    raw = os.environ.get(ENV_PRESSURE_OVERRIDE)
    if raw is None or not raw.strip():
        return None
    try:
        return parse_pressure_level(raw)
    except ValueError:
        print(
            f"[pressure] ignoring invalid {ENV_PRESSURE_OVERRIDE}={raw!r}",
            file=sys.stderr,
            flush=True,
        )
        return None


# ---------------------------------------------------------------------------
# macOS: XNU kern.memorystatus_vm_pressure_level
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _darwin_sysctlbyname():
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    return ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_size_t,
    )(("sysctlbyname", lib))


def parse_macos_vm_pressure_level(raw: int) -> PressureLevel:
    """Map an XNU ``kern.memorystatus_vm_pressure_level`` integer to ``PressureLevel``."""
    if raw >= _XNU_VM_PRESSURE_CRITICAL:
        return PressureLevel.CRITICAL
    if raw >= _XNU_VM_PRESSURE_WARNING:
        return PressureLevel.WARNING
    return PressureLevel.NORMAL


def macos_vm_pressure_level() -> PressureLevel:
    """Read XNU's dispatch memory-pressure level via ``sysctlbyname``."""
    if sys.platform != "darwin":
        return PressureLevel.NORMAL
    try:
        sysctlbyname = _darwin_sysctlbyname()
        value = ctypes.c_int(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        rc = sysctlbyname(
            b"kern.memorystatus_vm_pressure_level",
            ctypes.byref(value),
            ctypes.byref(size),
            None,
            0,
        )
        if rc == 0:
            return parse_macos_vm_pressure_level(int(value.value))
    except (OSError, AttributeError):
        pass
    return PressureLevel.NORMAL


# ---------------------------------------------------------------------------
# Linux: PSI /proc/pressure/memory and cgroup v2 memory.events
# ---------------------------------------------------------------------------
# systemd-oomd v255 uses PSI full avg10 > 60% for at least 30 monotonic seconds.
# https://www.freedesktop.org/software/systemd/man/255/oomd.conf.html
# https://github.com/systemd/systemd/blob/v255/src/oom/oomd-util.c#L66-L100
# https://github.com/systemd/systemd/blob/v255/src/oom/oomd-util.c#L549
# https://github.com/systemd/systemd/blob/v255/src/oom/oomd-util.c#L579
# Keep the start time across delayed observations above the limit.
_PSI_FULL_LIMIT = 60.0
_PSI_FULL_DURATION = 30.0
# The kernel computes avg10 as a moving average with a 10-second period.
_PSI_AVERAGE_WINDOW = 10.0
# Use the existing native Caliper poll interval for the in-process sampler.
_PSI_POLL_INTERVAL = 0.5


def _linux_counter(text: str) -> int | None:
    if not text.isascii() or not text.isdigit():
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    return value if value < (1 << 64) else None


def _linux_psi_percent(text: str) -> float | None:
    whole, dot, fraction = text.partition(".")
    if len(text) >= 64 or not text.isascii() or not whole.isdigit() or (dot and not fraction.isdigit()):
        return None
    value = float(text)
    return value if value <= 100.0 else None


def parse_linux_psi_metrics(text: str | None) -> dict[str, dict[str, float | int]]:
    """Parse ``/proc/pressure/memory`` lines into ``{'some': {...}, 'full': {...}}``."""
    metrics: dict[str, dict[str, float | int]] = {}
    if not isinstance(text, str):
        return metrics
    for line in text.splitlines():
        parts = line.strip().split()
        if not parts or parts[0] not in ("some", "full"):
            continue
        entry: dict[str, float | int] = {}
        for token in parts[1:]:
            key, _, raw_val = token.partition("=")
            if key == "total":
                value = _linux_counter(raw_val)
            elif key in ("avg10", "avg60", "avg300"):
                value = _linux_psi_percent(raw_val)
            else:
                continue
            if value is not None:
                entry[key] = value
            else:
                entry.pop(key, None)
        metrics[parts[0]] = entry
    return metrics


def parse_linux_psi_memory(text: str) -> PressureLevel:
    """Get the ``some`` warning from a single Linux PSI sample."""
    metrics = parse_linux_psi_metrics(text)
    some_avg10 = metrics.get("some", {}).get("avg10", 0.0)
    if some_avg10 > 0.0:
        return PressureLevel.WARNING
    return PressureLevel.NORMAL


def parse_cgroup_memory_events(text: str | None) -> dict[str, int]:
    """Parse Linux cgroup v2 ``memory.events`` key-value counters."""
    events: dict[str, int] = {}
    if not isinstance(text, str):
        return events
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        key, raw_val = parts
        count = _linux_counter(raw_val)
        if count is not None:
            events[key] = count
    return events


def _read_linux_psi_file() -> str | None:
    try:
        return Path("/proc/pressure/memory").read_text(encoding="ascii", errors="replace")
    except OSError:
        return None


def _read_linux_cgroup_events_file() -> tuple[str, str] | None:
    root = Path("/sys/fs/cgroup")
    candidates: list[Path] = []
    try:
        proc_cgroup = Path("/proc/self/cgroup").read_text(encoding="utf-8")
    except OSError:
        proc_cgroup = ""
    for line in proc_cgroup.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0":
            rel = parts[2].strip().lstrip("/")
            cur = root / rel if rel else root
            candidates.append(cur / "memory.events")
            break
    root_events = root / "memory.events"
    if root_events not in candidates:
        candidates.append(root_events)
    for path in candidates:
        try:
            return str(path), path.read_text(encoding="ascii", errors="replace")
        except OSError:
            continue
    return None


class LinuxPressureTracker:
    """Track sustained full PSI and separate cgroup v2 event increases."""

    def __init__(
        self,
        *,
        psi_reader: Callable[[], str | None] | None = None,
        events_reader: Callable[[], str | tuple[str, str] | None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        _poll_live: bool = False,
    ):
        self._psi_reader = _read_linux_psi_file if psi_reader is None else psi_reader
        self._events_reader = (
            _read_linux_cgroup_events_file if events_reader is None else events_reader
        )
        self._clock = clock
        self._poll_live = _poll_live
        self._polling = False
        self._lock = threading.Lock()
        self._full_since: float | None = None
        self._last_full: float | None = None
        self._last_full_total: int | None = None
        self._prev_some_total: int | None = None
        self._prev_events: dict[str, int] = {}
        self._events_source = ""

    def _update_full(self, full: dict[str, float | int]) -> bool:
        now = self._clock()
        last = self._last_full
        if (
            full.get("avg10", 0.0) <= _PSI_FULL_LIMIT
            or not math.isfinite(now)
            or now < 0.0
            or (last is not None and now < last)
        ):
            self._full_since = self._last_full = None
            self._last_full_total = None
            return False
        total = full.get("total")
        total = total if isinstance(total, int) else None
        # As in the native probe, use cumulative stall time to check a gap
        # longer than the avg10 period, even if the poller missed a sample.
        if last is not None and now - last > _PSI_AVERAGE_WINDOW:
            previous = self._last_full_total
            sustained = (
                total is not None and previous is not None and total >= previous
                and (total - previous) / 1e6 > (now - last) * _PSI_FULL_LIMIT / 100.0
            )
            if not sustained:
                self._full_since = None
        if self._full_since is None:
            self._full_since = now
        self._last_full = now
        self._last_full_total = total
        return now - self._full_since >= _PSI_FULL_DURATION

    def _poll_full(self) -> None:
        # Keep PSI observations near each other when foreground checks are sparse.
        # A background read must leave cgroup event deltas for foreground readers.
        while True:
            time.sleep(_PSI_POLL_INTERVAL)
            with self._lock:
                if self._full_since is not None:
                    metrics = parse_linux_psi_metrics(self._psi_reader())
                    self._update_full(metrics.get("full", {}))
                if self._full_since is None:
                    self._polling = False
                    return

    def sample(
        self,
        psi_text: str | None = None,
        events_text: str | None = None,
    ) -> PressureLevel:
        with self._lock:
            metrics = parse_linux_psi_metrics(self._psi_reader() if psi_text is None else psi_text)
            critical_psi = self._update_full(metrics.get("full", {}))
            if self._poll_live and self._full_since is not None and not self._polling:
                worker = threading.Thread(target=self._poll_full, daemon=True)
                self._polling = True
                try:
                    worker.start()
                except RuntimeError:
                    self._polling = False

            some = metrics.get("some", {})
            total = some.get("total")
            some_grew = False
            if isinstance(total, int):
                some_grew = self._prev_some_total is not None and total > self._prev_some_total
                self._prev_some_total = total

            event_sample = self._events_reader() if events_text is None else events_text
            if isinstance(event_sample, tuple):
                source, event_sample = event_sample
                if source != self._events_source:
                    self._events_source = source
                    self._prev_events.clear()
            events = parse_cgroup_memory_events(event_sample)
            grew = {key for key, value in events.items()
                    if key in self._prev_events and value > self._prev_events[key]}
            self._prev_events.update(events)

            if critical_psi or grew.intersection(("oom", "oom_kill", "max")):
                return PressureLevel.CRITICAL
            if "high" in grew or some_grew or some.get("avg10", 0.0) > 0.0:
                return PressureLevel.WARNING
            return PressureLevel.NORMAL


# ---------------------------------------------------------------------------
# Windows: CreateMemoryResourceNotification / QueryMemoryResourceNotification
# ---------------------------------------------------------------------------
class WindowsPressureTracker:
    """Stateful Windows low-memory notification tracker.

    Maps ``False`` to ``NORMAL``, the first ``True`` to ``WARNING``, consecutive
    ``True`` readings after the warning shrink to ``CRITICAL``, and a subsequent
    ``False`` back to ``NORMAL``.
    """

    def __init__(self, *, query_fn: Callable[[], bool] | None = None):
        self._query_fn = query_fn
        self._handle: int | None = None
        self._was_low = False

    def _ensure_handle(self) -> int | None:
        if self._handle is not None:
            return self._handle
        if sys.platform != "win32":
            return None
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return None
        try:
            k32 = windll.kernel32
            k32.CreateMemoryResourceNotification.argtypes = [ctypes.c_int]
            k32.CreateMemoryResourceNotification.restype = ctypes.c_void_p
            handle = k32.CreateMemoryResourceNotification(0)  # LowMemoryResourceNotification
            if handle:
                self._handle = int(handle)
        except (OSError, AttributeError):
            self._handle = None
        return self._handle

    def _query_os_low_memory(self) -> bool:
        handle = self._ensure_handle()
        if not handle:
            return False
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return False
        try:
            k32 = windll.kernel32
            k32.QueryMemoryResourceNotification.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
            ]
            k32.QueryMemoryResourceNotification.restype = ctypes.c_int
            state = ctypes.c_int(0)
            if k32.QueryMemoryResourceNotification(ctypes.c_void_p(handle), ctypes.byref(state)):
                return bool(state.value)
        except (OSError, AttributeError):
            pass
        return False

    def sample(self) -> PressureLevel:
        low = bool(self._query_fn()) if self._query_fn is not None else self._query_os_low_memory()
        if not low:
            self._was_low = False
            return PressureLevel.NORMAL
        if not self._was_low:
            self._was_low = True
            return PressureLevel.WARNING
        return PressureLevel.CRITICAL

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle and sys.platform == "win32":
            windll = getattr(ctypes, "windll", None)
            if windll is not None:
                try:
                    windll.kernel32.CloseHandle(ctypes.c_void_p(handle))
                except (OSError, AttributeError):
                    pass

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Callback registry and global sampler
# ---------------------------------------------------------------------------
_HANDLER_LOCK = threading.Lock()
_HANDLERS: dict[int, Callable[[], None]] = {}
_HANDLER_IDS = itertools.count(1)

_STATE_LOCK = threading.Lock()
_DEFAULT_LINUX_TRACKER: LinuxPressureTracker | None = None
_DEFAULT_WINDOWS_TRACKER: WindowsPressureTracker | None = None
_LAST_OS_LEVEL = PressureLevel.NORMAL
_LAST_OS_TIME = -float("inf")
_LAST_SHRINK_TIME = -float("inf")
_SHRINK_COUNT = 0


def _reset_linux_probe_after_fork() -> None:
    global _STATE_LOCK, _DEFAULT_LINUX_TRACKER, _LAST_OS_TIME, _LAST_SHRINK_TIME
    _STATE_LOCK = threading.Lock()
    _DEFAULT_LINUX_TRACKER = None
    _LAST_OS_TIME = _LAST_SHRINK_TIME = -float("inf")


if sys.platform.startswith("linux"):
    os.register_at_fork(after_in_child=_reset_linux_probe_after_fork)


def register_warning_handler(fn: Callable[[], None]) -> Callable[[], None]:
    """Register a zero-argument cache-shrinking callback and return an unregister function."""
    if not callable(fn):
        raise TypeError("warning handler must be callable")
    token = next(_HANDLER_IDS)
    with _HANDLER_LOCK:
        _HANDLERS[token] = fn

    def unregister() -> None:
        with _HANDLER_LOCK:
            _HANDLERS.pop(token, None)

    return unregister


def shrink_count() -> int:
    """Return the monotonic count of ``shrink_caches_for_pressure()`` invocations."""
    return _SHRINK_COUNT


def shrink_caches_for_pressure() -> None:
    """Run all registered warning handlers and empty initialized torch accelerator caches."""
    global _SHRINK_COUNT
    with _STATE_LOCK:
        _SHRINK_COUNT += 1
    with _HANDLER_LOCK:
        callbacks = list(_HANDLERS.values())
    for fn in callbacks:
        try:
            fn()
        except Exception:
            pass

    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        backends = getattr(torch_mod, "backends", None)
        mps_backend = getattr(backends, "mps", None)
        mps_mod = getattr(torch_mod, "mps", None)
        if mps_backend is not None and mps_mod is not None and mps_backend.is_available():
            is_init = getattr(mps_backend, "is_initialized", None)
            if is_init is None or is_init():
                empty_cache = getattr(mps_mod, "empty_cache", None)
                if callable(empty_cache):
                    empty_cache()
    except Exception:
        pass
    try:
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is not None and cuda_mod.is_available():
            is_init = getattr(cuda_mod, "is_initialized", None)
            if is_init is None or is_init():
                empty_cache = getattr(cuda_mod, "empty_cache", None)
                if callable(empty_cache):
                    empty_cache()
    except Exception:
        pass


def _read_os_pressure(tracker=None) -> PressureLevel:
    global _DEFAULT_LINUX_TRACKER, _DEFAULT_WINDOWS_TRACKER
    if tracker is not None:
        return parse_pressure_level(tracker.sample())
    if sys.platform == "darwin":
        return macos_vm_pressure_level()
    if sys.platform.startswith("linux"):
        if _DEFAULT_LINUX_TRACKER is None:
            _DEFAULT_LINUX_TRACKER = LinuxPressureTracker(_poll_live=True)
        return _DEFAULT_LINUX_TRACKER.sample()
    if sys.platform == "win32":
        if _DEFAULT_WINDOWS_TRACKER is None:
            _DEFAULT_WINDOWS_TRACKER = WindowsPressureTracker()
        return _DEFAULT_WINDOWS_TRACKER.sample()
    return PressureLevel.NORMAL


def read_pressure(*, tracker=None) -> PressureLevel:
    """Read current memory-pressure severity without invoking cache shrinkers."""
    override = read_pressure_override()
    if override is not None:
        return override
    if tracker is not None:
        return _read_os_pressure(tracker=tracker)
    with _STATE_LOCK:
        return _read_os_pressure()


def sample_pressure(*, tracker=None) -> PressureLevel:
    """Sample memory-pressure severity and shrink caches on ``WARNING`` or ``CRITICAL``."""
    global _LAST_OS_LEVEL, _LAST_OS_TIME, _LAST_SHRINK_TIME
    override = read_pressure_override()
    if override is not None:
        if override >= PressureLevel.WARNING:
            shrink_caches_for_pressure()
        return override

    if tracker is not None:
        level = _read_os_pressure(tracker=tracker)
        if level >= PressureLevel.WARNING:
            shrink_caches_for_pressure()
        return level

    should_shrink = False
    with _STATE_LOCK:
        level = _read_os_pressure()
        now = time.monotonic()
        prev_level = _LAST_OS_LEVEL
        _LAST_OS_LEVEL = level
        _LAST_OS_TIME = now
        if level >= PressureLevel.WARNING and (
            level > prev_level or (now - _LAST_SHRINK_TIME) >= _SHRINK_MIN_INTERVAL_S
        ):
            _LAST_SHRINK_TIME = now
            should_shrink = True
    if should_shrink:
        shrink_caches_for_pressure()
    return level


def current_pressure(*, max_age: float = 0.25) -> PressureLevel:
    """Fast cached pressure check for high-frequency snapshot rings.

    Honors ``CALIPER_MEMORY_PRESSURE_OVERRIDE`` immediately without polluting the
    cached OS probe state.
    """
    override = read_pressure_override()
    if override is not None:
        return override
    now = time.monotonic()
    with _STATE_LOCK:
        if max_age > 0.0 and (now - _LAST_OS_TIME) < max_age:
            return _LAST_OS_LEVEL
    return sample_pressure()
