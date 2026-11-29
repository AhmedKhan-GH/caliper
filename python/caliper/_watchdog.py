"""Silence-based progress watchdog shared across Caliper Python components.

Long operations are bounded by the time elapsed since their last observed
progress rather than by a fixed total wall-clock cap. The default silence
limit derives from Wire Protocol v3 heartbeat timing: ``PROTOCOL_HEARTBEAT_S``
(10 s, matching ``CALIPER_NET_PING_INTERVAL_MS``) and ``DEFAULT_SILENCE_S``
(30 s = 3 missed heartbeats, matching ``CALIPER_NET_IDLE_TIMEOUT_MS``).

Importing this module stays stdlib-only and never imports ``torch`` or any
native extension.
"""
from __future__ import annotations

import math
import os
import re
import sys
import threading
import time
from typing import Callable

from ._env_gen import CALIPER_WATCHDOG_SILENCE_MS

__all__ = [
    "PROTOCOL_HEARTBEAT_S",
    "DEFAULT_SILENCE_S",
    "parse_duration_s",
    "resolve_silence_s",
    "ProgressWatchdog",
]

# Wire Protocol v3 heartbeat period (CALIPER_NET_PING_INTERVAL_MS = 10000 ms).
PROTOCOL_HEARTBEAT_S: float = 10.0
# Three missed protocol heartbeats (CALIPER_NET_IDLE_TIMEOUT_MS = 30000 ms).
DEFAULT_SILENCE_S: float = 3.0 * PROTOCOL_HEARTBEAT_S

_DURATION_RE = re.compile(r"^\+?(\d+(?:\.\d+)?|\.\d+)\s*([a-zA-Z]*)$")
_DURATION_UNITS: dict[str, float] = {
    "ms": 1e-3,
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
}


def _parse_duration_s(text: str, *, default_unit: str = "s") -> float:
    if isinstance(text, bool) or not isinstance(text, str):
        raise ValueError(f"duration must be a positive string, got {text!r}")
    stripped = text.strip()
    if not stripped:
        raise ValueError("duration must not be empty")
    match = _DURATION_RE.match(stripped)
    if match is None:
        raise ValueError(f"invalid duration {text!r}")
    number_text, unit_text = match.group(1), match.group(2).lower()
    effective_unit = unit_text if unit_text else default_unit
    scale = _DURATION_UNITS.get(effective_unit)
    if scale is None:
        raise ValueError(f"unknown duration unit {match.group(2)!r} in {text!r}")
    value = float(number_text)
    seconds = value * scale
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError(f"duration must be positive and finite, got {text!r}")
    return seconds


def parse_duration_s(text: str) -> float:
    """Parse a positive finite duration string into seconds.

    Accepted suffixes (case-insensitive): ``ms``, ``s`` (default when bare),
    ``m``, and ``h``. Raises ``ValueError`` on zero, negative, non-finite, or
    malformed values.
    """
    return _parse_duration_s(text, default_unit="s")


def resolve_silence_s(
    env_var: str | None = None,
    default_s: float = DEFAULT_SILENCE_S,
) -> float:
    """Resolve a silence threshold in seconds from environment overrides.

    Checks ``env_var`` (if given) and then ``CALIPER_WATCHDOG_SILENCE_MS``.
    Bare numbers in ``*_MS`` variables are interpreted as milliseconds; bare
    numbers in ``*_S`` (or other) variables are interpreted as seconds.
    Explicit unit suffixes (``ms``, ``s``, ``m``, ``h``) always use their unit.
    Invalid values log a warning to ``sys.stderr`` and fall back to the next
    candidate or ``default_s``.
    """
    candidates: list[str] = []
    if env_var:
        candidates.append(env_var)
    if CALIPER_WATCHDOG_SILENCE_MS not in candidates:
        candidates.append(CALIPER_WATCHDOG_SILENCE_MS)

    for name in candidates:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            continue
        default_unit = "ms" if name.upper().endswith("_MS") else "s"
        try:
            return _parse_duration_s(raw, default_unit=default_unit)
        except ValueError as exc:
            print(
                f"[watchdog] ignoring invalid {name}={raw!r}: {exc}",
                file=sys.stderr,
                flush=True,
            )
    return float(default_s)


def _normalize_silence_s(silence_s: float | None) -> float:
    if silence_s is None:
        return 0.0
    if isinstance(silence_s, bool) or not isinstance(silence_s, (int, float)):
        raise ValueError(f"silence_s must be a finite number or None, got {silence_s!r}")
    value = float(silence_s)
    if not math.isfinite(value):
        raise ValueError(f"silence_s must be finite, got {silence_s!r}")
    return value if value > 0.0 else 0.0


class ProgressWatchdog:
    """Thread-safe watchdog that expires only after prolonged silence."""

    def __init__(
        self,
        silence_s: float | None = DEFAULT_SILENCE_S,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._silence_s: float = _normalize_silence_s(silence_s)
        self._last_progress: float = float(clock())
        self._progress_events: int = 0
        self._total_units: int = 0

    def touch(self, units: int = 1) -> None:
        """Record observed progress and restart the silence timer."""
        with self._lock:
            self._last_progress = float(self._clock())
            self._progress_events += 1
            if units > 0:
                self._total_units += int(units)

    def reset(self, silence_s: float | None = None) -> None:
        """Reset the silence timer and optionally update the silence threshold."""
        normalized = _normalize_silence_s(silence_s) if silence_s is not None else None
        with self._lock:
            if normalized is not None:
                self._silence_s = normalized
            self._last_progress = float(self._clock())

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._silence_s > 0.0

    @property
    def silence_s(self) -> float:
        with self._lock:
            return self._silence_s

    def elapsed_s(self) -> float:
        with self._lock:
            elapsed = float(self._clock()) - self._last_progress
            return elapsed if elapsed > 0.0 else 0.0

    def remaining_s(self) -> float | None:
        with self._lock:
            if self._silence_s <= 0.0:
                return None
            elapsed = float(self._clock()) - self._last_progress
            if elapsed < 0.0:
                elapsed = 0.0
            remaining = self._silence_s - elapsed
            return remaining if remaining > 0.0 else 0.0

    def expired(self) -> bool:
        with self._lock:
            if self._silence_s <= 0.0:
                return False
            return (float(self._clock()) - self._last_progress) >= self._silence_s

    @property
    def progress_events(self) -> int:
        with self._lock:
            return self._progress_events

    @property
    def total_units(self) -> int:
        with self._lock:
            return self._total_units
