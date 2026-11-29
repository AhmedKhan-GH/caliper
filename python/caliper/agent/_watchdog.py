"""Re-export of ``caliper._watchdog`` for ``caliper.agent``."""
from __future__ import annotations

from .._watchdog import (
    DEFAULT_SILENCE_S,
    PROTOCOL_HEARTBEAT_S,
    ProgressWatchdog,
    parse_duration_s,
    resolve_silence_s,
)

__all__ = [
    "PROTOCOL_HEARTBEAT_S",
    "DEFAULT_SILENCE_S",
    "parse_duration_s",
    "resolve_silence_s",
    "ProgressWatchdog",
]
