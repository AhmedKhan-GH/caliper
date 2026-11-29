"""Overhead targets for the acceptance tests and timing tests.

Tests measure and report overhead shares and throughput ratios against their
targets. Each function prints the measured value with its target on one line,
such as ``overhead share 0.0187 (target 0.02): tower_arcs``, and prints a line
that starts with ``warning:`` when the value misses its target. Each function
returns a failure string only when the caller passes a missing or invalid
measurement, and returns None otherwise.

The acceptance drivers under tests/ load this file by path. The tests in this
folder import it directly.
"""
from __future__ import annotations

import math

OVERHEAD_SHARE_TARGET = 0.02     # Target share of step time while views attach (docs/agents/gpu-programs.md:132).
THROUGHPUT_TARGET = 0.95         # Target speed ratio of a watched run (docs/agents/gpu-programs.md:100).


def overhead_share(name: str, share, target: float = OVERHEAD_SHARE_TARGET, out=print):
    """Report the measured overhead share of ``name`` against ``target``.

    Prints the share and prints a warning when the share exceeds the target.
    Returns a failure string only when ``share`` is missing or invalid, and
    returns None otherwise.
    """
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not math.isfinite(share) or share < 0:
        return f"{name} has no measured overhead share: {share!r}"
    out(f"overhead share {share:.4f} (target {target:g}): {name}")
    if share > target:
        out(f"warning: the overhead share {share:.4f} of {name} misses its target {target:g}")
    return None


def throughput(name: str, speed: float, target: float = THROUGHPUT_TARGET, out=print):
    """Report the measured throughput ratio of ``name`` against ``target``.

    Prints the speed ratio and prints a warning when it falls below the target.
    Returns a failure string only when ``speed`` is missing, non-finite, or
    non-positive, and returns None otherwise.
    """
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed) or speed <= 0:
        return f"{name} has no measured throughput: {speed!r}"
    out(f"throughput {100 * speed:.1f} % (target {100 * target:g} %): {name}")
    if speed < target:
        out(f"warning: the throughput {100 * speed:.1f} % of {name} misses its target {100 * target:g} %")
    return None
