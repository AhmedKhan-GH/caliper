"""Local producer events in the viewer's tab-separated load log."""

from __future__ import annotations

import functools
import os
import threading
from time import monotonic_ns

from ._env_gen import CALIPER_LOAD_LOG


def _open():
    path = os.environ.get(CALIPER_LOAD_LOG)
    if path:
        try:
            return os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        except OSError:
            pass
    return None


_fd = _open()
enabled = _fd is not None


def record(stage, item, start, step=None):
    end = monotonic_ns()
    item = str(item).replace("\t", " ").replace("\n", " ").replace("\r", " ")
    row = f"{stage}\t{item}\t{start}\t{end}\t{step if step is not None else -1}\t{os.getpid()}\t{threading.get_ident()}\n"
    try:
        os.write(_fd, row.encode())
    except OSError:
        pass


def timed(stage):
    def decorate(func):
        if not enabled:
            return func

        first_name = func.__code__.co_varnames[0]

        @functools.wraps(func)
        def measure(*args, **kwargs):
            first = args[0] if args else kwargs[first_name]
            start = monotonic_ns()
            try:
                return func(*args, **kwargs)
            finally:
                record(stage, getattr(first, "id", first), start)
        return measure
    return decorate


def inventory(programs, drawn):
    record("run.inventory", ",".join(sorted((*programs, *drawn))), monotonic_ns())


def checkpoint(programs, step):
    counts = ",".join(f"{p.id}={p.runs}" for p in programs.values() if p.state == "running" and not p.error)
    record("run.step", counts, monotonic_ns(), step)


def cadence(step, n, cost_s, is_pass, taken, next_pass):
    """The cadence at the checkpoint of ``step``: N, the pass cost D, whether the step was a pass
    and how many snapshots it took, and whether the next step is a pass."""
    d = "-" if cost_s is None else f"{cost_s * 1e3:.3f}"
    record("run.cadence", f"n={n} d_ms={d} pass={int(bool(is_pass))} taken={taken} next={int(bool(next_pass))}",
           monotonic_ns(), step)


def published(program):
    if enabled and program.trace_first_ns:
        record("run.first_publish", program.id, program.trace_first_ns, program.last_step)
        program.trace_first_ns = 0
