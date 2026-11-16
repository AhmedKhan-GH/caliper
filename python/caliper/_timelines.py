"""The timelines of this process's session (wire protocol 3.2 draft,
capability "timelines").

A timeline is a named, ordered axis on which logged items are stamped. Every
session has ``step`` (id 0, a sequence) and ``time`` (id 1, nanoseconds since
the Unix epoch, the wall clock unless the script pins it) and may declare up
to six more with :func:`declare`, which get the ids 2 to 7 in the order they
are declared and are never removed.

The **stamp** of an item is its position on every timeline declared when it
was made: a tuple of T signed 64-bit integers in id order, ``ABSENT`` on a
timeline that has no value yet. :func:`stamp` makes one from the current
values, which are process-wide, and the wall clock. It reads no device and
takes no lock: the values are one tuple, replaced whole under ``_lock`` by
the calls that change them, so a reader on any thread sees one consistent
row.

Who stamps what, once per call on the calling thread, so that every route of
a call (``caliper.serve()``, a hub connection, and later a recorder) receives
the same stamp instead of reading its own:

* ``caliper.show``, ``points`` and ``histogram`` (``caliper._dispatch``) and
  ``caliper.update`` and the grouped views of ``watch``
  (``caliper._dv_dispatch``) read it once the first route is due and hand it
  to every NetRing's ``take_call``; a call that every route rate limits
  reads none, and a call with ``static=True`` has none (None);
* ``caliper.series`` reads it at every call, since every value is retained,
  and hands it to the network tap: the values of one call share one stamp;
* every call of a scene (caliper/_scene.py) reads it once its rate limit
  passes and keeps it on the item it makes (``Batch.stamp``,
  ``Transform.stamp``, ``Classes.stamp``, ``Clear.stamp``; None when static);
* the controls (caliper/_controls.py) read it when the run state, a
  parameter, an action or the parameter list changes.

Nothing here imports torch. A value is set from host numbers only: a tensor
is refused, since reading it would wait for its device.
"""
from __future__ import annotations

import datetime as _dt
import numbers
import re
import threading
import time as _time

__all__ = ["ABSENT", "STEP", "TIME", "stamp", "declare", "set_value", "set_step", "declared",
           "names", "version"]

# The protocol's constants (caliper/_wire.py has them too; importing it here
# would load numpy with `import caliper`, which stays light).
ABSENT = -(1 << 63)                      # CALIPER_NET_STAMP_ABSENT: absent on that timeline
MAX_TIMELINES = 8                        # CALIPER_NET_MAX_TIMELINES, step and time included
STEP, TIME = 0, 1
SEQUENCE, TIME_KIND = "sequence", "time"
_NAME = re.compile(r"[A-Za-z0-9_.\-]{1,63}")
_I64 = (-(1 << 63) + 1, (1 << 63) - 1)  # a value; -2**63 itself means absent
_EPOCH = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)

_lock = threading.Lock()
_decl: list = []                         # [(name, kind, epoch)] in id order
_index: dict = {}                        # name -> id
# The current values, one per timeline: ABSENT, or an int; at TIME, None
# while the time timeline follows the wall clock.
_row: tuple = ()
version = 0                              # grows at every declaration (VIEWS is sent again)


def _reset() -> None:
    """Back to step and time only, step absent and time on the wall clock
    (tests; a session never removes a timeline)."""
    global _decl, _index, _row, version
    with _lock:
        _decl = [("step", SEQUENCE, False), ("time", TIME_KIND, True)]
        _index = {"step": STEP, "time": TIME}
        _row = (ABSENT, None)
        version += 1


_reset()
version = 0


def stamp() -> tuple:
    """The stamp of an item made now: the current value of every declared
    timeline, in id order, and the wall clock for ``time`` unless it is
    pinned. A tuple of ints; ``ABSENT`` on a timeline without a value."""
    r = _row
    if r[1] is None:
        return (r[0], _time.time_ns()) + r[2:]
    return r


def names() -> list:
    """The declared timelines' names, in id order."""
    return [d[0] for d in _decl]


def declared() -> list:
    """The VIEWS key "timelines": one object per timeline in id order,
    ``{"name", "kind"}`` and, for a time timeline, ``"epoch"``."""
    out = []
    for name, kind, epoch in _decl:
        d = {"name": name, "kind": kind}
        if kind == TIME_KIND:
            d["epoch"] = epoch
        out.append(d)
    return out


def declare(name, kind: str = SEQUENCE, epoch: bool = False) -> bool:
    """Declare a timeline of ``kind`` "sequence" or "time"; ``epoch`` marks a
    time timeline whose values count nanoseconds from the Unix epoch. A name
    declared again with the same kind and epoch changes nothing (False);
    another kind or epoch, a seventh timeline of the script's own, a bad name
    or ``epoch`` on a sequence raises ValueError. True when it was added."""
    global _decl, _row, version
    if not isinstance(name, str) or _NAME.fullmatch(name) is None:
        raise ValueError(f"invalid timeline name {name!r}: 1 to 63 bytes of [A-Za-z0-9_.-]")
    if kind not in (SEQUENCE, TIME_KIND):
        raise ValueError(f"a timeline's kind is 'sequence' or 'time', got {kind!r}")
    if not isinstance(epoch, bool):
        raise TypeError(f"epoch must be True or False, got {epoch!r}")
    if epoch and kind != TIME_KIND:
        raise ValueError("epoch=True marks a time timeline; a sequence has no epoch")
    with _lock:
        i = _index.get(name)
        if i is not None:
            if _decl[i][1:] != (kind, epoch):
                have = _decl[i][1] + (" from the epoch" if _decl[i][2] else "")
                raise ValueError(f"timeline {name!r} is already a {have} timeline")
            return False
        if len(_decl) >= MAX_TIMELINES:
            raise ValueError(f"a session has at most {MAX_TIMELINES} timelines: step, time and "
                             f"{MAX_TIMELINES - 2} of the script's own")
        _index[name] = len(_decl)
        _decl = _decl + [(name, kind, epoch)]
        _row = _row + (ABSENT,)
        version += 1
    return True


def _value(name: str, kind: str, value) -> int:
    """A timeline value from host numbers: an int; for a time timeline also
    a float in seconds or a datetime (naive: local time)."""
    if isinstance(value, bool):
        raise TypeError(f"timeline {name!r} takes an integer, not a bool")
    if isinstance(value, numbers.Integral):
        v = int(value)
    elif kind == TIME_KIND and isinstance(value, _dt.datetime):
        d = value if value.tzinfo is not None else value.astimezone()
        delta = d - _EPOCH
        v = (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1000
    elif kind == TIME_KIND and isinstance(value, numbers.Real):
        f = float(value)
        if f != f or f in (float("inf"), float("-inf")):
            raise ValueError(f"timeline {name!r} takes a finite time, got {value!r}")
        v = round(f * 1e9)
    elif kind == TIME_KIND:
        raise TypeError(f"timeline {name!r} takes an int of nanoseconds, a float of seconds or a "
                        f"datetime, got {type(value).__name__} (a tensor would have to be read "
                        "back from its device)")
    else:
        raise TypeError(f"timeline {name!r} is a sequence and takes an int, got "
                        f"{type(value).__name__} (a tensor would have to be read back from its "
                        "device)")
    if not _I64[0] <= v <= _I64[1]:
        raise ValueError(f"timeline {name!r}: {value!r} is outside the signed 64-bit range")
    return v


def set_value(name, value) -> None:
    """Set a declared timeline's current value (see caliper.set_time). None
    makes later items absent on it; on ``time`` it returns to the wall clock."""
    global _row
    if not isinstance(name, str):
        raise TypeError(f"a timeline name is a str, got {type(name).__name__}")
    i = _index.get(name)
    if i is None:
        raise ValueError(f"no timeline {name!r}: declare it with caliper.timeline first "
                         f"(declared: {', '.join(names())})")
    if value is None:
        v = None if i == TIME else ABSENT
    else:
        v = _value(name, _decl[i][1], value)
    with _lock:
        r = list(_row)
        r[i] = v
        _row = tuple(r)


def set_step(n: int) -> None:
    """The step timeline's value (caliper.step)."""
    global _row
    with _lock:
        _row = (n,) + _row[1:]


def step_value():
    """The current step, or None while it is absent."""
    v = _row[STEP]
    return None if v == ABSENT else v


def step_int(n) -> int:
    """A step number for caliper.step(n): an int in the signed 64-bit range."""
    if isinstance(n, bool) or not isinstance(n, numbers.Integral):
        raise TypeError(f"the step is an int, got {type(n).__name__} (a tensor would have to be "
                        "read back from its device)")
    v = int(n)
    if not _I64[0] <= v <= _I64[1]:
        raise ValueError(f"step {n!r} is outside the signed 64-bit range")
    return v


def rows(stamps, counts=None):
    """An (N, T) int64 array of stamps for N values, from a list of stamps
    (tuples, None for a value without one) and, with ``counts``, the number
    of values each stamp covers (the values of one series call share one).
    T is the longest stamp; shorter ones end in ABSENT, as a receiver reads
    missing trailing values. None when no stamp is given."""
    import numpy as np
    width = max((len(s) for s in stamps if s is not None), default=0)
    if width == 0:
        return None
    n = len(stamps) if counts is None else int(sum(counts))
    out = np.full((n, width), ABSENT, dtype=np.int64)
    at = 0
    for i, s in enumerate(stamps):
        k = 1 if counts is None else counts[i]
        if s is not None and k:
            out[at:at + k, :len(s)] = s
        at += k
    return out
