"""The network route: ``caliper.serve()`` and wire protocol v3 in the producer.

``caliper.serve(port=0)`` starts a WebSocket server on 127.0.0.1 inside the
training process, on its own thread with its own asyncio loop. Viewers (the
browser page this server also serves, the notebook widget, the native app)
connect to ``ws://127.0.0.1:<port>/v3/stream?token=<token>`` and speak the
protocol of include/caliper/live_net.h and docs/reference/wire-protocol.md,
through the codec caliper/_wire.py.

The pieces, from the training loop outwards:

* :class:`caliper._net_ring.NetRing` (training thread): reduces each snapshot
  of a subscribed view on its device, queues a non-blocking copy into pinned
  host memory and records a ``torch.mps.Event``. It never waits for the GPU.
* :class:`NetTransport`: the route's ``Transport`` (caliper/_ring.py).
  ``attached()`` is True while a viewer is attached; with none, a view call
  returns after that check, as with the other routes.
* The pump (network thread) publishes what completed: it reads the pinned
  memory only after the event, hands snapshots to the links of the group's
  subscribers (latest wins) and appends series values to the retained history.
* :class:`Link` (network thread): the protocol of one connection after the
  handshake: subscriptions, VIEW_REPLY, EVENT, PING, and the order in which
  frames leave (control first, then series, then snapshots, each subscription
  at its own rate). It knows nothing about sockets: ``handle(frame)`` takes
  bytes in and ``next_frame()`` gives bytes out, so an outbound producer
  connection to a hub can reuse it.
* :class:`_Listener`: the websockets server: the upgrade checks (path, Host,
  Origin, token), the viewer page and its files over plain HTTP, HELLO and
  WELCOME, and one reader and one writer task per connection.
* :class:`NetServer`: what ``caliper.serve()`` returns.
"""
from __future__ import annotations

import asyncio
import collections
import copy
import hmac
import itertools
import json
import logging
import os
import queue
import re
import secrets
import struct
import sys
import threading
import time
import warnings
import weakref
from dataclasses import dataclass, replace
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Callable
from urllib.parse import parse_qs

from . import _interpret_protocol, _load_log, _wire
from ._env_gen import (
    CALIPER_DATA_DIR,
    CALIPER_HIDDEN,
    CALIPER_HUB_FILE,
    CALIPER_HUB_URL,
    CALIPER_NETIO,
)
from ._machine_budget import control_queue_bytes
from ._names_gen import PRODUCT_TITLES
from ._net_ring import Group, NetRing, Pending, Retained, STAGE_SETS, ViewState, canonical
from ._ring import KIND_HEATMAP, KIND_POINTS, KIND_SERIES, SnapshotMeta, Slot

if TYPE_CHECKING:
    from ._audio import _AudioPending

__all__ = ["serve", "current_server", "NetServer", "NetTransport", "Link"]

SERIES_RETAIN = 1 << 20            # values of each series the producer keeps (>= SERIES_RETAIN_MIN)
MAX_CONNECTIONS = 64
WRITE_LIMIT = 1 << 16              # the socket buffer a send waits to drain below
POLL_S = 0.004                     # the pump's event poll while snapshots are in flight
                                   # (they spend ~15 ms in torch's queue; every wake of
                                   # this thread costs the training loop GIL time)
IDLE_S = 0.25                      # the pump's poll while idle: values of unwatched
                                   # series reach the history this often
SCRIPT_MAX = 127

_log = logging.getLogger("caliper.net")
_log.addHandler(logging.NullHandler())
_log.propagate = False


class _RedactToken(logging.Filter):
    """The websockets server logs request paths, which carry the session token:
    a handler attached to "caliper.net" sees them with the token as ``...``."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        clean = redact(msg)
        if clean != msg:
            record.msg, record.args = clean, None
        if record.exc_info and record.exc_info[1] is not None:
            text = logging.Formatter().formatException(record.exc_info)
            if redact(text) != text:
                record.msg = f"{record.msg}\n{redact(text)}"
                record.exc_info = record.exc_text = None
        return True


_log.addFilter(_RedactToken())

_ORIGIN_LOOPBACK = re.compile(r"(?i)^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d{1,5})?$")
_ORIGIN_VSCODE = re.compile(r"(?i)^vscode-webview://[^/\s?#@]+$")
_NOT_BUILT = (b"<!doctype html><meta charset=utf-8><title>Caliper</title>"
              b"<p>The Caliper viewer assets are not built.</p>\n")


# The control frames waiting to be sent on one connection (as caliper._netio).
MAX_CONTROL_FRAMES = 65536
MAX_CONTROL_BYTES = control_queue_bytes()
CLOSE_OVERFLOW = 1008                # as the hub closes an overflowing send queue
FINAL_S = 0.5                        # close(): what the controls held back goes out within this


class _Fatal(Exception):
    """Close the connection with ``code`` (after an optional fatal ERROR)."""

    def __init__(self, code: int, reason: str, error: str | None = None):
        super().__init__(reason)
        self.code, self.reason, self.error = code, reason, error


def redact(text: str, token: str | None = None) -> str:
    """``text`` (a link, or a message that may quote one) with the value of
    every ``token=`` query parameter, and ``token`` itself when given, written
    as ``...``: a repr, an error or a log line never repeats the session
    token, which only the link that serve() prints carries."""
    out = re.sub(r"(?<=[?&]" + _wire.TOKEN_PARAM + r"=)[^&#\s'\"]*", "...", str(text))
    if token:
        out = out.replace(token, "...")
    return out


def origin_ok(origin: str | None) -> bool:
    """The protocol's Origin rule (docs/reference/wire-protocol.md)."""
    if origin is None:
        return True
    return (origin == "null" or bool(_ORIGIN_LOOPBACK.match(origin))
            or bool(_ORIGIN_VSCODE.match(origin)))


def host_ok(host: str | None, port: int) -> bool:
    """The protocol's Host rule: 127.0.0.1:<port> or localhost:<port>."""
    if not host:
        return False
    h = host.lower()
    ok = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if port == 80:
        ok |= {"127.0.0.1", "localhost"}
    return h in ok


def _audio_enabled() -> bool:
    from . import _env_gen
    return os.environ.get(getattr(_env_gen, "CALIPER_AUDIO", "CALIPER_AUDIO")) == "1"


def _script_name() -> str:
    a = sys.argv[0] if sys.argv and sys.argv[0] else ""
    if not a or a == "-c":
        return "python"
    return os.path.basename(a)[:SCRIPT_MAX] or "python"


# ===========================================================================
# what a viewer receives
# ===========================================================================
@dataclass(eq=False)
class SnapData:
    """One completed snapshot, copied out of pinned memory (shared by every
    link of its group; each link encodes its own frame with its ``sub``)."""
    view: str
    view_id: int
    seq: int
    stamp_ns: int
    kind: int
    resolved: dict
    data: Any                 # numpy
    aux: Any                  # numpy or None
    stats: list
    red: Any                  # reduction metadata (colormap, flags, range, axes, points fields)
    stamp_steps: tuple | None = None   # (run step or None, wall ns) for the "timelines" stamp
    cadence: dict | None = None        # the shared cadence of its pass, for "programs" peers
    sample_rate: int | None = None     # 3.2 draft, capability "audio": PCM sample rate in Hz
    eval_id: str | None = None


@dataclass(frozen=True)
class _EvaluationPublication:
    eval_id: str
    view_id: int
    revision: int
    missed: frozenset


_OWNED_SINGLE_PREFIX = _interpret_protocol.EVAL_OWNED_SINGLE_VIEW + "."


def _full_occlusion_id(name, args) -> str | None:
    # The model service packs the evaluated frame on the CPU before it shows either alias.
    if not name.startswith(_OWNED_SINGLE_PREFIX) or args is None:
        return None
    frame = args[0]
    if (getattr(getattr(frame, "device", None), "type", None) != "cpu"
            or str(frame.dtype) != "torch.float32" or frame.ndim != 2 or not frame.is_contiguous()):
        return None
    flat = frame.view(-1)
    try:
        count = int(flat[0].item())
        if not 0 < count <= min(flat.numel() - 1, _wire.MAX_META_BYTES):
            return None
        header = json.loads(bytes(int(value) for value in flat[1:count + 1].tolist()))
    except (IndexError, TypeError, ValueError, OverflowError):
        return None
    if (isinstance(header, dict) and header.get("format") == "instrument_eval/1"
            and header.get("single") is True and isinstance(header.get("id"), str)
            and isinstance(header.get("views"), list)
            and any(isinstance(role, list) and len(role) == 2 and role[0] == "occlusion"
                    for role in header["views"])):
        return header["id"]
    return None


class _DeliveryRing(NetRing):
    """Record which groups took the full-occlusion frame in the immediate tick."""

    def __init__(self, engine, *, wake):
        super().__init__(engine, wake=wake)
        self.evaluations: dict[str, _EvaluationPublication] = {}
        self.replay_waiting: set[Group] = set()
        self.replay_failures: collections.deque = collections.deque()
        self._scoped_call: tuple[str, str] | None = None
        self._staged: set[Group] = set()

    def forget(self, name: str) -> None:
        super().forget(name)
        self._forget_delivery(name)

    def _forget_delivery(self, name: str) -> None:
        with self.lock:
            self.evaluations.pop(name, None)
            self.replay_waiting.difference_update([g for g in self.replay_waiting if g.view == name])

    def scoped_view(self, name, view_id=None) -> bool:
        with self.lock:
            view = self.views.get(name)
            if view is None or (view_id is not None and view.id != view_id):
                return False
            result = self.evaluations.get(name)
            return ((self._scoped_call is not None and self._scoped_call[0] == name)
                    or (result is not None and result.view_id == view.id))

    def due(self, name: str, interval: float, now: float) -> bool:
        # An unchanged offer can precede the first subscription. Each immediate
        # result still needs its own publication record before control success.
        return (super().due(name, interval, now)
                or (name.startswith(_OWNED_SINGLE_PREFIX) and self._is_immediate()))

    def take_call(self, name, plan, now, args) -> bool:
        if not name.startswith(_OWNED_SINGLE_PREFIX):
            return super().take_call(name, plan, now, args)
        eval_id = _full_occlusion_id(name, args) if self._is_immediate() else None
        if eval_id is None:
            self._forget_delivery(name)
            return super().take_call(name, plan, now, args)

        with self.lock:
            view = self.views.get(name)
            groups = list(view.groups.values()) if view is not None else []
            subscribers = {g: list(g.subs.items()) for g in groups}
            busy = {g for g in groups if len(g.stages) >= STAGE_SETS
                    and all(stage.busy for stage in g.stages)}
            self._scoped_call = name, eval_id
        try:
            return super().take_call(name, plan, now, args)
        finally:
            self._finish_evaluation(name, eval_id, subscribers, busy)

    def _stage(self, group, view, red, stamp, steps=None):
        scope = self._scoped_call
        eval_id = scope[1] if scope is not None and scope[0] == view.name else None
        start = _load_log.monotonic_ns() if eval_id and _load_log.enabled else None
        pending = super()._stage(group, view, red, stamp, steps)
        if pending is not None:
            if eval_id is not None or hasattr(group, "eval_seq"):
                group.eval_seq = pending.seq
            if eval_id is not None:
                pending.eval_id = eval_id
                self._staged.add(group)
                if start is not None:
                    _load_log.record("pen.stage", eval_id, start, steps[0] if steps is not None else None)
        return pending

    def _finish_evaluation(self, name, eval_id, subscribers, busy):
        staged, self._staged = self._staged, set()
        retry = []
        with self.lock:
            self._scoped_call = None
            view = self.views.get(name)
            if view is None:
                return
            previous = self.evaluations.get(name)
            replay = (previous is not None and previous.view_id == view.id and previous.eval_id == eval_id)
            missed = set()
            for group, members in subscribers.items():
                self.replay_waiting.discard(group)
                if group in staged or view.groups.get(group.key) is not group:
                    continue
                affected = [(link, subscriber) for (link, sub), subscriber in members
                            if _wire.CAP_EVAL_FULL_OCCLUDE in link.caps
                            and group.subs.get((link, sub)) is subscriber]
                missed.update(weakref.ref(subscriber) for _, subscriber in affected)
                if not replay or not affected:
                    continue
                if group not in busy:
                    self.replay_failures.extend((link, sub, eval_id) for link, sub in affected)
                elif all(stage.busy for stage in group.stages):
                    self.replay_waiting.add(group)
                else:
                    retry.append(group)
            self.evaluations[name] = _EvaluationPublication(eval_id, view.id, self.views_version,
                                                            frozenset(missed))
        for group in retry:
            self._resume_replay(group)
        if replay and missed:
            self._wake()

    def stage_released(self, group):
        with self.lock:
            if group not in self.replay_waiting:
                return
            self.replay_waiting.remove(group)
        self._resume_replay(group)

    def _resume_replay(self, group):
        if self._request_replay(group.view):
            return
        with self.lock:
            result = self.evaluations.get(group.view)
            if result is not None:
                self.replay_failures.extend((link, sub, result.eval_id)
                                            for (link, _), sub in group.subs.items()
                                            if _wire.CAP_EVAL_FULL_OCCLUDE in link.caps
                                            and weakref.ref(sub) in result.missed)
        self._wake()

    @staticmethod
    def _request_replay(view) -> bool:
        # Use the same cached view set and checkpoint wake as a new subscriber.
        from ._controls import CONTROLS
        service = CONTROLS.eval_service
        if not getattr(service, "supports_full_occlusion", False):
            return False
        with service._lock:
            if service._closed or view not in service._last_view_names:
                return False
            service._republish_views.add(view)
            service._has_pending = True
        if service.controls is not None:
            with service.controls.lock:
                service.controls._update_busy()
                service.controls.cond.notify_all()
        return True


class _History:
    """The retained values and stamps of one series (network thread only)."""

    def __init__(self):
        import numpy as np
        self._np = np
        self.buf = np.empty(4096, dtype=np.float32)
        self.stamps = np.empty((4096, 2), dtype=np.int64)
        self.has_stamps = False
        self.total = 0                       # values appended so far
        self.stamp_ns = 0

    def first(self) -> int:
        return max(0, self.total - self.buf.shape[0])

    def append(self, vals, stamp_ns: int, stamps=None) -> None:
        np = self._np
        n = len(vals)
        if n == 0:
            return
        cap = self.buf.shape[0]
        if self.total + n > cap and cap < SERIES_RETAIN:
            new = cap
            while new < self.total + n and new < SERIES_RETAIN:
                new *= 2
            nb = np.empty(new, dtype=np.float32)
            nb[:self.total] = self.buf[:self.total]   # not wrapped yet: cap < SERIES_RETAIN
            self.buf = nb
            ns = np.empty((new, 2), dtype=np.int64)
            ns[:self.total] = self.stamps[:self.total]
            self.stamps = ns
            cap = new
        if stamps is None:
            st_arr = np.empty((n, 2), dtype=np.int64)
            st_arr[:, 0] = _wire.STAMP_ABSENT
            st_arr[:, 1] = 0
        else:
            self.has_stamps = True
            st_arr = np.asarray(stamps, dtype=np.int64).reshape(n, 2)
        if n > cap:
            vals = vals[-cap:]
            st_arr = st_arr[-cap:]
            self.total += n - cap
            n = cap
        i = self.total % cap
        k = min(n, cap - i)
        self.buf[i:i + k] = vals[:k]
        self.stamps[i:i + k] = st_arr[:k]
        if k < n:
            self.buf[:n - k] = vals[k:]
            self.stamps[:n - k] = st_arr[k:]
        self.total += n
        self.stamp_ns = stamp_ns

    def values(self, start: int, stop: int):
        """Values with absolute indices [start, stop), start >= first()."""
        np = self._np
        cap = self.buf.shape[0]
        a, b = start % cap, stop - start
        if a + b <= cap:
            return self.buf[a:a + b]
        return np.concatenate((self.buf[a:], self.buf[:b - (cap - a)]))

    def stamps_slice(self, start: int, stop: int):
        """Stamps (M, 2) with absolute indices [start, stop), start >= first()."""
        np = self._np
        cap = self.stamps.shape[0]
        a, b = start % cap, stop - start
        if a + b <= cap:
            return self.stamps[a:a + b]
        return np.concatenate((self.stamps[a:], self.stamps[:b - (cap - a)]))


@dataclass(eq=False)
class Sub:
    sub: int
    view: str
    view_id: int
    kind: int
    resolved: dict
    interval: float
    max_rate: float
    group: Group | None = None
    last_sent: float = -float("inf")
    snap: SnapData | None = None             # the pending snapshot (latest wins)
    snapshots_sent: int = 0
    series: Any = None                       # SeriesState for a series subscription
    next: int = 0                            # series: the next absolute index to send


class _Wake:
    """``set()`` and ``await wait(timeout)`` like an asyncio.Event, without the
    task that ``asyncio.wait_for`` creates on every wait (each costs the
    training loop GIL time). Network thread only."""
    __slots__ = ("_flag", "_fut")

    def __init__(self):
        self._flag = False
        self._fut = None

    def set(self) -> None:
        self._flag = True
        f = self._fut
        if f is not None and not f.done():
            f.set_result(None)

    def clear(self) -> None:
        self._flag = False

    def is_set(self) -> bool:
        return self._flag

    async def wait(self, timeout: float | None = None) -> None:
        if self._flag:
            return
        loop = asyncio.get_running_loop()
        f = self._fut = loop.create_future()
        h = loop.call_later(max(timeout, 0.0), _resolve, f) if timeout is not None else None
        try:
            await f
        finally:
            self._fut = None
            if h is not None:
                h.cancel()


def _resolve(f) -> None:
    if not f.done():
        f.set_result(None)


# ===========================================================================
# one connection's protocol (no sockets)
# ===========================================================================
_VIEWS = object()                            # control-queue marker: send the current view list
_COALESCED = object()                        # control-queue marker: send latest coalesced state frame
_link_ids = itertools.count(1)


@dataclass(frozen=True)
class _RequiredFrame:
    frame: bytes
    offer: tuple[str, int] | None
    request_id: int


def _eval_view_error(request_id):
    return _wire.Error(_wire.ERR_INTERNAL, "The evaluation view is unavailable.",
                       in_reply_to=int(_wire.MsgType.CONTROL), request_id=request_id)


def _coalesce_key(frame) -> tuple | None:
    """Coalescing key for a producer-originated state broadcast frame, or None
    for peer-provoked replies, errors, and non-coalescing frames."""
    if not isinstance(frame, (bytes, bytearray, memoryview)) or len(frame) < _wire.HEADER_BYTES:
        return None
    magic, _, _, msg_type, _, _, meta_len, sec_count, _ = _wire.HEADER.unpack_from(frame, 0)
    if magic != _wire.MAGIC:
        return None
    if msg_type in (_wire.MsgType.CONTROLS, _wire.MsgType.SESSIONS, _wire.MsgType.VIEWS):
        return (int(msg_type),)
    if msg_type not in (_wire.MsgType.SELECTION, _wire.MsgType.PROGRAM_STATE):
        return None
    meta_off = _wire.HEADER_BYTES + 4 * sec_count
    meta_end = meta_off + meta_len
    if meta_end > len(frame):
        return None
    try:
        meta = json.loads(bytes(frame[meta_off:meta_end]).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(meta, dict):
        return None
    if msg_type == _wire.MsgType.SELECTION:
        space = meta.get("space")
        return (int(msg_type), space) if isinstance(space, str) else None
    return (int(msg_type),) if meta.get("request_id") is None else None


@dataclass
class _PendingPing:
    nonce: int
    frame: bytes
    sent: asyncio.Future[float]
    reply: asyncio.Future[None]
    started: bool = False


class Link:
    """The producer's side of one connection after the handshake.

    ``handle(frame)`` processes one received frame and may raise
    :class:`_Fatal`; ``next_frame(now)`` returns ``(frame, None)`` for the next
    frame to send, either bytes or (for snapshots and series) the pair
    ``(buffers, frame_len)`` of ``_wire.encode_parts``, or ``(None, wait)``
    with the seconds until a rate-limited frame is due (None: nothing pending). ``wake`` is set when something new
    may be sendable. Network thread only."""
    caps: frozenset = frozenset()            # 3.1: "controls", "selection" if the peer announced them
    may_control = False                      # 3.1: a CONTROL from it is accepted
    scenes = None                            # 3.2 draft: its scene subscriptions (caliper._net_scene)

    def __init__(self, producer: "_Producer", peer: str = ""):
        self.p = producer
        self.id = next(_link_ids)
        self.peer = peer
        self.control: collections.deque = collections.deque()
        self._coalesced: dict[tuple, bytes] = {} # latest producer-originated state frame per key
        self.control_bytes = 0                   # the bytes of the frames in control
        self.overflow = False                    # past the limits below: closed with 1008
        self.pong: int | None = None             # the PONG to send, to the latest PING only
        self._pending_ping: _PendingPing | None = None
        self.subs: dict[int, Sub] = {}
        self.attached = False
        self.attachment = 0
        self.follows_default = True
        self.wake = _Wake()
        self.closed = False
        self._required_failed = False
        self._scoped_delivery = False
        self._announced_views = {}
        self._sending_eval: str | None = None
        self._sending_required = False
        self.stats = collections.Counter()
        self.software: dict | None = None

    # -- queueing -------------------------------------------------------------
    def queue(self, msg) -> None:
        self.push(_wire.encode(msg))

    def queue_required(self, msg, offer=None, request_id=0) -> bool:
        try:
            return self.send_required(_wire.encode(msg), offer, request_id)
        except _wire.WireError:
            self.close_required()
            return False

    def send_required(self, frame, offer=None, request_id=0) -> bool:
        if offer is not None:
            self._scoped_delivery = True
            if self._announced_views.get(offer[0]) != offer[1]:
                self.queue_views()
        if self.push(frame, required=_RequiredFrame(frame, offer, request_id)):
            return True
        self.close_required()
        return False

    def close_required(self) -> None:
        self._required_failed = True
        self.wake.set()

    def scoped_view(self, name, view_id=None) -> bool:
        return (_wire.CAP_EVAL_FULL_OCCLUDE in self.caps
                and isinstance(self.p.ring, _DeliveryRing)
                and self.p.ring.scoped_view(name, view_id))

    def fail_snapshot(self, s, reason: str) -> None:
        if self.subs.get(s.sub) is not s:
            return
        self.drop(s.sub)
        self.queue_required(_wire.Error(_wire.ERR_INTERNAL, reason,
                                        in_reply_to=int(_wire.MsgType.SNAPSHOT),
                                        sub=s.sub, view=s.view))

    def backlog(self) -> int:
        """The bytes of the control frames still queued for this peer."""
        return self.control_bytes

    def push(self, frame, *, required=None) -> bool:
        """Queue an encoded control frame (from any thread). Producer-originated
        state broadcasts (VIEWS, SESSIONS, CONTROLS, SELECTION per item space,
        and unrequested PROGRAM_STATE) coalesce in place so a slow viewer never
        closes with 1008 on rapid producer updates. A peer that keeps sending
        requests while it reads nothing fills the non-coalesced control queue:
        past MAX_CONTROL_FRAMES frames or MAX_CONTROL_BYTES bytes it is dropped
        and the connection is closed with 1008."""
        if self.overflow:
            return False
        key = _coalesce_key(frame)
        if key is not None:
            old = self._coalesced.get(key)
            if old is not None:
                self._coalesced[key] = frame
                self.control_bytes += len(frame) - len(old)
                self.stats["coalesced"] += 1
                self.wake.set()
                return True
            self._coalesced[key] = frame
            self.control.append((_COALESCED, key))
            self.control_bytes += len(frame)
            self.wake.set()
            return True
        if len(self.control) >= MAX_CONTROL_FRAMES or self.control_bytes + len(frame) > MAX_CONTROL_BYTES:
            self.overflow = True
            self.control.clear()
            self._coalesced.clear()
            self.control_bytes = 0
            self.p.counters["overflow_closed"] += 1
            self.wake.set()
            return False
        self.control.append(frame if required is None else required)
        self.control_bytes += len(frame)
        self.wake.set()
        return True

    def queue_views(self) -> None:
        if _VIEWS not in self.control and not self.overflow:
            self.control.append(_VIEWS)
        self.wake.set()

    def start_upstream(self) -> None:
        """After a hub's WELCOME on an outbound producer connection (not built
        yet): the hub is this session's one viewer, so the link is attached and
        sends VIEWS; everything else is the same as for a viewer."""
        self.follows_default = False
        if not self.attached:
            self.attached = True
            self.p.attached_changed(+1)
        self.queue_views()

    def start(self, capabilities: list) -> None:
        """After WELCOME: the session list and the server's default attachment."""
        self.queue(self.p.sessions_msg(capabilities))
        if self.follows_default:
            self.attach(self.p.identity["id"])

    def attach(self, session: str | None) -> None:
        if session is not None and session != self.p.identity["id"]:
            self.queue(_wire.Error(_wire.ERR_UNKNOWN_SESSION, f"no session {session!r}",
                                   in_reply_to=int(_wire.MsgType.ATTACH), session=session))
            return
        if self.attached and session is None:
            self.drop_all()
        was = self.attached
        self.attached = session is not None
        if self.attached != was:
            self.attachment += 1
            self.p.attached_changed(+1 if self.attached else -1)
        self.queue_views()
        if self.attached and self.p.controls is not None:
            self.p.controls.on_attach(self)

    # -- incoming -------------------------------------------------------------
    def handle(self, frame) -> None:
        self.stats["frames_in"] += 1
        try:
            decoded = _wire.decode_frame(frame)
        except _wire.WireError as e:
            raise _Fatal(e.close_code, e.reason, str(e)) from None
        try:
            msg = _wire._decode_message(decoded)
        except _wire.MessageError as e:
            if (decoded.type == _wire.MsgType.CONTROL
                    and _wire.CAP_EVAL_FULL_OCCLUDE in self.caps
                    and decoded.meta.get("op") == _wire.OP_INTERPRET
                    and _interpret_protocol.is_full_occlusion_request(decoded.meta.get("interpretation"))):
                request_id = decoded.meta.get("request_id")
                if not _wire._u32(request_id) or request_id == 0:
                    raise _Fatal(_wire.CLOSE_PROTOCOL_ERROR, "CONTROL has no valid request ID") from None
                self.queue_required(_wire.Error(e.code, "Invalid CONTROL request.",
                                                in_reply_to=int(decoded.type), request_id=request_id))
            else:
                self.queue(_wire.Error(e.code, e.message))
            return
        t = type(msg)
        if t is _wire.Ping:
            self.pong = msg.nonce                # a PING flood leaves one PONG, to the latest
            self.wake.set()
        elif t is _wire.Pong:
            ping = self._pending_ping
            if ping is not None and ping.started and msg.nonce == ping.nonce and not ping.reply.done():
                ping.reply.set_result(None)
        elif t is _wire.Subscribe:
            self.subscribe(msg)
        elif t is _wire.Unsubscribe:
            self.drop(msg.sub)
        elif t is _wire.ViewRequest:
            self.view_request(msg)
        elif t is _wire.Event:
            self.p.event(self, msg)
        elif t is _wire.Attach:
            self.follows_default = False
            self.attach(msg.session)
        elif t is _wire.Control and self.p.controls is not None:
            if msg.request_id == 0 and _interpret_protocol.is_full_occlusion_request(msg.interpretation):
                raise _Fatal(_wire.CLOSE_PROTOCOL_ERROR, "CONTROL has no valid request ID")
            self.p.controls.on_control(self, msg)
        elif t is _wire.Program and self.p.controls is not None:
            self.p.controls.programs.on_program(self, msg)
        elif t is _wire.Bye:
            raise _Fatal(_wire.CLOSE_NORMAL, "bye")
        elif t is _wire.Error:
            self.stats["errors_in"] += 1
            if msg.fatal:
                raise _Fatal(_wire.CLOSE_NORMAL, f"peer error {msg.code}")
        elif t is _wire.Unknown:
            self.stats["unknown_in"] += 1
        else:                                # a known message in the wrong direction
            raise _Fatal(_wire.CLOSE_PROTOCOL_ERROR, f"unexpected {t.__name__.lower()}",
                         f"a producer does not accept {t.__name__.lower()}")

    def _reply_error(self, msg, code: str, text: str) -> None:
        queue = self.queue_required if self.scoped_view(msg.view) else self.queue
        queue(_wire.ViewReply(msg.request_id, msg.sub, msg.view, error={"code": code, "message": text}))

    def subscribe(self, msg: _wire.Subscribe) -> None:
        if not self.attached:
            self._reply_error(msg, _wire.ERR_NOT_ATTACHED, "attach to a session first")
            return
        if msg.sub not in self.subs and len(self.subs) >= _wire.MAX_SUBSCRIPTIONS:
            self._reply_error(msg, _wire.ERR_LIMIT,
                              f"at most {_wire.MAX_SUBSCRIPTIONS} subscriptions per connection")
            return
        self.drop(msg.sub)
        try:
            v, resolved = self.p.resolve(msg.view, msg.data_view, self.caps)
        except _wire.MessageError as e:
            self._reply_error(msg, e.code, e.message)
            return
        rate = min(float(msg.max_rate or _wire.DEFAULT_RATE_HZ), float(_wire.LIMIT_RATE_HZ))
        s = Sub(msg.sub, v.name, v.id, v.kind, resolved, 1.0 / rate, rate)
        self.subs[msg.sub] = s
        reply = _wire.ViewReply(msg.request_id, msg.sub, v.name, data_view=resolved)
        if self.scoped_view(v.name, v.id):
            self._scoped_delivery = True
            try:
                joined = self.p.join(self, s, confirmation=reply)
            except (_wire.WireError, ValueError, RuntimeError):
                joined = False
            if not joined:
                self.drop(s.sub)
                self.queue_required(_wire.ViewReply(msg.request_id, msg.sub, v.name,
                                                    error={"code": _wire.ERR_INTERNAL,
                                                           "message": "The evaluation view is unavailable."}))
            return
        self.queue(reply)
        self.p.join(self, s)

    def view_request(self, msg: _wire.ViewRequest) -> None:
        s = self.subs.get(msg.sub)
        if s is None:
            self._reply_error(msg, _wire.ERR_UNKNOWN_SUBSCRIPTION, f"no subscription {msg.sub}")
            return
        if msg.view != s.view:
            self._reply_error(msg, _wire.ERR_BAD_REQUEST,
                              f"subscription {msg.sub} is to view {s.view!r}")
            return
        try:
            v, resolved = self.p.resolve(s.view, msg.data_view, self.caps)
        except _wire.MessageError as e:
            self._reply_error(msg, e.code, e.message)
            return
        self.p.leave(self, s)
        s.resolved = resolved
        s.view_id = v.id
        self.queue(_wire.ViewReply(msg.request_id, msg.sub, s.view, data_view=resolved))
        self.p.join(self, s)

    def drop(self, sub: int) -> None:
        s = self.subs.pop(sub, None)
        if s is not None:
            self.p.leave(self, s)

    def drop_all(self) -> None:
        for sub in list(self.subs):
            self.drop(sub)

    # -- from the pump ----------------------------------------------------------
    def offer_snapshot(self, sub: int, snap: SnapData) -> None:
        s = self.subs.get(sub)
        if s is None:
            return
        if s.snap is not None:
            self.stats["superseded"] += 1
        s.snap = snap
        self.wake.set()

    def views_changed(self, views: dict) -> None:
        """The view list changed: end subscriptions whose view went away or was
        re-created, and send the new list."""
        for sub, s in list(self.subs.items()):
            v = views.get(s.view)
            if v is None or v.id != s.view_id:
                self.drop(sub)
        if self.attached:
            self.queue_views()

    # -- outgoing ---------------------------------------------------------------
    def next_frame(self, now: float):
        self._sending_eval = None
        self._sending_required = False
        if self.overflow:
            raise _Fatal(CLOSE_OVERFLOW, "control queue full")
        if self._required_failed:
            raise _Fatal(_wire.CLOSE_PROTOCOL_ERROR, "cannot deliver evaluation outcome")
        if self.pong is not None:
            nonce, self.pong = self.pong, None
            return _wire.encode(_wire.Pong(nonce)), None
        while self.control:
            item = self.control.popleft()
            if item is _VIEWS:
                msg = self.p.views_msg(self) if self.attached else _wire.Views([], None)
                try:
                    frame = _wire.encode(msg)
                except _wire.WireError:
                    if self._scoped_delivery:
                        raise _Fatal(_wire.CLOSE_PROTOCOL_ERROR, "cannot encode evaluation view list") from None
                    raise
                if _wire.CAP_EVAL_FULL_OCCLUDE in self.caps:
                    self._announced_views = {entry["name"]: entry["id"] for entry in msg.views}
                self._sending_required = self._scoped_delivery
                return frame, None
            if isinstance(item, _RequiredFrame):
                self.control_bytes -= len(item.frame)
                self._sending_required = True
                if item.offer is None:
                    return item.frame, None
                view, view_id = item.offer
                if self._announced_views.get(view) == view_id:
                    return item.frame, None
                try:
                    return _wire.encode(_eval_view_error(item.request_id)), None
                except _wire.WireError:
                    raise _Fatal(_wire.CLOSE_PROTOCOL_ERROR, "cannot encode evaluation refusal") from None
            if type(item) is tuple and item[0] is _COALESCED:
                frame = self._coalesced.pop(item[1], None)
                if frame is None:
                    continue
                self.control_bytes -= len(frame)
                return frame, None
            self.control_bytes -= len(item)
            return item, None
        wait = None
        # series before snapshots; every subscription at its own rate
        for s in self.subs.values():
            if s.series is None:
                continue
            h = self.p.history(s.series)
            if h is None or s.next >= h.total:
                continue
            due = s.last_sent + s.interval - now
            if due > 0:
                wait = due if wait is None else min(wait, due)
                continue
            start = max(s.next, h.first())
            stop = min(h.total, start + _wire.SERIES_MAX_VALUES)
            vals = h.values(start, stop)
            stamps = (h.stamps_slice(start, stop)
                      if _wire.CAP_TIMELINES in self.caps and h.has_stamps else None)
            s.next = stop
            s.last_sent = now
            self.stats["series_sent"] += 1
            self.stats["series_values"] += stop - start
            return _wire.encode_parts(_wire.Series(s.sub, s.view, start, h.total, h.stamp_ns,
                                                   vals, stamps=stamps)), None
        if self.scenes is not None:          # 3.2 draft: scene messages after series
            frame, due = self.scenes.next_frame(now)
            if frame is not None:
                self.stats["scenes_sent"] += 1
                return frame, None
            if due is not None:
                wait = due if wait is None else min(wait, due)
        best = None
        for s in self.subs.values():
            if s.snap is None:
                continue
            due = s.last_sent + s.interval - now
            if due > 0:
                wait = due if wait is None else min(wait, due)
                continue
            if best is None or s.last_sent < best.last_sent:
                best = s
        if best is not None:
            snap, best.snap = best.snap, None
            best.last_sent = now
            try:
                frame = self._snapshot_frame(best.sub, snap, _wire.CAP_TIMELINES in self.caps,
                                             _wire.CAP_PROGRAMS in self.caps)
            except _wire.WireError:
                self.p.counters["encode_failed"] += 1
                if snap.eval_id is not None and _wire.CAP_EVAL_FULL_OCCLUDE in self.caps:
                    self.fail_snapshot(best, "The evaluation snapshot could not be encoded.")
                return self.next_frame(now)
            if _wire.CAP_EVAL_FULL_OCCLUDE in self.caps:
                self._sending_eval = snap.eval_id
                self._sending_required = snap.eval_id is not None
            best.snapshots_sent += 1
            self.stats["snapshots_sent"] += 1
            return frame, None
        return None, wait

    @staticmethod
    def _snapshot_frame(sub: int, snap: SnapData, stamped: bool = False, cadence: bool = False):
        r = snap.red
        stamp = None
        if stamped and snap.stamp_steps is not None:
            import numpy
            step, wall = snap.stamp_steps
            stamp = numpy.array([_wire.STAMP_ABSENT if step is None else step, wall],
                                dtype=numpy.int64)
        return _wire.encode_parts(_wire.Snapshot(
            sub, snap.view, snap.seq, snap.stamp_ns, snap.kind, snap.resolved, snap.data,
            aux=snap.aux, colormap=r.colormap, flags=r.flags, vmin=r.vmin, vmax=r.vmax,
            stats=snap.stats, axes=r.axes, tile=r.tile, points_dims=r.points_dims,
            label_count=r.label_count, stamp=stamp,
            cadence=snap.cadence if cadence and snap.cadence else None,
            sample_rate=snap.sample_rate))

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.drop_all()
        if self.attached:
            self.attached = False
            self.p.attached_changed(-1)


# ===========================================================================
# the session: views, groups, publishing (network thread)
# ===========================================================================
class _Producer:
    controls = None                            # 3.1: the server's caliper._net_controls.ControlsPort
    stream_file = None                         # serve()'s StreamFile, told when the view list changes

    def __init__(self, ring: NetRing, identity: dict, transport: "NetTransport"):
        self.ring = ring
        self.identity = identity
        self.transport = transport
        self.links: set[Link] = set()
        self.views_version = -1
        self.hist: dict = {}                       # SeriesState -> _History
        self.events: collections.deque = collections.deque(maxlen=_wire.MAX_QUEUED_EVENTS)
        self.handlers: list[Callable] = []
        self._event_q: queue.SimpleQueue | None = None
        self.counters = collections.Counter()

    # -- identity and lists -----------------------------------------------------
    def sessions_msg(self, capabilities: list) -> _wire.Sessions:
        with self.ring.lock:
            n = len(self.ring.views)
        return _wire.Sessions([dict(self.identity, state=_wire.SESSION_LIVE, views=n,
                                    capabilities=capabilities)])

    def capabilities(self, allow_full_occlusion: bool) -> list:
        from ._net_controls import capabilities, eval_full_occlude_enabled
        caps = capabilities(self.controls is not None) + [_wire.CAP_SCENES, _wire.CAP_SCENE_PIECES,
                                                           _wire.CAP_TIMELINES]
        if _wire.CAP_INTERPRETATION in caps and allow_full_occlusion and eval_full_occlude_enabled():
            caps.append(_wire.CAP_EVAL_FULL_OCCLUDE)
        if _wire.CAP_PROGRAMS in caps:               # pieces: RESOURCE and the relayed draw halves
            caps.append(_wire.CAP_RESOURCES)
        if _audio_enabled():
            caps.append(_wire.CAP_AUDIO)
        return sorted(caps)

    def views_msg(self, link: Link | None = None) -> _wire.Views:
        with self.ring.lock:
            entries = [v.entry() for v in self.ring.views.values()][:_wire.MAX_VIEWS]
        if link is not None and self.controls is not None and _wire.CAP_SELECTION in link.caps:
            entries = self.controls.annotate(entries)
        if link is None or _wire.CAP_SCENES not in link.caps:          # 3.2 draft
            entries = [e for e in entries if e["kind"] != _wire.Kind.SCENE]
        if not _audio_enabled() or link is None or _wire.CAP_AUDIO not in link.caps:
            entries = [e for e in entries if e["kind"] != _wire.Kind.AUDIO]
        timelines = None
        if link is not None and _wire.CAP_TIMELINES in link.caps:
            timelines = [{"name": "step", "kind": "sequence"},
                         {"name": "time", "kind": "time", "epoch": True}]
        return _wire.Views(entries, self.identity["id"], timelines=timelines)

    def attached_changed(self, delta: int) -> None:
        self.transport.n_attached = max(0, self.transport.n_attached + delta)
        self.ring.changed()

    # -- subscriptions ------------------------------------------------------------
    def resolve(self, name: str, request: dict | None, caps=None):
        """The view and its resolved data view. ``caps``, the capabilities of the
        peer that subscribes: a scene is unknown to a peer without "scenes",
        whatever data view it names (3.2 draft)."""
        with self.ring.lock:
            v = self.ring.views.get(name)
            entry = v.entry() if v is not None else None
        if (v is None
                or (caps is not None and v.kind == _wire.Kind.SCENE and _wire.CAP_SCENES not in caps)
                or (v.kind == _wire.Kind.AUDIO
                    and (not _audio_enabled() or (caps is not None and _wire.CAP_AUDIO not in caps)))):
            raise _wire.MessageError(_wire.ERR_UNKNOWN_VIEW, f"no view {name!r}")
        try:
            if v.kind == KIND_SERIES:
                return v, _wire.resolve_data_view(entry, request, retain=SERIES_RETAIN)
            if v.kind == _wire.Kind.SCENE:                          # 3.2 draft
                return v, _wire.resolve_scene_data_view(entry, request)
            if v.kind == _wire.Kind.AUDIO:                          # 3.2 draft
                return v, _wire.resolve_data_view(entry, request)
            return v, self.ring.engine.resolve(entry, request)
        except _wire.MessageError:
            raise
        except Exception as e:                     # an engine bug: say so, keep the connection
            raise _wire.MessageError(_wire.ERR_INTERNAL, f"{type(e).__name__}: {e}") from None

    def join(self, link: Link, s: Sub, confirmation=None) -> bool | None:
        if s.kind == _wire.Kind.SCENE:                              # 3.2 draft
            from ._net_scene import route_of
            route_of(self.ring).join(link, s)
            return
        if s.kind == KIND_SERIES:
            st = self.ring.series.get(s.view)
            if st is None:
                return
            got, s_busy = self._pump_series(st)
            h = self.history(st)
            back = s.resolved["budget"]["max_backfill"]
            s.series = st
            s.next = max(h.first(), h.total - back)
            if got and st.watched:
                for ln in self.links:
                    if any(x.series is st for x in ln.subs.values()):
                        ln.wake.set()
            st.watched = True
            link.wake.set()
            self.ring.changed()
            if s_busy or st.q:
                self.ring._wake()
            return
        with self.ring.lock:
            v = self.ring.views.get(s.view)
            if self.ring.closed or v is None or v.id != s.view_id:
                return
            key = canonical(s.resolved)
            g = v.groups.get(key)
            if g is None:
                g = v.groups[key] = Group(s.view, s.resolved, key)
            g.subs[(link, s.sub)] = s
            g.update_rate()
            s.group = g
            if s.kind == _wire.Kind.AUDIO:
                latest = v.latest
                snap = self._copy_snapshot(latest.pending(v, g)) if latest is not None else None
            else:
                saved = v.retained.get(key)
                if saved is not None and saved.source_epoch is not v.source_epoch(s.resolved.get("source")):
                    del v.retained[key]
                    saved = None
                snap = saved.payload if saved is not None else None
            if confirmation is None:
                self._open_snapshot_sub(link, s, g, snap)
                opened = True
            else:
                opened = False
                try:
                    opened = self._open_snapshot_sub(link, s, g, snap, confirmation)
                finally:
                    if not opened:
                        g.subs.pop((link, s.sub))
                        s.group = None
                        if g.subs:
                            g.update_rate()
                        else:
                            del v.groups[key]
                if not opened:
                    return False
        self.ring.changed()
        return opened

    def _open_snapshot_sub(self, link: Link, s: Sub, group: Group, snap, confirmation=None) -> bool:
        if confirmation is not None and not link.queue_required(confirmation):
            return False
        if snap is not None:
            link.offer_snapshot(s.sub, snap)
        return True

    def leave(self, link: Link, s: Sub) -> None:
        s.snap = None
        if s.kind == _wire.Kind.SCENE:                              # 3.2 draft
            from ._net_scene import route_of
            route_of(self.ring).leave(link, s)
            return
        if s.series is not None:
            st = s.series
            s.series = None
            st.watched = any(x.series is st for ln in self.links for x in ln.subs.values())
            self.ring.changed()
            return
        g = s.group
        if g is None:
            return
        s.group = None
        with self.ring.lock:
            g.subs.pop((link, s.sub), None)
            if g.subs:
                g.update_rate()
            else:
                if isinstance(self.ring, _DeliveryRing):
                    self.ring.replay_waiting.discard(g)
                v = self.ring.views.get(g.view)
                if v is not None and v.groups.get(g.key) is g:
                    del v.groups[g.key]
        self.ring.changed()

    def history(self, st) -> _History | None:
        h = self.hist.get(st)
        if h is None and st is not None:
            h = self.hist[st] = _History()
        return h

    # -- events -------------------------------------------------------------------
    def event(self, link: Link, msg: _wire.Event) -> None:
        ev = {"view": msg.view, "type": msg.type, "detail": msg.detail, "sub": msg.sub,
              "seq": msg.seq, "data_view": msg.data_view, "connection": link.id,
              "time": time.time()}
        self.counters["events"] += 1
        self.events.append(ev)
        q = self._event_q
        if q is not None:
            q.put(ev)
        if msg.type == _wire.EVENT_SELECT and self.controls is not None:
            self.controls.on_select(link, msg)

    # -- the pump -----------------------------------------------------------------
    def pump_once(self) -> bool:
        """Publish what completed. Returns True while work is still in flight."""
        ring = self.ring
        if ring.views_version != self.views_version:
            with ring.lock:
                self.views_version = ring.views_version
                views = dict(ring.views)
                live = set(ring.series.values())
            for st in [st for st in self.hist if st not in live]:
                del self.hist[st]
            for link in list(self.links):
                link.views_changed(views)
            sf = self.stream_file
            if sf is not None:
                sf.views(views)
        busy = False
        with ring.lock:
            pend = ring.pending
            ready = [p for p in pend if p.ready()]
            if ready:
                ring.pending = [p for p in pend if p not in ready]
            busy = len(ring.pending) > 0
        self._send_replay_failures()
        for p in ready:
            self.transport.publish(p.view, Slot(0, p.stage.data, p.stage.stats, p.stage.aux,
                                                p.event), _NetMeta(p))
        scenes = ring.__dict__.get("scenes")                        # 3.2 draft
        if scenes is not None and scenes.pump():
            busy = True
        for st in list(ring.series.values()):
            got, s_busy = self._pump_series(st)
            if s_busy:
                busy = True
            if got and st.watched:
                for link in self.links:
                    for s in link.subs.values():
                        if s.series is st:
                            link.wake.set()
                            break
        return busy

    def _send_replay_failures(self) -> None:
        ring = self.ring
        if not isinstance(ring, _DeliveryRing):
            return
        with ring.lock:
            failures = []
            while ring.replay_failures:
                link, sub, eval_id = ring.replay_failures.popleft()
                result = ring.evaluations.get(sub.view)
                if (result is not None and result.view_id == sub.view_id and result.eval_id == eval_id
                        and weakref.ref(sub) in result.missed):
                    failures.append((link, sub))
        for link, sub in failures:
            link.fail_snapshot(sub, "The evaluation replay could not be staged.")

    def _pump_series(self, st) -> tuple[bool, bool]:
        q = st.q
        got = False
        busy = False
        floats, stamps, stamp = [], [], 0
        while q:
            item = q[0]
            if isinstance(item, tuple):
                floats.append(item[0])
                stamp = item[1]
                if len(item) >= 4:
                    stamps.append((item[2], item[3]))
            else:
                if floats:
                    self.history(st).append(floats, stamp, stamps or None)
                    floats, stamps = [], []
                if not item.ready():
                    busy = True
                    break
                h = self.history(st)
                c_stamps = None
                if item.stamps:
                    c_stamps = h._np.empty((item.n, 2), dtype=h._np.int64)
                    at = 0
                    for cnt, step, wall in item.stamps:
                        c_stamps[at:at + cnt, 0] = step
                        c_stamps[at:at + cnt, 1] = wall
                        at += cnt
                h.append(item.buf.numpy()[:item.n], item.stamp_ns, c_stamps)
            q.popleft()
            got = True
        if floats:
            self.history(st).append(floats, stamp, stamps or None)
        return got, busy

    def _snapshot_view(self, p: Pending | _AudioPending) -> ViewState | None:
        """The current owner of a completed stage, with the ring lock held."""
        v = self.ring.views.get(p.view)
        if self.ring.closed or v is None or v.id != p.view_id:
            return None
        if p.kind == _wire.Kind.AUDIO:
            return v                 # audio already coalesces pending clips and keeps its own latest value
        if getattr(p, "eval_id", None) and p.seq < p.group.eval_seq:
            return None
        epoch = v.source_epoch(p.group.resolved.get("source"))
        if epoch is None or epoch is not p.source_epoch:
            return None
        current = v.retained.get(p.group.key)
        return v if current is None or p.seq > current.seq else None

    def deliver(self, p: Pending | _AudioPending) -> None:
        """Keep the latest completed host snapshot, even if its group went away."""
        eval_id = getattr(p, "eval_id", None)
        try:
            with self.ring.lock:
                available = self._snapshot_view(p) is not None
            if not available:
                if eval_id is not None:
                    self._fail_delivery(p, "The evaluation snapshot source is unavailable.")
                return
            snap = self._copy_snapshot(p)
        except Exception:
            if eval_id is None:
                raise
            self._fail_delivery(p, "The evaluation snapshot could not be copied.")
            return
        finally:
            p.stage.busy = False
            if isinstance(self.ring, _DeliveryRing) and (eval_id or p.group in self.ring.replay_waiting):
                self.ring.stage_released(p.group)
        try:
            with self.ring.lock:
                v = self._snapshot_view(p)
                if v is not None:
                    key = p.group.key
                    if eval_id is not None:
                        self._publish_snapshot(p.group, snap, eval_id=eval_id)
                    elif p.kind == _wire.Kind.AUDIO or not p.retain:
                        self._publish_snapshot(p.group, snap)
                    else:
                        v.retained[key] = Retained(p.seq, p.source_epoch, snap)
                        self._publish_snapshot(v.groups.get(key), snap)
            if v is None:
                if eval_id is not None:
                    self._fail_delivery(p, "The evaluation snapshot source is unavailable.")
                return
        except Exception:
            if eval_id is None:
                raise
            self._fail_delivery(p, "The evaluation snapshot could not be queued.")
            return
        self.counters["published"] += 1

    def _fail_delivery(self, pending, message):
        with self.ring.lock:
            view = self.ring.views.get(pending.view)
            if (view is None or view.id != pending.view_id or pending.seq < pending.group.eval_seq
                    or view.groups.get(pending.group.key) is not pending.group):
                return
            affected = list(pending.group.subs.items())
        for (link, _), sub in affected:
            if _wire.CAP_EVAL_FULL_OCCLUDE in link.caps:
                link.fail_snapshot(sub, message)

    def _copy_snapshot(self, p: Pending | _AudioPending) -> SnapData:
        stage, red = p.stage, p.red
        if p.kind == _wire.Kind.AUDIO:
            # Caliper.audio already owns the host PCM buffer and never reuses it.
            return SnapData(p.view, p.view_id, p.seq, p.stamp_ns, p.kind, p.group.resolved,
                            stage.data, None, p.stats_list, red, p.stamp_steps, sample_rate=p.sample_rate)
        data = stage.data.numpy().copy()
        aux = stage.aux.numpy().copy() if stage.aux is not None else None
        if red.stats is None:
            stats = host_stats(p.kind, data, aux)
        else:
            stats = stage.stats[:red.stats_count].numpy().tolist() if red.stats_count else []
        metadata = replace(red, data=None, aux=None, stats=None,
                           axes=copy.deepcopy(red.axes), tile=copy.deepcopy(red.tile))
        return SnapData(p.view, p.view_id, p.seq, p.stamp_ns, p.kind, p.group.resolved,
                        data, aux, stats, metadata, p.stamp_steps, p.cadence,
                        eval_id=getattr(p, "eval_id", None))

    def _publish_snapshot(self, group: Group | None, snap, eval_id=None) -> None:
        if group is not None:
            for link, sub in group.subs:
                link.offer_snapshot(sub, snap)


def host_stats(kind: int, data, aux) -> list:
    """The stats of a snapshot from its payload as sent (NaN left out, NaN when
    nothing is left), as caliper._netio computes them: heatmap [min, max];
    points [aux min, aux max, x min, x max, y min, y max, z min, z max]."""
    import numpy as np

    def rng(a):
        a = a[~np.isnan(a)] if a.size else a
        return [float(a.min()), float(a.max())] if a.size else [float("nan")] * 2
    if kind == KIND_HEATMAP:
        return rng(data.reshape(-1))
    if kind == KIND_POINTS:
        out = rng(aux) if aux is not None else [0.0, 0.0]
        for k in range(3):
            out += rng(data[:, k]) if k < data.shape[1] else [0.0, 0.0]
        return out
    return []


class _NetMeta(SnapshotMeta):
    """SnapshotMeta plus the pending entry the network route publishes."""

    def __init__(self, pending):
        super().__init__(kind=0, slot=0, seq=pending.seq, stamp_ns=pending.stamp_ns)
        self.pending = pending


# ===========================================================================
# the Transport of the route (caliper/_ring.py protocol)
# ===========================================================================
class NetTransport:
    """Where the network route's slots live (pinned host memory) and where
    completed snapshots go (the links). ``attached()`` is True while a viewer
    is attached and some view may be due now: an attribute read and a clock
    read, so a call between due times costs what it costs with no viewer."""
    n_attached = 0                      # the attached viewers; attached_changed() counts them

    def __init__(self):
        self.producer: _Producer | None = None
        self.server: "NetServer | None" = None
        self.ring = None

    def attached(self) -> bool:
        return self.n_attached > 0 and time.perf_counter() >= self.ring.next_due

    def alloc(self, name, spec, slot, role, shape, dtype):
        import torch
        return torch.empty(shape, dtype=dtype, pin_memory=spec.device.type != "cpu")

    def reading_slot(self, name: str) -> int:
        return -1

    def publish(self, name: str, slot: Slot, meta: SnapshotMeta) -> None:
        self.producer.deliver(meta.pending)

    def remove(self, name: str) -> None:
        if self.server is not None:
            self.server.ring.forget(name)

    def stats(self) -> dict:
        return self.server.stats() if self.server is not None else {}

    def close(self) -> None:
        if self.server is not None:
            self.server.close()


# ===========================================================================
# the listener
# ===========================================================================
def _response(status: int, body: bytes, ctype: str = "text/plain; charset=utf-8"):
    from websockets.datastructures import Headers
    from websockets.http11 import Response
    h = Headers()
    h["Content-Type"] = ctype
    h["Content-Length"] = str(len(body))
    h["Cache-Control"] = "no-store"
    h["X-Content-Type-Options"] = "nosniff"
    h["Connection"] = "close"
    return Response(status, HTTPStatus(status).phrase, h, body)


def _static(path: str, origin: str | None = None):
    """The viewer page and its files, or None for a 404. Public code with no
    data, so no token; a cross-origin request from an origin the protocol
    accepts (a notebook page fetching the widget's modules) gets that origin
    back in Access-Control-Allow-Origin, never a wildcard."""
    r = _static_file(path)
    if r is not None and origin is not None and origin_ok(origin):
        r.headers["Access-Control-Allow-Origin"] = origin
        r.headers["Vary"] = "Origin"
    return r


def _static_file(path: str):
    try:
        from . import _assets
    except ImportError:
        _assets = None
    if _assets is None or not _assets.asset_names():
        return _response(200, _NOT_BUILT, "text/html; charset=utf-8") if path in ("/", "/index.html") else None
    try:
        name = _assets.name_for_url_path(path)
        body = _assets.read_asset(name)
    except FileNotFoundError:
        if path in ("/", "/index.html"):
            return _response(200, _NOT_BUILT, "text/html; charset=utf-8")
        return None
    except ValueError:
        return None
    return _response(200, body, _assets.content_type(name))


def _ws_header(n: int) -> bytes:
    """RFC 6455 header of an unmasked, unfragmented binary frame of n bytes."""
    if n < 126:
        return bytes((0x82, n))
    if n < 65536:
        return struct.pack("!BBH", 0x82, 126, n)
    return struct.pack("!BBQ", 0x82, 127, n)


async def _send_parts(ws, parts: list, n: int) -> None:
    """Send one binary message given as buffers without copying them.

    websockets copies a message twice while it frames it; for megabyte
    snapshots that is most of the network thread's time, and it holds the GIL
    the training loop needs. A server frame is unmasked, so this writes the
    2 to 10 header bytes and the buffers to the connection's transport in one
    call (asyncio sends a list with sendmsg, no copy), then waits for the write
    buffer with websockets' own flow control. Nothing else can write in between:
    the call does not yield. Falls back to ``ws.send`` when the connection is
    not open or the attributes are missing."""
    from websockets.protocol import State
    transport = getattr(ws, "transport", None)
    proto = getattr(ws, "protocol", None)
    if transport is None or proto is None or proto.state is not State.OPEN \
            or transport.is_closing():
        await ws.send(b"".join(parts))
        return
    transport.writelines([_ws_header(n), *parts])
    await ws.drain()


class _Listener:
    """The websockets server on 127.0.0.1 and the connections it accepts."""

    def __init__(self, server: "NetServer"):
        self.s = server
        self.ws_server = None
        self.port = 0
        self.conns: set = set()

    async def start(self, port: int) -> None:
        from websockets.asyncio.server import serve
        self.ws_server = await serve(
            self.handler, "127.0.0.1", port, process_request=self.process_request,
            compression=None, ping_interval=None, ping_timeout=None,
            max_size=_wire.MAX_FRAME_BYTES, max_queue=16, write_limit=WRITE_LIMIT,
            server_header=None, open_timeout=_wire.HANDSHAKE_TIMEOUT_MS / 1000,
            close_timeout=2, logger=_log)
        self.port = self.ws_server.sockets[0].getsockname()[1]

    def process_request(self, connection, request):
        s = self.s
        s.counters["http_requests"] += 1
        if not host_ok(request.headers.get("Host"), self.port):
            s.counters["refused_host"] += 1
            return _response(403, b"Forbidden: Host\n")
        if getattr(request, "method", "GET") != "GET":
            r = _response(405, b"Method Not Allowed\n")
            r.headers["Allow"] = "GET"
            return r
        path, _, query = request.path.partition("?")
        if path == _wire.PATH:
            if not origin_ok(request.headers.get("Origin")):
                s.counters["refused_origin"] += 1
                return _response(403, b"Forbidden: Origin\n")
            token = parse_qs(query, keep_blank_values=True).get(_wire.TOKEN_PARAM, [""])[0]
            if not hmac.compare_digest(token.encode("utf-8"), s.token.encode("utf-8")):
                s.counters["refused_token"] += 1
                return _response(403, b"Forbidden: token\n")
            if len(self.conns) >= MAX_CONNECTIONS:
                s.counters["refused_full"] += 1
            return None
        r = _static(path, request.headers.get("Origin"))
        if r is None:
            return _response(404, b"Not Found\n")
        s.counters["http_files"] += 1
        return r

    async def handler(self, ws) -> None:
        s = self.s
        self.conns.add(ws)
        link = None
        try:
            if len(self.conns) > MAX_CONNECTIONS:
                await ws.close(_wire.CLOSE_SERVER_FULL, "server full")
                return
            try:
                first = await asyncio.wait_for(ws.recv(), _wire.HANDSHAKE_TIMEOUT_MS / 1000)
            except asyncio.TimeoutError:
                await ws.close(_wire.CLOSE_HANDSHAKE_TIMEOUT, "The peer did not complete the handshake.")
                return
            if isinstance(first, str):
                await ws.close(_wire.CLOSE_UNSUPPORTED_DATA, "binary frames only")
                return
            try:
                hello = _wire.decode(first)
            except _wire.WireError as e:
                await ws.close(e.close_code, e.reason)
                return
            except _wire.MessageError as e:
                await self._fatal(ws, e.code, e.message, _wire.CLOSE_PROTOCOL_ERROR)
                return
            if isinstance(hello, _wire.Bye):
                await ws.close(_wire.CLOSE_NORMAL)
                return
            if not isinstance(hello, _wire.Hello):
                await self._fatal(ws, _wire.ERR_BAD_REQUEST, "the first message is hello",
                                  _wire.CLOSE_PROTOCOL_ERROR)
                return
            if hello.role != _wire.ROLE_VIEWER:
                await self._fatal(ws, _wire.ERR_UNSUPPORTED,
                                  "caliper.serve() accepts viewers only; producers connect "
                                  "to a hub", _wire.CLOSE_ROLE_REFUSED)
                return
            link = Link(s.producer, peer=str(ws.remote_address))
            link.software = hello.software
            ctl = s.producer.controls
            control = None
            if ctl is not None:
                from ._net_controls import peer_caps
                link.caps = peer_caps(hello.capabilities)
                if _wire.CAP_CONTROLS in link.caps:
                    control = link.may_control = ctl.allow
                # 3.2 draft: the resources of pieces and their draw halves go to a viewer that
                # announced "resources" beside "programs", which watch() turns on.
                if _wire.CAP_PROGRAMS in link.caps and _wire.CAP_RESOURCES in hello.capabilities:
                    link.caps = link.caps | {_wire.CAP_RESOURCES}
            if _wire.CAP_SCENES in hello.capabilities:            # 3.2 draft
                link.caps = link.caps | {_wire.CAP_SCENES}
                if _wire.CAP_SCENE_PIECES in hello.capabilities:  # the piece form of scene batches
                    link.caps = link.caps | {_wire.CAP_SCENE_PIECES}
            if _wire.CAP_TIMELINES in hello.capabilities:
                link.caps = link.caps | {_wire.CAP_TIMELINES}
            if _audio_enabled() and _wire.CAP_AUDIO in hello.capabilities:
                link.caps = link.caps | {_wire.CAP_AUDIO}
            caps = s.producer.capabilities(
                _wire.CAP_CONTROLS in link.caps and _wire.CAP_INTERPRETATION in link.caps
                and _wire.CAP_EVAL_FULL_OCCLUDE in hello.capabilities)
            if _wire.CAP_EVAL_FULL_OCCLUDE in caps:
                link.caps = link.caps | {_wire.CAP_EVAL_FULL_OCCLUDE}
            await ws.send(_wire.encode(_wire.Welcome(
                _wire.ROLE_PRODUCER, caps, s.software, s.identity,
                control=control)))
            s.producer.links.add(link)
            s.counters["connections"] += 1
            link.start(caps)
            await self.run(ws, link)
        except Exception as e:                    # a closed socket mid-handshake, a bug
            from websockets.exceptions import ConnectionClosed
            if not isinstance(e, (ConnectionClosed, asyncio.CancelledError)):
                s.counters["handler_errors"] += 1
                _log.debug("connection failed", exc_info=True)
        finally:
            self.conns.discard(ws)
            if link is not None:
                s.producer.links.discard(link)
                link.close()

    async def _fatal(self, ws, code: str, text: str, close_code: int) -> None:
        try:
            await ws.send(_wire.encode(_wire.Error(code, text, True)))
        finally:
            await ws.close(close_code, text[:120])

    async def run(self, ws, link: Link) -> None:
        tasks = {
            asyncio.create_task(self._reader(ws, link)),
            asyncio.create_task(self._writer(ws, link)),
            asyncio.create_task(self._heartbeat(link)),
        }
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        for t in done:
            exc = t.exception()
            if isinstance(exc, _Fatal):
                if exc.error and exc.code != _wire.CLOSE_NORMAL:
                    try:
                        await asyncio.wait_for(
                            ws.send(_wire.encode(_wire.Error(_wire.ERR_BAD_REQUEST, exc.error, True))), 1.0)
                    except Exception:
                        pass
                try:                                 # a peer that reads nothing cannot take the close
                    await asyncio.wait_for(ws.close(exc.code, exc.reason[:120]), 3.0)
                except asyncio.TimeoutError:
                    ws.transport.abort()
            elif exc is not None:
                raise exc
        await ws.close()

    async def _reader(self, ws, link: Link) -> None:
        from websockets.exceptions import ConnectionClosed
        while True:
            try:
                msg = await ws.recv()
            except ConnectionClosed:
                return
            if isinstance(msg, str):
                raise _Fatal(_wire.CLOSE_UNSUPPORTED_DATA, "binary frames only")
            link.handle(msg)
            if link.overflow:
                raise _Fatal(CLOSE_OVERFLOW, "control queue full")

    async def _heartbeat(self, link: Link) -> None:
        loop = asyncio.get_running_loop()
        interval = _wire.PING_INTERVAL_MS / 1000
        timeout = _wire.PONG_TIMEOUT_MS / 1000
        next_ping = loop.time() + interval
        for seq in itertools.count(1):
            await asyncio.sleep(max(0, next_ping - loop.time()))
            nonce = seq & 0xFFFFFFFF
            ping = _PendingPing(nonce, _wire.encode(_wire.Ping(nonce)), loop.create_future(), loop.create_future())
            link._pending_ping = ping
            if not link.push(ping.frame):
                raise _Fatal(CLOSE_OVERFLOW, "control queue full")
            sent = await ping.sent
            if not ping.reply.done():
                await asyncio.wait({ping.reply}, timeout=max(0, sent + timeout - loop.time()))
            if not ping.reply.done():
                raise _Fatal(_wire.CLOSE_IDLE_TIMEOUT, "The peer did not answer the ping.")
            link._pending_ping = None
            next_ping = sent + interval

    async def _writer(self, ws, link: Link) -> None:
        mono = time.monotonic
        while True:
            frame, wait = link.next_frame(mono())
            if frame is None:
                link.wake.clear()
                frame, wait = link.next_frame(mono())
                if frame is None:
                    await link.wake.wait(wait)
                    continue
            eval_id = link._sending_eval
            start = _load_log.monotonic_ns() if eval_id and _load_log.enabled else None
            try:
                if type(frame) is tuple:
                    parts, n = frame
                    await _send_parts(ws, parts, n)
                else:
                    ping = link._pending_ping
                    if ping is not None and ping.frame is frame:
                        # ws.send() waits for flow control. For this frame, wait until the
                        # transport has written all buffered bytes before arming the deadline.
                        low, high = ws.transport.get_write_buffer_limits()
                        ws.transport.set_write_buffer_limits(high=0, low=0)
                        try:
                            ping.started = True
                            await ws.send(frame)
                            ping.sent.set_result(asyncio.get_running_loop().time())
                        finally:
                            ws.transport.set_write_buffer_limits(high=high, low=low)
                    else:
                        await ws.send(frame)
                    n = len(frame)
            except Exception:
                if link._sending_required:
                    raise _Fatal(_wire.CLOSE_PROTOCOL_ERROR, "cannot send evaluation outcome") from None
                raise
            if start is not None:
                _load_log.record("pen.sender", eval_id, start)
            link.stats["frames_out"] += 1
            link.stats["bytes_out"] += n

    async def shutdown(self) -> None:
        bye = _wire.encode(_wire.Bye(_wire.BYE_SHUTDOWN, "the producer is closing"))
        conns = list(self.conns)

        async def close_one(ws):
            try:
                await asyncio.wait_for(ws.send(bye), 1.0)
            except Exception:
                pass
            try:
                await asyncio.wait_for(ws.close(_wire.CLOSE_GOING_AWAY, "shutdown"), 2.0)
            except Exception:
                pass
        await asyncio.gather(*(close_one(ws) for ws in conns), return_exceptions=True)
        if self.ws_server is not None:
            self.ws_server.close()
            try:
                await asyncio.wait_for(self.ws_server.wait_closed(), 3.0)
            except asyncio.TimeoutError:
                pass


# ===========================================================================
# the server object
# ===========================================================================
class NetServer:
    """The running stream server, returned by [`serve`][caliper.serve].

    It works as a context manager that closes the server on exit.

    Attributes:
        url (str): The link of the viewer page, with the token.
        stream_url (str): The `ws://` URL of the stream, with the token.
        port (int): The port the server listens on.
        token (str): The session token.
        closed (bool): `True` once the server is stopped.
    """

    _stream_file = None                 # serve()'s StreamFile while it listens

    def __init__(self, port: int = 0, *, engine=None, control: bool = True):
        port = int(port)
        if not 0 <= port <= 65535:
            raise ValueError(f"port must be in 0..65535, got {port}")
        self.token = secrets.token_urlsafe(24)
        self.counters = collections.Counter()
        self.closed = False
        pid = os.getpid()
        self.identity = {"id": f"clp-{pid}-{secrets.token_hex(3)}", "script": _script_name(),
                         "pid": pid, "start_unix_ms": int(time.time() * 1000)}
        from . import __version__
        self.software = {"name": "caliper-python", "version": __version__}
        self.transport = NetTransport()
        self.transport.server = self
        self._loop = asyncio.new_event_loop()
        self._pump_wake: _Wake | None = None
        self._pump_idle = True
        self.ring = _DeliveryRing(engine, wake=self._wake)
        self.transport.ring = self.ring
        self.producer = _Producer(self.ring, self.identity, self.transport)
        self.transport.producer = self.producer
        self._listener = _Listener(self)
        self._thread = threading.Thread(target=self._run, name="caliper.net", daemon=True)
        self._started = threading.Event()
        self._error: BaseException | None = None
        self._pump_task = None
        self._events_thread: threading.Thread | None = None
        self._thread.start()
        fut = asyncio.run_coroutine_threadsafe(self._start(port), self._loop)
        try:
            fut.result(15)
        except BaseException:
            self._stop_loop()
            raise
        self.port = self._listener.port
        self.url = f"http://127.0.0.1:{self.port}/?token={self.token}"
        self.stream_url = f"ws://127.0.0.1:{self.port}{_wire.PATH}?{_wire.TOKEN_PARAM}={self.token}"
        from ._net_controls import ControlsPort
        self.producer.controls = ControlsPort(self, control, native=False)

    @property
    def control(self) -> bool:
        """Whether viewers may control the run, as `serve()` was told."""
        c = self.producer.controls
        return c is not None and c.allow

    @property
    def session(self) -> str:
        """The session id that viewers see, `clp-<pid>-<6 hex>`."""
        return self.identity["id"]

    # -- the network thread -------------------------------------------------------
    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_forever()
        finally:
            # Finish every task here, on this loop: a websockets task left
            # pending (a stalled viewer at shutdown) would otherwise be
            # collected on another thread, whose loop would get its async
            # generators to close.
            try:
                left = [t for t in asyncio.all_tasks(self._loop) if not t.done()]
                for t in left:
                    t.cancel()
                if left:
                    self._loop.run_until_complete(asyncio.wait(left, timeout=2.0))
                self._loop.run_until_complete(self._loop.shutdown_asyncgens())
            except Exception:
                pass
            self._loop.close()

    async def _start(self, port: int) -> None:
        self._pump_wake = _Wake()
        await self._listener.start(port)
        self._pump_task = asyncio.ensure_future(self._pump())

    def _wake(self) -> None:
        """From the training thread: something new for the pump."""
        if self._pump_idle and not self.closed:
            self._pump_idle = False
            try:
                self._loop.call_soon_threadsafe(self._pump_wake.set)
            except RuntimeError:                      # the loop has closed
                pass

    async def _pump(self) -> None:
        p = self.producer
        while True:
            t0 = time.thread_time()
            try:
                busy = p.pump_once()
            except Exception:
                self.counters["pump_errors"] += 1
                _log.debug("pump failed", exc_info=True)
                busy = False
            self.ring.publish_s += time.thread_time() - t0   # the sender's share of the cadence
            if busy or any(st.watched and st.q for st in list(self.ring.series.values())):
                await asyncio.sleep(POLL_S)
                continue
            self._pump_idle = True
            self._pump_wake.clear()
            # A wake does nothing while the pump runs (_wake). Thus every change that a wake
            # signals is checked again once the pump is idle, so that a change made during the
            # pass above does not wait for the idle poll.
            sc = self.ring.__dict__.get("scenes")
            if (self.ring.pending or self.ring.views_version != p.views_version
                    or (sc is not None and sc.pending)
                    or any(st.watched and st.q for st in list(self.ring.series.values()))):
                continue
            await self._pump_wake.wait(IDLE_S)
            self._pump_idle = False

    # -- events --------------------------------------------------------------------
    def on_event(self, fn: Callable[[dict], Any]) -> Callable[[dict], Any]:
        """Call `fn(event)` for every viewer event from now on.

        An event is a dict with `view`, `type` (`"select"`, `"pick"` or `"hover"`), `detail`, `sub`,
        `seq`, `data_view`, `connection` and `time`. The `detail` is in source indices, as the
        [Wire Protocol](../reference/data-messages.md#events) reference lists for each kind. Events
        are data for Python code to read, and nothing in them runs as a command.

        The functions run on a thread named `caliper.events`, never on the training thread. An
        exception in one becomes a `RuntimeWarning` and does not stop the others. The server keeps
        at most 256 unread events for `events()` and drops the oldest.

        Args:
            fn (Callable[[dict], object]): The function to call with each event.

        Returns:
            Callable[[dict], object]: `fn`, so the method also works as a decorator.

        Raises:
            TypeError: When `fn` is not callable.
        """
        if not callable(fn):
            raise TypeError("on_event() takes a callable")
        p = self.producer
        p.handlers.append(fn)
        if self._events_thread is None:
            p._event_q = queue.SimpleQueue()
            self._events_thread = threading.Thread(target=self._dispatch_events,
                                                   name="caliper.events", daemon=True)
            self._events_thread.start()
        return fn

    def remove_event_handler(self, fn) -> bool:
        """Stop calls to `fn`.

        Args:
            fn (Callable[[dict], object]): A function registered with `on_event`.

        Returns:
            bool: `True` if the function was registered.
        """
        try:
            self.producer.handlers.remove(fn)
            return True
        except ValueError:
            return False

    def _dispatch_events(self) -> None:
        q = self.producer._event_q
        while True:
            ev = q.get()
            if ev is None:
                return
            for fn in list(self.producer.handlers):
                try:
                    fn(ev)
                except Exception as e:
                    warnings.warn(f"caliper: event handler {fn!r} raised {type(e).__name__}: {e}",
                                  RuntimeWarning, stacklevel=1)

    def events(self) -> list[dict]:
        """Return the events received since the last call, oldest first, and clear them.

        The call never blocks. The server keeps at most 256 unread events and drops the oldest.

        Returns:
            list[dict]: The events, in the form that `on_event` describes.
        """
        out = []
        d = self.producer.events
        while True:
            try:
                out.append(d.popleft())
            except IndexError:
                return out

    # -- inspection ----------------------------------------------------------------
    def stats(self) -> dict:
        """Return the state and the counters of the server.

        Returns:
            dict: `url`, `port`, `session`, `closed`, `attached` (connected viewers), `connections`,
                `views` (per view its `id`, `kind`, `groups` of subscriptions with one data view,
                and `seq`), `series` (values retained per series) and counters.
        """
        p = self.producer
        links = []
        for ln in list(p.links):
            links.append({"id": ln.id, "peer": ln.peer, "attached": ln.attached,
                          "subscriptions": len(ln.subs), "control_frames": len(ln.control),
                          "control_bytes": ln.control_bytes, **dict(ln.stats)})
        with self.ring.lock:
            views = {n: {"id": v.id, "kind": v.kind, "groups": len(v.groups), "seq": v.seq}
                     for n, v in self.ring.views.items()}
        return {"url": self.url, "port": self.port, "session": self.session,
                "closed": self.closed, "attached": self.transport.n_attached,
                "connections": links, "views": views, "ring": dict(self.ring.counters),
                "server": dict(self.counters), "producer": dict(p.counters),
                "series": {st.name: self.producer.hist[st].total
                           for st in list(self.producer.hist)}}

    # -- lifetime -------------------------------------------------------------------
    def close(self) -> None:
        """Deliver what is pending for about a second, end every connection and stop the server.

        The call may be made more than once. It also runs at `caliper.close()` and at interpreter
        exit, and it removes the stream file.
        """
        if self.closed:
            return
        if self._stream_file is not None:
            self._stream_file.remove()          # the app stops listing it before it goes
        if self._loop.is_running() and threading.current_thread() is not self._thread:
            try:
                # gathered series values (moved only if this thread gathered
                # them) and queued snapshots
                self.ring.flush(timeout=1.0)
                asyncio.run_coroutine_threadsafe(self._drain(1.0), self._loop).result(3)
            except Exception:
                pass
        self.closed = True
        self.ring.close()
        self.transport.n_attached = 0
        _unroute(self)
        if self._loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop)
            try:
                fut.result(10)
            except Exception:
                pass
        self._stop_loop()
        q = self.producer._event_q
        if q is not None:
            q.put(None)

    async def _drain(self, timeout: float) -> None:
        """Publish what completed, hand over the replies and the run state that the controls
        stored, and let the writers send it all. A run state that waits for its data goes out
        when the data went, or at ``timeout`` with FINAL_S more for the writers to send it."""
        end = time.monotonic() + timeout
        ctl = self.producer.controls
        final = False
        while True:
            busy = self.producer.pump_once()
            if ctl is not None:
                ctl.flush(final=final)
            links = list(self.producer.links)
            if not busy and not self.ring.pending and (ctl is None or not ctl.pending()) and all(
                    not ln.control and all(s.snap is None and (s.series is None or s.next >= (
                        self.producer.history(s.series).total)) for s in ln.subs.values())
                    for ln in links):
                return
            now = time.monotonic()
            if now >= end:
                if final:
                    return
                final, end = True, now + FINAL_S
            await asyncio.sleep(0.005)

    async def _shutdown(self) -> None:
        if self._pump_task is not None:
            self._pump_task.cancel()
        await self._listener.shutdown()

    def _stop_loop(self) -> None:
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(5)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self.closed else "running"
        return f"<caliper.NetServer {redact(self.url)} {state}>"


class NetRoute:
    """The route caliper/__init__.py keeps for the server (as ``_Route``).
    Series reach it through ``caliper._series_tap``, not its ring."""
    sync = False
    taps_series = True

    def __init__(self, server: NetServer):
        self.server = server
        self.transport = server.transport
        self.ring = server.ring

    @property
    def closed(self) -> bool:
        return self.server.closed

    def close(self) -> None:
        self.server.close()

    def __repr__(self) -> str:
        return "serve"


# ===========================================================================
# caliper.serve()
# ===========================================================================
def current_server() -> NetServer | None:
    """The running server, or None."""
    import caliper
    s = getattr(caliper, "_server", None)
    return s if s is not None and not s.closed else None


_said_python_sender = False


def _make_server(port: int, control: bool = True) -> NetServer:
    """The native sender (caliper._netio) when it is built, else the Python
    sender, which says once what that costs. ``CALIPER_NETIO=0`` forces the
    Python sender."""
    global _said_python_sender
    if os.environ.get(CALIPER_NETIO, "1") != "0":
        try:
            from . import _netio  # noqa: F401
        except ImportError:
            pass
        else:
            from ._net_native import NativeServer
            return NativeServer(port, control=control)
        if not _said_python_sender:
            _said_python_sender = True
            print("caliper: the native network sender (caliper._netio) is not built, so serve() "
                  "sends from Python, which costs a training loop about 5 to 9 % of its steps "
                  "while a viewer watches; build it with `python scripts/build_netio.py`.",
                  file=sys.stderr, flush=True)
    return NetServer(port, control=control)


def _add_route(s) -> None:
    """Make ``s`` this process's network route (under caliper.LOCK)."""
    import caliper
    global _producer
    route = NetRoute(s)
    s._route = route
    caliper._extra_routes.append(route)
    caliper._set_routes()
    caliper._series_tap = s.ring.tap
    sc = sys.modules.get("caliper._scene")      # 3.2 draft: list the scenes made before
    if sc is not None:
        sc.attach_ring(s.ring)
    caliper._list_offered(s.ring, caliper._dataview.REGISTRY.fetchable())   # and the offered views
    _producer = s


_producer = None                     # the route's server: serve()'s, or connect()'s without a listener


def serve(port: int = 0, control: bool = True) -> NetServer:
    """Start (or return) the stream server of this process. See caliper.serve."""
    import caliper
    with caliper.LOCK:
        s = current_server()
        if s is not None:
            return s
        p = _producer
        if p is not None and not p.closed and not getattr(p, "listening", True):
            p.listen(port, control=control)   # connect() came first: one producer, now listening too
            s = p
            scope = p._stream_scope
        else:
            scope = _stream_scope()
            s = _make_server(port, control)
            _add_route(s)
        caliper._server = s
        sf = StreamFile(s, scope)
        s._stream_file = sf
        s.producer.stream_file = sf
        sf.write()
    print(s.url, flush=True)
    from ._assets import note_missing_views
    note_missing_views()
    return s


# ---------------------------------------------------------------------------
# the stream file: how the Caliper app on this machine finds serve()'s stream
# ---------------------------------------------------------------------------
class AppDataRefused(RuntimeError):
    """A test or hidden run asked for the app-data folder without a data folder
    of its own (app_data_dir())."""


def _test_run_reason() -> str:
    """Why this process is a test or hidden run, "" when it is not, by the
    app's rule (src/app_paths.h, THE GUARD): CALIPER_HIDDEN=1, or a
    CALIPER_TEST_* variable that is set and not empty, such as the
    CALIPER_TEST_RUN=1 that ctest and the package's own tests set."""
    if os.environ.get(CALIPER_HIDDEN) == "1":
        return f"the hidden app ({CALIPER_HIDDEN}=1)"
    for k in sorted(os.environ):
        if k.startswith("CALIPER_TEST_") and os.environ[k]:
            return f"a test run ({k} is set)"
    return ""


def app_data_dir() -> str:
    """Caliper's app-data folder by the app's own rule (src/app_paths.cpp):
    $CALIPER_DATA_DIR when it is set and not empty, else the folder of the OS.
    A test or hidden run never gets the folder of the OS: it raises
    AppDataRefused, so that serve() and connect() fail with that message
    rather than writing into your own app-data folder."""
    d = os.environ.get(CALIPER_DATA_DIR)
    if d:
        return d
    home = os.path.expanduser("~")
    if sys.platform == "darwin":
        folder = os.path.join(home, "Library", "Application Support", "Caliper")
    elif os.name == "nt":
        folder = os.path.join(os.environ.get("APPDATA") or os.getcwd(), "Caliper")
    else:
        xdg = os.environ.get("XDG_DATA_HOME")
        folder = os.path.join(xdg, "caliper") if xdg else os.path.join(home, ".local", "share", "caliper")
    why = _test_run_reason()
    if why:
        raise AppDataRefused(f"caliper: {why} has no data folder of its own and would use your app-data "
                             f"folder {folder}; set {CALIPER_DATA_DIR} to a folder of its own")
    return folder


_LINUX_STREAMS = sys.platform == "linux"
STREAM_FILE_VERSION = 2 if _LINUX_STREAMS else 1
_stream_process = object()

if _LINUX_STREAMS:
    import fcntl

    # The fork handlers and each open and close use the same lock. A child
    # must not keep an open description that can keep a dead stream listed.
    _stream_fds: set[int] = set()
    _stream_fds_lock = threading.Lock()

    def _stream_after_fork() -> None:
        global _stream_process
        for fd in _stream_fds:
            os.close(fd)
        _stream_fds.clear()
        _stream_process = object()
        _stream_fds_lock.release()

    os.register_at_fork(before=_stream_fds_lock.acquire,
                        after_in_parent=_stream_fds_lock.release,
                        after_in_child=_stream_after_fork)

    def _open_stream_fd(path, flags, mode=0o777, *, dir_fd=None) -> int:
        with _stream_fds_lock:
            fd = os.open(path, flags | os.O_CLOEXEC | os.O_NOFOLLOW, mode, dir_fd=dir_fd)
            _stream_fds.add(fd)
            return fd

    def _close_stream_fd(fd: int) -> None:
        with _stream_fds_lock:
            _stream_fds.remove(fd)
            os.close(fd)


def _stream_scope() -> tuple[str, int] | None:
    """Capture the boot and network namespace before the listener thread starts."""
    if not _LINUX_STREAMS:
        return None
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as boot_file:
            boot = boot_file.read().strip()
        net_ns = os.stat("/proc/thread-self/ns/net").st_ino
    except (OSError, UnicodeError):
        return None
    return (boot, net_ns) if boot and net_ns else None


class StreamFile:
    """Owner-only discovery record for a listening server on this host.

    The record carries the loopback URL and its token. The pump replaces it
    atomically when views change, and close removes it. On Linux the record
    holds an owner lock, and its name includes the server's session ID. A
    failure to publish leaves the server and its link working.
    """

    def __init__(self, server, scope: tuple[str, int] | None):
        self.server = server
        self._scope = scope
        self._pid = os.getpid()
        self._process = _stream_process
        file_id = server.identity["id"] if _LINUX_STREAMS else str(self._pid)
        self.path = os.path.join(app_data_dir(), "streams", f"{file_id}.json")
        self._fd: int | None = None
        self._lock = threading.Lock()
        self._views: tuple | None = None
        self._closed = False

    def _names(self) -> tuple:
        ring = self.server.ring
        with ring.lock:
            return tuple(ring.views)

    def text(self, views: tuple) -> str:
        s = self.server
        info = {"version": STREAM_FILE_VERSION, "pid": self._pid, "host": _host_name(),
                "session": s.identity["id"], "script": s.identity["script"],
                "start_unix_ms": s.identity["start_unix_ms"], "port": s.port,
                "stream_url": s.stream_url, "control": bool(s.control), "views": list(views)}
        if self._scope is not None:
            info["boot_id"], info["net_ns"] = self._scope
        return json.dumps(info, indent=2, sort_keys=True) + "\n"

    def _in_owner(self) -> bool:
        # A child can inherit a held instance mutex. Check before taking it.
        return self._process is _stream_process and self._pid == os.getpid()

    def write(self, views: tuple | None = None) -> bool:
        """Replace the record atomically. Return True after publication."""
        if not self._in_owner():
            return False
        with self._lock:
            if self._closed or not self.server.stream_url:
                return False
            if _LINUX_STREAMS and self._scope is None:
                _log.debug("cannot identify the Linux stream network namespace")
                return False
            if views is None:
                views = self._names()
            body = self.text(views).encode("utf-8")
            folder = os.path.dirname(self.path)
            try:
                os.makedirs(folder, mode=0o700, exist_ok=True)
                why = _private_folder(folder)
                if why:
                    self._refuse(folder, why)
                    return False
                if _LINUX_STREAMS:
                    if not self._write_linux(folder, body):
                        return False
                else:
                    self._write_legacy(body)
            except OSError as e:
                _log.debug("cannot write the stream file %s: %s", self.path, e)
                return False
            self._views = views
            return True

    def _write_legacy(self, body: bytes) -> None:
        tmp = f"{self.path}.tmp.{self._pid}"
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        fd = os.open(tmp, flags, 0o600)
        try:
            with os.fdopen(fd, "wb") as output:
                output.write(body)
            os.replace(tmp, self.path)
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    @staticmethod
    def _matches_record(directory: int, name: str, fd: int) -> bool:
        try:
            named = os.stat(name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            return False
        return os.path.samestat(named, os.fstat(fd))

    def _write_linux(self, folder: str, body: bytes) -> bool:
        directory = _open_stream_fd(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            why = _private_folder(folder, fd=directory)
            if why:
                self._refuse(folder, why)
                return False
            name = os.path.basename(self.path)
            stem = os.path.splitext(name)[0]
            # Version 1 readers remove names that contain .json.tmp. by PID.
            tmp = f"{stem}.tmp.v2.{secrets.token_hex(8)}"
            fd = _open_stream_fd(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
            try:
                # Discovery tests only complete records. Take the lock before
                # writing any bytes, and hold both locks during replacement.
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with os.fdopen(fd, "wb", closefd=False) as output:
                    output.write(body)
                previous = self._fd
                if previous is None:
                    # Link without replacement. A different producer can have
                    # the same PID and a colliding session ID.
                    try:
                        os.link(tmp, name, src_dir_fd=directory, dst_dir_fd=directory)
                    except FileExistsError:
                        name = f"{stem}-{secrets.token_hex(8)}.json"
                        os.link(tmp, name, src_dir_fd=directory, dst_dir_fd=directory)
                        self.path = os.path.join(folder, name)
                else:
                    if not self._matches_record(directory, name, previous):
                        return False
                    os.replace(tmp, name, src_dir_fd=directory, dst_dir_fd=directory)
                self._fd = fd
                if previous is not None:
                    _close_stream_fd(previous)
                return True
            finally:
                try:
                    os.unlink(tmp, dir_fd=directory)
                except OSError:
                    pass
                if self._fd != fd:
                    _close_stream_fd(fd)
        finally:
            _close_stream_fd(directory)

    def _refuse(self, folder: str, why: str) -> None:
        """Report a publication failure once, without the token."""
        if getattr(self, "_refused", False):
            return
        self._refused = True
        print(f"caliper: the stream file is not written, so {PRODUCT_TITLES['app']}'s session list does not show this "
              f"stream; attach with its link instead: {folder} {why}", file=sys.stderr, flush=True)

    def views(self, names) -> None:
        """Replace the record when view names change."""
        names = tuple(names)
        if names != self._views:
            self.write(names)

    def remove(self) -> None:
        """Remove the record and stop all updates."""
        if not self._in_owner():
            return
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                if _LINUX_STREAMS:
                    self._remove_linux()
                else:
                    os.unlink(self.path)
            except OSError:
                pass

    def _remove_linux(self) -> None:
        fd = self._fd
        if fd is None:
            return
        try:
            folder, name = os.path.split(self.path)
            directory = _open_stream_fd(folder, os.O_RDONLY | os.O_DIRECTORY)
            try:
                if self._matches_record(directory, name, fd):
                    os.unlink(name, dir_fd=directory)
            finally:
                _close_stream_fd(directory)
        finally:
            _close_stream_fd(fd)
            self._fd = None


def _private_folder(folder: str, *, fd: int | None = None) -> str:
    """Return why a POSIX folder is unsuitable for a private record."""
    if os.name == "nt":
        return ""
    import stat
    st = os.fstat(fd) if fd is not None else os.lstat(folder)
    if not stat.S_ISDIR(st.st_mode):
        return "is not a folder"
    if st.st_uid != os.getuid():
        return "is not owned by this user"
    if st.st_mode & 0o077:
        return "can be read or entered by other users (it needs mode 0700)"
    return ""


def _host_name() -> str:
    import socket
    try:
        return socket.gethostname()
    except OSError:
        return ""


# ---------------------------------------------------------------------------
# caliper.connect(): the producer's connection out to a `caliper serve` hub
# ---------------------------------------------------------------------------
def hub_file() -> str:
    """Where `caliper serve` writes its hub file: $CALIPER_HUB_FILE, else
    hub.json in Caliper's app-data folder (the hub's own rule)."""
    p = os.environ.get(CALIPER_HUB_FILE)
    if p:
        return p
    return os.path.join(app_data_dir(), "hub.json")


def hub_stream_url(url: str | None = None) -> str:
    """The hub's stream URL with its token: ``url`` (a ws:// stream URL, or the
    http:// viewer link the hub prints), else $CALIPER_HUB_URL, else the hub file."""
    from urllib.parse import parse_qs, urlsplit
    src = url or os.environ.get(CALIPER_HUB_URL)
    if not src:
        path = hub_file()
        try:
            with open(path, encoding="utf-8") as f:
                info = json.load(f)
        except FileNotFoundError:
            raise RuntimeError(f"caliper.connect(): no hub runs (no hub file {path}); start one with "
                               "`caliper serve`, or pass its URL") from None
        except (OSError, ValueError) as e:
            raise RuntimeError(f"caliper.connect(): cannot read the hub file {path}: {e}") from None
        token, port = info.get("token"), info.get("port")
        if not isinstance(token, str) or not isinstance(port, int):
            raise RuntimeError(f"caliper.connect(): the hub file {path} has no port and token")
        base = info.get("stream_url") or f"ws://127.0.0.1:{port}{_wire.PATH}"
        return f"{base.split('?', 1)[0]}?{_wire.TOKEN_PARAM}={token}"
    u = urlsplit(src)
    token = parse_qs(u.query).get(_wire.TOKEN_PARAM, [""])[0]
    if u.scheme not in ("ws", "http") or not u.hostname or not token:
        raise ValueError(f"caliper.connect(): expected ws://127.0.0.1:<port>/v3/stream?token=<token> "
                         f"or the hub's http:// link, got {redact(src)!r}")
    if u.hostname not in ("127.0.0.1", "localhost"):
        raise ValueError("caliper.connect(): the hub must be on this machine (127.0.0.1)")
    port = u.port or 80
    return f"ws://127.0.0.1:{port}{_wire.PATH}?{_wire.TOKEN_PARAM}={token}"


def connect(url: str | None = None):
    """Connect this process to a `caliper serve` hub. See caliper.connect."""
    import caliper
    ws_url = hub_stream_url(url)
    try:
        from . import _netio  # noqa: F401
    except ImportError:
        raise RuntimeError("caliper.connect() needs the native sender (caliper._netio); build it "
                           "with `python scripts/build_netio.py`") from None
    with caliper.LOCK:
        p = _producer if _producer is not None and not _producer.closed else None
        if p is None:
            from ._net_native import NativeServer
            scope = _stream_scope()
            p = NativeServer(None)
            # A later serve() opens the listener on this sender's thread.
            p._stream_scope = scope
            _add_route(p)
        elif not hasattr(p, "connect_hub"):
            raise RuntimeError("caliper.connect() needs the native sender, and caliper.serve() runs "
                               f"on the Python sender ({CALIPER_NETIO}=0)")
        return p.connect_hub(ws_url)


def _unroute(server: NetServer) -> None:
    import caliper
    global _producer
    ctl = server.producer.controls
    if ctl is not None:
        ctl.detach()                     # a paused run with no other route goes on
    with caliper.LOCK:
        if _producer is server:
            _producer = None
        route = getattr(server, "_route", None)
        if route is not None and route in caliper._extra_routes:
            caliper._extra_routes.remove(route)
            caliper._set_routes()
        if getattr(caliper, "_server", None) is server:
            caliper._server = None
            caliper._series_tap = None
