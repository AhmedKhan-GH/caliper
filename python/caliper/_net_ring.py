"""The training-thread side of the network route (``caliper.serve()``).

:class:`NetRing` takes the place of :class:`caliper._ring.SnapshotRing` in the
network route: ``_dispatch`` calls its ``due`` and ``take_call``, ``series``
calls its ``tap``, and ``flush``/``forget``/``close`` work as for the other
routes. Everything here runs on the thread that made the view call and only
QUEUES device work:

* a snapshot of a subscribed view is reduced to each subscription group's data
  view by the engine (caliper/_net_dataview.py) and copied with
  ``copy_(non_blocking=True)`` into pinned host memory. The network thread reads
  the pinned memory only once a ``torch.mps.Event`` recorded after the copy has
  completed, so nothing waits for the GPU. (Reading a device tensor with
  ``.cpu()`` on another thread instead drains torch's queue and stalls
  training: measured at 64 to 70 % of the commit-matched control.)
* THE TICK. Recording an event commits torch's command buffer, and commits
  beyond the commit-matched control's 60 a second cost the loop by themselves
  (events at 300 Hz: 3 %). So the views take their snapshots together, in a
  tick at the session's rate (60 Hz): the first call after the tick is due
  opens it, every due subscription group and watched series called in the same
  step joins it, and ONE event recorded when it closes covers all of their
  copies, which go to the network thread in one batch. A tick closes as soon as
  every due group that was called in the last second has its snapshot (right
  after the step's last view call, so the last step of a run is not held back),
  when a group already served in it is called again (the next step began), at
  the first call after it has been open for TICK_MAX_AGE_S (the calls stopped),
  or at flush and close. A tick has no shorter age limit, so that the view calls
  of one step share it however far apart in the step they are made.
* a series value is retained whether or not anyone subscribes (the protocol's
  backfill rule): floats go to the network thread as they are, tensors are
  gathered (detached) and moved in chunks the same way as snapshots.
* THE PASS. While the script calls caliper.step() and a viewer subscribes,
  the shared cadence of caliper._programs decides at each checkpoint whether
  the next step is a pass, from the overhead that passes add to the run's wall
  clock (design/gpu-programs.md, Cadence). Only the view calls of a pass step
  take snapshots (its gate is open from the checkpoint before it to its own
  checkpoint, which closes the tick with one event), and a watched series moves
  its gathered values only then, so every step's value still arrives, in one
  chunk a pass. Between passes a view call returns after
  NetTransport.attached(). The ring tells the cadence what a pass would take
  (wants_pass: a subscription's own rate allows a snapshot) and the training
  thread's time of each pass's view calls (gate_cost). A view that the passes
  leave out, because it was not called in the second before the last gate
  opened (a view called less than once a second), would never update again:
  its call goes through the closed gate when a group of it is overdue by more
  than FLOOR_S, and takes its snapshot with an event of its own (_held).
  Without a checkpoint for STEP_IDLE_S, the ticks follow the clock again, as
  for a script that calls the views by hand.

There is no ``.item()``, ``.cpu()``, ``.numpy()``, ``.tolist()`` or
``synchronize()`` in this module (python/tests/test_net.py checks it).

The state shared with the network thread (views, groups, the queue of pending
snapshots and series chunks) is guarded by ``NetRing.lock``. A view call with
no viewer connected never gets here: the route's ``attached()`` is False and
``caliper.show`` returns after that check.
"""
from __future__ import annotations

import collections
from contextlib import contextmanager
import json
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from . import _dataview, _wire
from ._net_dataview import Call, Reduced, make_engine
from ._programs import FLOOR_S
from ._ring import DEFAULT_RATE_HZ, KIND_SERIES, rate_interval

OFFER_REFRESH_S = 1.0          # an unsubscribed view's offer is rechecked this often
STAGE_SETS = 3                 # pinned staging sets per group: in flight, pending, free
SERIES_CHUNK = 64              # tensor values gathered before a chunk is moved to the host
SERIES_IDLE_FLUSH_S = 1.0      # chunk cadence of a series nobody watches
SERIES_CAPACITY = 4096         # values kept of one huge tensor call (as caliper.series)
TICK_MAX_AGE_S = 1.0           # a tick still open after this closes at the next call
STEP_IDLE_S = 1.0              # without a checkpoint for this long, the ticks follow the clock again
PASS_RATE_SAMPLES = 8          # the last passes over which the status gives snapshots a second
PASS_SLACK = 0.9               # a view wants a pass at this share of its interval: the snapshot
                               # itself comes later, in the next step's view call


_TORCH = None


def _torch():
    global _TORCH
    if _TORCH is None:
        import torch
        _TORCH = torch
    return _TORCH


def canonical(dv: dict) -> str:
    return json.dumps(dv, sort_keys=True, separators=(",", ":"))


@dataclass(eq=False)
class Stage:
    """Pinned host buffers one snapshot is copied into."""
    key: tuple
    data: Any
    aux: Any
    stats: Any
    busy: bool = False


@dataclass(eq=False)
class Group:
    """Every subscription to one view under one resolved data view; the
    snapshot is computed once per group."""
    view: str
    resolved: dict
    key: str
    subs: dict = field(default_factory=dict)   # (link, sub) -> current subscription
    interval: float = 1.0 / DEFAULT_RATE_HZ
    last: float = -math.inf
    stages: list = field(default_factory=list)

    def update_rate(self) -> None:
        rate = max(sub.max_rate for sub in self.subs.values()) if self.subs else DEFAULT_RATE_HZ
        self.interval = 1.0 / rate


@dataclass(frozen=True)
class Retained:
    seq: int
    source_epoch: object
    payload: Any


@dataclass(eq=False)
class ViewState:
    name: str
    id: int
    kind: int
    sig: Any = None
    offer: dict = field(default_factory=dict)
    offer_t: float = -math.inf
    groups: dict = field(default_factory=dict)  # key -> Group
    retained: dict[str, Retained] = field(default_factory=dict)  # canonical data view -> host snapshot
    source_epochs: dict = field(default_factory=dict)
    registry_backed: bool = False
    last: float = -math.inf
    seq: int = 0
    seen: float = -math.inf                     # perf_counter of its last call through due()
    iv: float = 0.0                             # the call's own interval (rate=)
    eval_reply: bool = False                    # a run.eval reply view (caliper._watch_eval), of any watch

    def set_offer(self, sig, offer: dict, registry_entry) -> None:
        """Keep values for sources whose registration and schema still match."""
        names = [s["name"] for s in offer.get("sources", [])]
        if registry_entry is None:
            epochs = {name: object() for name in names}
        else:
            # A Source replaces its metadata tuple when its schema changes. The
            # tuple identifies the publication without keeping the Source or its getter.
            epochs = {name: registry_entry.sources[name].meta for name in names
                      if name in registry_entry.sources}
        live = {id(epoch) for epoch in epochs.values()}
        for key, value in list(self.retained.items()):
            if id(value.source_epoch) not in live:
                del self.retained[key]
        self.source_epochs = epochs
        self.registry_backed = registry_entry is not None
        self.sig, self.offer = sig, offer

    def source_epoch(self, name: str | None) -> object | None:
        epoch = self.source_epochs.get(name)
        if epoch is None or not self.registry_backed:
            return epoch
        entry = _dataview.REGISTRY.get(self.name)
        source = entry.sources.get(name) if entry is not None else None
        return epoch if source is not None and source.meta is epoch else None

    def entry(self) -> dict:
        e = {"id": self.id, "name": self.name, "kind": int(self.kind),
             "sources": self.offer.get("sources", [])}
        if self.offer.get("default"):
            e["default"] = self.offer["default"]
        return e


def _run_step() -> int | None:
    """The run's step, ``caliper._controls.CONTROLS.n``, or None when it is
    out of range or cannot be read."""
    try:
        from . import _controls
        n = int(_controls.CONTROLS.n)
    except Exception:
        return None
    return n if 0 <= n <= _wire._SAFE_INT else None


@dataclass(eq=False)
class Pending:
    """A snapshot queued on the device, waiting for its event."""
    group: Group
    view: str
    view_id: int
    seq: int
    stamp_ns: int
    stage: Stage
    red: Reduced
    kind: int
    source_epoch: object | None
    event: Any = None
    mps: bool = False                           # its copies are on torch's MPS stream
    stamp_steps: tuple | None = None            # (run step or None, wall ns) of the call
    cadence: dict | None = None                 # the shared cadence at its pass (3.2 draft)
    retain: bool = True

    def ready(self) -> bool:
        return self.event is None or self.event.query()


@dataclass(eq=False)
class Chunk:
    """Series values on their way to the host."""
    buf: Any                  # pinned f32 tensor holding n values
    n: int
    stamp_ns: int
    event: Any = None
    mps: bool = False
    stamps: list = field(default_factory=list)   # (count, step, wall_ns) per tap call
    first: int = 0                             # first append index in this chunk

    def ready(self) -> bool:
        return self.event is None or self.event.query()


@dataclass(eq=False)
class SeriesState:
    name: str
    view: ViewState
    q: collections.deque = field(default_factory=collections.deque)  # floats (v, stamp, step, wall) and Chunks
    refs: list = field(default_factory=list)     # training thread: values not yet in a chunk
    ref_stamps: list = field(default_factory=list)  # (count, step, wall_ns) for refs
    nref: int = 0
    accepted: int = 0                           # values accepted, including gathered refs
    queued: int = 0                             # values assigned to the sender or the open tick
    thread: int = 0                              # the thread that gathered refs (device work
                                                 # happens only there: torch's MPS stream is
                                                 # not safe from two threads)
    flush_t: float = -math.inf
    watched: bool = False                        # some subscription (read on the training thread)
    pool: list = field(default_factory=list)     # pinned chunk buffers the pump has finished with
    held: bool = False                           # a chunk of it waits in the open tick
    scalars: bool = False                        # refs are all 0-d tensors
    seen: float = -math.inf                      # perf_counter of its last tensor value


@dataclass(eq=False)
class Tick:
    """The snapshots and series chunks taken together, sharing one event."""
    t0: float
    thread: int
    served: set = field(default_factory=set)     # Groups and SeriesStates served in it
    pending: list = field(default_factory=list)  # Pendings, no event yet
    chunks: list = field(default_factory=list)   # (SeriesState, Chunk), no event yet
    mps: bool = False


class NetRing:
    """The ring of the network route. See the module docstring."""

    def __init__(self, engine=None, wake=None):
        self.engine = engine or make_engine()
        self.lock = threading.Lock()
        self.default_interval = rate_interval(DEFAULT_RATE_HZ)
        self.counters = collections.Counter()
        self.views: dict[str, ViewState] = {}
        self.series: dict[str, SeriesState] = {}
        self.pending: list[Pending] = []
        self.views_version = 0
        # The earliest perf_counter at which any recently called view may have
        # work: until then NetTransport.attached() is False and a view call
        # returns after that check, as with no viewer. 0 forces calls through
        # (a new view, a subscription change).
        self.next_due = 0.0
        self.tick: Tick | None = None
        self.tick_interval = rate_interval(DEFAULT_RATE_HZ)
        self.tick_next = 0.0                    # perf_counter when the next tick may open
        self.tick_views: set = set()            # the views the last tick served (see due)
        self._next_id = 1
        self._wake = wake or (lambda: None)
        self.closed = False
        # The pass gate (see "THE PASS" in the module docstring): while the script calls
        # caliper.step(), the shared cadence of caliper._programs opens the gate for the
        # steps that are passes, and the views take snapshots only then.
        self.step_mode = False                  # a checkpoint came within STEP_IDLE_S
        self.step_seen = -math.inf              # perf_counter of the last checkpoint
        self.gate_open = False
        self.gate_step: int | None = None       # the step of the open gate
        self.gate_taken = 0                     # snapshots and series chunks queued in it
        self.gate_cost = 0.0                    # the training thread's seconds in its view calls
        self.gate_t = math.inf                  # perf_counter when the last gate opened
        self.pass_t = -math.inf                 # perf_counter of the last pass that took something
        self.passes = collections.deque(maxlen=PASS_RATE_SAMPLES + 1)   # (perf_counter, step)
        self.cadence: dict = {}                 # the shared cadence for the snapshots' status
        self.registered = False                 # caliper._programs gates this ring
        self.float_wake_t = -math.inf           # the last wake for a float series value
        self.publish_s = 0.0                    # the sender thread's CPU seconds so far (it adds)
        self.held_t = math.inf                  # when a view the passes leave out is overdue (_hold_t)
        self.held: ViewState | None = None      # the view whose call due() let through the gate
        # Rule G2 (caliper._send_final_reads): (view, source) -> the step of the last caliper.update
        # call of an offered source that took no snapshot, and the step of the last snapshot of each
        # source read through its getter. Numbers only, one of each for each source.
        self.untaken: dict = {}
        self.taken_steps: dict = {}
        self.stamp_step = None                  # the step of the latest snapshot (take_call)
        self._immediate = threading.local()

    def _is_immediate(self) -> bool:
        return getattr(self._immediate, "depth", 0) > 0

    @contextmanager
    def immediate_publish(self, step=None, *, retain: bool = True):
        """Bypass pass gating and tick pacing for out-of-band snapshots on this thread."""
        depth = getattr(self._immediate, "depth", 0)
        if depth == 0 and self.tick is not None:
            self._close_tick()
        previous_step = getattr(self._immediate, "step", None)
        previous_retain = getattr(self._immediate, "retain", True)
        self._immediate.step = previous_step if step is None else step
        self._immediate.retain = previous_retain and retain
        self._immediate.depth = depth + 1
        self.next_due = 0.0
        try:
            yield
        finally:
            self._immediate.step = previous_step
            self._immediate.retain = previous_retain
            self._immediate.depth = depth
            if depth == 0:
                if self.tick is not None:
                    self._close_tick(immediate=True)
                if self.step_mode and not self.gate_open:
                    now = time.perf_counter()
                    self.held_t = self._hold_t(now)
                    self.next_due = min(self.step_seen + STEP_IDLE_S, self.held_t)

    # -- the registry (training thread writes, network thread reads) -----------
    def _view(self, name: str, kind: int, now: float, sig=None,
              offer: dict | None = None, registry_entry=None) -> ViewState:
        v = self.views.get(name)
        if v is None or v.kind != kind:
            v = ViewState(name, self._next_id, kind)
            if offer is not None:
                v.set_offer(sig, offer, registry_entry)
                v.offer_t = now
            self._next_id += 1
            with self.lock:
                old = self.views.get(name)
                if old is not None:
                    self.series.pop(name, None)
                    old.retained.clear()
                self.views[name] = v
                self.views_version += 1
            self.next_due = 0.0
            self._wake()
        return v

    def _register(self, call: Call, now: float) -> ViewState:
        sig = self.engine.signature(call)
        write = call.plan.write
        entry = write.call.entry if isinstance(write, _dataview.DVWrite) else None
        v = self.views.get(call.name)
        if v is None or v.kind != call.kind:
            # A new view enters the list together with its offer, in one change of the list: a
            # pass of the pump between the two would announce the view without its sources.
            return self._view(call.name, call.kind, now, sig, self.engine.offer(call), entry)
        if sig != v.sig or now - v.offer_t >= OFFER_REFRESH_S:
            v.offer_t = now
            if sig != v.sig:
                offer = self.engine.offer(call)
                with self.lock:
                    changed = offer != v.offer
                    v.set_offer(sig, offer, entry)
                    if changed:
                        self.views_version += 1
                self._wake()
        return v

    def register_offer(self, name: str, plan, now: float) -> None:
        """Register an explicit offer without taking a snapshot, including a replacement."""
        # The hub and viewers use the wire ID to discard the previous source,
        # even when its replacement has the same name and shape.
        if name in self.views:
            self.forget(name)
        v = self._register(Call(plan.kind, name, plan), now)
        v.seen = now  # An offer counts as a recent call for the step gate, just as in take_call.

    # -- the ring interface (caliper._dispatch, under caliper's module lock) ----
    def wants(self, name: str, source: str) -> bool:
        """Whether a call carrying source ``source`` of view ``name`` (a view
        with several sources, caliper._dataview) has a use here: a subscription
        selects that source, or the view's offer is to be registered or
        refreshed (no device work)."""
        v = self.views.get(name)
        if v is None or time.perf_counter() - v.offer_t >= OFFER_REFRESH_S or self._stale(v):
            return True
        return any(g.resolved.get("source") == source for g in list(v.groups.values()))

    def _stale(self, v: ViewState) -> bool:
        """The engine says the view's offer changed (a source got its shape)."""
        sig = getattr(self.engine, "view_signature", None)
        if sig is None:
            return False
        s = sig(v.name)
        return s is not None and s != v.sig

    def due(self, name: str, interval: float, now: float) -> bool:
        immediate = self._is_immediate()
        v = self.views.get(name)
        gated = False if immediate else self._gated(now)
        held = gated and v is not None and self._held(v, now)
        self.held = v if held else None
        if v is not None:
            v.seen = now
            v.iv = interval
        if v is None or now - v.offer_t >= OFFER_REFRESH_S or self._stale(v):
            self.next_due = 0.0
            return True                     # register or refresh the offer; no device work
        if not v.groups:
            self.counters["unsubscribed"] += 1
            if not immediate:
                self._idle_due(now)
            return False
        if gated and not held:
            self.counters["gated"] += 1
            self.next_due = min(self.step_seen + STEP_IDLE_S, self.held_t)
            return False
        if immediate:
            return True
        t = self.tick
        if t is not None and now - t.t0 > TICK_MAX_AGE_S:
            self._close_tick()              # its step's calls stopped
            t = None
        if t is None:
            if now < self.tick_next and not self.gate_open and not held:
                self.counters["skipped"] += 1
                if name in self.tick_views:     # the next step began: calls wait for the tick
                    self.next_due = self.tick_next
                return False
            if not any(self._group_due(g, v, now, False) for g in list(v.groups.values())):
                self.counters["rate_limited"] += 1
                return False                # a slower view: not due for this tick
        return True                         # take_call opens or joins the tick

    def _idle_due(self, now: float) -> None:
        """next_due while this view has no subscription: the next tick if some
        view has one, else the next offer refresh of a view called lately."""
        if self.tick is not None:
            return
        if any(v.groups for v in list(self.views.values())):
            return                          # the ticks set next_due
        nd = math.inf
        for v in list(self.views.values()):
            if now - v.seen < OFFER_REFRESH_S:
                nd = min(nd, v.offer_t + OFFER_REFRESH_S)
        self.next_due = 0.0 if nd == math.inf else nd

    def snapshot_subscriptions(self, names) -> set:
        """Identify the subscribers that can receive a snapshot of each named view."""
        with self.lock:
            return {(id(self), name, group, subscriber)
                    for name in names if name in self.views
                    for group in self.views[name].groups.values()
                    for subscriber in group.subs.values()}

    def changed(self) -> None:
        """A subscription opened or closed (network thread): recheck at once, and tell the
        shared cadence whether this ring has snapshots to take."""
        self.next_due = 0.0
        with self.lock:
            busy = not self.closed and (any(v.groups for v in self.views.values())
                                        or any(s.watched for s in self.series.values()))
        if busy != self.registered:
            self.registered = busy
            from . import _programs
            if busy:
                _programs.views(self)
            else:
                _programs.views_closed(self)        # only while no other ring took its place
        from . import _controls
        eval_service = _controls.CONTROLS.eval_service
        if eval_service is not None:
            eval_service.on_subscriptions_changed(self)

    # -- the pass gate (caliper._programs, on the training thread) --------------
    def step_tick(self, step: int, now: float) -> None:
        """A checkpoint: the gate decides from now on. While it is closed, a view call
        returns after NetTransport.attached(), as between two ticks; if the checkpoints
        stop for STEP_IDLE_S, the next call finds the ticks on the clock again."""
        self.step_seen = now
        self.step_mode = True
        if not self.gate_open:
            self.held_t = self._hold_t(now)
            self.next_due = min(now + STEP_IDLE_S, self.held_t)

    def wants_pass(self, now: float) -> bool:
        """Whether a pass at the next step would take something: a group of a view called
        lately whose own rate allows a snapshot, or a watched series with values gathered."""
        tick = self.tick_interval
        lately = min(now, self.gate_t) - OFFER_REFRESH_S   # the calls reach the ring only in a gate
        for v in list(self.views.values()):
            if v.kind == KIND_SERIES or not v.groups or v.seen < lately:
                continue
            for g in list(v.groups.values()):
                if now - g.last >= PASS_SLACK * max(g.interval, v.iv):
                    return True
        for s in list(self.series.values()):
            if s.watched and s.refs and now - s.flush_t >= PASS_SLACK * tick:
                return True
        return False

    def asked_interval(self) -> float | None:
        """The shortest interval that a subscription of a view called lately asks for."""
        lately = min(time.perf_counter(), self.gate_t) - OFFER_REFRESH_S
        out = None
        for v in list(self.views.values()):
            if v.kind == KIND_SERIES or not v.groups or v.seen < lately:
                continue
            for g in list(v.groups.values()):
                iv = max(g.interval, v.iv)
                out = iv if out is None else min(out, iv)
        if out is None and any(s.watched for s in list(self.series.values())):
            out = self.tick_interval
        return out

    def open_pass(self, step: int) -> None:
        """The next step is a pass: its view calls take the snapshots that are due."""
        self.gate_open = True
        self.gate_step = step
        self.gate_taken = 0
        self.gate_cost = 0.0
        self.gate_t = time.perf_counter()
        self.next_due = 0.0

    def close_pass(self, step: int, now: float) -> int:
        """The checkpoint of the pass step: the tick of its snapshots closes (one event for
        all of them), and the gate closes. Returns how many snapshots and series chunks the
        pass queued."""
        if self.tick is not None:
            t0 = time.perf_counter()
            self._close_tick()
            self.gate_cost += time.perf_counter() - t0
        taken = self.gate_taken
        self.gate_open = False
        self.gate_step = None
        self.held_t = self._hold_t(now)
        self.next_due = min(now + STEP_IDLE_S, self.held_t)
        if taken:
            self.pass_t = now
            self.passes.append((now, step))
        return taken

    def release_gate(self) -> None:
        """The shared cadence no longer gates this ring: the ticks follow the clock again."""
        self.step_mode = False
        self.gate_open = False
        self.next_due = 0.0

    def pass_rate(self) -> float | None:
        """The passes that took something, a second, over the last PASS_RATE_SAMPLES."""
        p = self.passes
        if len(p) < 2 or p[-1][0] <= p[0][0]:
            return None
        return (len(p) - 1) / (p[-1][0] - p[0][0])

    def _gated(self, now: float) -> bool:
        """The gate holds the snapshots back: a checkpoint came lately and this step is not a
        pass. Past STEP_IDLE_S without a checkpoint, the ticks follow the clock again."""
        if not self.step_mode:
            return False
        if now - self.step_seen > STEP_IDLE_S:
            self.step_mode = False
            self.gate_open = False
            return False
        return not self.gate_open

    def _held(self, v: ViewState, now: float) -> bool:
        """A call of view ``v`` goes through the closed gate: the passes leave the view out
        (wants_pass), because it was not called in the second before the last gate opened, and a
        group of it is overdue by more than FLOOR_S. A view called at each step is called in each
        pass and keeps to the passes."""
        if v.kind == KIND_SERIES or not v.groups or v.seen >= min(now, self.gate_t) - OFFER_REFRESH_S:
            return False
        return any(now - g.last > max(g.interval, v.iv) + FLOOR_S for g in list(v.groups.values()))

    def _hold_t(self, now: float) -> float:
        """The time from which a group of a view that the passes leave out is overdue by more
        than FLOOR_S (_held): the closed gate hides the view calls only until then, so that the
        next call of that view reaches due(). Infinite while there is no such view."""
        lately = min(now, self.gate_t) - OFFER_REFRESH_S
        t = math.inf
        for v in list(self.views.values()):
            if v.kind == KIND_SERIES or not v.groups or v.seen >= lately:
                continue
            for g in list(v.groups.values()):
                t = min(t, g.last + max(g.interval, v.iv) + FLOOR_S)
        return t

    def _group_due(self, g: Group, v: ViewState, now: float, joining: bool) -> bool:
        """The group may take a snapshot: its subscription's rate and the
        call's own rate allow it. A group joining an open tick, or one at the
        session's rate, has half a tick of slack, so that it keeps to the
        ticks; a slower group that would open a tick itself waits its whole
        interval, so that it never exceeds its rate."""
        iv = max(g.interval, v.iv)
        tick = self.tick_interval
        slack = tick / 2 if joining or iv <= tick * 1.01 else 0.001
        return now - g.last >= iv - slack

    def _complete(self, t: Tick, now: float) -> bool:
        """Every due group of a view called lately, and every watched series
        with values gathered, has been served in tick ``t``."""
        for v in list(self.views.values()):
            if v.kind == KIND_SERIES or not v.groups or now - v.seen > OFFER_REFRESH_S:
                continue                    # a view not called for a second does not hold ticks
            for g in list(v.groups.values()):
                if g not in t.served and self._group_due(g, v, now, True):
                    return False
        for st in list(self.series.values()):
            if st.watched and st.refs and st not in t.served and now - st.seen <= OFFER_REFRESH_S:
                return False
        return True

    def _open_tick(self, now: float) -> Tick:
        t = self.tick = Tick(now, threading.get_ident())
        self.next_due = 0.0                 # calls pass while it is open
        return t

    def _close_tick(self, *, immediate: bool = False) -> None:
        """One event for everything the tick queued, then one batch to the
        network thread. The event is recorded on the calling thread, which is
        one of the threads that queue torch work (the training thread, or
        autograd's worker thread on MPS, where backward hooks run); never on
        one of caliper's own threads (pump, network, events), which do no
        device work: there the tick stays open for the next view call."""
        t = self.tick
        if t is None or threading.current_thread().name.startswith("caliper."):
            return
        self.tick = None
        if not immediate:
            self.tick_next = max(t.t0 + self.tick_interval, time.perf_counter() + 1e-4)
            # The calls after the tick in its step still reach due(), which keeps
            # their views counted as called (v.seen), so that a view called after
            # the tick completed is waited for by the next one; the first call of
            # a view or a series the tick served (the next step) makes calls wait.
            # A tick of series values alone counts too: else the views called
            # after the series in each step would never reach the ring again.
            self.tick_views = {p.view for p in t.pending} | \
                {x.name for x in t.served if isinstance(x, SeriesState)}
            self.next_due = 0.0 if self.tick_views else self.tick_next
        ev = None
        if t.mps:
            torch = _torch()
            ev = torch.mps.Event()
            ev.record()
        for p in t.pending:
            if p.mps:
                p.event = ev
        for st, c in t.chunks:
            if c.mps:
                c.event = ev
            st.q.append(c)
            st.held = False
        if t.pending:
            with self.lock:
                self.pending.extend(t.pending)
        self.counters["ticks"] += 1
        self._wake()

    def take(self, name: str, plan, now: float) -> bool:
        return self.take_call(name, plan, now, None)

    def take_call(self, name: str, plan, now: float, args) -> bool:
        """Reduce ``plan`` for every due group of view ``name`` and queue the
        copies to pinned memory. Returns True if a snapshot was queued."""
        immediate = self._is_immediate()
        call = Call(plan.kind, name, plan, args)
        v = self._register(call, now)
        v.seen = now
        held = self.held is v
        self.held = None
        if not v.groups or (not immediate and self._gated(now) and not held):   # outside a pass only the offer
            return False                                                        # is refreshed
        with self.lock:
            groups = list(v.groups.values())
        t = self.tick
        stamp = time.monotonic_ns()
        step = getattr(self._immediate, "step", None)
        steps = (_run_step() if step is None else step, time.time_ns())
        self.stamp_step = steps[0]
        taken = 0
        serves = getattr(self.engine, "serves", None)
        for g in groups:
            if serves is not None:
                fits = serves(call, g.resolved)
                if v.registry_backed and self._stale(v):   # a getter can reveal changed source metadata
                    self._register(call, now)
                if not fits:
                    continue                 # another source's group, or a data view that no longer fits
            if t is not None and g in t.served:
                self._close_tick(immediate=immediate)          # served in this tick: the next step began
                if immediate:
                    self.next_due = 0.0
                    t = None
                else:
                    return bool(taken)
            if not immediate and not self._group_due(g, v, now, t is not None):
                self.counters["rate_limited"] += 1
                continue
            stage_free = any(not s.busy for s in g.stages) or len(g.stages) < STAGE_SETS
            if not stage_free:
                self.counters["ring_full"] += 1
                continue
            if t is None:
                if not immediate and now < self.tick_next and not self.gate_open and not held:
                    return False
                t = self._open_tick(now)
            red = self.engine.apply(call, g.resolved)
            p = self._stage(g, v, red, stamp, steps)
            if p is None:
                self.counters["ring_full"] += 1
                continue
            g.last = now
            t.served.add(g)
            t.pending.append(p)
            t.mps = t.mps or p.mps
            taken += 1
        if taken:
            v.last = now
            self.counters["taken"] += taken
            if not immediate:
                self.gate_taken += taken
        if held:
            # Outside the passes: its own event, and the gate hides the calls again.
            self.counters["held"] += taken
            self._close_tick()
            self.held_t = self._hold_t(now)
            self.next_due = min(self.step_seen + STEP_IDLE_S, self.held_t)
        elif t is not None and not immediate and self._complete(t, now):
            self._close_tick()
        if taken and self.gate_open and not immediate:        # from the view call's start, its plan included
            self.gate_cost += time.perf_counter() - now
        return bool(taken)

    def _stage(self, g: Group, v: ViewState, red: Reduced, stamp: int,
               steps: tuple | None = None) -> Pending | None:
        import torch
        data, aux = red.data, red.aux
        key = (tuple(data.shape), data.dtype, None if aux is None else tuple(aux.shape))
        stage = None
        for s in g.stages:
            if not s.busy and s.key == key:
                stage = s
                break
        if stage is None:
            g.stages = [s for s in g.stages if s.busy]
            if len(g.stages) >= STAGE_SETS:
                return None
            # The senders read these buffers as host memory, so the CPU is named: without a
            # device, the caller's default device (torch.device("cuda") as a context, or
            # torch.set_default_device) would put them on the GPU.
            host = {"device": "cpu", "pin_memory": data.device.type != "cpu"}
            stage = Stage(key, torch.empty(data.shape, dtype=data.dtype, **host),
                          None if aux is None else torch.empty(aux.shape, dtype=torch.float32, **host),
                          torch.zeros(_wire.MAX_STATS, dtype=torch.float32, **host))
            g.stages.append(stage)
        nb = data.device.type != "cpu"
        stage.data.copy_(data, non_blocking=nb)
        if aux is not None:
            stage.aux.copy_(aux, non_blocking=nb)
        if red.stats is not None and red.stats_count:
            stage.stats[:red.stats_count].copy_(red.stats[:red.stats_count], non_blocking=nb)
        stage.busy = True
        v.seq += 1
        return Pending(g, v.name, v.id, v.seq, stamp, stage, red, v.kind,
                       v.source_epoch(g.resolved.get("source")), None,
                       data.device.type == "mps", steps,
                       self.cadence if self.gate_open and self.cadence else None,
                       retain=getattr(self._immediate, "retain", True))

    def append(self, name, sp, now, interval) -> bool:
        return False                         # series come through tap()

    def poll(self) -> int:
        return 0                             # the network thread publishes

    def has_pending(self) -> bool:
        return False

    # -- series (caliper.series, before its route loop) -------------------------
    def tap(self, name: str, value) -> bool:
        """Retain one series call: a number or a tensor of values. Returns True
        while a viewer watches the series."""
        s = self.series.get(name)
        if s is None:
            v = self._view(name, KIND_SERIES, time.perf_counter())
            with self.lock:
                v.offer = {"sources": []}
                v.sig = KIND_SERIES
                s = self.series[name] = SeriesState(name, v)
        step = getattr(self._immediate, "step", None)
        if step is None:
            step = _run_step()
        stamp_step = _wire.STAMP_ABSENT if step is None else step
        wall_ns = time.time_ns()
        cls = value.__class__
        if (cls is float or cls is int) and not s.refs and not s.held:
            with self.lock:
                s.q.append((float(value), time.monotonic_ns(), stamp_step, wall_ns))
                s.accepted += 1
                s.queued += 1
            if s.watched:
                # A wake at each step costs the training thread the sender's turn with the GIL:
                # under the pass gate, floats wake it at most at the session's rate, and each
                # pass's wake carries the rest.
                if not self.step_mode:
                    self._wake()
                else:
                    now = time.perf_counter()
                    if now - self.float_wake_t >= self.tick_interval:
                        self.float_wake_t = now
                        self._wake()
            return s.watched
        torch = _TORCH or _torch()
        scalar = False
        if cls is torch.Tensor and value.ndim == 0:   # the common case: loss.detach()
            t = value.detach() if value.requires_grad else value
            n = 1
            scalar = True
        elif cls is float or cls is int or cls is bool:
            t = float(value)
            n = 1
        else:
            t = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
            t = t.detach()                       # reshaped when the chunk is made
            n = t.numel()
            if n == 0:
                raise ValueError("series: empty value")
            if n > SERIES_CAPACITY:
                t = t.reshape(-1)[-SERIES_CAPACITY:]
                n = SERIES_CAPACITY
        with self.lock:
            if not s.refs:
                s.thread = threading.get_ident()
                s.scalars = scalar
            elif not scalar:
                s.scalars = False
            s.refs.append(t)
            s.ref_stamps.append((n, stamp_step, wall_ns))
            s.nref += n
            s.accepted += n
        now = time.perf_counter()
        s.seen = now
        if s.watched:
            if self.tick is None and s.nref < SERIES_CAPACITY and self._gated(now):
                return True                  # the gate is closed: until the next pass
            if self.tick is None and now < self.tick_next and s.nref < SERIES_CAPACITY \
                    and not self.gate_open:
                if name in self.tick_views:  # the next step began: calls wait for the tick
                    self.next_due = self.tick_next
                return True                  # the common step: until the next tick
            self._tick_series(s, now)
            if self.gate_open:
                self.gate_cost += time.perf_counter() - now
        elif s.nref >= SERIES_CHUNK or now - s.flush_t >= SERIES_IDLE_FLUSH_S:
            self._flush_series(s, now)
        return s.watched

    def _tick_series(self, s: SeriesState, now: float) -> None:
        """A watched series moves its gathered values in the tick, with the
        snapshots; past SERIES_CAPACITY values it moves them on its own."""
        t = self.tick
        if t is not None and (now - t.t0 > TICK_MAX_AGE_S or s in t.served):
            self._close_tick()              # its step's calls stopped, or the next step began
            t = None
        if t is None:
            if (now < self.tick_next and not self.gate_open) or self._gated(now):
                if s.nref >= SERIES_CAPACITY:
                    self._flush_series(s, now)
                return
            t = self._open_tick(now)
        self._flush_series(s, now, t)
        self.gate_taken += 1
        t.served.add(s)
        if self._complete(t, now):
            self._close_tick()

    def _flush_series(self, s: SeriesState, now: float, tick: Tick | None = None) -> None:
        import torch
        with self.lock:
            refs, s.refs, ref_stamps, s.ref_stamps, n = s.refs, [], s.ref_stamps, [], s.nref
            s.nref = 0
        s.flush_t = now
        if not refs:
            return
        if s.scalars:                        # the common case: loss.detach() at every step
            try:
                chunk = torch.stack(refs)
            except RuntimeError:             # on several devices
                chunk = None
            if chunk is not None:
                self._move(s, chunk, n, chunk.device, ref_stamps, tick)
                return
        dev = next((r.device for r in refs if isinstance(r, torch.Tensor)), torch.device("cpu"))
        parts = []
        floats = []
        for r in refs:
            if isinstance(r, torch.Tensor):
                if floats:
                    parts.append(torch.tensor(floats, dtype=torch.float32).to(dev))
                    floats = []
                r = r.reshape(-1)
                parts.append(r.to(dev) if r.device != dev else r)
            else:
                floats.append(r)
        if floats:
            parts.append(torch.tensor(floats, dtype=torch.float32).to(dev))
        self._move(s, parts[0] if len(parts) == 1 else torch.cat(parts), n, dev, ref_stamps, tick)

    def _move(self, s: SeriesState, chunk, n: int, dev, stamps: list, tick: Tick | None = None) -> None:
        """Queue the copy to host memory. MPS can share the tick event.
        A CUDA chunk records its own event on the stream that copies it."""
        import torch
        pin = dev.type != "cpu"
        buf = None
        while s.pool:
            b = s.pool.pop()
            if b.numel() >= n:
                buf = b
                break
        if buf is None:
            # Host memory whatever the caller's default device is, as a stage's buffers.
            buf = torch.empty(max(n, SERIES_CHUNK), dtype=torch.float32, device="cpu", pin_memory=pin)
        event = None
        if dev.type == "cuda":
            stream = torch.cuda.current_stream(dev)
            with torch.cuda.stream(stream):
                buf[:n].copy_(chunk, non_blocking=True)
                chunk.record_stream(stream)
                event = torch.cuda.Event()
                event.record(stream)
        else:
            buf[:n].copy_(chunk, non_blocking=pin)            # casts to float32 if needed
        mps = dev.type == "mps"
        self.counters["series_chunks"] += 1
        with self.lock:
            c = Chunk(buf, n, time.monotonic_ns(), event, mps, stamps, s.queued)
            s.queued += n
        if tick is not None:
            tick.chunks.append((s, c))
            tick.mps = tick.mps or mps
            s.held = True
            return
        if mps:
            c.event = torch.mps.Event()
            c.event.record()
        s.q.append(c)
        if s.watched:
            self._wake()

    # -- lifetime --------------------------------------------------------------------
    def flush(self, name: str | None = None, timeout: float = 5.0) -> int:
        """Move gathered series values to the host and wait (polling) until the
        queued snapshots and chunks have completed on the device. Returns how
        many are still in flight. Not for the training loop."""
        now = time.perf_counter()
        me = threading.get_ident()
        if self.tick is not None:
            self._close_tick()
        for s in list(self.series.values()):
            if (name is None or s.name == name) and s.refs and s.thread == me:
                self._flush_series(s, now)       # on another thread they wait for the next call
        self._wake()
        deadline = time.perf_counter() + timeout
        while True:
            with self.lock:
                left = sum(1 for p in self.pending if not p.ready())
            left += sum(1 for s in self.series.values() for c in list(s.q)
                        if isinstance(c, Chunk) and not c.ready())
            if not left or time.perf_counter() >= deadline:
                return left
            time.sleep(0.001)

    def selects(self, name: str, source: str) -> bool:
        """Whether a subscription to view ``name`` selects source ``source``."""
        v = self.views.get(name)
        if v is None:
            return False
        with self.lock:
            groups = list(v.groups.values())
        return any(g.resolved.get("source") == source for g in groups)

    def forget(self, name: str) -> None:
        if self.tick is not None:
            self._close_tick()
        with self.lock:
            v = self.views.pop(name, None)
            if v is not None:
                v.retained.clear()
                self.views_version += 1
            self.series.pop(name, None)
        self.engine_forget(name)
        self._wake()

    def engine_forget(self, name: str) -> None:
        forget = getattr(self.engine, "forget", None)
        if forget is not None:
            forget(name)

    def close(self) -> None:
        """The server closed: the shared cadence stops gating this ring, so that a later step
        neither keeps the programs at the share of attached views nor gates the scene colors for
        a route that is gone."""
        with self.lock:
            self.closed = True
            for v in self.views.values():
                v.retained.clear()
        if self.registered:
            self.registered = False
            from . import _programs
            _programs.views_closed(self)

    def views_list(self) -> list:
        return list(self.views)

    def view_kind(self, name: str) -> int:
        v = self.views.get(name)
        return v.kind if v is not None else 0
