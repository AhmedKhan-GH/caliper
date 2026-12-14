"""Immediate first subscribed pass for rate-limited GPU programs.

When a rate-limited GPU program (such as ``limits = { every = 20 }``) runs its
first pass before a viewer subscribes to ``program.<id>``, ``NetRing`` only
registers the view offer in ``VIEWS`` and stages no snapshot. Once a viewer
subscribes, its ``Group`` starts with ``last = -math.inf``. The cadence allows
the program to run on the next budgeted cadence pass (while still honoring its
own ``slow_every`` time-budget factor), delivers the first snapshot, and then
resumes the declared ``every`` interval.
"""
from __future__ import annotations

import collections
import math
import threading
import types

import pytest
import torch

import caliper
from caliper import _adapter, _net_ring
from caliper import _programs as P
from caliper._programs_cadence import _every_ok
from caliper._programs_types import _Program


class _Link:
    pass


class _AttachedTransport:
    def __init__(self, ring: _net_ring.NetRing):
        self._ring = ring
        self.n_attached = 1

    def attached(self) -> bool:
        return self.n_attached > 0 and _net_ring.time.perf_counter() >= self._ring.next_due


class _FakeRoute:
    sync = False

    def __init__(self, ring: _net_ring.NetRing):
        self.ring = ring
        self.transport = _AttachedTransport(ring)
        self.closed = False


class _Sim:
    """Fake training clock for deterministic cadence and NetRing stepping."""

    def __init__(self, step_s: float = 0.01):
        self.t = 1.0
        self.step_s = step_s
        self.ran_steps: list[int] = []

    def clock(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += max(s, 1e-6)

    def event(self):
        return _ImmediateEvent()


class _ImmediateEvent:
    def record(self) -> None:
        pass

    def query(self) -> bool:
        return True


class _SimRuntime:
    def __init__(self, sim: _Sim, tensor_out: torch.Tensor):
        self.sim = sim
        self.tensor_out = tensor_out

    def run(self, handles, step, time_s, every):
        self.sim.ran_steps.append(step)
        return {"ran": 1}

    def status(self, handle):
        return {"state": "running", "last_pass_ms": 0.2}

    def remove(self, handle):
        pass

    def stats(self):
        return {}


class _RingClock:
    def __init__(self, sim: _Sim):
        import time as _real_time

        self.perf_counter = sim.clock
        self.monotonic_ns = _real_time.monotonic_ns
        self.time_ns = _real_time.time_ns
        self.sleep = _real_time.sleep


def _subscribe(ring: _net_ring.NetRing, view_name: str, key: str = "k") -> _net_ring.Group:
    with ring.lock:
        v = ring.views[view_name]
        g = _net_ring.Group(view_name, ring.engine.resolve(v.entry(), None), key)
        g.subs[(_Link(), 1)] = types.SimpleNamespace(max_rate=60.0)
        v.groups[key] = g
    ring.changed()
    return g


def _release_stages(ring: _net_ring.NetRing) -> None:
    """Mark queued staging buffers free, simulating the network pump finishing them."""
    with ring.lock:
        for pend in ring.pending:
            pend.stage.busy = False


@pytest.fixture
def program_harness(monkeypatch):
    """Wire a real NetRing and fake runtime into caliper._programs on a fake clock."""
    created_ids: list[str] = []

    def setup(
        prog_id: str,
        *,
        kind: str = "tensor",
        every: int = 20,
        time_ms: float | None = None,
        shape: list[int] | None = None,
    ):
        sim = _Sim()
        if kind == "tensor":
            shape = shape or [4, 4]
            out_tensor = torch.arange(math.prod(shape), dtype=torch.float32)
            out_decl = {"kind": "tensor", "shape": shape}
            outs = {"out": out_tensor, "count": out_tensor.numel()}
        elif kind == "pixels":
            out_tensor = torch.zeros((4, 4, 4), dtype=torch.uint8)
            out_decl = {"kind": "pixels", "width": 4, "height": 4}
            outs = {"pixels": out_tensor, "count": 16}
        else:
            raise ValueError(f"unsupported kind {kind!r}")

        ring_clock = _RingClock(sim)
        monkeypatch.setattr(caliper, "time", ring_clock)
        monkeypatch.setattr(_net_ring, "time", ring_clock)
        monkeypatch.setattr(P, "_clock", sim.clock)
        monkeypatch.setattr(_adapter, "time", types.SimpleNamespace(sleep=sim.sleep))
        monkeypatch.setitem(P._STATE, "rt", _SimRuntime(sim, out_tensor))
        monkeypatch.setitem(P._STATE, "marks", _adapter.StepMarks(sim.event, size=64))
        for k, v in (
            ("step", None),
            ("dense", True),
            ("drained", 0),
            ("short", 0),
            ("long", 0),
            ("switches", 0),
            ("pass", None),
            ("pass_budget", True),
            ("floor", 0),
            ("interp", False),
            ("view_s", collections.deque(maxlen=P.VIEW_SAMPLES)),
        ):
            monkeypatch.setitem(P._STATE, k, v)
        monkeypatch.setattr(P, "_outputs", lambda rt, p: outs)
        monkeypatch.setattr(P, "_refresh", lambda p: None)

        ring = _net_ring.NetRing()
        route = _FakeRoute(ring)
        monkeypatch.setattr(caliper, "_routes", (route,))
        monkeypatch.setattr(caliper, "_auto_routes", lambda: (route,))

        P._CAD.reset()
        limits = {"every": every}
        if time_ms is not None:
            limits["time_ms"] = time_ms
        p = _Program(prog_id, {"output": out_decl, "limits": limits}, "", None, "")
        p.handle = 1
        p.state = "compiled"
        P._PROGS[prog_id] = p
        created_ids.append(prog_id)
        P._set_active()

        def step(k: int) -> None:
            sim.t += sim.step_s
            P.at_step(k)
            _release_stages(ring)

        return sim, ring, p, step

    yield setup

    for pid in created_ids:
        P._PROGS.pop(pid, None)
    P.views(None)
    P._set_active()
    P._CAD.reset()


def test_rate_limited_tensor_program_publishes_on_first_subscribed_pass_then_resumes_every(program_harness):
    sim, ring, p, step = program_harness("probe_images_0", kind="tensor", every=20, shape=[4, 4])
    view_name = "program.probe_images_0"

    # Step 1 runs the compiled program before any subscriber exists: VIEWS registers the offer only.
    step(1)
    assert p.runs == 1
    assert p.last_attempt == 1
    assert view_name in ring.views
    assert ring.views[view_name].groups == {}
    assert len(ring.pending) == 0

    # A viewer subscribes after receiving VIEWS (around step 2): Group.last starts at -inf.
    group = _subscribe(ring, view_name)
    assert not math.isfinite(group.last)

    # The program runs on the first budgeted cadence pass (step 4 with N_MIN = 3), not step 21.
    for k in range(2, 5):
        step(k)

    assert p.runs == 2
    assert p.last_attempt == 4
    assert math.isfinite(group.last)
    assert len(ring.pending) == 1
    assert ring.pending[0].view == view_name

    # Once the first snapshot is staged, the program strictly resumes its every=20 interval.
    for k in range(5, 24):
        step(k)
    assert p.runs == 2
    assert len(ring.pending) == 1

    # The next pass at or after 4 + 20 = 24 publishes the second snapshot.
    for k in range(24, 30):
        step(k)
    assert p.runs == 3
    assert p.last_attempt >= 24
    assert len(ring.pending) == 2


def test_rate_limited_pixels_program_publishes_on_late_subscriber_join(program_harness):
    sim, ring, p, step = program_harness("pixels_probe", kind="pixels", every=20)
    view_name = "program.pixels_probe"

    # Step 1 registers the offer; steps 2..8 run without a subscriber and do not re-run the program.
    for k in range(1, 9):
        step(k)
    assert p.runs == 1
    assert len(ring.pending) == 0

    # Simulates switching to an instrument tab mid-run: viewer subscribes after step 8.
    group = _subscribe(ring, view_name)
    assert not math.isfinite(group.last)

    # Runs on the very next budgeted cadence pass (well before step 21).
    for k in range(9, 13):
        step(k)
    assert p.runs == 2
    first_sub_step = p.last_attempt
    assert 9 <= first_sub_step <= 12
    assert math.isfinite(group.last)
    assert len(ring.pending) == 1

    # Strictly resumes every=20 from first_sub_step.
    for k in range(13, first_sub_step + 20):
        step(k)
    assert p.runs == 2
    assert len(ring.pending) == 1

    for k in range(first_sub_step + 20, first_sub_step + 26):
        step(k)
    assert p.runs == 3
    assert len(ring.pending) == 2


def test_slow_every_guard_is_respected_even_with_unserved_subscriber(program_harness):
    sim, ring, p, step = program_harness("slow_probe", kind="tensor", every=20, time_ms=1.0)
    view_name = "program.slow_probe"

    step(1)
    group = _subscribe(ring, view_name)
    assert not math.isfinite(group.last)

    # Program exceeded limits.time_ms and slowed to slow_every = 4 with N = 3 -> slow_period = 12.
    P._CAD.n = 3
    p.slow_every = 4
    assert not _every_ok(p, 4)
    assert not _every_ok(p, 10)
    assert not _every_ok(p, 12)
    # Once slow_period (12) elapses, the unserved subscriber can run before every=20.
    assert _every_ok(p, 13)

    # When slow_period exceeds every_min (slow_every = 10 -> slow_period = 30), never bypass it.
    p.slow_every = 10
    assert not _every_ok(p, 21)
    assert not _every_ok(p, 30)
    assert _every_ok(p, 31)


def test_every_ok_edge_cases_and_other_program_kinds(monkeypatch):
    ring = _net_ring.NetRing()
    P._CAD.reset()
    P._CAD.n = 3
    monkeypatch.setattr(caliper, "_routes", ())
    P.views(ring)
    try:
        # Prepare views for piece, tensor, and scene checks.
        v_tensor = _net_ring.ViewState("program.t1", 1, 1)
        g_empty = _net_ring.Group("program.t1", {}, "k")
        v_tensor.groups["k"] = g_empty
        ring.views["program.t1"] = v_tensor

        p_tensor = _Program("t1", {"output": {"kind": "tensor", "shape": [2, 2]}, "limits": {"every": 20}}, "", None, "")
        p_tensor.last_attempt = 1

        # Empty g.subs must not trigger an early pass.
        assert not _every_ok(p_tensor, 4)

        # Adding a subscriber triggers on step >= 1 + 3.
        g_empty.subs[(_Link(), 1)] = types.SimpleNamespace(max_rate=60.0)
        assert _every_ok(p_tensor, 4)

        # Closed ring must not trigger an early pass.
        ring.closed = True
        assert not _every_ok(p_tensor, 4)
        ring.closed = False

        # Piece programs do not map to NetRing views and must stay on their declared interval.
        p_piece = _Program("pc1", {"limits": {"every": 20}}, "", None, "")
        p_piece.kind = "piece"
        p_piece.last_attempt = 1
        assert not _every_ok(p_piece, 4)

        # Scene kind checks p.scene view groups.
        v_scene = _net_ring.ViewState("model", 2, 6)
        g_scene = _net_ring.Group("model", {}, "k")
        g_scene.subs[(_Link(), 1)] = types.SimpleNamespace(max_rate=60.0)
        v_scene.groups["k"] = g_scene
        ring.views["model"] = v_scene
        p_scene = _Program("sc1", {"limits": {"every": 20}}, "", "model", "")
        p_scene.kind = "scene"
        p_scene.last_attempt = 1
        assert _every_ok(p_scene, 4)

        # Extra route in caliper._routes (outside P._VIEWS["ring"]) is also inspected.
        P.views(None)
        route = _FakeRoute(ring)
        monkeypatch.setattr(caliper, "_routes", (route,))
        assert _every_ok(p_tensor, 4)

        # Fast path: first attempt or step counter reset always returns True.
        p_tensor.last_attempt = None
        assert _every_ok(p_tensor, 1)
        p_tensor.last_attempt = 10
        assert _every_ok(p_tensor, 5)
    finally:
        P.views(None)
        P._CAD.reset()


def test_concurrent_subscribe_and_every_ok_no_deadlock(monkeypatch):
    ring = _net_ring.NetRing()
    v = _net_ring.ViewState("program.race", 1, 1)
    ring.views["program.race"] = v
    P._CAD.reset()
    P._CAD.n = 3
    route = _FakeRoute(ring)
    monkeypatch.setattr(caliper, "_routes", (route,))

    p = _Program("race", {"output": {"kind": "tensor", "shape": [2, 2]}, "limits": {"every": 20}}, "", None, "")
    p.last_attempt = 1

    errors: list[BaseException] = []
    stop = threading.Event()
    link = _Link()

    def cadence_thread():
        try:
            for _ in range(500):
                with P._LOCK:
                    _every_ok(p, 4)
        except BaseException as exc:
            errors.append(exc)
        finally:
            stop.set()

    def net_thread():
        try:
            i = 0
            while not stop.is_set() and i < 500:
                i += 1
                with ring.lock:
                    g = _net_ring.Group("program.race", {}, "k")
                    g.subs[(link, 1)] = types.SimpleNamespace(max_rate=60.0)
                    v.groups["k"] = g
                ring.changed()
                with ring.lock:
                    v.groups.pop("k", None)
                ring.changed()
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=cadence_thread)
    t2 = threading.Thread(target=net_thread)
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    P.views(None)
    P._CAD.reset()

    assert not t1.is_alive() and not t2.is_alive(), "lock ordering deadlock detected"
    assert errors == []
