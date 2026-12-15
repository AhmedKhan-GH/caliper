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
from caliper import _programs_step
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
        self.fail_steps: set[int] = set()
        self.fail_always = False

    def run(self, handles, step, time_s, every):
        self.sim.ran_steps.append(step)
        if self.fail_always or step in self.fail_steps:
            return {"ran": 0, "failed": 1}
        return {"ran": 1}

    def status(self, handle):
        return {"state": "running", "last_pass_ms": 0.2, "last_failure": "simulated gpu pass failure"}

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


def _subscribe(
    ring: _net_ring.NetRing,
    view_name: str,
    key: str = "k",
    request: dict | None = None,
) -> _net_ring.Group:
    with ring.lock:
        v = ring.views[view_name]
        g = _net_ring.Group(view_name, ring.engine.resolve(v.entry(), request), key)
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
        outputs_by_id: dict[str, dict] = {}
        next_handle = [1]

        def make_program(
            pid: str,
            *,
            p_kind: str = "tensor",
            p_every: int = 20,
            p_time_ms: float | None = None,
            p_shape: list[int] | None = None,
        ) -> _Program:
            if p_kind == "tensor":
                resolved_shape = p_shape or [4, 4]
                out_tensor = torch.arange(math.prod(resolved_shape), dtype=torch.float32)
                out_decl = {"kind": "tensor", "shape": resolved_shape}
                outs = {"out": out_tensor, "count": out_tensor.numel()}
            elif p_kind == "pixels":
                out_tensor = torch.zeros((4, 4, 4), dtype=torch.uint8)
                out_decl = {"kind": "pixels", "width": 4, "height": 4}
                outs = {"pixels": out_tensor, "count": 16}
            else:
                raise ValueError(f"unsupported kind {p_kind!r}")
            outputs_by_id[pid] = outs
            limits = {"every": p_every}
            if p_time_ms is not None:
                limits["time_ms"] = p_time_ms
            prog = _Program(pid, {"output": out_decl, "limits": limits}, "", None, "")
            prog.handle = next_handle[0]
            next_handle[0] += 1
            prog.state = "compiled"
            P._PROGS[pid] = prog
            created_ids.append(pid)
            P._set_active()
            return prog

        ring_clock = _RingClock(sim)
        monkeypatch.setattr(caliper, "time", ring_clock)
        monkeypatch.setattr(_net_ring, "time", ring_clock)
        monkeypatch.setattr(P, "_clock", sim.clock)
        monkeypatch.setattr(_adapter, "time", types.SimpleNamespace(sleep=sim.sleep))
        rt = _SimRuntime(sim, torch.zeros(1, dtype=torch.float32))
        monkeypatch.setitem(P._STATE, "rt", rt)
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
            ("pub_pass", None),
            ("floor", 0),
            ("interp", False),
            ("view_s", collections.deque(maxlen=P.VIEW_SAMPLES)),
        ):
            monkeypatch.setitem(P._STATE, k, v)
        monkeypatch.setattr(P, "_outputs", lambda _rt, prog: outputs_by_id[prog.id])

        ring = _net_ring.NetRing()
        route = _FakeRoute(ring)
        monkeypatch.setattr(caliper, "_routes", (route,))
        monkeypatch.setattr(caliper, "_auto_routes", lambda: (route,))

        P._CAD.reset()
        p = make_program(prog_id, p_kind=kind, p_every=every, p_time_ms=time_ms, p_shape=shape)
        sim.runtime = rt
        sim.outputs = outputs_by_id
        sim.add_program = make_program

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
    saved_state = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in P._STATE.items()}
    saved_active = P.ACTIVE
    P._CAD.reset()
    P._CAD.n = 3
    P._STATE["pass"] = None
    P._STATE["pass_budget"] = True
    monkeypatch.setattr(caliper, "_routes", ())
    P.views(ring)
    try:
        v_tensor = _net_ring.ViewState("program.t1", 1, 1)
        g_empty = _net_ring.Group("program.t1", {}, "k")
        v_tensor.groups["k"] = g_empty
        ring.views["program.t1"] = v_tensor

        p_tensor = _Program("t1", {"output": {"kind": "tensor", "shape": [2, 2]}, "limits": {"every": 20}}, "", None, "")
        p_tensor.last_attempt = 1

        # Empty g.subs must not trigger an early pass.
        assert not _every_ok(p_tensor, 4)

        # Adding a subscriber grants one early pass for step 4 (matching lookahead and execution).
        g_empty.subs[(_Link(), 1)] = types.SimpleNamespace(max_rate=60.0)
        assert _every_ok(p_tensor, 4)
        assert _every_ok(p_tensor, 4)

        # Closed ring must not trigger an early pass.
        ring.closed = True
        assert not _every_ok(p_tensor, 4)
        ring.closed = False

        # Once granted for step 4, a subsequent step does not re-grant the same group.
        assert not _every_ok(p_tensor, 7)

        # Closed gate on a pre-scheduled budgeted pass returns False without consuming a new group's grant.
        g_gate = _net_ring.Group("program.t1", {}, "k_gate")
        g_gate.subs[(_Link(), 2)] = types.SimpleNamespace(max_rate=60.0)
        v_tensor.groups["k_gate"] = g_gate
        P._STATE["pass"] = 7
        P._STATE["pass_budget"] = True
        ring.gate_open = False
        assert not _every_ok(p_tensor, 7)
        P._STATE["pass"] = None
        assert _every_ok(p_tensor, 10)

        # Piece programs do not publish NetRing snapshot views and stay on their declared interval.
        v_piece = _net_ring.ViewState("program.pc1", 2, 1)
        g_piece = _net_ring.Group("program.pc1", {}, "k")
        g_piece.subs[(_Link(), 1)] = types.SimpleNamespace(max_rate=60.0)
        v_piece.groups["k"] = g_piece
        ring.views["program.pc1"] = v_piece
        p_piece = _Program("pc1", {"limits": {"every": 20}}, "", None, "")
        p_piece.kind = "piece"
        p_piece.last_attempt = 1
        assert not _every_ok(p_piece, 4)

        # Geometry programs route through SceneRoute rather than NetRing program.<id> views.
        v_model = _net_ring.ViewState("model", 3, 6)
        g_model = _net_ring.Group("model", {}, "k")
        g_model.subs[(_Link(), 1)] = types.SimpleNamespace(max_rate=60.0)
        v_model.groups["k"] = g_model
        ring.views["model"] = v_model
        v_geom = _net_ring.ViewState("program.g1", 4, 1)
        g_geom = _net_ring.Group("program.g1", {}, "k")
        g_geom.subs[(_Link(), 1)] = types.SimpleNamespace(max_rate=60.0)
        v_geom.groups["k"] = g_geom
        ring.views["program.g1"] = v_geom
        p_geom = _Program("g1", {"output": {"kind": "geometry"}, "limits": {"every": 20}}, "", "model", "")
        assert p_geom.kind == "geometry"
        p_geom.last_attempt = 1
        assert not _every_ok(p_geom, 4)

        # A secondary ring in caliper._routes outside P._VIEWS["ring"] must NOT trigger an early pass.
        g_secondary = _net_ring.Group("program.t1", {}, "k_sec")
        g_secondary.subs[(_Link(), 3)] = types.SimpleNamespace(max_rate=60.0)
        v_tensor.groups["k_sec"] = g_secondary
        P.views(None)
        route = _FakeRoute(ring)
        monkeypatch.setattr(caliper, "_routes", (route,))
        assert not _every_ok(p_tensor, 13)

        # Fast path: first attempt or step counter reset always returns True.
        p_tensor.last_attempt = None
        assert _every_ok(p_tensor, 1)
        p_tensor.last_attempt = 10
        assert _every_ok(p_tensor, 5)
    finally:
        P.views(None)
        P._CAD.reset()
        P._STATE.clear()
        P._STATE.update(saved_state)
        P.ACTIVE = saved_active


def test_incompatible_data_view_gets_at_most_one_early_pass_then_resumes_every(program_harness):
    sim, ring, p, step = program_harness("stale_dv", kind="tensor", every=20, shape=[8, 8])
    view_name = "program.stale_dv"

    # Step 1 registers the [8, 8] offer before any subscriber joins.
    step(1)
    assert p.runs == 1
    assert p.last_attempt == 1

    # Viewer subscribes with a data_view index range valid for [8, 8] (rows 4..8).
    group = _subscribe(ring, view_name, request={"index": {"row": [4, 8]}})
    assert not math.isfinite(group.last)

    # Program output shrinks to [2, 2] under the same view name and kind: serves() returns False.
    p.shape = [2, 2]
    sim.outputs[p.id] = {"out": torch.arange(4, dtype=torch.float32), "count": 4}

    # Gets at most one early pass at step 4; g.last stays -inf, then falls back to every=20.
    for k in range(2, 24):
        step(k)

    assert p.runs == 2
    assert p.last_attempt == 4
    assert sim.ran_steps == [1, 4]
    assert not math.isfinite(group.last)
    assert len(ring.pending) == 0

    # Resumes declared every=20 cadence at step >= 24 and stays idle for the following 20 steps.
    for k in range(24, 30):
        step(k)
    assert p.runs == 3
    next_step = p.last_attempt
    assert next_step >= 24

    for k in range(30, next_step + 20):
        step(k)
    assert p.runs == 3


def test_failed_gpu_pass_gets_at_most_one_early_pass_then_resumes_every(program_harness):
    sim, ring, p, step = program_harness("fail_probe", kind="tensor", every=20, shape=[4, 4])
    view_name = "program.fail_probe"

    step(1)
    assert p.runs == 1
    assert p.last_attempt == 1

    group = _subscribe(ring, view_name)
    assert not math.isfinite(group.last)

    # Rig the runtime so the early pass fails on the GPU and publishes nothing.
    sim.runtime.fail_always = True
    for k in range(2, 24):
        step(k)

    assert p.runs == 1
    assert p.failed_passes == 1
    assert p.last_attempt == 4
    assert sim.ran_steps == [1, 4]
    assert not math.isfinite(group.last)
    assert len(ring.pending) == 0

    # Once the GPU recovers, the program runs at its declared every=20 interval and delivers.
    sim.runtime.fail_always = False
    for k in range(24, 30):
        step(k)

    assert p.runs == 2
    assert p.last_attempt >= 24
    assert math.isfinite(group.last)
    assert len(ring.pending) == 1


def test_waiting_input_during_early_pass_does_not_spin_or_wait_on_gpu(program_harness, monkeypatch):
    sim, ring, p, step = program_harness("wait_probe", kind="tensor", every=20, shape=[4, 4])
    view_name = "program.wait_probe"

    step(1)
    assert p.runs == 1
    assert p.last_attempt == 1

    group = _subscribe(ring, view_name)
    assert not math.isfinite(group.last)

    waiting = [True]
    refresh_steps: list[int] = []
    wait_steps: list[int] = []

    orig_refresh = _programs_step._refresh

    def fake_refresh(prog):
        refresh_steps.append(P._STATE["step"])
        if waiting[0]:
            raise P._Waiting()
        return orig_refresh(prog)

    orig_wait = P._STATE["marks"].wait

    def tracked_wait(k, clock):
        wait_steps.append(k)
        return orig_wait(k, clock)

    monkeypatch.setattr(_programs_step, "_refresh", fake_refresh)
    monkeypatch.setattr(P._STATE["marks"], "wait", tracked_wait)

    # Early pass is tried once at step 4; _Waiting leaves last_attempt=1, and steps 5..20 do not spin.
    for k in range(2, 21):
        step(k)

    assert refresh_steps == [4]
    assert wait_steps == [4]
    assert p.runs == 1
    assert p.last_attempt == 1
    assert not math.isfinite(group.last)
    for k in range(5, 21):
        assert not _every_ok(p, k)

    # Once the input returns, the regular every=20 pass runs at step 21 and stages the snapshot.
    waiting[0] = False
    for k in range(21, 25):
        step(k)

    assert p.runs == 2
    assert p.last_attempt >= 21
    assert math.isfinite(group.last)
    assert len(ring.pending) == 1


@pytest.mark.parametrize("order", ["fast_first", "slow_first"])
def test_multi_program_closed_gate_defers_early_pass_until_open_gate(program_harness, order):
    if order == "fast_first":
        sim, ring, p_fast, step = program_harness("fast_a", kind="tensor", every=1, shape=[2, 2])
        p_slow = sim.add_program("slow_b", p_kind="tensor", p_every=20, p_shape=[4, 4])
    else:
        sim, ring, p_slow, step = program_harness("slow_b", kind="tensor", every=20, shape=[4, 4])
        p_fast = sim.add_program("fast_a", p_kind="tensor", p_every=1, p_shape=[2, 2])

    # Step 1 runs both A and B with no subscriber attached, so _VIEWS["ring"] stays None.
    step(1)
    assert p_fast.runs == 1
    assert p_slow.runs == 1
    assert P._VIEWS["ring"] is None

    # By step 3, A schedules state["pass"] = 4 while _VIEWS["ring"] is still None (gate_open=False).
    step(2)
    step(3)
    assert P._STATE["pass"] == 4
    assert P._STATE["pass_budget"] is True
    assert P._VIEWS["ring"] is None
    assert not ring.gate_open

    # Viewer subscribes to program.slow_b before step 4: _VIEWS["ring"] attaches with gate_open=False.
    group = _subscribe(ring, "program.slow_b")
    assert P._VIEWS["ring"] is ring
    assert P._STATE["pass"] == 4
    assert not ring.gate_open
    assert not math.isfinite(group.last)

    # Step 4 runs A, but B does NOT waste its one-shot early pass against the closed gate.
    step(4)
    assert p_fast.runs == 2
    assert p_slow.runs == 1
    assert p_slow.last_attempt == 1
    assert len(ring.pending) == 0
    assert not math.isfinite(group.last)

    # Next budgeted cadence pass (step 7) opens the ring gate and stages B's first snapshot cleanly.
    for k in range(5, 8):
        step(k)
    assert p_slow.runs == 2
    assert p_slow.last_attempt == 7
    assert math.isfinite(group.last)
    assert len(ring.pending) == 1
    assert ring.pending[0].view == "program.slow_b"

    # After delivery, B strictly resumes its declared every=20 interval.
    for k in range(8, 27):
        step(k)
    assert p_slow.runs == 2
    assert len(ring.pending) == 1

    for k in range(27, 32):
        step(k)
    assert p_slow.runs == 3
    assert p_slow.last_attempt >= 27
    assert len(ring.pending) == 2


def test_step_number_jump_repass_preserves_early_grant(program_harness):
    sim, ring, p, step = program_harness("jump_probe", kind="tensor", every=20, shape=[4, 4])
    view_name = "program.jump_probe"

    step(1)
    assert p.runs == 1
    group = _subscribe(ring, view_name)
    assert not math.isfinite(group.last)

    # Step 3 lookahead schedules step 4 and records the early grant for step 4.
    step(2)
    step(3)
    assert P._STATE["pass"] == 4
    assert ring.gate_open

    # Script step numbers jump past 4 directly to 10: Cadence.repass(4, 10) moves the grant too.
    step(10)
    assert p.runs == 2
    assert p.last_attempt == 10
    assert math.isfinite(group.last)
    assert len(ring.pending) == 1

    # Strictly resumes every=20 from step 10.
    for k in range(11, 30):
        step(k)
    assert p.runs == 2
    for k in range(30, 35):
        step(k)
    assert p.runs == 3
    assert len(ring.pending) == 2


def test_concurrent_subscribe_and_every_ok_no_deadlock(monkeypatch):
    ring = _net_ring.NetRing()
    v = _net_ring.ViewState("program.race", 1, 1)
    ring.views["program.race"] = v
    saved_state = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in P._STATE.items()}
    saved_active = P.ACTIVE
    P._CAD.reset()
    P._CAD.n = 3
    P._STATE["pass"] = None
    P._STATE["pass_budget"] = True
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
    try:
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
    finally:
        stop.set()
        if t1.is_alive():
            t1.join(timeout=2.0)
        if t2.is_alive():
            t2.join(timeout=2.0)
        P.views(None)
        P._CAD.reset()
        P._STATE.clear()
        P._STATE.update(saved_state)
        P.ACTIVE = saved_active

    assert not t1.is_alive() and not t2.is_alive(), "lock ordering deadlock detected"
    assert errors == []
