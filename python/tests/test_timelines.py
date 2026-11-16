"""Timelines and stamps in Caliper LIB (wire protocol 3.2 draft, capability
"timelines"; caliper/_timelines.py):

* the state: ``step`` and ``time`` first, ``caliper.step(n)``,
  ``caliper.timeline`` and ``caliper.set_time`` with their refusals, values
  shared by every thread;
* over a real loopback connection, on both senders: VIEWS lists the timelines
  and goes out again when the script declares one; every snapshot, series
  value, CONTROLS and scene message carries the stamp of the call that made
  it, read at that call; a static item carries none; a call that its rate
  limit drops leaves no stamp;
* a peer without "timelines" receives none of it: a real 3.1 peer (the codec
  of protocol 3.1 as released, tests/wire_3_1.py) decodes every frame and
  encodes it back to the same bytes, and a scenes peer without "timelines"
  gets scene messages without stamps;
* the hub connection of caliper.connect() carries stamps only when the hub
  announced "timelines";
* stamping reads no device: with MPS tensors, every call returns while a
  readback or a synchronize on the training thread would raise.
"""
from __future__ import annotations

import asyncio
import calendar
import datetime
import os
import sys
import threading
import time

import numpy as np
import pytest
import torch

import caliper
from caliper import _controls as C
from caliper import _scene, _timelines
from caliper import _wire as w

sys.path.insert(0, os.path.dirname(__file__))
import wire_3_1 as w31  # noqa: E402

websockets = pytest.importorskip("websockets")
from websockets.asyncio.client import connect  # noqa: E402

ABSENT = _timelines.ABSENT
MPS = torch.backends.mps.is_available()
try:
    from caliper import _netio  # noqa: F401
    NATIVE = True
except ImportError:
    NATIVE = False
MODES = ["python", pytest.param("native", marks=pytest.mark.skipif(
    not NATIVE, reason="caliper._netio is not built (python scripts/build_netio.py)"))]
TL = (w.CAP_CONTROLS, w.CAP_SCENES, w.CAP_SELECTION, w.CAP_TIMELINES)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    """Step and time only, and fresh controls, for every test."""
    _timelines._reset()
    c = C.Controls()
    monkeypatch.setattr(C, "CONTROLS", c)
    monkeypatch.setattr(caliper, "_CTL", c)
    yield c
    with c.lock:
        c.state = C.RUN_RUNNING
        c.cond.notify_all()
    for name in list(_scene.SCENES):
        caliper.remove(name)
    _timelines._reset()


@pytest.fixture(params=MODES)
def server(request, monkeypatch):
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.setenv("CALIPER_NETIO", "1" if request.param == "native" else "0")
    s = caliper.serve(port=0)
    assert (type(s).__name__ == "NativeServer") == (request.param == "native")
    yield s
    s.close()


def run(coro, timeout=60.0):
    return asyncio.run(asyncio.wait_for(coro, timeout))


class Viewer:
    """A viewer that announces ``caps`` and keeps every frame it receives,
    raw and decoded; ``codec`` decodes them (the 3.1 peer passes wire_3_1)."""

    def __init__(self, server, caps=TL, codec=w):
        self.url = server.stream_url
        self.caps = list(caps)
        self.codec = codec
        self.inbox: list = []
        self.frames: list = []
        self.views: dict = {}

    async def __aenter__(self):
        self.ws = await connect(self.url, max_size=None, compression=None, ping_interval=None,
                                close_timeout=1).__aenter__()
        c = self.codec
        await self.ws.send(c.encode(c.Hello("viewer", self.caps)))
        self.welcome = await self.expect(c.Welcome)
        return self

    async def __aexit__(self, *exc):
        await self.ws.close()

    async def recv(self, timeout):
        b = await asyncio.wait_for(self.ws.recv(), timeout)
        self.frames.append(bytes(b))
        m = self.codec.decode(b)
        if isinstance(m, self.codec.Views):
            self.views = {v["name"]: v for v in m.views}
        return m

    async def expect(self, cls, pred=lambda m: True, timeout=10.0, pump=None):
        """The next ``cls`` matching ``pred``; ``pump()`` runs while waiting, as a
        training step would, so that the network ring's ticks come round."""
        deadline = time.monotonic() + timeout
        while True:
            for i, m in enumerate(self.inbox):
                if isinstance(m, cls) and pred(m):
                    return self.inbox.pop(i)
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"no {cls.__name__}; got {[type(m).__name__ for m in self.inbox]}")
            if pump is not None:
                pump()
            try:
                self.inbox.append(await self.recv(0.02 if pump is not None else left))
            except asyncio.TimeoutError:
                pass

    async def subscribe(self, sub, view, pump=None, **kw):
        c = self.codec
        if view not in self.views:
            await self.expect(c.Views, lambda m: any(v["name"] == view for v in m.views), pump=pump)
        await self.ws.send(c.encode(c.Subscribe(sub, view, 100 + sub, **kw)))
        r = await self.expect(c.ViewReply, lambda m: m.request_id == 100 + sub, pump=pump)
        assert r.error is None, r.error
        return r


def stamp_of(m):
    """A message's stamp as a list, or None."""
    s = getattr(m, "stamp", None)
    return None if s is None else s.array().tolist()


# ---------------------------------------------------------------------------
# the state
# ---------------------------------------------------------------------------
def test_step_and_time_come_first_and_step_starts_absent():
    assert _timelines.declared() == [{"name": "step", "kind": "sequence"},
                                     {"name": "time", "kind": "time", "epoch": True}]
    assert w.Views([], None, _timelines.declared()).timelines == _timelines.declared()
    w.decode(w.encode(w.Views([], "s", _timelines.declared())))         # a valid VIEWS key
    before = time.time_ns()
    s = _timelines.stamp()
    assert len(s) == 2 and s[0] == ABSENT and before <= s[1] <= time.time_ns()
    assert ABSENT == w.STAMP_ABSENT and _timelines.MAX_TIMELINES == w.MAX_TIMELINES


def test_step_counts_and_sets_the_step_timeline(fresh):
    assert caliper.step(5) == 5 and _timelines.stamp()[0] == 5
    assert caliper.step() == 6 and _timelines.stamp()[0] == 6
    assert fresh.n == 6
    for bad in (1.5, "7", True, torch.tensor(3)):
        with pytest.raises(TypeError):
            caliper.step(bad)
    with pytest.raises(ValueError):
        caliper.step(1 << 63)
    assert caliper.step(np.int64(-3)) == -3                     # any integer, negative included


def test_set_time_on_step_sets_it_without_a_checkpoint(fresh, monkeypatch):
    calls = []
    monkeypatch.setattr(fresh, "checkpoint", lambda: calls.append(1))
    fresh.busy = True
    caliper.set_time("step", 10)
    assert calls == [] and fresh.n == 10 and _timelines.stamp()[0] == 10
    caliper.set_time("step", None)                              # absent; the count goes on
    assert _timelines.stamp()[0] == ABSENT and fresh.n == 10
    assert caliper.step() == 11 and calls == [1] and _timelines.stamp()[0] == 11


def test_declaring_timelines():
    v = _timelines.version
    assert caliper.timeline("epoch") is None
    assert _timelines.names() == ["step", "time", "epoch"] and _timelines.version == v + 1
    caliper.timeline("epoch", "sequence")                       # again, the same kind: nothing
    caliper.timeline("step")
    caliper.timeline("time", "time", epoch=True)
    assert _timelines.version == v + 1
    with pytest.raises(ValueError):
        caliper.timeline("epoch", "time")                       # another kind
    with pytest.raises(ValueError):
        caliper.timeline("time")                                # time is a time timeline
    with pytest.raises(ValueError):
        caliper.timeline("sim", "sequence", epoch=True)         # a sequence has no epoch
    for bad in ("", "a b", "x" * 64, "ü", 3):
        with pytest.raises(ValueError):
            caliper.timeline(bad)
    with pytest.raises(ValueError):
        caliper.timeline("sim", "clock")
    caliper.timeline("sim", "time")
    caliper.timeline("wall", "time", epoch=True)
    for k in range(3):
        caliper.timeline(f"t{k}")
    assert len(_timelines.names()) == 8
    with pytest.raises(ValueError):
        caliper.timeline("one_more")                            # a seventh of the script's own
    assert _timelines.declared()[3] == {"name": "sim", "kind": "time", "epoch": False}
    assert _timelines.declared()[4] == {"name": "wall", "kind": "time", "epoch": True}
    s = _timelines.stamp()
    assert len(s) == 8 and s[2:] == (ABSENT,) * 6
    w.decode(w.encode(w.Views([], "s", _timelines.declared())))


def test_set_time_values():
    caliper.timeline("epoch")
    caliper.timeline("sim", "time")
    with pytest.raises(ValueError):
        caliper.set_time("episode", 1)                          # not declared
    caliper.set_time("epoch", 3)
    caliper.set_time("sim", 1.5)                                # seconds
    assert _timelines.stamp()[2:] == (3, 1_500_000_000)
    caliper.set_time("sim", 7)                                  # nanoseconds
    assert _timelines.stamp()[3] == 7
    d = datetime.datetime(2026, 11, 15, 12, 0, 0, 123456, tzinfo=datetime.timezone.utc)
    caliper.set_time("time", d)                                 # pins the wall clock
    want = calendar.timegm(d.utctimetuple()) * 1_000_000_000 + 123_456_000
    assert _timelines.stamp()[1] == want and _timelines.stamp()[1] == want
    naive = datetime.datetime(2026, 11, 15, 12, 0, 0)
    caliper.set_time("time", naive)                             # local time
    assert _timelines.stamp()[1] == round(naive.timestamp()) * 1_000_000_000
    caliper.set_time("time", None)                              # back to the wall clock
    before = time.time_ns()
    assert before <= _timelines.stamp()[1] <= time.time_ns()
    caliper.set_time("epoch", None)
    assert _timelines.stamp()[2] == ABSENT
    for name, bad, err in (("epoch", 1.5, TypeError), ("epoch", True, TypeError),
                           ("epoch", torch.tensor(2), TypeError), ("sim", torch.tensor(2.0), TypeError),
                           ("sim", float("nan"), ValueError), ("epoch", 1 << 63, ValueError),
                           ("epoch", -(1 << 63), ValueError), ("epoch", "3", TypeError)):
        with pytest.raises(err):
            caliper.set_time(name, bad)
    with pytest.raises(TypeError):
        caliper.set_time(3, 1)


def test_the_values_are_process_wide():
    caliper.timeline("epoch")
    t = threading.Thread(target=lambda: (caliper.step(42), caliper.set_time("epoch", 2)))
    t.start()
    t.join()
    s = _timelines.stamp()                                      # read on another thread
    assert s[0] == 42 and s[2] == 2


def test_rows_pads_short_stamps_with_absent():
    assert _timelines.rows([None, None]) is None
    r = _timelines.rows([(1, 2), (3, 4, 5), None])
    assert r.dtype == np.int64 and r.tolist() == [[1, 2, ABSENT], [3, 4, 5], [ABSENT] * 3]
    r = _timelines.rows([(1, 2), (3, 4)], [2, 3])
    assert r.tolist() == [[1, 2], [1, 2], [3, 4], [3, 4], [3, 4]]


# ---------------------------------------------------------------------------
# over a connection
# ---------------------------------------------------------------------------
def test_views_carry_the_timelines_and_a_declaration_sends_them_again(server):
    caliper.series(1.0, name="loss")

    async def body():
        async with Viewer(server) as v, Viewer(server, caps=(w.CAP_SCENES,)) as plain:
            m = await v.expect(w.Views, lambda m: "loss" in {x["name"] for x in m.views})
            assert m.timelines == _timelines.declared()
            assert (await plain.expect(w.Views, lambda m: bool(m.views))).timelines is None
            assert w.CAP_TIMELINES in v.welcome.capabilities
            caliper.timeline("epoch")
            m = await v.expect(w.Views, lambda m: m.timelines is not None and len(m.timelines) == 3)
            assert m.timelines[2] == {"name": "epoch", "kind": "sequence"}
            m = await plain.expect(w.Views)                     # the same list again, no timelines
            assert m.timelines is None and b"timelines" not in plain.frames[-1]
    run(body())


def test_snapshots_carry_the_stamp_of_their_call(server):
    """Each call pins time to its own value, so that the stamp a snapshot carries names the
    call that made it; a stamp is the step, time and the script's timeline in id order."""
    caliper.timeline("epoch")
    caliper.set_time("epoch", 9)
    x, z = torch.rand(8, 8), torch.rand(16, 3)
    k = [0]

    def call():
        k[0] += 1
        caliper.step(k[0])
        caliper.set_time("time", 1_000 + k[0])
        took = (caliper.show(x, name="h", rate=0), caliper.points(z, name="p", rate=0),
                caliper.histogram(x, name="g", rate=0))
        calls[k[0]] = took

    calls = {}

    async def body():
        async with Viewer(server) as v:
            for sub, name in ((1, "h"), (2, "p"), (3, "g")):
                await v.subscribe(sub, name, pump=call)
            for sub in (1, 2, 3):
                m = await v.expect(w.Snapshot, lambda m: m.sub == sub, pump=call)
                st = stamp_of(m)
                assert len(st) == 3 and st[2] == 9 and not m.static
                assert st[1] == 1_000 + st[0]                   # the step and time of one call
                assert calls[st[0]][sub - 1] is True            # a call that took a snapshot
    run(body())


def test_a_static_snapshot_has_no_stamp_and_others_take_the_wall_clock(server):
    x = torch.rand(4, 4)
    start = time.time_ns()

    async def body():
        async with Viewer(server) as v:
            await v.subscribe(1, "h", pump=lambda: caliper.show(x, name="h", rate=0))
            m = await v.expect(w.Snapshot, pump=lambda: caliper.show(x, name="h", rate=0))
            st = stamp_of(m)
            assert st[0] == ABSENT and start <= st[1] <= time.time_ns()
            m = await v.expect(w.Snapshot, lambda m: m.static,
                               pump=lambda: caliper.show(x, name="h", rate=0, static=True))
            assert m.stamp is None
            for f in (caliper.show, caliper.points, caliper.histogram):
                with pytest.raises(TypeError):
                    f(x if f is not caliper.points else torch.rand(3, 2), static=1)
    run(body())


def test_only_calls_that_took_a_snapshot_leave_stamps(server):
    """A call that the rate limit drops reads a stamp nowhere: every stamp that arrives is the
    step of a call that returned True, and the steps whose calls returned False never arrive."""
    x = torch.rand(4, 4)
    took = {}
    k = [0]

    def call():
        k[0] += 1
        caliper.step(k[0])
        took[k[0]] = caliper.show(x, name="h", rate=30)

    async def body():
        async with Viewer(server) as v:
            await v.subscribe(1, "h", pump=call)
            seen = set()
            while len(seen) < 4:
                m = await v.expect(w.Snapshot, pump=call)
                seen.add(stamp_of(m)[0])
            assert all(took[s] for s in seen)
            assert any(not t for t in took.values())            # some calls were dropped
    run(body())


def test_series_values_carry_the_stamps_of_their_calls(server):
    caliper.step(1)
    caliper.series(0.5, name="loss")                            # retained before any viewer
    caliper.step(2)
    caliper.series(torch.tensor([1.0, 2.0, 3.0]), name="loss")  # one call: one stamp
    caliper.flush()

    async def body():
        async with Viewer(server) as v, Viewer(server, caps=(w.CAP_SCENES,)) as plain:
            await v.subscribe(1, "loss")
            await plain.subscribe(1, "loss")
            got, stamps = [], []
            while len(got) < 4:
                m = await v.expect(w.Series)
                got += m.values.array().tolist()
                rows = (m.stamps.array().tolist() if m.stamps is not None
                        else [stamp_of(m)] * m.values.shape[0])
                stamps += rows
            assert got == [0.5, 1.0, 2.0, 3.0]
            assert [s[0] for s in stamps] == [1, 2, 2, 2]
            assert stamps[1] == stamps[2] == stamps[3] and stamps[0][1] <= stamps[1][1]
            caliper.step(3)
            caliper.series(4.0, name="loss")
            m = await v.expect(w.Series, lambda m: m.start == 4)
            assert m.stamps is None and stamp_of(m)[0] == 3     # one value: one shared stamp
            n = 0
            while n < 5:
                m = await plain.expect(w.Series)
                assert m.stamp is None and m.stamps is None
                n += m.values.shape[0]
    run(body())


def test_controls_carry_the_stamp_of_the_change(server):
    caliper.step(3)
    lr = caliper.param("lr", 0.1)

    async def body():
        async with Viewer(server) as v, Viewer(server, caps=(w.CAP_CONTROLS,)) as plain:
            m = await v.expect(w.Controls, lambda m: any(p["name"] == "lr" for p in m.params))
            assert stamp_of(m)[0] == 3                          # the late viewer: the last change
            m = await plain.expect(w.Controls)
            assert m.stamp is None
            caliper.step(4)
            lr.set(0.2)
            m = await v.expect(w.Controls, lambda m: m.params[0]["value"] == 0.2)
            assert stamp_of(m)[0] == 4
            m = await plain.expect(w.Controls, lambda m: m.params[0]["value"] == 0.2)
            assert m.stamp is None
    try:
        run(body())
    finally:
        lr.remove()


def test_scene_messages_carry_the_stamps_of_their_calls(server):
    sc = caliper.scene("world")
    caliper.step(1)
    sc.points("floor", torch.rand(4, 3), static=True)           # static: no stamp
    sc.transform("arm", translation=(0.0, 1.0, 0.0))            # kept, stamped at step 1
    sc.classes({0: "a"}, static=False)

    async def body():
        async with Viewer(server) as v, Viewer(server, caps=(w.CAP_SCENES,)) as plain:
            await v.subscribe(1, "world")
            await plain.subscribe(1, "world")
            reset = await v.expect(w.SceneClear, lambda m: m.reset)
            assert reset.stamp is None and reset.state           # the reset is no item: no stamp
            k = await v.expect(w.SceneClasses)
            assert stamp_of(k)[0] == 1 and not k.static
            t = await v.expect(w.SceneTransforms)
            assert stamp_of(t)[0] == 1 and t.state
            u = await v.expect(w.SceneUpdate, lambda m: m.path == "floor")
            assert u.static and u.stamp is None
            caliper.step(2)
            sc.points("arm/tip", torch.rand(3, 3), rate=0)
            u = await v.expect(w.SceneUpdate, lambda m: m.path == "arm/tip")
            assert stamp_of(u)[0] == 2
            sc.transform("arm", translation=(0.0, 2.0, 0.0))
            sc.transform("arm/tip", translation=(0.0, 0.0, 1.0))
            t = await v.expect(w.SceneTransforms, lambda m: not m.state and "arm/tip" in m.paths)
            rows = t.stamps.array().tolist() if t.stamps is not None else [stamp_of(t)]
            assert {r[0] for r in rows} == {2}
            caliper.step(3)
            sc.clear("arm/tip")
            c = await v.expect(w.SceneClear, lambda m: m.path == "arm/tip")
            assert stamp_of(c)[0] == 3
            await plain.expect(w.SceneClear, lambda m: m.path == "arm/tip")
            scene = (w.SceneClear, w.SceneClasses, w.SceneTransforms, w.SceneUpdate)
            got = [m for m in map(w.decode, plain.frames) if isinstance(m, scene)]
            assert {type(m) for m in got} == set(scene)
            assert all(m.stamp is None and getattr(m, "stamps", None) is None for m in got)
    run(body())


def test_a_dropped_scene_batch_leaves_no_stamp(server, monkeypatch):
    """With the scene's clock set by the test: steps 1 and 3 pass the batch's rate limit and
    step 2 does not, so only steps 1 and 3 arrive."""
    from test_net_scene import Clock
    clock = Clock()
    monkeypatch.setattr(_scene, "time", clock)
    sc = caliper.scene("rated", rate=10)

    async def body():
        async with Viewer(server) as v:
            await v.subscribe(1, "rated", max_rate=1000)
            await v.expect(w.SceneClear, lambda m: m.reset)
            got = []
            for step, dt in ((1, 0.0), (2, 0.05), (3, 0.1)):
                clock.now += dt
                caliper.step(step)
                got.append(sc.points("p", torch.rand(2, 3)))
            assert got == [True, False, True]
            steps = []
            while 3 not in steps:                               # step 1 may be replaced, pending
                steps.append(stamp_of(await v.expect(w.SceneUpdate))[0])
            assert steps in ([1, 3], [3])
    run(body())


def test_a_3_1_peer_gets_only_frames_it_knows_byte_for_byte(server):
    """A real 3.1 peer, the codec of protocol 3.1 as released, announces controls and selection:
    every frame it receives is of a type it knows and encodes back to the same bytes, so that
    no stamp section, `timelines`, `static` or scene reaches it."""
    caliper.timeline("epoch")
    caliper.set_time("epoch", 1)
    caliper.step(1)
    lr = caliper.param("lr", 0.1)
    sc = caliper.scene("world")
    sc.points("floor", torch.rand(4, 3), static=True)
    x = torch.rand(4, 4)

    def call():
        caliper.step()
        caliper.show(x, name="h", rate=0, static=_timelines.stamp()[0] % 2 == 0)
        caliper.series(0.25, name="loss")
        sc.points("p", torch.rand(2, 3), rate=0)

    async def body():
        async with Viewer(server, caps=(w31.CAP_CONTROLS, w31.CAP_SELECTION), codec=w31) as v:
            await v.subscribe(1, "h", pump=call)
            await v.subscribe(2, "loss", pump=call)
            assert "world" not in v.views
            for _ in range(4):
                await v.expect(w31.Snapshot, pump=call)
            await v.expect(w31.Series, pump=call)
            lr.set(0.3)
            await v.expect(w31.Controls, lambda m: m.params[0]["value"] == 0.3, pump=call)
            caliper.timeline("later")
            await v.expect(w31.Views, pump=call)
        assert len(v.frames) > 10
        for f in v.frames:
            m = w31.decode(f)
            assert not isinstance(m, w31.Unknown), m
            assert w31.encode(m) == f, (type(m).__name__, f[:300])
    try:
        run(body())
    finally:
        lr.remove()


@pytest.mark.skipif(not NATIVE, reason="caliper.connect() needs caliper._netio")
@pytest.mark.parametrize("hub_caps", [(w.CAP_SCENES, w.CAP_TIMELINES), ()])
def test_the_hub_connection_carries_stamps_only_when_the_hub_announced_timelines(
        monkeypatch, hub_caps):
    from test_net import FakeHub
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.setenv("CALIPER_NETIO", "1")
    hub = FakeHub(caps=list(hub_caps))
    try:
        conn = caliper.connect(hub.url)
        assert conn.wait_connected(10)
        caliper.step(5)
        caliper.series(1.0, name="loss")
        deadline = time.monotonic() + 10
        views = None
        while views is None and time.monotonic() < deadline:
            views = next((m for m in hub.msgs if isinstance(m, w.Views) and m.views), None)
            time.sleep(0.01)
        assert views is not None
        assert (views.timelines is not None) == bool(hub_caps)
        hub.send(w.Subscribe(1, "loss", 1))
        while not any(isinstance(m, w.Series) for m in hub.msgs) and time.monotonic() < deadline:
            caliper.series(2.0, name="loss")
            time.sleep(0.01)
        s = next(m for m in hub.msgs if isinstance(m, w.Series))
        assert (s.stamp is not None or s.stamps is not None) == bool(hub_caps)
        if hub_caps:
            rows = s.stamps.array().tolist() if s.stamps is not None else [stamp_of(s)]
            assert rows[0][0] == 5
        else:
            for f in hub.raw:
                m = w31.decode(f)
                assert not isinstance(m, w31.Unknown) and w31.encode(m) == f
    finally:
        caliper.close()
        hub.close()


# ---------------------------------------------------------------------------
# no device read
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not MPS, reason="no MPS device")
def test_stamping_reads_no_device(server, monkeypatch):
    """Every stamped call with MPS tensors returns while a readback or a synchronize on the
    training thread would raise, and its stamp arrives: stamping costs no device read."""
    main = threading.main_thread()
    x = torch.rand(64, 64, device="mps")
    z = torch.rand(256, 3, device="mps")
    loss = torch.tensor(0.5, device="mps")
    sc = caliper.scene("dev")
    caliper.timeline("epoch")
    caliper.set_time("epoch", 2)

    def calls():
        caliper.step()
        caliper.show(x, name="h", rate=0)
        caliper.points(z, name="p", rate=0)
        caliper.histogram(x, name="g", rate=0)
        caliper.series(loss, name="loss")
        sc.points("cloud", z, rate=0)
        sc.transform("cloud", translation=loss.expand(3))

    async def body():
        async with Viewer(server) as v:
            for sub, name in ((1, "h"), (2, "p"), (3, "g"), (4, "loss"), (5, "dev")):
                await v.subscribe(sub, name, pump=calls)
            torch.mps.synchronize()

            def guard(name, orig):
                """``orig`` on caliper's own threads (they read finished host copies); an
                error on the training thread."""
                def f(*a, **k):
                    if threading.current_thread() is main:
                        raise AssertionError(f"{name} on the training thread")
                    return orig(*a, **k)
                return f

            with monkeypatch.context() as m:
                m.setattr(torch.mps, "synchronize", guard("synchronize()", torch.mps.synchronize))
                for attr in ("item", "cpu", "numpy", "tolist"):
                    m.setattr(torch.Tensor, attr, guard(f".{attr}()", getattr(torch.Tensor, attr)))
                for _ in range(5):
                    calls()
                checks = [(w.Snapshot, lambda m: m.sub == 1), (w.Snapshot, lambda m: m.sub == 2),
                          (w.Snapshot, lambda m: m.sub == 3), (w.Series, lambda m: True),
                          (w.SceneUpdate, lambda m: True), (w.SceneTransforms, lambda m: not m.state)]
                for cls, pred in checks:
                    msg = await v.expect(cls, pred, pump=calls)
                    st = stamp_of(msg) if getattr(msg, "stamps", None) is None else \
                        msg.stamps.array().tolist()[0]
                    assert st[0] >= 1 and st[2] == 2, (cls.__name__, st)
    run(body())
