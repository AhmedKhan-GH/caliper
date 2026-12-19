"""The controls of a running script over caliper.serve() (wire protocol 3.1),
on both senders, with a websockets viewer: the capabilities and WELCOME's
control flag, CONTROLS after VIEWS, pause, resume and step of a loop that
calls caliper.step(), parameter values with clamping, actions with their two
replies, a read-only server, a script without a checkpoint, a flood of
requests, a 3.0 viewer, linked selection from sampled points to row ids with
details, the last step's snapshot of a paused run, the run state of a pause
that a close sends before BYE, and the cost of caliper.step() with a viewer
attached."""
from __future__ import annotations

import asyncio
import math
import threading
import time
import timeit
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

import caliper
from caliper import _controls as C
from caliper import _wire as w
from net_helpers import close_viewer, confirm_attachment, views_entry

websockets = pytest.importorskip("websockets")
from websockets.asyncio.client import connect  # noqa: E402

try:
    from caliper import _netio  # noqa: F401
    NATIVE = True
except ImportError:
    NATIVE = False
MODES = ["python", pytest.param("native", marks=pytest.mark.skipif(
    not NATIVE, reason="caliper._netio is not built (python scripts/build_netio.py)"))]
CAPS = [w.CAP_CONTROLS, w.CAP_SELECTION]


@pytest.fixture(params=MODES)
def mode(request, monkeypatch):
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.setenv("CALIPER_NETIO", "1" if request.param == "native" else "0")
    return request.param


@pytest.fixture
def ctl(monkeypatch):
    c = C.Controls()
    monkeypatch.setattr(C, "CONTROLS", c)
    monkeypatch.setattr(caliper, "_CTL", c)
    monkeypatch.setattr(C, "WAIT_POLL_S", 0.01)
    yield c
    with c.lock:
        c.state = C.RUN_RUNNING
        c.cond.notify_all()


@pytest.fixture
def make_server(mode, ctl):
    made = []

    def make(control=True):
        s = caliper.serve(port=0, control=control)
        assert (type(s).__name__ == "NativeServer") == (mode == "native")
        made.append(s)
        return s
    yield make
    for s in made:
        s.close()


@pytest.fixture
def server(make_server):
    return make_server()


def run(coro):
    return asyncio.run(coro)


class Viewer:
    """A viewer that announces ``caps``; it keeps every message it decodes. The connection ends
    at the VIEWS that confirms the attachment (net_helpers.confirm_attachment)."""

    def __init__(self, server, caps=CAPS):
        self.url = server.stream_url
        self.caps = caps
        self.inbox: list = []
        self.seen: list = []                    # every message, in order
        self._rid = 0

    async def __aenter__(self):
        self.ws = await connect(self.url, max_size=None, compression=None, ping_interval=None,
                                open_timeout=None, close_timeout=None).__aenter__()
        try:
            await self.send(w.Hello("viewer", list(self.caps), {"name": "test", "version": "0"}))
            self.welcome = await self.expect(w.Welcome)
            await confirm_attachment(self)
        except BaseException:
            self.ws.transport.abort()
            raise
        return self

    async def __aexit__(self, *exc):
        await close_viewer(self.ws, failed=exc[0] is not None)

    async def send(self, msg):
        await self.ws.send(w.encode(msg))

    async def expect(self, cls, pred=lambda m: True):
        while True:
            for i, m in enumerate(self.inbox):
                if isinstance(m, cls) and pred(m):
                    return self.inbox.pop(i)
            m = w.decode(await self.ws.recv())
            if isinstance(m, w.Ping):
                await self.send(w.Pong(m.nonce))
            self.inbox.append(m)
            self.seen.append(m)

    async def control(self, op, **kw):
        """Send a CONTROL; returns its first CONTROL_REPLY."""
        self._rid += 1
        rid = self._rid
        await self.send(w.Control(rid, op, **kw))
        return await self.expect(w.ControlReply, lambda m: m.request_id == rid)

    async def state(self, pred):
        return await self.expect(w.Controls, pred)


class Loop:
    """A training loop on a thread: caliper.step(), then ``body(i)``."""

    def __init__(self, body=None, delay=0.002):
        self.count = 0
        self.stop = False
        self.body = body
        self.delay = delay
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            while not self.stop:
                caliper.step()
                if self.body is not None:
                    self.body(self.count)
                self.count += 1
                time.sleep(self.delay)
        except BaseException as e:            # noqa: BLE001
            self.error = e

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop = True
        caliper._CTL._release()
        self.thread.join()
        assert self.error is None, self.error

    def alive(self) -> bool:
        """True while the loop thread runs. A loop that ended fails the wait with its error."""
        assert self.thread.is_alive(), f"the loop ended: {self.error!r}"
        return True


async def until(fn):
    """Waits until ``fn()`` is true. The shared pytest notice reports a long wait."""
    while not fn():
        await asyncio.sleep(0.01)


# ---------------------------------------------------------------------------
# the handshake and the state a viewer receives
# ---------------------------------------------------------------------------
def test_capabilities_welcome_and_state_after_views(server, ctl):
    caliper.param("lr", 2e-3, min=1e-4, max=1e-1, log=True)

    async def go():
        async with Viewer(server) as v:
            assert set(CAPS) <= set(v.welcome.capabilities)
            assert v.welcome.control is True
            sessions = await v.expect(w.Sessions)
            assert set(CAPS) <= set(sessions.sessions[0]["capabilities"])
            await v.expect(w.Views)
            c = await v.state(lambda m: True)
            assert c.run == {"state": "none"} and c.params[0]["name"] == "lr"
            kinds = [type(m) for m in v.seen]
            assert kinds.index(w.Views) < kinds.index(w.Controls)
    run(go())


def test_a_30_viewer_is_served_as_before(server, ctl):
    caliper.param("lr", 2e-3)
    z = torch.zeros(10, 2)

    async def go():
        async with Viewer(server, caps=[]) as v:
            assert v.welcome.control is None
            with Loop(body=lambda i: caliper.points(z, name="embedding", items="test")):
                view = await views_entry(v, "embedding")
                assert "items" not in str(view)
                await v.send(w.Control(1, "pause"))       # a 3.0 viewer has no business here
                err = await v.expect(w.Error)
                assert err.code == w.ERR_BAD_REQUEST and err.request_id == 1 and not err.fatal
                await v.send(w.Ping(5))
                await v.expect(w.Pong, lambda m: m.nonce == 5)
                assert not any(isinstance(m, (w.Controls, w.Selection, w.ControlReply))
                               for m in v.seen)
                async with Viewer(server) as v2:           # a 3.1 viewer gets the item spaces
                    dims = (await views_entry(v2, "embedding"))["sources"][0]["dims"]
                    assert dims[-1].get("items") == "test"
    run(go())


def test_a_read_only_server(make_server, ctl):
    s = make_server(control=False)
    p = caliper.param("lr", 2e-3)
    caliper.step()
    assert s.control is False

    async def go():
        async with Viewer(s) as v:
            assert v.welcome.control is False
            await v.state(lambda m: True)                   # still shown
            for op, kw in (("pause", {}), ("set", {"name": "lr", "value": 0.5}),
                           ("run", {"name": "x"})):
                r = await v.control(op, **kw)
                assert r.status == "error" and r.error["code"] == w.ERR_FORBIDDEN
    run(go())
    assert p.value == 2e-3 and ctl.state == "running"


# ---------------------------------------------------------------------------
# pause, resume, step, values, actions
# ---------------------------------------------------------------------------
def test_without_a_checkpoint(server, ctl, monkeypatch):
    monkeypatch.setattr(C, "ACTION_WAIT_S", 0.3)
    p = caliper.param("lr", 2e-3, min=1e-4, max=1e-1)
    caliper.action("save", lambda: "saved")

    async def go():
        async with Viewer(server) as v:
            r = await v.control("pause")
            assert r.status == "error" and r.error["code"] == w.ERR_UNSUPPORTED
            r = await v.control("set", name="lr", value=0.01)
            assert r.status == "ok" and p.value == 0.01           # at once: no checkpoint
            r = await v.control("run", name="save")
            assert r.status == "queued"
            last = await v.expect(w.ControlReply, lambda m: m.request_id == r.request_id)
            assert last.status == "error" and last.error["code"] == w.ERR_TIMEOUT
    run(go())


def test_pause_step_and_resume_a_training_loop(server, ctl):
    async def go():
        async with Viewer(server) as v:
            with Loop() as loop:
                await v.state(lambda m: m.run["state"] == "running")
                assert (await v.control("pause")).status == "ok"
                # The loop thread announces "paused" after it holds in caliper.step(). An advance in
                # the hold shows in the counts after the step command below.
                paused = await v.state(lambda m: m.run["state"] == "paused")
                n = loop.count
                assert paused.run["step"] == ctl.n
                assert (await v.control("step", count=3)).status == "ok"
                await v.state(lambda m: m.run["state"] == "stepping")
                again = await v.state(lambda m: m.run["state"] == "paused")
                assert loop.count == n + 3 and again.run["step"] == paused.run["step"] + 3
                assert (await v.control("resume")).status == "ok"
                await v.state(lambda m: m.run["state"] == "running")
                await until(lambda: loop.alive() and loop.count > n + 3)    # it steps again past where it held
    run(go())


def test_values_are_clamped_echoed_and_used(server, ctl):
    lr = caliper.param("lr", 2e-3, min=1e-4, max=1e-1, log=True)
    used = []

    async def go():
        async with Viewer(server) as v:
            with Loop(body=lambda i: used.append(lr.value)):
                await v.state(lambda m: m.run["state"] == "running")
                r = await v.control("set", name="lr", value=0.5)
                assert r.status == "ok" and r.value == 0.1         # clamped, as applied
                await v.state(lambda m: m.params[0]["value"] == 0.1 and "pending" not in m.params[0])
                await until(lambda: used and used[-1] == 0.1)
                r = await v.control("set", name="lr", value="fast")
                assert r.error["code"] == w.ERR_BAD_VALUE
                r = await v.control("set", name="nope", value=1)
                assert r.error["code"] == w.ERR_UNKNOWN_CONTROL
    run(go())
    assert lr.value == 0.1


def test_actions_reply_twice_and_report_errors(server, ctl):
    ran = []

    def save():
        ran.append(threading.current_thread().name)
        return "saved ckpt.pt"

    caliper.action("save checkpoint", save)
    caliper.action("boom", lambda: 1 / 0)

    async def go():
        async with Viewer(server) as v:
            with Loop() as loop:
                await v.state(lambda m: m.run["state"] == "running")
                r = await v.control("run", name="save checkpoint")
                assert r.status == "queued"
                done = await v.expect(w.ControlReply, lambda m: m.request_id == r.request_id)
                assert done.status == "ok" and done.message == "saved ckpt.pt"
                assert ran == [loop.thread.name]
                # The action warns on the loop's thread, which can be before the "queued" reply
                # is read. Thus the capture is open from the request until the final reply.
                with pytest.warns(RuntimeWarning):
                    r = await v.control("run", name="boom")
                    assert r.status == "queued"
                    failed = await v.expect(w.ControlReply, lambda m: m.request_id == r.request_id)
                assert failed.error["code"] == w.ERR_ACTION_FAILED
                assert "ZeroDivisionError" in failed.error["message"]
                busy = [m for m in v.seen if isinstance(m, w.Controls)
                        and any(a["running"] or a["queued"] for a in m.actions)]
                assert busy                                       # every viewer sees it busy
    run(go())


def test_a_flood_of_requests(server, ctl):
    p = caliper.param("p", 0, min=0, max=10 ** 6)
    n = 2000

    async def go():
        async with Viewer(server) as v:
            with Loop():
                await v.state(lambda m: m.run["state"] == "running")
                for i in range(n):
                    await v.send(w.Control(i + 1, "set", name="p", value=i))
                replies = []
                while len(replies) < n:
                    replies.append(await v.expect(w.ControlReply))
                statuses = {r.status for r in replies}
                assert statuses <= {"ok", "error"}
                assert all(r.error["code"] == w.ERR_LIMIT for r in replies if r.status == "error")
                last_ok = max(r.value for r in replies if r.status == "ok")
                await until(lambda: p.value == last_ok and p.pending is None)
                await v.send(w.Ping(9))
                await v.expect(w.Pong, lambda m: m.nonce == 9)
                controls = sum(isinstance(m, w.Controls) for m in v.seen)
                print(f"{n} set requests: {controls} CONTROLS sent")
                assert controls < n                              # coalesced
    run(go())


# ---------------------------------------------------------------------------
# linked selection
# ---------------------------------------------------------------------------
def test_selection_maps_sampled_points_to_row_ids_with_details(server, ctl):
    z = torch.randn(1000, 2)
    caliper.items("test", details={"label": torch.arange(1000) % 6})

    def body(i):
        caliper.points(z, name="embedding", items="test")

    async def go():
        async with Viewer(server) as v:
            with Loop(body=body):
                view = await views_entry(v, "embedding")
                assert view["sources"][0]["dims"][0]["items"] == "test"
                await v.send(w.Subscribe(1, "embedding", 1, None, {"budget": {"max_points": 4}}))
                rep = await v.expect(w.ViewReply)
                assert rep.data_view["budget"]["max_points"] == 4
                snap = await v.expect(w.Snapshot)
                (axis,) = snap.axes
                assert (axis["count"], axis["size"]) == (1000, 4)
                # only the indices in the sent sample: the producer maps them
                await v.send(w.Event("embedding", "select", {"indices": [1, 3]}, sub=1,
                                     seq=snap.seq))
                sel = await v.expect(w.Selection)
                assert sel.items == [250, 750] and sel.view == "embedding"
                assert sel.details == {"fields": ["label"], "items": [250, 750],
                                       "values": [[250 % 6], [750 % 6]]}
                # a 3.1 viewer names the space and the items itself
                await v.send(w.Event("embedding", "select", {"indices": [0], "row_ids": [0],
                                                             "space": "test", "items": [7, 3]}))
                sel = await v.expect(w.Selection, lambda m: m.items == [3, 7])
                assert ctl.spaces["test"].selection == [3, 7]
                # a late viewer gets the selection after CONTROLS
                async with Viewer(server) as late:
                    await late.expect(w.Selection, lambda m: m.items == [3, 7])
                    kinds = [type(m) for m in late.seen]
                    assert kinds.index(w.Views) < kinds.index(w.Controls) < kinds.index(w.Selection)
    run(go())


def test_the_script_sets_a_selection(server, ctl):
    space = caliper.items("test")

    async def go():
        async with Viewer(server) as v:
            await v.expect(w.Controls)
            space.select([5, 1])
            sel = await v.expect(w.Selection)
            assert sel.items == [1, 5] and sel.view is None
    run(go())


# ---------------------------------------------------------------------------
# the training thread's side
# ---------------------------------------------------------------------------
def _before(v, msg):
    """The messages ``v`` received before ``msg`` (by identity)."""
    return v.seen[:next(k for k, m in enumerate(v.seen) if m is msg)]


def _last(msgs, cls, view, key):
    vals = [getattr(m, key) for m in msgs if isinstance(m, cls) and m.view == view]
    return max(vals) if vals else None


def test_a_paused_run_shows_its_last_step(server, ctl):
    """On the connection, the run state of a pause follows the data taken
    before it, read at once: every series value appended before the
    checkpoint and the last snapshot each subscribed view took come before the
    CONTROLS that says "paused", and so after a single step."""
    z = torch.randn(500, 2)

    def body(i):
        caliper.series(torch.tensor(float(i)), "loss")       # gathered, moved in chunks
        caliper.points(z + i * 1e-3, name="z")

    async def go():
        async with Viewer(server) as v:
            with Loop(body=body, delay=0.0005) as loop:
                await v.expect(w.Views, lambda m: {"loss", "z"} <= {x["name"] for x in m.views})
                await v.send(w.Subscribe(1, "loss", 1))
                await v.send(w.Subscribe(2, "z", 2))
                await v.expect(w.Snapshot)
                await v.control("pause")
                paused = await v.state(lambda m: m.run["state"] == "paused")
                before = _before(v, paused)
                total = loop.count                           # the loop waits in caliper.step()
                assert paused.run["step"] == ctl.n
                assert _last(before, w.Series, "loss", "total") == total
                seq = _last(before, w.Snapshot, "z", "seq")
                assert seq == server.stats()["views"]["z"]["seq"]
                # a single step: its data, then "paused" again
                await v.control("step", count=1)
                again = await v.state(lambda m: m.run["state"] == "paused" and m is not paused
                                      and m.run["step"] == paused.run["step"] + 1)
                after = v.seen[len(before) + 1:len(_before(v, again))]
                # Only the step's data comes between the two held states: no data from before the
                # pause follows "paused".
                assert all(m.start >= total for m in after if isinstance(m, w.Series)), after
                assert all(m.seq > seq for m in after if isinstance(m, w.Snapshot)), after
                before = _before(v, again)
                assert loop.count == total + 1
                assert _last(before, w.Series, "loss", "total") == total + 1
                assert _last(before, w.Snapshot, "z", "seq") == server.stats()["views"]["z"]["seq"]
    run(go())


def test_pause_waits_only_for_series_accepted_before_its_boundary(server, ctl, monkeypatch):
    from caliper._net_ring import Chunk

    boundary = threading.Event()
    continue_checkpoint = threading.Event()
    earlier_ready = threading.Event()
    later_ready = threading.Event()
    earlier_queried = threading.Event()
    train_thread = None
    ready = Chunk.ready

    def copy_ready(chunk):
        if chunk.first == 1:
            if threading.get_ident() == train_thread:
                earlier_queried.set()
            return earlier_ready.is_set() and ready(chunk)
        return later_ready.is_set() and ready(chunk)

    def after_boundary(*args):
        boundary.set()
        continue_checkpoint.wait()

    def checkpoint():
        nonlocal train_thread
        train_thread = threading.get_ident()
        ctl.step()

    monkeypatch.setattr(Chunk, "ready", copy_ready)
    monkeypatch.setattr(ctl, "_held_programs", after_boundary)

    async def go():
        ctl.step()
        caliper.series(0.0, "loss")
        async with Viewer(server) as viewer:
            await viewer.expect(w.Views, lambda m: any(view["name"] == "loss" for view in m.views))
            await viewer.send(w.Subscribe(1, "loss", 1))
            initial = await viewer.expect(w.Series)
            assert initial.values.array().tolist() == [0.0]
            caliper.series(torch.tensor(1.0), "loss")
            server.ring.flush(timeout=0)
            assert (await viewer.control("pause")).status == w.STATUS_OK
            with ThreadPoolExecutor(max_workers=1) as executor:
                held = executor.submit(checkpoint)
                try:
                    boundary.wait()
                    caliper.series(torch.tensor(2.0), "loss")
                    server.ring.flush(timeout=0)
                    continue_checkpoint.set()
                    earlier_queried.wait()
                    assert not held.done()
                    earlier_ready.set()
                    with ctl.cond:
                        ctl.cond.notify_all()
                    paused = await viewer.state(lambda m: m.run["state"] == w.RUN_PAUSED)
                    before = _before(viewer, paused)
                    assert _last(before, w.Series, "loss", "total") == 2
                    assert not later_ready.is_set()
                    later_ready.set()
                    late = await viewer.expect(w.Series, lambda m: m.start == 2)
                    assert late.values.array().tolist() == [2.0]
                    assert (await viewer.control("resume")).status == w.STATUS_OK
                    await asyncio.wrap_future(held)
                finally:
                    continue_checkpoint.set()
                    earlier_ready.set()
                    later_ready.set()
                    ctl._release()

    run(go())


def test_pause_separates_unflushed_series_from_held_action_append(server, ctl, monkeypatch):
    from caliper._net_ring import Chunk

    ring = server.ring
    reached_held_work = threading.Event()
    action_queued = threading.Event()
    first_copy_seen = threading.Event()
    earlier_ready = threading.Event()
    later_ready = threading.Event()
    first_sizes = []
    action_threads = []
    train_thread = None
    ready = Chunk.ready
    held_programs = ctl._held_programs

    def copy_ready(chunk):
        if chunk.first == 1:
            if threading.get_ident() == train_thread and not first_copy_seen.is_set():
                first_sizes.append(chunk.n)
                first_copy_seen.set()
            if not earlier_ready.is_set():
                return False
            if chunk.n == 1:
                return ready(chunk)
        return later_ready.is_set() and ready(chunk)

    def append_loss():
        action_threads.append(threading.get_ident())
        caliper.series(torch.tensor(2.0), "loss")

    def service_held_action(*args):
        reached_held_work.set()
        action_queued.wait()
        ctl._service()
        held_programs(*args)

    def checkpoint():
        nonlocal train_thread
        train_thread = threading.get_ident()
        caliper.series(torch.tensor(1.0), "loss")
        with ring.lock:
            series = ring.series["loss"]
            assert series.thread == train_thread
            assert series.nref == 1 and series.queued == 1
        ctl.step()

    monkeypatch.setattr(ring, "_gated", lambda now: True)
    monkeypatch.setattr(Chunk, "ready", copy_ready)
    monkeypatch.setattr(ctl, "_held_programs", service_held_action)

    async def go():
        ctl.step()
        ctl.action("append_loss", append_loss)
        caliper.series(0.0, "loss")
        async with Viewer(server) as viewer:
            await viewer.expect(w.Views, lambda m: any(view["name"] == "loss" for view in m.views))
            await viewer.send(w.Subscribe(1, "loss", 1))
            initial = await viewer.expect(w.Series)
            assert initial.values.array().tolist() == [0.0]
            assert (await viewer.control("pause")).status == w.STATUS_OK
            with ThreadPoolExecutor(max_workers=1) as executor:
                held = executor.submit(checkpoint)

                def wake_on_exit(_):
                    reached_held_work.set()
                    first_copy_seen.set()

                held.add_done_callback(wake_on_exit)
                try:
                    reached_held_work.wait()
                    assert not held.done()
                    accepted = await viewer.control("run", name="append_loss")
                    assert accepted.status == w.STATUS_QUEUED
                    action_queued.set()
                    finished = await viewer.expect(w.ControlReply, lambda m: m.request_id == accepted.request_id)
                    assert finished.status == w.STATUS_OK
                    assert action_threads == [train_thread]
                    first_copy_seen.wait()
                    assert first_sizes == [1]
                    assert not held.done()
                    earlier_ready.set()
                    with ctl.cond:
                        ctl.cond.notify_all()
                    earlier = await viewer.expect(w.Series, lambda m: m.start == 1)
                    assert earlier.values.array().tolist() == [1.0]
                    paused = await viewer.state(lambda m: m.run["state"] == w.RUN_PAUSED)
                    assert any(m is earlier for m in _before(viewer, paused))
                    assert not later_ready.is_set()
                    assert not held.done()
                    later_ready.set()
                    later = await viewer.expect(w.Series, lambda m: m.start == 2)
                    assert later.values.array().tolist() == [2.0]
                    assert (await viewer.control("resume")).status == w.STATUS_OK
                    await asyncio.wrap_future(held)
                    assert ctl.state == w.RUN_RUNNING
                finally:
                    action_queued.set()
                    earlier_ready.set()
                    later_ready.set()
                    ctl._release()

    run(go())


def test_close_releases_a_paused_run(make_server, ctl):
    s = make_server()

    async def go():
        async with Viewer(s) as v:
            with Loop() as loop:
                await v.state(lambda m: m.run["state"] == "running")
                await v.control("pause")
                await v.state(lambda m: m.run["state"] == "paused")
                n = loop.count
                s.close()
                await until(lambda: loop.alive() and loop.count > n)        # the released loop steps again
    run(go())


def test_close_leaves_the_controls_to_a_pump_thread_that_still_runs(monkeypatch):
    """The native sender's close flushes the controls only after its pump thread ended: a pump
    thread that did not end within PUMP_END_S flushes them itself, and two flushes at once
    would hand over the same stored messages twice."""
    import types
    import weakref
    from caliper import _net, _net_native
    monkeypatch.setattr(_net, "_unroute", lambda server: None)
    monkeypatch.setattr(_net_native, "_SERVERS", weakref.WeakSet())
    flushes = []

    class Server:
        def __init__(self, **attributes):
            self.__dict__.update(attributes)

    def closed(alive):
        ns = types.SimpleNamespace
        ctl = ns(flush=lambda final=False: flushes.append((alive, final)))
        srv = Server(closed=False, _stream_file=None, transport=ns(n_attached=1),
                     ring=ns(flush=lambda timeout: 0, close=lambda: None),
                     producer=ns(busy=lambda: False, controls=ctl, _event_q=None),
                     nio=ns(wake=lambda: None, close=lambda: None),
                     _thread=ns(join=lambda timeout=None: None, is_alive=lambda: alive))
        _net_native._SERVERS.add(srv)
        assert srv in _net_native._SERVERS
        _net_native.NativeServer.close(srv)
        assert srv not in _net_native._SERVERS
        _net_native.NativeServer.close(srv)
        return srv

    assert closed(True).closed and closed(False).closed
    assert flushes == [(False, True)]

def test_step_stays_cheap_with_a_viewer(server, ctl, monkeypatch):
    # With a viewer attached, an ordinary step only counts the step and reads one flag. The
    # periodic report is the timer's call to ctl._report, which the test makes itself.
    monkeypatch.setattr(C, "RUN_REPORT_S", 3600.0)
    checkpoints = []
    checkpoint = ctl.checkpoint

    def counted():
        checkpoints.append(ctl.n)
        checkpoint()
    monkeypatch.setattr(ctl, "checkpoint", counted)
    caliper.param("lr", 2e-3)

    async def go():
        async with Viewer(server) as v:
            await v.expect(w.Controls)
            caliper.step()
            assert ctl.busy is False
            first, sent, done = ctl.n, ctl.counters["controls_out"], len(checkpoints)
            number = 200_000
            best = min(timeit.repeat("step()", globals={"step": caliper.step}, number=number,
                                     repeat=5)) / number
            # The test measures and reports the step cost and does not gate on it (#385).
            print(f"caliper.step() with a viewer attached: {best * 1e9:.1f} ns per call")
            assert math.isfinite(best) and best >= 0
            # Each call counted its step, and none took the checkpoint or sent CONTROLS.
            assert ctl.n == first + 5 * number
            assert len(checkpoints) == done
            assert ctl.counters["controls_out"] == sent
            # A due report makes the next step a checkpoint that sends the latest step.
            ctl._report()
            assert ctl.busy is True
            caliper.step()
            assert checkpoints[done:] == [ctl.n]
            reported = await v.state(lambda m: m.run.get("step") == ctl.n)
            assert reported.run["state"] == "running"
            assert ctl.busy is False
    run(go())


def test_interpretation_capability_and_real_service_round_trip(mode, ctl, make_server, tmp_path, monkeypatch):
    from caliper.interp._backend import make_tiny_backend
    from caliper.interp._index import FeatureIndex, build_index
    from caliper.interp._service import register_service, unregister_service

    backend = make_tiny_backend()
    model, tokenizer, dictionary = backend.model, backend.tokenizer, backend.dictionary
    build_index(tmp_path, [("fixture", [2, 37, 38, 39] * 16)], model=model, tokenizer=tokenizer,
                dictionary=dictionary, provenance={"partition": "fixture"}, context_length=17)
    index = FeatureIndex(tmp_path, model=model, tokenizer=tokenizer, dictionary=dictionary)
    feature = int(index.counts[0].argmax())
    published = {}
    monkeypatch.setattr("caliper.interp._publish._TENSORS", published)
    service = register_service(model=model, tokenizer=tokenizer, dictionary=dictionary, index=index, controls=ctl)
    server = make_server()

    async def step_and_reply(viewer, rid):
        # Run each step on the same model thread. Keep the viewer available for PINGs.
        step = asyncio.get_running_loop().run_in_executor(model_thread, ctl.step, rid)
        _, reply = await asyncio.gather(
            step, viewer.expect(w.ControlReply, lambda x: x.request_id == rid and x.status != "queued"))
        return reply

    async def check():
        async with Viewer(server, CAPS + [w.CAP_INTERPRETATION]) as viewer:
            assert w.CAP_INTERPRETATION in viewer.welcome.capabilities
            requests = [("feature.dictionary", {}), ("feature.show", {"layer": 0, "feature": feature}),
                        ("feature.examples", {"layer": 0, "feature": feature}),
                        ("trace.run", {"prompt": "AB", "max_targets": 4, "max_nodes": 64, "max_edges": 128}),
                        ("trace.status", {}), ("trace.read", {"node_limit": 2})]
            for rid, (method, params) in enumerate(requests, 1):
                await viewer.send(w.Control(rid, "interpret", interpretation={"version": 1, "method": method, "params": params}))
                reply = await viewer.expect(w.ControlReply, lambda x: x.request_id == rid)
                if method != "trace.status":
                    assert reply.status == "queued"
                    reply = await step_and_reply(viewer, rid)
                assert reply.status == "ok", reply.error
                assert reply.result
            for rid, method, params in (
                (10, "trace.validate", {}),
                (11, "patch.sweep", {"clean_prompt": "AB", "corrupted_prompt": "AC",
                                     "metric": {"positive_token": 1, "negative_token": 2}}),
            ):
                await viewer.send(w.Control(rid, "interpret", interpretation={"version": 1, "method": method, "params": params}))
                assert (await viewer.expect(w.ControlReply, lambda x: x.request_id == rid)).status == "queued"
                refused = await step_and_reply(viewer, rid)
                assert refused.status == "error" and refused.error["code"] == "interpret.unsupported"
        async with Viewer(server) as old:
            await old.send(w.Control(20, "interpret", interpretation={"version": 1, "method": "trace.status", "params": {}}))
            reply = await old.expect(w.ControlReply, lambda x: x.request_id == 20)
            assert reply.status == "error" and reply.error["code"] == "interpret.unsupported"
            await old.send(w.Control(21, "resume"))
            assert (await old.expect(w.ControlReply, lambda x: x.request_id == 21)).status == "ok"

    try:
        with ThreadPoolExecutor(max_workers=1) as model_thread:
            run(check())
        assert published["examples.example_ids"].tolist() == list(range(16))
    finally:
        unregister_service(service, controls=ctl)
        index.close()
        published.clear()


def test_free_text_capability_round_trip(mode, ctl, make_server):
    parameter = caliper.param("prompt", "é" * 2048)
    server = make_server()

    async def check():
        async with Viewer(server, CAPS + [w.CAP_TEXT_PARAMS]) as viewer:
            controls = await viewer.expect(w.Controls)
            assert controls.params[0]["type"] == "text"
            assert controls.params[0]["value"] == "é" * 2048
            await viewer.send(w.Control(1, "set", name="prompt", value="river " * 682 + "leaf"))
            answer = await viewer.expect(w.ControlReply)
            assert answer.status == "ok" and parameter.value == "river " * 682 + "leaf"
        async with Viewer(server) as old:
            controls = await old.expect(w.Controls)
            assert controls.params == []
            for request, value in enumerate(["short", "", "é" * 2048], 1):
                await old.send(w.Control(request, "set", name="prompt", value=value))
                answer = await old.expect(w.ControlReply)
                assert answer.status == "error" and answer.error["code"] == w.ERR_UNSUPPORTED
                assert answer.value is None
                assert parameter.value == "river " * 682 + "leaf"
    run(check())


def test_legacy_choice_controls_keep_short_text(mode, ctl, make_server):
    parameter = caliper.param("mode", "first", choices=["first", "line\n\tbreak"])
    server = make_server()

    async def check():
        async with Viewer(server) as viewer:
            await viewer.expect(w.Controls)
            await viewer.send(w.Control(1, "set", name="mode", value="line\n\tbreak"))
            answer = await viewer.expect(w.ControlReply)
            assert answer.status == "ok" and parameter.value == "line\n\tbreak"
    run(check())


def test_interpretation_ack_precedes_early_completion(mode, ctl, make_server, tmp_path, monkeypatch):
    from caliper import _net_controls
    from caliper.interp._backend import make_tiny_backend
    from caliper.interp._service import register_service, unregister_service

    dictionary = make_tiny_backend().dictionary
    # An ordinary step is idle. Only the submission can require the next checkpoint.
    monkeypatch.setattr(ctl, "_arm_report", lambda: None)
    ctl.step(0)
    assert not ctl.busy
    busy_at_ack = []
    acknowledged = threading.Event()
    sent = []
    original_send = _net_controls.ControlsPort._send

    def send(port, link, frame):
        message = w.decode(frame)
        original_send(port, link, frame)
        if isinstance(message, w.ControlReply) and message.op == "interpret":
            sent.append(message.status)
            if message.status == "queued":
                busy_at_ack.append(ctl.busy)
                acknowledged.set()

    def factory():
        assert acknowledged.is_set(), "The run saw work before the queue acknowledgment."
        return dictionary

    monkeypatch.setattr(_net_controls.ControlsPort, "_send", send)
    service = register_service(dictionary_factory=factory, controls=ctl)
    original_submit = service.submit

    def complete_before_return(*args, **kwargs):
        result = original_submit(*args, **kwargs)
        worker = threading.Thread(target=service.step)
        worker.start()
        worker.join()
        assert not worker.is_alive()
        return result

    monkeypatch.setattr(service, "submit", complete_before_return)
    server = make_server()

    async def check():
        async with Viewer(server, CAPS + [w.CAP_INTERPRETATION]) as viewer:
            await viewer.send(w.Control(1, "interpret", interpretation={
                "version": 1, "method": "feature.dictionary", "params": {}}))
            first = await viewer.expect(w.ControlReply, lambda x: x.request_id == 1)
            second = await viewer.expect(w.ControlReply, lambda x: x.request_id == 1)
            assert first.status == "queued"
            assert second.status == "ok", second.error
            assert second.result["metadata"] == dictionary.metadata

    try:
        run(check())
        assert sent == ["queued", "ok"]
        assert busy_at_ack == [True]
    finally:
        unregister_service(service, controls=ctl)


def test_a_shown_value_keeps_the_step_of_its_newest_frame(server, ctl, monkeypatch):
    """Rule G2 cannot read again a value that the script passed to a view call, so it does not send
    one that no pass took: the view's newest frame keeps its own step, and the finished state does
    not relabel it."""
    import types
    from caliper import _programs

    passing = threading.Event()
    passing.set()

    def body(i):
        caliper.show(torch.full((4, 4), float(ctl.n)), name="h")

    # The steps are passes until the viewer has a frame of h, and then none is.
    monkeypatch.setattr(_programs._CAD, "due", lambda step: passing.is_set())
    monkeypatch.setattr(_programs, "_floor_due", lambda ring, now: False)
    finished = types.SimpleNamespace(stopping=False)
    thread = threading.Thread(target=ctl._wait, kwargs={"finished_run": finished}, daemon=True)

    async def go():
        async with Viewer(server, caps=CAPS + [w.CAP_TIMELINES, w.CAP_FINISHED_RUNS]) as v:
            with Loop(body=body, delay=0.0005) as loop:
                await v.expect(w.Views, lambda m: "h" in {x["name"] for x in m.views})
                await v.send(w.Subscribe(1, "h", 1))
                await v.expect(w.Snapshot, lambda m: m.view == "h")
                passing.clear()
                start = loop.count
                await until(lambda: loop.alive() and loop.count > start + 5)       # calls that no pass took
            thread.start()
            done = await v.state(lambda m: m.run["state"] == "finished")
            # The finished state follows the data of the run (rule G2), thus every frame of h comes
            # before it. No frame takes the step of the calls that no pass took.
            frames = [m for m in _before(v, done) if isinstance(m, w.Snapshot) and m.view == "h"]
            assert frames and max(m.stamp.array().tolist()[0] for m in frames) < ctl.n

    try:
        run(go())
    finally:
        finished.stopping = True
        with ctl.lock:
            ctl.cond.notify_all()
        if thread.is_alive():
            thread.join()


def _finish_after_untaken_calls(server, ctl, monkeypatch, names, call, after, viewer=None):
    """Rule G2's harness: steps whose calls (``call()``) the gate holds back, with ``names``
    subscribed; then steps without calls, ``after()``, and the finish. ``viewer(v, loop)`` gets the
    viewer and its event loop before the finish. Returns the step of the last calls, the last
    snapshot of each view before the CONTROLS that says "finished", and the ring's records then."""
    import types
    from caliper import _programs

    calling = threading.Event()
    calling.set()
    called = [0]

    def body(i):
        if calling.is_set():
            call()
            called[0] = ctl.n

    # No step is a pass: the cadence decides none and the views get no floor pass.
    monkeypatch.setattr(_programs._CAD, "due", lambda step: False)
    monkeypatch.setattr(_programs, "_floor_due", lambda ring, now: False)
    finished = types.SimpleNamespace(stopping=False)
    thread = threading.Thread(target=ctl._wait, kwargs={"finished_run": finished}, daemon=True)
    out = {}

    async def go():
        async with Viewer(server, caps=CAPS + [w.CAP_TIMELINES, w.CAP_FINISHED_RUNS]) as v:
            with Loop(body=body, delay=0.0005) as loop:
                await v.expect(w.Views, lambda m: set(names) <= {x["name"] for x in m.views})
                for k, name in enumerate(names, 1):
                    await v.send(w.Subscribe(k, name, k))
                await until(lambda: all(server.ring.views[n].groups for n in names))
                start = loop.count
                await until(lambda: loop.alive() and loop.count > start + 5)
                calling.clear()
                await until(lambda: loop.alive() and ctl.n > called[0] + 2)       # steps after the last calls
            out["step"] = called[0]
            after()
            if viewer is not None:
                viewer(v, asyncio.get_running_loop())
            thread.start()
            done = await v.state(lambda m: m.run["state"] == "finished")
            out["snaps"] = {m.view: m for m in _before(v, done) if isinstance(m, w.Snapshot)}
            out["held"] = dict(server.ring.untaken)

    try:
        run(go())
    finally:
        finished.stopping = True
        with ctl.lock:
            ctl.cond.notify_all()
        if thread.is_alive():
            thread.join()
    return out["step"], out["snaps"], out["held"]


def _as_it_was(snap, step):
    return snap.stamp.array().tolist()[0] == step and set(snap.data.array().ravel().tolist()) == {float(step)}


def test_an_offered_buffer_goes_out_with_the_step_of_its_last_update(server, ctl, monkeypatch):
    """An offered buffer belongs to the step of its last caliper.update: the finish reads it once and
    sends it with that step, k, with the buffer's value, though the run ends at a later step K."""
    from caliper import _dataview

    buf = torch.zeros(4, 4)
    caliper.offer("buffer", buf, dims=("row", "col"))
    call = lambda: (buf.fill_(float(ctl.n)), caliper.update("buffer"))          # noqa: E731
    try:
        step, snaps, held = _finish_after_untaken_calls(server, ctl, monkeypatch, ("buffer",), call,
                                                        lambda: None)
    finally:
        _dataview.REGISTRY.clear()
    assert _as_it_was(snaps["buffer"], step) and step < ctl.n and held == {}


def test_an_offered_source_without_updates_goes_out_with_the_last_step(server, ctl, monkeypatch):
    """An offered source that never gets a caliper.update call is live state, such as a parameter or
    a callable that returns the current tensor: the finish reads it once and sends it with the run's
    last completed step and its value then."""
    from caliper import _dataview

    caliper.offer("live", lambda: torch.full((4, 4), float(ctl.n)), dims=("row", "col"))
    try:
        _, snaps, _ = _finish_after_untaken_calls(server, ctl, monkeypatch, ("live",), lambda: None,
                                                  lambda: None)
    finally:
        _dataview.REGISTRY.clear()
    assert _as_it_was(snaps["live"], ctl.n)


def test_a_callable_source_with_updates_goes_out_with_the_last_step(server, ctl, monkeypatch):
    """A callable source computes its value from the current state, so it is live state also when
    the script updates it: updated at step k, it goes out at the finish with the run's last
    completed step K and the value that the callable returns then."""
    from caliper import _dataview

    caliper.offer("live", lambda: torch.full((4, 4), float(ctl.n)), dims=("row", "col"))
    try:
        step, snaps, held = _finish_after_untaken_calls(server, ctl, monkeypatch, ("live",),
                                                        lambda: caliper.update("live"), lambda: None)
    finally:
        _dataview.REGISTRY.clear()
    assert step < ctl.n and _as_it_was(snaps["live"], ctl.n) and held == {}


def test_watch_weights_go_out_with_the_last_step(server, ctl, monkeypatch):
    """watch's weights are state that the library reads through its own getter: the finish reads
    them once and sends them with the run's last completed step and the final weights."""
    model = torch.nn.Linear(4, 3, bias=False)
    handle = caliper.watch(model, activations=False, scene=False)

    def call():
        with torch.no_grad():
            model.weight.fill_(float(ctl.n))
        caliper.update()                                         # reads the weights for the views

    def after():
        with torch.no_grad():
            model.weight.fill_(float(ctl.n))                     # the final weights

    try:
        _, snaps, _ = _finish_after_untaken_calls(server, ctl, monkeypatch, ("weights",), call, after)
    finally:
        handle.remove()
    assert _as_it_was(snaps["weights"], ctl.n)


def test_a_skipped_call_runs_no_getter_and_no_clone(server, ctl, monkeypatch):
    """Rule G2 keeps one number for a call that no pass took, the step of a skipped update of a
    tensor source: no getter runs and no tensor is cloned at a skipped call."""
    from caliper import _dataview, _programs

    reads = [0]

    def getter():
        reads[0] += 1
        return torch.ones(4, 4)

    caliper.offer("o", getter, dims=("row", "col"))
    caliper.offer("b", torch.ones(4, 4), dims=("row", "col"))
    t = torch.ones(4, 4)
    clones = [0]
    real_clone = torch.Tensor.clone

    def counting_clone(self, *args, **kwargs):
        clones[0] += 1
        return real_clone(self, *args, **kwargs)

    monkeypatch.setattr(_programs._CAD, "due", lambda step: False)
    monkeypatch.setattr(_programs, "_floor_due", lambda ring, now: False)

    async def go():
        async with Viewer(server, caps=CAPS) as v:
            caliper.step()
            caliper.show(t, name="h")
            await v.expect(w.Views, lambda m: {"h", "o", "b"} <= {x["name"] for x in m.views})
            for k, name in enumerate(("h", "o", "b"), 1):
                await v.send(w.Subscribe(k, name, k))
            await until(lambda: all(server.ring.views[n].groups for n in ("h", "o", "b")))
            before = reads[0]
            monkeypatch.setattr(torch.Tensor, "clone", counting_clone)
            try:
                for _ in range(5):
                    caliper.step()                           # a checkpoint that opens no pass
                    caliper.show(t, name="h")
                    caliper.update("o")
                    caliper.update("b")
            finally:
                monkeypatch.setattr(torch.Tensor, "clone", real_clone)
            assert reads[0] == before and clones[0] == 0
            assert server.ring.untaken == {("b", "b"): ctl.n}   # none for the callable source

    try:
        run(go())
    finally:
        _dataview.REGISTRY.clear()


def test_an_unsubscribe_during_the_finish_does_not_stop_it(server, ctl, monkeypatch):
    """An unsubscribe that the network thread handles while the finish reads does not break the
    finish: the view that lost its subscriber is left out, and the finished state still comes after
    the data of the other view."""
    from caliper import _dataview

    box = {}

    def first():                    # read at the finish: the viewer unsubscribes from b meanwhile
        if "v" in box and not box.get("done"):
            box["done"] = True
            sent = asyncio.run_coroutine_threadsafe(box["v"].send(w.Unsubscribe(2)), box["loop"])
            # A failed check closes the viewer's loop before it runs the send. The read then goes on.
            while not sent.done() and not box["loop"].is_closed():
                time.sleep(0.005)
            if sent.done():
                sent.result()
                while server.ring.views["b"].groups:      # the server has the unsubscription
                    time.sleep(0.005)
        return torch.full((4, 4), float(ctl.n))

    caliper.offer("a", first, dims=("row", "col"))
    caliper.offer("b", lambda: torch.full((4, 4), float(ctl.n)), dims=("row", "col"))
    try:
        _, snaps, _ = _finish_after_untaken_calls(
            server, ctl, monkeypatch, ("a", "b"), lambda: None, lambda: None,
            viewer=lambda v, loop: box.update(v=v, loop=loop))
    finally:
        _dataview.REGISTRY.clear()
    assert box.get("done") and not server.ring.views["b"].groups
    assert _as_it_was(snaps["a"], ctl.n) and "b" not in snaps


def test_a_read_that_fails_at_the_finish_is_skipped_with_a_warning(server, ctl, monkeypatch):
    """A source whose read raises at the finish is skipped with a warning, the other source still
    goes out, and nothing raises into the script."""
    from caliper import _dataview

    broken = threading.Event()

    def fails():
        if broken.is_set():
            raise RuntimeError("no device")
        return torch.zeros(4, 4)

    caliper.offer("a", fails, dims=("row", "col"))
    caliper.offer("b", lambda: torch.full((4, 4), float(ctl.n)), dims=("row", "col"))
    try:
        with pytest.warns(RuntimeWarning, match="could not be read at the finish"):
            _, snaps, _ = _finish_after_untaken_calls(server, ctl, monkeypatch, ("a", "b"),
                                                      lambda: None, broken.set)
    finally:
        _dataview.REGISTRY.clear()
    assert "a" not in snaps and _as_it_was(snaps["b"], ctl.n)


def test_each_finish_announces_its_state_after_its_data(ctl, monkeypatch):
    """Rule G2 in a process that finishes twice: until each finish announces its state, a publish in
    between reports the run as running."""
    import types

    seen = []
    monkeypatch.setattr(ctl, "_publish", lambda after_data=False: seen.append(
        (ctl._run_obj()["state"], after_data)))
    monkeypatch.setattr(ctl, "_finish_data", lambda programs: ctl._publish())   # a publish meanwhile
    for _ in range(2):
        finished = types.SimpleNamespace(stopping=False)
        # The held loop services Stop after the ordered announcement.
        monkeypatch.setattr(ctl, "_service", lambda: setattr(finished, "stopping", True))
        ctl._wait(finished_run=finished)
    assert seen == [(C.RUN_RUNNING, False), (C.RUN_FINISHED, True)] * 2

    seen.clear()
    ctl._wait(finished_run=types.SimpleNamespace(stopping=True))
    assert seen == [(C.RUN_RUNNING, False)]


def test_a_view_offered_before_the_server_keeps_the_first_step(make_server, ctl):
    """A view offered before serve() is in VIEWS as soon as a viewer attaches, before the script's
    first update, so the viewer subscribes in time and keeps the frame of step 1."""
    from caliper import _dataview

    probe = torch.zeros(4, 3)
    caliper.offer("probe", probe, dims=("row", "col"))

    def first_update():
        caliper.step()
        probe.fill_(float(ctl.n))
        caliper.update("probe")

    async def go(server):
        async with Viewer(server, caps=CAPS + [w.CAP_TIMELINES]) as v:
            await v.expect(w.Views, lambda m: "probe" in {x["name"] for x in m.views})
            await v.send(w.Subscribe(1, "probe", 1))
            await until(lambda: bool(server.ring.views["probe"].groups))
            # A newer snapshot can replace an unsent one. Make only the first update.
            await asyncio.to_thread(first_update)
            first = await v.expect(w.Snapshot, lambda m: m.view == "probe")
            assert first.stamp.array().tolist()[0] == 1
            assert set(first.data.array().ravel().tolist()) == {1.0}

    try:
        run(go(make_server()))
    finally:
        _dataview.REGISTRY.clear()


def test_mnist_retains_step_zero_until_the_first_probe_subscription(server, ctl, monkeypatch):
    from caliper import _dataview
    from caliper.examples import mnist

    pixels = torch.linspace(-0.4, 1.2, 2 * 28 * 28).reshape(2, 1, 28, 28)
    labels = torch.tensor([3, 7])
    batch = [(pixels, labels)]
    monkeypatch.setattr(mnist, "load_mnist", lambda *_: (batch, batch, None))
    monkeypatch.setattr(mnist, "make_probe", lambda *_: (pixels, labels, torch.zeros(128, 3)))
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(1)
        untrained = mnist.Net().eval()(pixels)

    views = ["probe.class_separation.logits", "probe.class_separation.labels", "probe.class_separation.images"]

    async def go():
        async with Viewer(server, caps=CAPS + [w.CAP_TIMELINES]) as v:
            training = asyncio.create_task(asyncio.to_thread(mnist.main, [
                "--mode", "app", "--device", "cpu", "--seed", "1", "--steps", "40",
                "--probe-every", "2", "--pace", "0.025", "--wait", "inf",
            ]))
            try:
                await v.expect(w.Views, lambda m: set(views) <= {e["name"] for e in m.views})
                await until(lambda: ctl.n >= 4 or training.done())
                if training.done():
                    training.result()                    # the training raised before step 4
                assert ctl.n >= 4
                for sub, name in enumerate(views, 1):
                    await v.send(w.Subscribe(sub, name, sub))
                for name in views:
                    snap = await v.expect(w.Snapshot, lambda m: m.view == name)
                    assert snap.stamp.array().tolist()[0] == 0, name
                    values = torch.from_numpy(snap.data.array().copy())
                    if name == "probe.class_separation.labels":
                        torch.testing.assert_close(values, labels.int().unsqueeze(0), check_dtype=False)
                    elif name == "probe.class_separation.images":
                        images = (pixels.flatten(1) * mnist.MNIST_STD[0] + mnist.MNIST_MEAN[0]).clamp(0, 1)
                        torch.testing.assert_close(values, images)
                    else:
                        torch.testing.assert_close(values, untrained)
                trained = await v.expect(w.Snapshot, lambda m: m.view == "probe.class_separation.logits")
                assert trained.stamp.array().tolist()[0] >= 4
                assert not torch.equal(torch.from_numpy(trained.data.array().copy()), untrained)
            finally:
                assert await training == 0

    try:
        run(go())
    finally:
        _dataview.REGISTRY.clear()


def test_finished_state_is_paused_for_a_peer_without_finished_runs():
    import types
    from caliper import _net_controls

    meta = {"run": {"state": C.RUN_FINISHED, "step": 7}, "params": [], "actions": []}
    old = types.SimpleNamespace(caps=frozenset(CAPS))
    new = types.SimpleNamespace(caps=frozenset(CAPS + [w.CAP_FINISHED_RUNS]))

    assert _net_controls._for_peer(meta, old)["run"] == {"state": C.RUN_PAUSED, "step": 7}
    assert _net_controls._for_peer(meta, new)["run"]["state"] == C.RUN_FINISHED
    assert meta["run"]["state"] == C.RUN_FINISHED
    assert w.CAP_FINISHED_RUNS in _net_controls.peer_caps([w.CAP_FINISHED_RUNS])
    assert w.CAP_FINISHED_RUNS in _net_controls.capabilities(True)


def test_interventions_points_dedup_step1_shapes_and_late_joiner(server, ctl):
    from caliper import _net_programs as NP

    model = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.ReLU(), torch.nn.Linear(6, 2))
    x = torch.randn(2, 4)
    lr = ctl.param("lr", 0.1, min=0.0, max=1.0)
    NP.enable()
    svc = ctl.interventions_on(model)
    iv_caps = CAPS + [w.CAP_INTERVENTIONS]

    async def go():
        async with Viewer(server, caps=iv_caps) as v1, Viewer(server, caps=CAPS) as v31:
            c1_init = await v1.expect(w.Controls, lambda m: m.interventions is not None)
            assert "points" in c1_init.interventions and len(c1_init.interventions["points"]) > 0
            assert all(p.get("shape") is None for p in c1_init.interventions["points"])
            c31_init = await v31.expect(w.Controls)
            assert c31_init.interventions is None

            # Step 1 captures tensor shapes and resends points with shapes.
            model(x)
            ctl.step(1)
            c1_step1 = await v1.expect(
                w.Controls,
                lambda m: m.interventions is not None and "points" in m.interventions
                and any(p.get("shape") is not None for p in m.interventions["points"]),
            )
            shaped_points = c1_step1.interventions["points"]
            assert any(p.get("shape") == [2, 6] for p in shaped_points)

            # Steady-state control update omits points for v1.
            await v1.send(w.Control(1, w.OP_SET, name="lr", value=0.25))
            reply = await v1.expect(w.ControlReply, lambda m: m.request_id == 1)
            assert reply.status == w.STATUS_OK
            c1_compact = await v1.expect(
                w.Controls,
                lambda m: any(p["name"] == "lr" and p.get("pending") == 0.25 for p in m.params),
            )
            assert c1_compact.interventions is not None
            assert "points" not in c1_compact.interventions
            assert c1_compact.interventions["active"] == []

            # Late joiner receives full points (with shapes) right after VIEWS, then compact updates.
            async with Viewer(server, caps=iv_caps) as v2:
                c2_init = await v2.expect(w.Controls, lambda m: m.interventions is not None)
                assert c2_init.interventions.get("points") == shaped_points

                model(x)
                ctl.step(2)
                c1_step2 = await v1.expect(
                    w.Controls,
                    lambda m: any(p["name"] == "lr" and p["value"] == 0.25 and "pending" not in p for p in m.params),
                )
                c2_step2 = await v2.expect(
                    w.Controls,
                    lambda m: any(p["name"] == "lr" and p["value"] == 0.25 and "pending" not in p for p in m.params),
                )
                assert c1_step2.interventions is not None and "points" not in c1_step2.interventions
                assert c2_step2.interventions is not None and "points" not in c2_step2.interventions

            # Turning interventions off resets link state so re-enabling sends points again.
            svc.remove()
            c1_off = await v1.expect(w.Controls, lambda m: m.interventions is None)
            assert c1_off.interventions is None
            # Viewer.expect() leaves non-matching messages in v1.inbox (for example a periodic
            # 1.0 s report at step 1); drop older Controls frames before re-enabling interventions.
            v1.inbox = [m for m in v1.inbox if not isinstance(m, w.Controls)]
            off_seen = len(v1.seen)

            svc2 = ctl.interventions_on(torch.nn.Sequential(torch.nn.Linear(4, 3)))
            try:
                c1_on = await v1.expect(
                    w.Controls,
                    lambda m: m.interventions is not None and m.run.get("step") == 2,
                )
                assert "points" in c1_on.interventions and len(c1_on.interventions["points"]) == 1
                assert c1_on.interventions["points"][0]["point"] == "0"
                after_off = [
                    m for m in v1.seen[off_seen:]
                    if isinstance(m, w.Controls) and m.interventions is not None
                ]
                assert after_off and after_off[0] is c1_on
                assert all("points" in m.interventions for m in after_off)
            finally:
                svc2.remove()

            c31_last = await v31.expect(w.Controls, lambda m: any(p["name"] == "lr" and p["value"] == 0.25 for p in m.params))
            assert c31_last.interventions is None
            assert lr.value == 0.25

    try:
        run(go())
    finally:
        svc.remove()
        NP.disable()


def test_controls_port_held_frame_does_not_mark_points_sent():
    import types
    from caliper import _net_controls

    class _DummyProducer:
        def __init__(self, links):
            self.links = links
            self.pumps = 0

        def pump_once(self):
            self.pumps += 1

    class _DummyLoop:
        def call_later(self, delay, fn):
            pass

        def call_soon_threadsafe(self, fn):
            pass

    class _DummyLink:
        def __init__(self):
            self.caps = frozenset(CAPS + [w.CAP_INTERVENTIONS])
            self.attached = True
            self.closed = False
            self.subs = {}
            self._coalesced = {}
            self.pushed = []

        def push(self, frame):
            self.pushed.append(frame)

    link = _DummyLink()
    server = types.SimpleNamespace(
        producer=_DummyProducer([link]),
        _loop=_DummyLoop(),
        closed=False,
    )
    port = _net_controls.ControlsPort(server, allow=True, native=False)
    try:
        sub = types.SimpleNamespace(snap=object(), snapshots_sent=0, series=None, next=0)
        link.subs[1] = sub
        meta = {
            "run": {"state": C.RUN_PAUSED, "step": 1},
            "params": [],
            "actions": [],
            "interventions": {"points": [{"point": "fc", "module": "fc", "kind": "module"}], "active": []},
        }
        port.broadcast_controls(meta, after_data=True, points_rev=1)
        port.flush(final=False)
        assert port.holding()
        assert len(link.pushed) == 0
        assert getattr(link, "_iv_points_rev", None) is None

        # Closing cannot announce a pause before the snapshot either.
        port.flush(final=True)
        assert port.holding() and not link.pushed
        # The first snapshot leaves. A later snapshot does not extend this pause's boundary.
        sub.snapshots_sent += 1
        sub.snap = object()
        port.flush(final=False)
        assert not port.holding()
        assert len(link.pushed) == 1
        assert getattr(link, "_iv_points_rev", None) == 1
        assert "points" in w.decode_frame(link.pushed[0]).meta["interventions"]

        # Next flush with the same points_rev omits points.
        port.broadcast_controls(meta, after_data=False, points_rev=1)
        port.flush(final=False)
        assert len(link.pushed) == 2
        assert "points" not in w.decode_frame(link.pushed[1]).meta["interventions"]

        # Stop uses resume. It cancels an unsent pause even if more data remains.
        port.broadcast_controls(meta, after_data=True, points_rev=1)
        port.flush()
        assert port.holding()
        port.broadcast_controls({**meta, "run": {"state": C.RUN_RUNNING, "step": 1}})
        port.flush()
        assert not port.holding()
        assert w.decode_frame(link.pushed[-1]).meta["run"]["state"] == C.RUN_RUNNING

        # The sender can flush the pending Step-to-Pause transition while its final state waits.
        port.broadcast_controls({**meta, "run": {"state": C.RUN_PAUSING, "step": 2}})
        port.broadcast_controls({**meta, "run": {"state": C.RUN_PAUSED, "step": 2}}, after_data=True)
        port.flush()
        assert port.holding()
        assert w.decode_frame(link.pushed[-1]).meta["run"]["state"] == C.RUN_PAUSING
        port.flush()
        assert port.holding()
        sub.snapshots_sent += 1
        port.flush()
        assert not port.holding()
        assert w.decode_frame(link.pushed[-1]).meta["run"]["state"] == C.RUN_PAUSED
    finally:
        port.detach()


def test_controls_port_coalesced_points_preserved_before_drain():
    import types
    from caliper import _net_controls

    class _DummyProducer:
        def __init__(self, links):
            self.links = links

        def pump_once(self):
            pass

    class _DummyLoop:
        def call_later(self, delay, fn):
            pass

        def call_soon_threadsafe(self, fn):
            pass

    class _CoalescingLink:
        def __init__(self):
            self.caps = frozenset(CAPS + [w.CAP_INTERVENTIONS])
            self.attached = True
            self.closed = False
            self.subs = {}
            self._coalesced = {}
            self.pushes = 0

        def push(self, frame):
            self.pushes += 1
            msg_type = int(w.decode_frame(frame).type)
            self._coalesced[(msg_type,)] = frame
            return True

        def drain_controls(self):
            return self._coalesced.pop((int(w.MsgType.CONTROLS),), None)

    link = _CoalescingLink()
    server = types.SimpleNamespace(
        producer=_DummyProducer([link]),
        _loop=_DummyLoop(),
        closed=False,
    )
    port = _net_controls.ControlsPort(server, allow=True, native=False)
    try:
        controls_key = (int(w.MsgType.CONTROLS),)
        points = [{"point": "fc", "module": "fc", "kind": "module"}]

        def make_meta(step):
            return {
                "run": {"state": C.RUN_RUNNING, "step": step},
                "params": [],
                "actions": [],
                "interventions": {"points": points, "active": []},
            }

        # First flush queues a full CONTROLS frame in link._coalesced.
        port.broadcast_controls(make_meta(1), after_data=False, points_rev=1)
        port.flush(final=False)
        assert link.pushes == 1
        assert getattr(link, "_iv_points_rev", None) == 1
        first_frame = link._coalesced[controls_key]
        assert getattr(link, "_iv_points_frame", None) is first_frame
        assert w.decode_frame(first_frame).meta["interventions"]["points"] == points

        # Second flush with the same points_rev before drain hits queued_points and keeps points.
        port.broadcast_controls(make_meta(2), after_data=False, points_rev=1)
        port.flush(final=False)
        assert link.pushes == 2
        second_frame = link._coalesced[controls_key]
        assert second_frame is not first_frame
        assert getattr(link, "_iv_points_frame", None) is second_frame
        decoded = w.decode_frame(second_frame).meta
        assert decoded["run"]["step"] == 2
        assert decoded["interventions"]["points"] == points

        # Once the queued frame drains, the next flush with the same points_rev omits points.
        assert link.drain_controls() is second_frame
        port.broadcast_controls(make_meta(3), after_data=False, points_rev=1)
        port.flush(final=False)
        assert link.pushes == 3
        compact_meta = w.decode_frame(link.drain_controls()).meta
        assert compact_meta["run"]["step"] == 3
        assert "points" not in compact_meta["interventions"]

        # Untracked broadcast(CONTROLS) clears _iv_points_rev and tracks _iv_points_frame.
        port.broadcast(w.MsgType.CONTROLS, make_meta(4), after_data=False)
        port.flush(final=False)
        assert getattr(link, "_iv_points_rev", "unset") is None
        fourth_frame = link._coalesced[controls_key]
        assert getattr(link, "_iv_points_frame", None) is fourth_frame
        assert w.decode_frame(fourth_frame).meta["interventions"]["points"] == points

        # A tracked flush before drain keeps points and restores _iv_points_rev.
        port.broadcast_controls(make_meta(5), after_data=False, points_rev=1)
        port.flush(final=False)
        fifth_meta = w.decode_frame(link.drain_controls()).meta
        assert fifth_meta["run"]["step"] == 5
        assert fifth_meta["interventions"]["points"] == points
        assert getattr(link, "_iv_points_rev", None) == 1
    finally:
        port.detach()


def test_pause_device_copy_wait_completes_or_cancels(ctl):
    from types import SimpleNamespace
    from caliper import _net_controls

    for release in ("complete", "resume", "detach"):
        queried = threading.Event()
        ready = threading.Event()
        done = threading.Event()

        class Copy:
            def ready(self):
                queried.set()
                return ready.is_set()

        copy = Copy()
        ring = SimpleNamespace(lock=threading.Lock(), pending=[copy], series={}, flush=lambda **kw: 1)
        producer = SimpleNamespace(links=[])
        loop = SimpleNamespace(call_soon_threadsafe=lambda fn: None)
        server = SimpleNamespace(closed=False, ring=ring, producer=producer, _loop=loop)
        port = _net_controls.ControlsPort(server, allow=True, native=False)
        with ctl.lock:
            ctl.state = C.RUN_PAUSED
        errors = []

        def wait_copy():
            try:
                port._before_wait()
            except BaseException as error:
                errors.append(error)
            finally:
                done.set()

        worker = threading.Thread(target=wait_copy)
        worker.start()
        try:
            queried.wait()
            assert not done.is_set()
            if release == "complete":
                ready.set()
            elif release == "resume":
                ctl._release()
            else:
                port.route.detach()
            with ctl.lock:
                ctl.cond.notify_all()
            done.wait()
            assert not errors
            assert ring.pending == [copy]  # Cancellation never frees an unfinished device copy.
        finally:
            ready.set()
            with ctl.lock:
                ctl.cond.notify_all()
            worker.join()
            port.detach()


def test_step_during_device_copy_wait_retains_its_checkpoint_count(ctl):
    from types import SimpleNamespace
    from caliper import _net_controls

    queried = threading.Event()
    ready = threading.Event()
    done = threading.Event()
    errors = []

    class Copy:
        def ready(self):
            queried.set()
            return ready.is_set()

    copy = Copy()
    ring = SimpleNamespace(lock=threading.Lock(), pending=[copy], series={}, flush=lambda **kw: 1)
    link = SimpleNamespace(closed=False, may_control=True)
    server = SimpleNamespace(
        closed=False, ring=ring, producer=SimpleNamespace(links=[link]),
        _loop=SimpleNamespace(call_soon_threadsafe=lambda fn: None),
    )
    port = _net_controls.ControlsPort(server, allow=True, native=False)
    ctl.step()
    assert ctl.pause()

    def checkpoint():
        try:
            ctl.step()
        except BaseException as error:
            errors.append(error)
        finally:
            queried.set()
            done.set()

    worker = threading.Thread(target=checkpoint)
    worker.start()
    try:
        queried.wait()
        assert not errors
        assert not done.is_set()
        reply = port.route.on_control(link, w.Control(1, w.OP_STEP, count=2).to_meta())
        assert reply["status"] == w.STATUS_OK
        done.wait()
        assert not errors
        assert ctl.state == C.RUN_STEPPING and ctl.steps_left == 2
        assert not ready.is_set() and ring.pending == [copy]
        ctl.step()
        assert ctl.state == C.RUN_STEPPING and ctl.steps_left == 1
    finally:
        ready.set()
        ctl._release()
        worker.join()
        port.detach()
