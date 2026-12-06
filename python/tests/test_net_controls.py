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
import threading
import time
import timeit

import pytest
import torch

import caliper
from caliper import _controls as C
from caliper import _wire as w
from net_helpers import confirm_attachment, views_entry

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


def run(coro, timeout=60.0):
    return asyncio.run(asyncio.wait_for(coro, timeout))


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
                                close_timeout=1).__aenter__()
        await self.send(w.Hello("viewer", list(self.caps), {"name": "test", "version": "0"}))
        self.welcome = await self.expect(w.Welcome)
        await confirm_attachment(self)
        return self

    async def __aexit__(self, *exc):
        await self.ws.close()

    async def send(self, msg):
        await self.ws.send(w.encode(msg))

    async def expect(self, cls, pred=lambda m: True, timeout=10.0):
        deadline = time.monotonic() + timeout
        while True:
            for i, m in enumerate(self.inbox):
                if isinstance(m, cls) and pred(m):
                    return self.inbox.pop(i)
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"no {cls.__name__}; got {[type(m).__name__ for m in self.inbox]}")
            try:
                m = w.decode(await asyncio.wait_for(self.ws.recv(), min(left, 0.05)))
            except asyncio.TimeoutError:
                continue
            self.inbox.append(m)
            self.seen.append(m)

    async def drain(self, seconds=0.2):
        try:
            await self.expect(type(None), timeout=seconds)
        except TimeoutError:
            pass

    async def control(self, op, **kw):
        """Send a CONTROL; returns its first CONTROL_REPLY."""
        self._rid += 1
        rid = self._rid
        await self.send(w.Control(rid, op, **kw))
        return await self.expect(w.ControlReply, lambda m: m.request_id == rid)

    async def state(self, pred, timeout=10.0):
        return await self.expect(w.Controls, pred, timeout)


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
        self.thread.join(5)
        assert self.error is None, self.error


async def until(fn, timeout=10.0):
    end = time.monotonic() + timeout
    while not fn():
        if time.monotonic() > end:
            raise TimeoutError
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
                await v.drain()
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
                paused = await v.state(lambda m: m.run["state"] == "paused")
                n = loop.count
                await asyncio.sleep(0.2)
                assert loop.count == n and paused.run["step"] == ctl.n
                assert (await v.control("step", count=3)).status == "ok"
                await v.state(lambda m: m.run["state"] == "stepping")
                again = await v.state(lambda m: m.run["state"] == "paused")
                await asyncio.sleep(0.2)
                assert loop.count == n + 3 and again.run["step"] == paused.run["step"] + 3
                assert (await v.control("resume")).status == "ok"
                await v.state(lambda m: m.run["state"] == "running")
                await until(lambda: loop.count > n + 3)    # it steps again past where it held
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
                await v.drain(0.3)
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
                assert _last(before, w.Snapshot, "z", "seq") == server.stats()["views"]["z"]["seq"]
                await v.drain(0.3)
                after = v.seen[len(before) + 1:]
                assert not any(isinstance(m, (w.Series, w.Snapshot)) for m in after), after
                # a single step: its data, then "paused" again
                await v.control("step", count=1)
                again = await v.state(lambda m: m.run["state"] == "paused" and m is not paused
                                      and m.run["step"] == paused.run["step"] + 1)
                before = _before(v, again)
                assert loop.count == total + 1
                assert _last(before, w.Series, "loss", "total") == total + 1
                assert _last(before, w.Snapshot, "z", "seq") == server.stats()["views"]["z"]["seq"]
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
                await until(lambda: loop.count > n)        # the released loop steps again
    run(go())


def test_close_sends_a_held_run_state_before_bye(make_server, ctl, monkeypatch):
    """The run state of a pause waits for the data of its step, here data that never goes out.
    A close in that wait still sends it, before BYE and the close code 1001."""
    from caliper import _net_controls
    s = make_server()
    monkeypatch.setattr(_net_controls.ControlsPort, "_data_pending", lambda self: True)

    async def go():
        async with Viewer(s) as v:
            with Loop():
                await v.state(lambda m: m.run["state"] == "running")
                await v.control("pause")
                await until(s.producer.controls.holding)
                closing = asyncio.get_running_loop().run_in_executor(None, s.close)
                bye = await v.expect(w.Bye)
                await closing
                await v.ws.wait_closed()
                paused = [m for m in v.seen if isinstance(m, w.Controls)
                          and m.run["state"] == "paused"]
                assert paused and v.seen.index(paused[-1]) < v.seen.index(bye)
                assert v.ws.close_code == w.CLOSE_GOING_AWAY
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

def test_step_stays_cheap_with_a_viewer(server, ctl):
    caliper.param("lr", 2e-3)

    async def go():
        async with Viewer(server) as v:
            await v.expect(w.Controls)
            caliper.step()
            assert ctl.busy is False
            number = 200_000
            best = min(timeit.repeat("step()", globals={"step": caliper.step}, number=number,
                                     repeat=5)) / number
            print(f"caliper.step() with a viewer attached: {best * 1e9:.1f} ns per call")
            assert best < 1e-6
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
                    ctl.step(rid)
                    reply = await viewer.expect(w.ControlReply, lambda x: x.request_id == rid and x.status != "queued")
                assert reply.status == "ok", reply.error
                assert reply.result
            for rid, method, params in (
                (10, "trace.validate", {}),
                (11, "patch.sweep", {"clean_prompt": "AB", "corrupted_prompt": "AC",
                                     "metric": {"positive_token": 1, "negative_token": 2}}),
            ):
                await viewer.send(w.Control(rid, "interpret", interpretation={"version": 1, "method": method, "params": params}))
                assert (await viewer.expect(w.ControlReply, lambda x: x.request_id == rid)).status == "queued"
                ctl.step(rid)
                refused = await viewer.expect(w.ControlReply, lambda x: x.request_id == rid and x.status != "queued")
                assert refused.status == "error" and refused.error["code"] == "interpret.unsupported"
        async with Viewer(server) as old:
            await old.send(w.Control(20, "interpret", interpretation={"version": 1, "method": "trace.status", "params": {}}))
            reply = await old.expect(w.ControlReply, lambda x: x.request_id == 20)
            assert reply.status == "error" and reply.error["code"] == "interpret.unsupported"
            await old.send(w.Control(21, "resume"))
            assert (await old.expect(w.ControlReply, lambda x: x.request_id == 21)).status == "ok"

    try:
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
    acknowledged = threading.Event()
    sent = []
    original_send = _net_controls.ControlsPort._send

    def send(port, link, frame):
        message = w.decode(frame)
        original_send(port, link, frame)
        if isinstance(message, w.ControlReply) and message.op == "interpret":
            sent.append(message.status)
            if message.status == "queued":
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
        worker.join(5)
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
    finally:
        unregister_service(service, controls=ctl)


def test_a_finished_run_shows_its_last_step(server, ctl, monkeypatch):
    """Rule G2: when a run finishes, each subscribed view whose newest call no pass took sends that
    call, stamped with its step, before the CONTROLS that says "finished", so that a viewer that reads
    the finished state holds the run's last step at once."""
    import types
    from caliper import _programs

    def body(i):
        caliper.show(torch.full((4, 4), float(ctl.n)), name="h")

    # No step is a pass: the cadence decides none and the views get no floor pass, so the gate holds
    # every call of h back.
    monkeypatch.setattr(_programs._CAD, "due", lambda step: False)
    monkeypatch.setattr(_programs, "_floor_due", lambda ring, now: False)
    finished = types.SimpleNamespace(stopping=False)
    thread = threading.Thread(target=ctl._wait, kwargs={"finished_run": finished}, daemon=True)

    async def go():
        async with Viewer(server, caps=CAPS + [w.CAP_TIMELINES, w.CAP_FINISHED_RUNS]) as v:
            with Loop(body=body, delay=0.0005) as loop:
                await v.expect(w.Views, lambda m: "h" in {x["name"] for x in m.views})
                await v.send(w.Subscribe(1, "h", 1))
                await until(lambda: bool(server.ring.views["h"].groups))
                start = loop.count
                await until(lambda: loop.count > start + 5)       # steps whose calls the gate held
            last = ctl.n                                          # the loop's last step
            assert not any(isinstance(m, w.Snapshot) for m in v.seen)
            thread.start()
            done = await v.state(lambda m: m.run["state"] == "finished")
            snaps = [m for m in _before(v, done) if isinstance(m, w.Snapshot) and m.view == "h"]
            assert snaps, "the finished state came before the last step's snapshot"
            assert snaps[-1].stamp.array().tolist()[0] == last
            assert set(snaps[-1].data.array().ravel().tolist()) == {float(last)}

    try:
        run(go())
    finally:
        finished.stopping = True
        with ctl.lock:
            ctl.cond.notify_all()
        thread.join(10)                                          # hang guard


def _finish_after_untaken_calls(server, ctl, monkeypatch, names, call, after):
    """Rule G2's harness: steps whose calls (``call()``) the gate holds back, with ``names``
    subscribed; then steps without calls, ``after()``, and the finish. Returns the step of the last
    calls and the last snapshot of each view before the CONTROLS that says "finished"."""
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
                await until(lambda: loop.count > start + 5)
                calling.clear()
                await until(lambda: ctl.n > called[0] + 2)       # steps after the last calls
            out["step"] = called[0]
            after()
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
            thread.join(10)                                      # hang guard
    return out["step"], out["snaps"], out["held"]


def _as_it_was(snap, step):
    return snap.stamp.array().tolist()[0] == step and set(snap.data.array().ravel().tolist()) == {float(step)}


def test_a_tensor_changed_in_place_after_its_skipped_call_goes_out_as_it_was(server, ctl, monkeypatch):
    """Rule G2 copies the value of a call that no pass took, as a logging tool does: a tensor changed
    in place after the call goes out at the finish with the call's step and its value then; the
    finish frees the copy."""
    t = torch.zeros(4, 4)
    call = lambda: (t.fill_(float(ctl.n)), caliper.show(t, name="h"))          # noqa: E731
    step, snaps, held = _finish_after_untaken_calls(server, ctl, monkeypatch, ("h",), call,
                                                    lambda: t.add_(100.0))
    assert _as_it_was(snaps["h"], step) and held == {}


def test_a_data_alias_changed_after_its_skipped_call_goes_out_as_it_was(server, ctl, monkeypatch):
    """A .data alias has a version counter of its own, which a change of its base does not move: the
    copy, not a counter, keeps the call's value."""
    base = torch.zeros(4, 4)
    call = lambda: (base.fill_(float(ctl.n)), caliper.show(base.data, name="h"))   # noqa: E731
    step, snaps, _ = _finish_after_untaken_calls(server, ctl, monkeypatch, ("h",), call,
                                                 lambda: base.add_(100.0))
    assert _as_it_was(snaps["h"], step)


def test_a_tensor_made_under_inference_mode_is_copied_without_an_error(server, ctl, monkeypatch):
    """A tensor made under torch.inference_mode() has no version counter: a skipped call of it raises
    nothing in the script, and its copy goes out at the finish with the call's step."""
    def call():
        with torch.inference_mode():
            t = torch.full((4, 4), float(ctl.n))
        caliper.show(t, name="h")
    step, snaps, _ = _finish_after_untaken_calls(server, ctl, monkeypatch, ("h",), call, lambda: None)
    assert _as_it_was(snaps["h"], step)


def test_points_with_numpy_labels_go_out_with_the_step_of_their_call(server, ctl, monkeypatch):
    """The value of a view must be a tensor to be copied, but an array beside it, such as NumPy
    labels, is copied too: a points view with NumPy labels goes out at the finish with its step."""
    import numpy as np

    z, labels = torch.zeros(5, 2), np.zeros(5, dtype=np.int64)
    call = lambda: (z.fill_(float(ctl.n)), caliper.points(z, labels, "p", classes=3))   # noqa: E731
    step, snaps, _ = _finish_after_untaken_calls(server, ctl, monkeypatch, ("p",), call,
                                                 lambda: labels.fill(2))
    assert snaps["p"].stamp.array().tolist()[0] == step


def test_an_offered_buffer_goes_out_with_the_step_of_its_last_update(server, ctl, monkeypatch):
    """An offered view's getter is read at the skipped update and its value copied: a buffer last
    written and updated at step k goes out at the finish, at a later step K, saying k with the value
    of k, also when the buffer changed after it."""
    from caliper import _dataview

    buf = torch.zeros(4, 4)
    caliper.offer("buffer", buf, dims=("row", "col"))
    call = lambda: (buf.fill_(float(ctl.n)), caliper.update("buffer"))          # noqa: E731
    try:
        step, snaps, _ = _finish_after_untaken_calls(server, ctl, monkeypatch, ("buffer",), call,
                                                     lambda: buf.add_(100.0))
    finally:
        _dataview.REGISTRY.clear()
    assert _as_it_was(snaps["buffer"], step) and step < ctl.n


def test_an_untaken_copy_is_freed_on_each_path(server, ctl, monkeypatch):
    """Rule G2 holds at most one copy for each subscribed view and none for a view without a
    subscriber. The copy goes when a later call of the view passes, when a later value cannot be
    copied (with one warning), when the view loses its subscriber, when an error leaves the watch
    and when the route closes, as a stop does; the finish frees it in the tests above."""
    import numpy as np
    from caliper import _programs

    monkeypatch.setattr(_programs._CAD, "due", lambda step: False)
    monkeypatch.setattr(_programs, "_floor_due", lambda ring, now: False)
    monkeypatch.setattr(caliper, "_UNCOPIED", set())
    t = torch.ones(4, 4)
    held = lambda: ("h", None) in server.ring.untaken        # noqa: E731

    def gated(name, value=t):
        caliper.step()                                       # a checkpoint that opens no pass
        caliper.show(value, name=name)

    async def go():
        async with Viewer(server, caps=CAPS) as v:
            caliper.step()
            caliper.show(t, name="h")
            caliper.show(t, name="u")
            await v.expect(w.Views, lambda m: {"h", "u"} <= {x["name"] for x in m.views})
            await v.send(w.Subscribe(1, "h", 1))
            await until(lambda: bool(server.ring.views["h"].groups))
            gated("h")
            gated("u")
            assert held() and ("u", None) not in server.ring.untaken    # no subscriber, no copy
            with server.ring.immediate_publish(step=ctl.n):
                caliper.show(t, name="h")                    # a later call that a pass takes
            assert not held()
            gated("h")
            with pytest.warns(RuntimeWarning, match="keeps no copy"):
                gated("h", np.ones((4, 4), dtype=np.float32))  # not a tensor: no copy, no older one
            assert not held()
            gated("h")
            assert held()
            await v.send(w.Unsubscribe(1))                    # the last subscriber goes
            await until(lambda: not held())
            await v.send(w.Subscribe(2, "h", 2))
            await until(lambda: bool(server.ring.views["h"].groups))
            gated("h")
            assert held()
            with pytest.raises(ZeroDivisionError):
                with caliper.watch(torch.nn.Linear(2, 2), scene=False):
                    1 / 0                                    # the run ends with an error
            assert not held()
            gated("h")
            assert held()
        server.close()                                       # the route closes, as a stop does
        assert server.ring.untaken == {}

    run(go())


def test_one_failed_replay_at_the_finish_does_not_stop_the_others(monkeypatch):
    """Rule G2 sends each untaken call at the finish; a call that raises is warned about, and the
    calls after it still go out."""
    import contextlib
    import types

    sent = []

    def fails():
        raise RuntimeError("no device")

    ring = types.SimpleNamespace(untaken={("a", None): ((fails, ()), 1),
                                          ("b", None): ((lambda: sent.append("b"), ()), 2)},
                                 immediate_publish=lambda step: contextlib.nullcontext())
    monkeypatch.setattr(caliper, "_routes", (types.SimpleNamespace(ring=ring),))
    with pytest.warns(RuntimeWarning, match="could not be sent"):
        caliper._send_untaken()
    assert sent == ["b"] and ring.untaken == {}


def test_each_finish_announces_its_state_after_its_data(ctl, monkeypatch):
    """Rule G2 in a process that finishes twice: until each finish announces its state, a publish in
    between reports the run as running."""
    import types

    seen = []
    monkeypatch.setattr(ctl, "_publish", lambda after_data=False: seen.append(
        (ctl._run_obj()["state"], after_data)))
    monkeypatch.setattr(ctl, "_finish_data", lambda programs: ctl._publish())   # a publish meanwhile
    for _ in range(2):
        ctl._wait(finished_run=types.SimpleNamespace(stopping=True))         # returns once announced
    assert seen == [(C.RUN_RUNNING, False), (C.RUN_FINISHED, True)] * 2


def test_a_view_offered_before_the_server_keeps_the_first_step(make_server, ctl):
    """A view offered before serve() is in VIEWS as soon as a viewer attaches, before the script's
    first update, so the viewer subscribes in time and keeps the frame of step 1."""
    from caliper import _dataview

    probe = torch.zeros(4, 3)
    caliper.offer("probe", probe, dims=("row", "col"))

    def body(i):
        probe.fill_(float(ctl.n))
        caliper.update("probe")

    async def go(server):
        async with Viewer(server, caps=CAPS + [w.CAP_TIMELINES]) as v:
            await v.expect(w.Views, lambda m: "probe" in {x["name"] for x in m.views})
            await v.send(w.Subscribe(1, "probe", 1))
            await until(lambda: bool(server.ring.views["probe"].groups))
            with Loop(body=body, delay=0.0005):
                first = await v.expect(w.Snapshot, lambda m: m.view == "probe")
            assert first.stamp.array().tolist()[0] == 1
            assert set(first.data.array().ravel().tolist()) == {1.0}

    try:
        run(go(make_server()))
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
