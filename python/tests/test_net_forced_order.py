"""The order of events in network tests. Each test holds one thread of
caliper.serve() or of the test with a test-only seam (monkeypatch and threading.Event, no sleep)
until the other side has done what the race lets it do first, and then runs the real test body
under that ordering. A test that trusts an ordering the protocol does not promise thus fails
every time here, and a test that waits for the condition it needs passes every time.

* T1, the native sender: the first VIEWS of a viewer is encoded from the view list that the pump
  last handed over, which can predate a view made before the viewer connected. The full list
  follows (docs/reference/data-messages.md: the producer sends the list again whenever it
  changes).
* T2: the ring lists a new view, and then computes its offer (caliper/_net_ring.py,
  NetRing._register), so a VIEWS can list a view without its sources before the VIEWS with them.
* T3, the Python sender: a viewer receives WELCOME before the server attaches it, and a producer
  call made while no viewer is attached is dropped. Only the VIEWS of the attachment confirms it
  (docs/reference/wire-protocol.md, Session Choice).
* T4: an action runs on the thread that calls caliper.step() and warns there, possibly before
  the viewer reads the "queued" reply of its request.
* T5: a broadcast still waits in the controls port when a new viewer receives a newer snapshot.

Every wait on an Event has the timeout of the viewer helpers as its hang guard."""
from __future__ import annotations

import asyncio
import threading

import pytest
from websockets.asyncio.client import ClientConnection

import caliper
from caliper import _controls as C
from caliper import _dataview as dv
from caliper import _net, _scene
from caliper import _wire as w

import test_net_controls
import test_net_dataview
import test_net_scene
from test_net_controls import ctl, make_server, mode, server  # noqa: F401  (fixtures of T2 and T4)

HANG_S = 10.0                       # the default timeout of the viewer helpers' expect()


def watch_decode(monkeypatch, pred) -> threading.Event:
    """An Event that is set once the codec decodes a message for which ``pred`` holds. The viewer
    helpers decode every message with caliper._wire.decode; the producer never decodes the
    messages that only it sends."""
    seen = threading.Event()
    real = w.decode

    def decode(buf):
        m = real(buf)
        if pred(m):
            seen.set()
        return m
    monkeypatch.setattr(w, "decode", decode)
    return seen


def serve(monkeypatch, native: bool):
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.setenv("CALIPER_NETIO", "1" if native else "0")
    s = caliper.serve(port=0)
    assert (type(s).__name__ == "NativeServer") == native
    return s


# ---------------------------------------------------------------------------
# T1: the first VIEWS predates a view made before the viewer connected
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not test_net_scene.NATIVE, reason="caliper._netio is not built")
def test_first_views_from_before_the_scene(monkeypatch):
    """The pump of the native sender is held until the viewer has decoded its first VIEWS, so
    that VIEWS comes from the view list of before the scene. test_2d_scene_mesh then runs."""
    s = serve(monkeypatch, native=True)
    first_views = watch_decode(monkeypatch, lambda m: isinstance(m, w.Views))
    entered = threading.Event()
    held = []
    real = s.producer.pump_once

    def pump_once():
        entered.set()
        if not first_views.is_set():
            held.append(first_views.wait(HANG_S))
        return real()
    monkeypatch.setattr(s.producer, "pump_once", pump_once)
    try:
        # One pass through the seam before the scene: the pump thread makes one pass at a time,
        # so no pass that began before the seam can hand over the list with the scene.
        s.nio.wake()
        assert entered.wait(HANG_S)
        test_net_scene.test_2d_scene_mesh(s)
        assert held == [True]               # the seam held the pump, and the first VIEWS released it
    finally:
        first_views.set()
        s.close()
        for name in list(_scene.SCENES):
            caliper.remove(name)


# ---------------------------------------------------------------------------
# T2: a VIEWS lists a view before its offer
# ---------------------------------------------------------------------------
def test_views_list_a_view_before_its_offer(server, ctl, monkeypatch):
    """The offer of the view "embedding" is held until the viewer has decoded a VIEWS that lists
    the view, so that VIEWS lists it without sources. The selection test then runs."""
    listed = watch_decode(monkeypatch, lambda m: isinstance(m, w.Views) and any(
        v["name"] == "embedding" for v in m.views))
    engine = server.ring.engine
    real = engine.offer
    held = []

    def offer(call):
        if call.name == "embedding" and not held:
            # A registration that lists the view only together with its offer leaves no VIEWS
            # without the sources to force: then nothing is held (None).
            held.append(listed.wait(HANG_S) if call.name in server.ring.views else None)
        return real(call)
    monkeypatch.setattr(engine, "offer", offer)
    try:
        test_net_controls.test_selection_maps_sampled_points_to_row_ids_with_details(server, ctl)
    finally:
        listed.set()
    assert held in ([True], [None])


# ---------------------------------------------------------------------------
# T3: a producer call between WELCOME and the attachment
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("body", [
    test_net_dataview.test_set_data_view_is_the_default_of_new_subscriptions,
    test_net_dataview.test_offer_and_update_fetch_only_what_is_subscribed,
], ids=["set_data_view", "offer_and_update"])
def test_one_shot_call_before_the_attachment(body, monkeypatch):
    """The Python sender's attachment of a viewer (Link.start, on the server's loop thread right
    after WELCOME went out) waits until either the test makes a producer call while nothing is
    attached, or the viewer goes on to read after WELCOME. A viewer helper that returns from its
    connection at WELCOME lets the test make its one producer call first, which is dropped; a
    helper that waits for the VIEWS of the attachment reads on, and the call follows the
    attachment."""
    s = serve(monkeypatch, native=False)
    welcome = watch_decode(monkeypatch, lambda m: isinstance(m, w.Welcome))
    gate = threading.Event()
    opened_by = []
    held = []

    def release(why):
        if welcome.is_set() and not gate.is_set():
            opened_by.append(why)
            gate.set()

    real_start = _net.Link.start

    def start(link, capabilities):
        held.append(gate.wait())
        return real_start(link, capabilities)

    real_attached = s.transport.attached

    def attached():
        a = real_attached()
        if not a:
            release("a producer call while nothing is attached")
        return a

    real_recv = ClientConnection.recv

    async def recv(conn, *args, **kwargs):
        release("the viewer reads on after WELCOME")
        return await real_recv(conn, *args, **kwargs)

    monkeypatch.setattr(_net.Link, "start", start)
    monkeypatch.setattr(s.transport, "attached", attached)
    monkeypatch.setattr(ClientConnection, "recv", recv)
    try:
        body(s)
    finally:
        gate.set()
        s.close()
        dv.REGISTRY.clear()
    assert held == [True]
    assert opened_by == ["the viewer reads on after WELCOME"]   # no call came before the attachment


# ---------------------------------------------------------------------------
# T4: an action warns before the viewer has read its "queued" reply
# ---------------------------------------------------------------------------
def test_action_warns_before_the_queued_reply_is_read(server, ctl, monkeypatch):
    """The viewer helper returns the "queued" reply of the action "boom" only after the action
    has run, and has warned, on the loop's thread. The action test then runs."""
    ran = threading.Event()
    forced = []
    real_run = C.Controls._run_action

    def run_action(self, a):
        try:
            return real_run(self, a)
        finally:
            if a.name == "boom":
                ran.set()

    real_control = test_net_controls.Viewer.control

    async def control(self, op, **kw):
        r = await real_control(self, op, **kw)
        if op == "run" and kw.get("name") == "boom":
            forced.append(await asyncio.to_thread(ran.wait, HANG_S))
        return r
    monkeypatch.setattr(C.Controls, "_run_action", run_action)
    monkeypatch.setattr(test_net_controls.Viewer, "control", control)
    test_net_controls.test_actions_reply_twice_and_report_errors(server, ctl)
    assert forced == [True]


def test_attach_snapshot_supersedes_pending_controls(server, ctl, monkeypatch):
    """The second viewer attaches after the first publication but before its flush."""
    port = server.producer.controls
    on_attach = port.on_attach
    monkeypatch.setattr(ctl, "_arm_report", lambda: None)

    def attach(link):
        ctl.step(1)  # The first step publishes the new run.
        ctl.step(2)  # An ordinary step only advances the count.
        on_attach(link)

    async def check():
        async with test_net_controls.Viewer(server) as first:
            await first.expect(w.Controls)
            monkeypatch.setattr(port, "on_attach", attach)
            async with test_net_controls.Viewer(server) as late:
                assert (await first.expect(w.Controls)).run["step"] == 1
                await late.expect(w.Controls)
                # The server answers this request after the flush, without a state change.
                reply = await late.control("set", name="missing", value=1)
                assert reply.error["code"] == w.ERR_UNKNOWN_CONTROL
                assert [m.run["step"] for m in late.seen if isinstance(m, w.Controls)] == [2]

                ctl.param("lr", 0.01)
                for viewer in (first, late):
                    update = await viewer.expect(w.Controls)
                    assert update.run["step"] == 2
                    assert update.params[0]["name"] == "lr"
    test_net_controls.run(check())
