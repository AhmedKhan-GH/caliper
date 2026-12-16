"""Thread orderings of the producer of caliper.serve(), forced with test-only seams
(monkeypatch and threading.Event, no sleep). Each test holds one thread of the producer at the
point where the ordering goes wrong and then checks the guarantee that the ordering must not
break, on both senders:

* Attachment. A viewer that has received the VIEWS that confirms its attachment
  (docs/reference/wire-protocol.md, Session Choice) finds the producer attached: a view call
  made from then on registers its view, which the next VIEWS lists. The native sender confirms
  the attachment on its native thread, and its pump thread records it later.
* Pump wake. A registration that lands after a pass of the pump and before the pump goes idle
  is announced before the pump enters its idle wait. A wake from the training thread does
  nothing while the pump runs.
* Registration. A VIEWS never lists a new view without its sources. The ring computes the
  offer of a new view while a pass of the pump can read the view list.

"""
from __future__ import annotations

import asyncio
import threading
from collections import deque
from contextlib import suppress

import pytest
import torch

import caliper
from caliper import _net, _net_native
from caliper import _wire as w

pytest.importorskip("websockets")
from websockets.asyncio.client import connect  # noqa: E402
from net_helpers import close_viewer  # noqa: E402

try:
    from caliper import _netio  # noqa: F401
    NATIVE = True
except ImportError:
    NATIVE = False

SENDERS = ["python", pytest.param("native", marks=pytest.mark.skipif(
    not NATIVE, reason="caliper._netio is not built (python scripts/build_netio.py)"))]


def serve(monkeypatch, sender: str):
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.setenv("CALIPER_NETIO", "1" if sender == "native" else "0")
    s = caliper.serve(port=0)
    assert (type(s).__name__ == "NativeServer") == (sender == "native")
    return s


class Viewer:
    """A viewer: HELLO, then each message in order. ``views`` keeps every VIEWS it received."""

    def __init__(self, server, *, capabilities=()):
        self.url = server.stream_url
        self.capabilities = list(capabilities)
        self.views: list = []
        self._pending = deque()

    async def __aenter__(self):
        self._conn = connect(self.url, max_size=None, compression=None, ping_interval=None,
                             open_timeout=None, close_timeout=None)
        self.ws = await self._conn.__aenter__()
        try:
            await self.send(w.Hello("viewer", capabilities=self.capabilities,
                                    software={"name": "test", "version": "0"}))
        except BaseException:
            self.ws.transport.abort()
            await self.ws.wait_closed()
            raise
        return self

    async def __aexit__(self, *exc):
        await close_viewer(self.ws, failed=exc[0] is not None)

    async def send(self, msg) -> None:
        await self.ws.send(w.encode(msg))

    async def _receive(self):
        m = w.decode(await self.ws.recv())
        if isinstance(m, w.Views):
            self.views.append(m)
        elif type(m) is w.Ping:
            await self.send(w.Pong(m.nonce))
        return m

    async def next(self, cls, pred=lambda m: True):
        """The next message of type ``cls`` for which ``pred`` holds. A PING gets its PONG."""
        while True:
            m = self._pending.popleft() if self._pending else await self._receive()
            if isinstance(m, cls) and pred(m):
                return m

    async def wait(self, awaitable):
        """Answer PING and keep messages in order while the producer signals an event."""
        async def receive():
            while True:
                self._pending.append(await self._receive())

        async with asyncio.TaskGroup() as tasks:
            reader = tasks.create_task(receive())
            try:
                return await awaitable
            finally:
                reader.cancel()


def lists(name: str, with_sources: bool = False):
    """A predicate: a VIEWS lists view ``name`` (with at least one source)."""
    return lambda m: any(e["name"] == name and (e["sources"] or not with_sources)
                         for e in m.views)


def entry(views: w.Views, name: str) -> dict:
    return next(e for e in views.views if e["name"] == name)


def notify(loop, event):
    with suppress(RuntimeError):  # The viewer loop can close before the producer shuts down.
        loop.call_soon_threadsafe(event.set)


def record_attachment(monkeypatch, server) -> asyncio.Event:
    """An Event that is set once the producer's Python side has recorded an attachment."""
    loop = asyncio.get_running_loop()
    recorded = asyncio.Event()
    cls = type(server.producer)
    real = cls.attached_changed

    def attached_changed(self, delta):
        real(self, delta)
        if self is server.producer and delta > 0:
            notify(loop, recorded)
    monkeypatch.setattr(cls, "attached_changed", attached_changed)
    return recorded


# ---------------------------------------------------------------------------
# attachment
# ---------------------------------------------------------------------------
def hold_native_record(monkeypatch, release: threading.Event) -> None:
    """The native sender: its pump thread waits for ``release`` before it records an
    attachment. The native thread goes on: it sends WELCOME, SESSIONS and the VIEWS of the
    attachment."""
    real = _net_native.NativeServer._on_control

    def _on_control(self, kind, conn, frame):
        if kind == "attached":
            release.wait()
        return real(self, kind, conn, frame)
    monkeypatch.setattr(_net_native.NativeServer, "_on_control", _on_control)


def hold_python_loop(monkeypatch, release: threading.Event) -> None:
    """The Python sender: its network thread waits for ``release`` right after it has sent the
    VIEWS of an attachment. Nothing else runs on that thread (the pump included) until then."""
    real = _net.Link.next_frame
    sent: set = set()

    def next_frame(self, now):
        if self in sent:
            release.wait()
        frame, wait = real(self, now)
        if type(frame) is bytes and self not in sent:
            m = w.decode(frame)
            if isinstance(m, w.Views) and m.session is not None:
                sent.add(self)
        return frame, wait
    monkeypatch.setattr(_net.Link, "next_frame", next_frame)


@pytest.mark.parametrize("sender", SENDERS)
def test_views_of_the_attachment_find_the_producer_attached(sender, monkeypatch):
    """The thread that records the attachment (native) or the thread that sent the VIEWS
    (Python) is held. A view call made once the viewer has the VIEWS of its attachment must
    find the producer attached and register its view, and the next VIEWS lists it."""
    release = threading.Event()
    (hold_native_record if sender == "native" else hold_python_loop)(monkeypatch, release)
    t = torch.randn(8, 8)
    s = serve(monkeypatch, sender)

    async def go():
        async with Viewer(s) as v:
            try:
                await v.next(w.Welcome)
                await v.next(w.Sessions)
                confirm = await v.next(w.Views)
                assert confirm.session == s.session
                assert s.transport.attached(), "the VIEWS of the attachment came before the attachment"
                caliper.show(t, name="once", rate=0)
                assert "once" in s.ring.views, "a call after the VIEWS of the attachment was dropped"
            finally:
                release.set()
            return await v.next(w.Views, lists("once"))
    try:
        listed = asyncio.run(go())
    finally:
        release.set()
        s.close()
    assert entry(listed, "once")["sources"]


# ---------------------------------------------------------------------------
# pump wake
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("sender", SENDERS)
def test_registration_after_a_pump_pass_is_announced(sender, monkeypatch):
    """The pump makes one pass with no change of the view list. A view is registered from the
    pump thread right after that pass, before the pump goes idle: the wake of that registration
    does nothing, because the pump runs. Check that the pump announces the view before it
    enters its idle wait.

    The wake for the pass: on the native sender a message that only Python answers (the pump
    wakes for each), on the Python sender caliper.flush(), whose wake finds the pump idle (the
    Python sender attaches a viewer without the pump)."""
    late = torch.randn(4, 4)
    s = serve(monkeypatch, sender)
    woken, idle_before_announcement = threading.Event(), threading.Event()
    injected_version = None

    def check_idle():
        if injected_version is not None and s.producer.views_version < injected_version:
            idle_before_announcement.set()

    if sender == "native":
        real_control = _net_native.NativeServer._on_control
        nio_type = type(s.nio)
        real_wait = nio_type.control

        def _on_control(self, kind, conn, frame):
            real_control(self, kind, conn, frame)
            if kind == "msg" and isinstance(w.decode(frame), w.Unsubscribe):
                woken.set()                     # the pass that follows is the one to end
        monkeypatch.setattr(_net_native.NativeServer, "_on_control", _on_control)

        def control(nio, timeout_ms):
            if nio is s.nio and s._idle:
                check_idle()
            return real_wait(nio, timeout_ms)

        monkeypatch.setattr(nio_type, "control", control)
    else:
        wake_type = type(s._pump_wake)
        real_wait = wake_type.wait

        async def wait(wake, timeout=None):
            if wake is s._pump_wake:
                check_idle()
            await real_wait(wake, timeout)

        monkeypatch.setattr(wake_type, "wait", wait)

    cls = type(s.producer)
    real = cls.pump_once

    def pump_once(self):
        nonlocal injected_version
        busy = real(self)
        if self is s.producer and woken.is_set() and injected_version is None and not s.closed:
            caliper.show(late, name="late", rate=0)
            injected_version = s.ring.views_version
        return busy
    monkeypatch.setattr(cls, "pump_once", pump_once)

    async def go():
        recorded = record_attachment(monkeypatch, s)
        async with Viewer(s) as v:
            await v.next(w.Views)
            await v.wait(recorded.wait())
            if sender == "native":
                await v.send(w.Unsubscribe(1))
            else:
                woken.set()
                caliper.flush()
            listed = await v.next(w.Views, lists("late"))
            assert injected_version is not None
            assert not idle_before_announcement.is_set(), "the pump went idle before it announced late"
            return listed
    try:
        listed = asyncio.run(go())
    finally:
        s.close()
    assert entry(listed, "late")["sources"]


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("sender", SENDERS)
def test_a_new_view_is_listed_with_its_sources(sender, monkeypatch):
    """The offer of a new view is held while the pump makes a pass, until the viewer has decoded
    every VIEWS that the pass announced. No VIEWS may list the view without its sources."""
    s = serve(monkeypatch, sender)
    in_offer, release = threading.Event(), threading.Event()
    engine = s.ring.engine
    real_offer = engine.offer

    async def one_pass():
        s.producer.pump_once()

    async def go():
        loop = asyncio.get_running_loop()
        recorded = record_attachment(monkeypatch, s)
        offer_started, passed = asyncio.Event(), asyncio.Event()

        def offer(call):
            if call.name == "fresh":
                in_offer.set()
                notify(loop, offer_started)
                release.wait()
            return real_offer(call)

        monkeypatch.setattr(engine, "offer", offer)
        if sender == "native":
            real_pump = _net_native._NativeProducer.pump_once

            def pump_once(self):
                after = self is s.producer and in_offer.is_set()
                busy = real_pump(self)
                if after and not release.is_set():
                    notify(loop, passed)
                return busy

            monkeypatch.setattr(_net_native._NativeProducer, "pump_once", pump_once)

        async with Viewer(s) as v:
            await v.next(w.Views)
            await v.wait(recorded.wait())
            before = s.ring.views_version
            t = torch.randn(8, 8)
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(asyncio.to_thread(caliper.show, t, name="fresh", rate=0))
                try:
                    await v.wait(offer_started.wait())
                    # One pass of the pump while the offer is held, on the pump's own thread.
                    if sender == "native":
                        await v.send(w.Unsubscribe(1))   # a message for Python: the pump wakes
                        await v.wait(passed.wait())
                    else:
                        done = asyncio.run_coroutine_threadsafe(one_pass(), s._loop)
                        await v.wait(asyncio.wrap_future(done))
                    if s.producer.views_version != before:  # the pass announced the half-made view
                        await v.next(w.Views, lists("fresh"))
                finally:
                    release.set()
            await v.next(w.Views, lists("fresh", with_sources=True))
            return v.views
    try:
        views = asyncio.run(go())
    finally:
        release.set()
        s.close()
    bare = [m for m in views if lists("fresh")(m) and not entry(m, "fresh")["sources"]]
    assert bare == [], "a VIEWS listed the new view without its sources"


@pytest.mark.parametrize("sender", SENDERS)
def test_late_series_subscriber_reads_unpumped_retained_history_first(sender, monkeypatch):
    """A late subscriber that sends SUBSCRIBE while pre-subscribe series samples sit in st.q
    (because unwatched float taps do not wake the idle pump) receives the retained backfill
    from sample 0 first, then continues live."""
    from unittest.mock import patch

    s = serve(monkeypatch, sender)
    initial_step = caliper._CTL.n
    for step in range(5):
        caliper.step()
        caliper.series(float(step) * 0.25, "acc")
    release = threading.Event()

    async def go_stamped():
        st = s.ring.series["acc"]
        producer = s.producer
        loop = asyncio.get_running_loop()
        idle = asyncio.Event()
        pending_at_join = loop.create_future()
        hold_drain = False
        real_drain = producer._pump_series
        real_join = producer.join

        def at_idle_wait():
            nonlocal hold_drain
            if (hold_drain or release.is_set() or st.q
                    or not any(link.attached for link in producer.links)):
                return
            if s.stats()["series"].get(st.name) == 5:
                hold_drain = True
                loop.call_soon_threadsafe(idle.set)

        def pump_series(state):
            # A background pass can run before SUBSCRIBE reaches the producer.
            if state is st and hold_drain and not release.is_set():
                return False if sender == "native" else (False, False)
            return real_drain(state)

        def join(link, sub):
            if sub.view == st.name and sub.sub == 1 and not release.is_set():
                pending = len(st.q)
                # The background pump and join run on the same sender thread.
                release.set()
                loop.call_soon_threadsafe(pending_at_join.set_result, pending)
            return real_join(link, sub)

        monkeypatch.setattr(producer, "_pump_series", pump_series)
        monkeypatch.setattr(producer, "join", join)
        if sender == "native":
            nio_type = type(s.nio)
            real_control = nio_type.control

            def control(nio, timeout_ms):
                if nio is s.nio and s._idle:
                    at_idle_wait()
                return real_control(nio, timeout_ms)

            monkeypatch.setattr(nio_type, "control", control)
        else:
            wake_type = type(s._pump_wake)
            real_wait = wake_type.wait

            async def wait(wake, timeout=None):
                if wake is s._pump_wake and s._pump_idle:
                    at_idle_wait()
                await real_wait(wake, timeout)

            monkeypatch.setattr(wake_type, "wait", wait)

        url = s.stream_url
        async with connect(url, max_size=None, compression=None, ping_interval=None,
                           open_timeout=None, close_timeout=None) as ws:
            await ws.send(w.encode(w.Hello("viewer", capabilities=[w.CAP_TIMELINES],
                                           software={"name": "test", "version": "0"})))
            while True:
                m = w.decode(await ws.recv())
                if type(m) is w.Ping:
                    await ws.send(w.encode(w.Pong(m.nonce)))
                if isinstance(m, w.Views) and m.session == s.session and lists("acc")(m):
                    break
            caliper.flush()

            async def subscribe_after_idle():
                await idle.wait()
                for step in range(5, 10):
                    caliper.step()
                    with patch.object(s.ring, "_wake", wraps=s.ring._wake) as wake:
                        caliper.series(float(step) * 0.25, "acc")
                    wake.assert_not_called()
                assert len(st.q) == 5
                # The cutoff is calculated after the pending samples enter history.
                await ws.send(w.encode(w.Subscribe(1, "acc", request_id=1,
                                                   data_view={"budget": {"max_backfill": 5}})))
                assert await pending_at_join == 5

            async def receive(sub, first, end):
                import numpy as np

                samples = []
                while first + len(samples) < end:
                    m = w.decode(await ws.recv())
                    if type(m) is w.Ping:
                        await ws.send(w.encode(w.Pong(m.nonce)))
                    if not isinstance(m, w.Series) or m.sub != sub:
                        continue
                    assert m.start == first + len(samples)
                    vals = np.frombuffer(m.values.data, dtype="<f4").tolist()
                    assert m.stamps is not None
                    stamp = np.frombuffer(m.stamps.data, dtype="<i8").reshape(m.stamps.shape)[:, 0]
                    assert stamp.tolist() == list(range(initial_step + m.start + 1,
                                                        initial_step + m.start + 1 + len(vals)))
                    samples.extend(vals)
                return samples

            # Keep the reader available for PING while the pump goes idle and joins.
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(subscribe_after_idle())
                assert await receive(1, 5, 10) == [float(i) * 0.25 for i in range(5, 10)]
            await ws.send(w.encode(w.Subscribe(2, "acc", request_id=2)))
            retained = await receive(2, 0, 10)

            caliper.step()
            caliper.series(10 * 0.25, "acc")
            caliper.flush()
            return retained + await receive(2, 10, 11)

    try:
        values = asyncio.run(go_stamped())
    finally:
        release.set()
        s.close()
    assert values == [float(i) * 0.25 for i in range(11)]


@pytest.mark.parametrize("sender", SENDERS)
def test_default_probe_column_replays_the_wire_window_after_rollover(sender, monkeypatch):
    """The existing wire budget keeps whole default-width probe rows and their stamps."""
    import numpy as np

    s = serve(monkeypatch, sender)
    rows = 512  # Default --probe-size in caliper.examples.mnist.
    frames = _net.SERIES_RETAIN // rows
    name = f"probe.class_separation.logits_history.{rows}.0"
    digit = torch.arange(rows, dtype=torch.float32)

    def publish(step):
        with s.ring.immediate_publish(step=step):
            s.ring.tap(name, digit + step * rows)

    async def receive(viewer, first, end):
        while first < end:
            packet = await viewer.next(w.Series, lambda m: m.sub == 1)
            assert packet.start == first
            values = np.frombuffer(packet.values.data, dtype="<f4")
            assert values.size > 0
            indices = np.arange(first, first + values.size)
            np.testing.assert_array_equal(values, indices)
            assert packet.stamps is not None
            stamps = np.frombuffer(packet.stamps.data, dtype="<i8").reshape(packet.stamps.shape)[:, 0]
            np.testing.assert_array_equal(stamps, indices // rows)
            first += values.size
        assert first == end

    async def subscribe(viewer):
        await viewer.next(w.Views, lists(name))
        await viewer.send(w.Subscribe(1, name, request_id=1,
                                      data_view={"budget": {"max_backfill": _net.SERIES_RETAIN}}))

    async def go():
        for step in range(frames):
            publish(step)
        assert s.ring.flush(name) == 0
        async with Viewer(s, capabilities=[w.CAP_TIMELINES]) as viewer:
            await subscribe(viewer)
            await receive(viewer, 0, frames * rows)

        publish(frames)
        assert s.ring.flush(name) == 0
        async with Viewer(s, capabilities=[w.CAP_TIMELINES]) as late:
            await subscribe(late)
            await receive(late, rows, (frames + 1) * rows)
            publish(frames + 1)
            assert s.ring.flush(name) == 0
            await receive(late, (frames + 1) * rows, (frames + 2) * rows)

    try:
        asyncio.run(go())
    finally:
        s.close()


def subscription_waiter(monkeypatch, ring, name):
    """Wait for a group change because VIEW_REPLY can arrive before the native pump joins."""
    loop = asyncio.get_running_loop()
    changed = asyncio.Event()
    real = ring.changed

    def notify_change():
        real()
        notify(loop, changed)

    monkeypatch.setattr(ring, "changed", notify_change)

    async def wait_for_subs(subs, viewer=None):
        while {s.sub for _, _, _, s in ring.snapshot_subscriptions([name])} != subs:
            if viewer is None:
                await changed.wait()
            else:
                await viewer.wait(changed.wait())
            changed.clear()

    return wait_for_subs


@pytest.mark.parametrize("sender", SENDERS)
def test_retained_snapshot_per_data_view_after_disconnect(sender, monkeypatch):
    """A new viewer gets the last publication of each slice, even while the model is idle."""
    from dataclasses import replace

    server = serve(monkeypatch, sender)
    name = "probe"
    rows = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    caliper.offer(name, rows, dims=("row", "col"))
    first = {"index": {"row": [0, 2]}}
    second = {"index": {"row": [2, 4]}}

    async def subscribe(viewer, sub, request):
        await viewer.send(w.Subscribe(sub, name, request_id=sub, data_view=request))
        reply = await viewer.next((w.ViewReply, w.Snapshot))
        assert isinstance(reply, w.ViewReply) and reply.sub == sub and reply.error is None

    async def go():
        wait_for_subs = subscription_waiter(monkeypatch, server.ring, name)
        async with Viewer(server, capabilities=[w.CAP_TIMELINES]) as v:
            await v.next(w.Views, lists(name))
            await subscribe(v, 1, first)
            await subscribe(v, 2, second)
            await wait_for_subs({1, 2}, v)
            for step in (0, 7):
                rows.add_(1)
                with server.ring.immediate_publish(step=step):
                    assert caliper.update(name)
                pair = [await v.next(w.Snapshot) for _ in range(2)]
                latest = {m.sub: m for m in pair}
                assert set(latest) == {1, 2}
                for m in pair:
                    assert m.stamp.array()[0] == step
                    assert (m.data.array() == rows.chunk(2)[m.sub - 1].numpy()).all()

        await wait_for_subs(set())
        # The publisher can reuse its storage. No new update or model step follows.
        rows.fill_(-1)
        async with Viewer(server, capabilities=[w.CAP_TIMELINES]) as late:
            await late.next(w.Views, lists(name))
            for sub, old in ((3, 2), (4, 1), (4, 1)):
                await subscribe(late, sub, latest[old].data_view)
                received = await late.next(w.Snapshot)
                assert w.encode(received) == w.encode(replace(latest[old], sub=sub))
            # A simultaneous subscriber uses its own capabilities and subscription number.
            async with Viewer(server) as plain:
                await plain.next(w.Views, lists(name))
                await subscribe(plain, 5, first)
                received = await plain.next(w.Snapshot)
                assert w.encode(received) == w.encode(replace(latest[1], sub=5, stamp=None))
            with server.ring.immediate_publish(step=8):
                assert caliper.update(name)
            live = [await late.next(w.Snapshot) for _ in range(2)]
            assert {m.sub for m in live} == {3, 4}
            assert all(m.stamp.array()[0] == 8 and (m.data.array() == -1).all() for m in live)

            # A hub discards its previous values when the wire ID changes.
            old_id = entry(late.views[-1], name)["id"]
            caliper.offer(name, torch.zeros_like(rows), dims=("row", "col"))
            changed = await late.next(w.Views, lists(name, with_sources=True))
            assert entry(changed, name)["id"] != old_id
            await wait_for_subs(set(), late)
            await subscribe(late, 6, first)
            await wait_for_subs({6}, late)
            with server.ring.immediate_publish(step=9):
                assert caliper.update(name)
            fresh = await late.next(w.Snapshot)
            assert fresh.sub == 6 and fresh.stamp.array()[0] == 9 and (fresh.data.array() == 0).all()

    try:
        asyncio.run(go())
    finally:
        caliper.remove(name)
        server.close()


@pytest.mark.parametrize("sender", SENDERS)
@pytest.mark.parametrize("replace_source", [False, True])
def test_retained_snapshot_completes_after_subscription_replacement(sender, monkeypatch, replace_source):
    """A copy in flight belongs to the same source, even if all its subscribers change."""
    from caliper._net_ring import Pending

    server = serve(monkeypatch, sender)
    name = "one-shot"
    caliper.offer(name, torch.ones(1, 2))
    release = threading.Event()
    ready = Pending.ready
    monkeypatch.setattr(Pending, "ready", lambda p: release.is_set() and ready(p))

    async def go():
        wait_for_subs = subscription_waiter(monkeypatch, server.ring, name)
        async with Viewer(server) as v:
            await v.next(w.Views, lists(name))
            await v.send(w.Subscribe(1, name, request_id=1))
            await v.next(w.ViewReply)
            await wait_for_subs({1}, v)
            with server.ring.immediate_publish(step=0):
                assert caliper.update(name)
            await v.send(w.Unsubscribe(1))
            await wait_for_subs(set(), v)
            if replace_source:
                caliper.offer(name, torch.full((1, 2), 2.0))
                await v.next(w.Views, lists(name, with_sources=True))
            await v.send(w.Subscribe(2, name, request_id=2))
            await v.next(w.ViewReply)
            await wait_for_subs({2}, v)
            if replace_source:
                with server.ring.immediate_publish(step=1):
                    assert caliper.update(name)
            release.set()
            snap = await v.next(w.Snapshot)
            expected = 2 if replace_source else 1
            assert snap.sub == 2 and (snap.data.array() == expected).all()

    try:
        asyncio.run(go())
    finally:
        release.set()
        caliper.remove(name)
        server.close()
