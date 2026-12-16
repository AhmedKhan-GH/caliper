"""Focused delivery outcomes for the negotiated, single-image evaluation view."""

import threading
from types import SimpleNamespace
import weakref

import pytest
import torch

from caliper import _wire as w
from caliper._convert import plan_show
from caliper._eval_frame import pack_evaluation
from caliper._net import CLOSE_OVERFLOW, Link, NetTransport, _DeliveryRing, _Fatal, _Producer
from caliper._net_controls import ControlsPort, _EvaluationCommand
from caliper._net_native import _NativeLink, _NativeProducer
from caliper._net_ring import STAGE_SETS


VIEW = "eval.own1.stroke"
EVAL_ID = "0123456789abcdef0123456789abcdef"
NEXT_ID = "f" * 32


@pytest.fixture
def sender():
    ring = _DeliveryRing(None, wake=lambda: None)
    transport = NetTransport()
    producer = _Producer(ring, {"id": "test-session"}, transport)
    transport.producer = producer
    link = new_link(producer)
    return ring, producer, link


def new_link(producer):
    link = Link(producer)
    link.caps = frozenset((w.CAP_CONTROLS, w.CAP_INTERPRETATION, w.CAP_EVAL_FULL_OCCLUDE,
                           w.CAP_TIMELINES))
    link.attached = True
    producer.links.add(link)
    return link


def publish(ring, eval_id=EVAL_ID, role="occlusion"):
    frame = pack_evaluation(eval_id, 0, [(role, torch.zeros(2, 2))], single=True)
    plan = plan_show(frame, 0)
    with ring.immediate_publish(step=0, retain=False):
        return ring.take_call(VIEW, plan, 1.0, (frame,))


def drain(link):
    out = []
    while True:
        frame, _ = link.next_frame(10.0)
        if frame is None:
            return out
        if isinstance(frame, tuple):
            frame = b"".join(frame[0])
        out.append(w.decode(frame))


def terminal(ring, producer, link, eval_id=EVAL_ID, subscribers=()):
    port = object.__new__(ControlsPort)
    port.server = SimpleNamespace(ring=ring, producer=producer)
    port.native = False
    command = _EvaluationCommand(link, link.attachment, VIEW, eval_id,
                                 tuple(weakref.ref(sub) for sub in subscribers))
    result = w.ControlReply(31, w.OP_INTERPRET, w.STATUS_OK, result={"eval_id": eval_id}).to_meta()
    port._send_evaluation(command, result, port._evaluation_publication(command, result))


def test_first_offer_and_replay_order(sender):
    ring, producer, link = sender
    assert not publish(ring)
    terminal(ring, producer, link)
    offer, done = drain(link)
    assert (offer.views[0]["name"], done.request_id, done.status) == (VIEW, 31, w.STATUS_OK)

    link.subscribe(w.Subscribe(7, VIEW, 32))
    assert publish(ring)
    producer.pump_once()
    messages = drain(link)
    confirmation = next(i for i, msg in enumerate(messages) if isinstance(msg, w.ViewReply))
    snapshot = next(i for i, msg in enumerate(messages) if isinstance(msg, w.Snapshot))
    assert confirmation < snapshot
    assert (messages[confirmation].request_id, messages[confirmation].sub,
            messages[confirmation].view) == (32, 7, VIEW)
    assert messages[snapshot].stamp.array().tolist()[0] == 0


@pytest.mark.parametrize("replace", [False, True])
def test_disappeared_offer_uses_control_error(sender, replace):
    ring, producer, link = sender
    publish(ring)
    terminal(ring, producer, link)
    ring.forget(VIEW)
    if replace:
        publish(ring, NEXT_ID)
    messages = drain(link)
    refused = messages[-1]
    assert isinstance(refused, w.Error)
    assert (refused.in_reply_to, refused.request_id, refused.sub, refused.view) == (
        w.MsgType.CONTROL, 31, None, None)


def test_exact_requester_group_refusal(sender):
    ring, producer, link = sender
    peer = new_link(producer)
    publish(ring)
    link.subscribe(w.Subscribe(7, VIEW, 32))
    peer.subscribe(w.Subscribe(8, VIEW, 33, data_view={"budget": {"max_extent": 16}}))
    first, other = link.subs[7], peer.subs[8]
    assert first.group is not other.group
    first.group.stages = [SimpleNamespace(busy=True) for _ in range(STAGE_SETS)]
    assert publish(ring, NEXT_ID)
    terminal(ring, producer, link, NEXT_ID, (first,))
    terminal(ring, producer, peer, NEXT_ID, (other,))
    assert isinstance(drain(link)[-1], w.Error)
    assert drain(peer)[-1].status == w.STATUS_OK


def test_snapshot_can_arrive_before_terminal_control(sender):
    ring, producer, link = sender
    publish(ring)
    link.subscribe(w.Subscribe(7, VIEW, 32))
    assert publish(ring, NEXT_ID)
    producer.pump_once()
    assert isinstance(drain(link)[-1], w.Snapshot)
    terminal(ring, producer, link, NEXT_ID, (link.subs[7],))
    done, = drain(link)
    assert done.status == w.STATUS_OK


def test_completion_retains_requester_across_queued_ack(sender, monkeypatch):
    ring, producer, link = sender
    observer = new_link(producer)
    port = object.__new__(ControlsPort)
    port.server = SimpleNamespace(ring=ring, producer=producer)
    port.native = False
    port._lock = threading.Lock()
    port._replies = []
    received = []

    def submit(requester, meta, *, acknowledge, sections):
        received.append(requester)
        acknowledge(w.ControlReply(meta["request_id"], w.OP_INTERPRET, w.STATUS_QUEUED).to_meta())

    port.route = SimpleNamespace(on_control=submit)
    monkeypatch.setattr(port, "_kick", lambda: None)
    monkeypatch.setattr("caliper._net_controls.eval_full_occlude_enabled", lambda: True)
    interpretation = {"version": 1, "method": "run.eval", "params": {
        "key": "stroke", "eval_id": EVAL_ID, "data_b64": ["AAAAAAAAAAAAAAAAAAAAAA=="],
        "shape": [1, 1, 2, 2], "reply": "full", "expand": {"occlude": {"size": 1, "stride": 1, "fill": 0}},
    }}
    port.on_control(link, w.Control(31, w.OP_INTERPRET, interpretation=interpretation))
    queued, = drain(link)
    assert queued.status == w.STATUS_QUEUED
    publish(ring)
    port.reply(received[0], w.ControlReply(31, w.OP_INTERPRET, w.STATUS_OK,
                                         result={"eval_id": EVAL_ID}).to_meta())
    pending, = port._replies
    port._send_evaluation(*pending)
    offer, done = drain(link)
    assert offer.views[0]["name"] == VIEW and done.request_id == 31
    assert not drain(observer)


def test_scoped_copy_failure_uses_exact_subscription(sender, monkeypatch):
    ring, producer, link = sender
    publish(ring)
    link.subscribe(w.Subscribe(7, VIEW, 32))
    assert publish(ring)

    def refuse_copy(_):
        raise RuntimeError("fixture")

    monkeypatch.setattr(producer, "_copy_snapshot", refuse_copy)
    pending, = ring.pending
    producer.pump_once()
    assert not pending.stage.busy
    *_, refused = drain(link)
    assert (refused.in_reply_to, refused.sub, refused.view) == (w.MsgType.SNAPSHOT, 7, VIEW)
    assert not link.subs


def test_permanent_replay_stage_refusal(sender, monkeypatch):
    ring, producer, link = sender
    publish(ring)
    link.subscribe(w.Subscribe(7, VIEW, 32))
    monkeypatch.setattr(ring.engine, "serves", lambda *_: False)
    assert not publish(ring)
    producer.pump_once()
    messages = drain(link)
    assert isinstance(messages[0], w.ViewReply)
    refused = messages[-1]
    assert (refused.in_reply_to, refused.sub, refused.view) == (w.MsgType.SNAPSHOT, 7, VIEW)


def test_busy_replay_retries_and_new_frame_supersedes_old_replay(sender, monkeypatch):
    ring, producer, link = sender
    publish(ring)
    link.subscribe(w.Subscribe(7, VIEW, 32))
    assert publish(ring)
    older, = ring.pending
    group = older.group
    group.stages.extend(SimpleNamespace(busy=True) for _ in range(STAGE_SETS - 1))
    resume = []
    monkeypatch.setattr(ring, "_request_replay", lambda view: resume.append(view) or True)
    assert not publish(ring)
    assert group in ring.replay_waiting
    producer.deliver(older)
    assert resume == [VIEW]
    assert group not in ring.replay_waiting

    ring.pending.clear()
    group.stages = [older.stage]
    assert publish(ring)
    replay, = ring.pending
    assert publish(ring, NEXT_ID)
    fresh = ring.pending[-1]
    producer.deliver(fresh)
    producer.deliver(replay)
    assert link.subs[7].snap.seq == fresh.seq


def test_scoped_snapshot_encode_and_overflow(sender, monkeypatch):
    ring, producer, link = sender
    peer = new_link(producer)
    publish(ring)
    link.subscribe(w.Subscribe(7, VIEW, 32))
    assert publish(ring)
    producer.pump_once()
    old_snapshot = link.subs[7].snap
    other = SimpleNamespace(sub=8, snap=old_snapshot, series=None, last_sent=-1.0, interval=0.0)
    peer.subs[8] = other
    original = Link._snapshot_frame

    def encode(sub, *args):
        if sub == 7:
            raise w.WireError("too_big", "fixture")
        return original(sub, *args)

    monkeypatch.setattr(Link, "_snapshot_frame", staticmethod(encode))
    *_, error = drain(link)
    assert (error.in_reply_to, error.sub, error.view, error.request_id) == (
        w.MsgType.SNAPSHOT, 7, VIEW, None)
    assert 7 not in link.subs
    assert isinstance(drain(peer)[-1], w.Snapshot)

    monkeypatch.setattr("caliper._net.MAX_CONTROL_FRAMES", 0)
    assert not link.queue_required(error)
    with pytest.raises(_Fatal) as exc:
        link.next_frame(10.0)
    assert exc.value.code == CLOSE_OVERFLOW


def test_native_bridge_refused_sub_open_uses_initial_request(sender):
    ring, _, _ = sender
    publish(ring)
    sent = []

    def refuse(*args):
        reply = w.decode(args[-1])
        assert (reply.request_id, reply.sub, reply.view, reply.error) == (32, 7, VIEW, None)
        return False

    nio = SimpleNamespace(sub_open=refuse, sub_close=lambda *_: None,
                          send_required=lambda _, frame, *_args: sent.append(w.decode(frame)) or True)
    producer = _NativeProducer(ring, {"id": "test-session"}, NetTransport(), nio)
    link = _NativeLink(producer, 1)
    link.caps = frozenset((w.CAP_EVAL_FULL_OCCLUDE,))
    link.attached = True
    link.subscribe(w.Subscribe(7, VIEW, 32))
    refusal, = sent
    assert (refusal.request_id, refusal.sub, refusal.view) == (32, 7, VIEW)
    assert refusal.error["code"] == w.ERR_INTERNAL
    assert not link.subs and not ring.views[VIEW].groups


def test_native_bridge_required_queue_refusal_ends_link(sender):
    ring, _, _ = sender
    publish(ring)
    closed = []
    nio = SimpleNamespace(send_required=lambda *_: False, close_link=closed.append)
    producer = _NativeProducer(ring, {"id": "test-session"}, NetTransport(), nio)
    link = _NativeLink(producer, 17)
    fault = w.Error(w.ERR_INTERNAL, in_reply_to=w.MsgType.SNAPSHOT, sub=7, view=VIEW)
    assert not link.queue_required(fault)
    assert closed == [17]


def test_required_views_encode_failure_ends_only_requesting_link(sender, monkeypatch):
    ring, producer, link = sender
    peer = new_link(producer)
    publish(ring)
    terminal(ring, producer, link)
    encode = w.encode

    def refuse_views(msg):
        if isinstance(msg, w.Views):
            raise w.WireError("too_big", "fixture")
        return encode(msg)

    monkeypatch.setattr(w, "encode", refuse_views)
    with pytest.raises(_Fatal) as exc:
        link.next_frame(10.0)
    assert exc.value.code == w.CLOSE_PROTOCOL_ERROR
    peer.queue(w.Pong(12))
    assert drain(peer) == [w.Pong(12)]
