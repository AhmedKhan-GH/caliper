"""CPU checks for native heartbeats and control replies."""
from __future__ import annotations

import asyncio
import ctypes
import json
import os
import subprocess
import sys
import threading

import pytest

from caliper import _controls, _wire as w

nio_module = pytest.importorskip("caliper._netio")
pytest.importorskip("websockets")
from websockets.asyncio.server import serve
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed


IDENTITY = {"id": "heartbeat-test", "script": "test", "pid": 1, "start_unix_ms": 1}
CAPS = [w.CAP_CONTROLS, w.CAP_INTERPRETATION]


async def welcome(ws):
    hello = w.decode(await ws.recv())
    assert isinstance(hello, w.Hello) and hello.role == "producer"
    await ws.send(w.encode(w.Welcome("hub", CAPS, session=IDENTITY, control=True)))


async def receive(ws, cls, predicate=lambda message: True):
    while True:
        message = w.decode(await ws.recv())
        if isinstance(message, cls) and predicate(message):
            return message
        if isinstance(message, w.Ping):
            await ws.send(w.encode(w.Pong(message.nonce)))


@pytest.mark.parametrize("hub_support", [False, True], ids=["legacy-hub", "current-hub"])
def test_native_upstream_negotiates_full_occlusion(monkeypatch, hub_support):
    import torch

    import caliper
    from caliper import _net
    from caliper._net_native import NativeServer
    from caliper._watch_eval import WatchEvalService

    monkeypatch.setenv("CALIPER_SESSION", "0")
    owner = _controls.Controls()
    monkeypatch.setattr(_controls, "CONTROLS", owner)
    monkeypatch.setattr(caliper, "_CTL", owner)
    # A producer without a listener leaves the series tap in place on close.
    monkeypatch.setattr(caliper, "_series_tap", None)
    producer = NativeServer(port=None)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(1, 2))
    evaluation = WatchEvalService(caliper, model, []).attach()
    feature = w.CAP_EVAL_FULL_OCCLUDE
    view = "eval.own1.stroke"
    request = {"version": 1, "method": "run.eval", "params": {
        "shape": [1, 1, 1, 1], "data_b64": ["AACAPw=="], "reply": "full", "key": "stroke",
        "eval_id": "a" * 32, "expand": {"occlude": {"size": 1, "stride": 1, "fill": 0}},
    }}

    def wait_for_replay():
        # The native thread can send VIEW_REPLY before the pump wakes the model service.
        with owner.cond:
            owner.cond.wait_for(lambda: evaluation.pending or producer.closed)
            assert evaluation.pending

    async def check():
        done = asyncio.get_running_loop().create_future()

        async def hub(ws):
            offers = {}

            async def outcome():
                nonlocal offers
                while True:
                    message = await receive(ws, (w.Views, w.ControlReply, w.ViewReply, w.Snapshot, w.Error))
                    if not isinstance(message, w.Views):
                        return message
                    assert message.session == IDENTITY["id"]
                    offers = {entry["name"]: entry["id"] for entry in message.views}

            async def evaluate(rid, command):
                await ws.send(w.encode(w.Control(rid, "interpret", interpretation=command)))
                reply = await outcome()
                assert isinstance(reply, w.ControlReply), reply
                assert (reply.request_id, reply.op) == (rid, "interpret")
                if not hub_support:
                    assert reply.status == "error"
                    assert reply.error["code"] == "interpret.unsupported"
                    assert not evaluation.pending
                    return
                assert reply.status == "queued"
                assert evaluation.step(0) == 1
                final = await outcome()
                assert isinstance(final, w.ControlReply), final
                assert (final.request_id, final.op, final.status) == (rid, "interpret", "ok")
                assert final.result["eval_id"] == command["params"]["eval_id"]
                assert view in final.result["sources"]
                with producer.ring.lock:
                    assert offers.get(view) == producer.ring.views[view].id

            try:
                hello = w.decode(await ws.recv())
                assert isinstance(hello, w.Hello) and hello.role == "producer"
                assert set(CAPS + [feature]) <= set(hello.capabilities)
                caps = CAPS + [feature] if hub_support else CAPS
                await ws.send(w.encode(w.Welcome("hub", caps, session=IDENTITY, control=True)))
                assert isinstance(await receive(ws, (w.Controls, w.Error)), w.Controls)
                await evaluate(11, request)
                if hub_support:
                    await ws.send(w.encode_frame(w.MsgType.CONTROL, {
                        "request_id": 12, "op": "interpret",
                        "interpretation": {**request, "version": 0},
                    }))
                    error = await outcome()
                    assert isinstance(error, w.Error), error
                    assert (error.in_reply_to, error.request_id, error.fatal) == (w.MsgType.CONTROL, 12, False)
                    assert not evaluation.pending

                    # A second result can replace the first before the hub subscribes.
                    latest = {**request["params"], "eval_id": "b" * 32}
                    await evaluate(13, {**request, "params": latest})
                    await ws.send(w.encode(w.Subscribe(1, view, 14)))
                    confirmation = await outcome()
                    assert isinstance(confirmation, w.ViewReply), confirmation
                    assert (confirmation.request_id, confirmation.sub, confirmation.view) == (14, 1, view)
                    assert confirmation.error is None
                    await asyncio.to_thread(wait_for_replay)
                    assert evaluation.step(0) == 0
                    snapshot = await outcome()
                    assert isinstance(snapshot, w.Snapshot), snapshot
                    assert (snapshot.sub, snapshot.view) == (1, view)
                    data = snapshot.data.array().ravel()
                    header = json.loads(bytes(data[1:1 + int(data[0])].astype("uint8")))
                    assert header["id"] == latest["eval_id"]
                    assert header["single"] and "occlusion" in dict(header["views"])
                done.set_result(None)
                await receive(ws, w.Bye)
            except Exception as exc:
                if not done.done():
                    done.set_exception(exc)
                else:
                    raise

        async with serve(hub, "127.0.0.1", 0, open_timeout=None, ping_interval=None,
                         close_timeout=None) as server:
            producer.connect_hub(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/stream")
            try:
                await done
            finally:
                await asyncio.to_thread(producer.close)

    try:
        # Register the same publication route as caliper.connect() before the handshake.
        with caliper.LOCK:
            _net._add_route(producer)
        asyncio.run(check())
    finally:
        evaluation.detach()
        producer.close()


def test_native_heartbeats_and_replies_survive_blocked_control_handler(monkeypatch):
    from caliper._net_native import NativeServer

    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.setattr(_controls, "CONTROLS", _controls.Controls())
    monkeypatch.setattr(w, "PING_INTERVAL_MS", 100)
    monkeypatch.setattr(w, "PONG_TIMEOUT_MS", 500)
    producer = NativeServer(port=None)
    producer.nio.enable_interpretation(True)
    release = threading.Event()
    entered = threading.Event()
    port = producer.producer.controls

    def control(link, meta, *, acknowledge, sections=()):
        assert not sections
        rid = meta["request_id"]
        if rid == 1:
            entered.set()
            acknowledge(w.ControlReply(rid, "interpret", "queued").to_meta())
            release.wait()
            port.reply(link, w.ControlReply(rid, "interpret", "ok", result={}).to_meta())
            return None
        return w.ControlReply(rid, "interpret", "ok", result={}).to_meta()

    monkeypatch.setattr(port.route, "on_control", control)

    async def check():
        done = asyncio.get_running_loop().create_future()

        async def hub(ws):
            try:
                await welcome(ws)
                await receive(ws, w.Controls)
                request = {"version": 1, "method": "feature.dictionary", "params": {}}
                await ws.send(w.encode(w.Control(1, "interpret", interpretation=request)))
                first = await receive(ws, w.ControlReply)
                assert (first.request_id, first.status) == (1, "queued")
                assert entered.is_set()
                await ws.send(w.encode(w.Control(2, "interpret", interpretation=request)))
                for nonce in range(6):
                    ping = await receive(ws, w.Ping)
                    await ws.send(w.encode(w.Pong(ping.nonce)))
                    await ws.send(w.encode(w.Ping(100 + nonce)))
                    await receive(ws, w.Pong, lambda message: message.nonce == 100 + nonce)
                    assert not release.is_set()
                assert producer.hub.stats()["connects"] == 1
                release.set()
                replies = [await receive(ws, w.ControlReply) for _ in range(2)]
                assert sorted((r.request_id, r.status) for r in replies) == [(1, "ok"), (2, "ok")]
                assert producer.counters["control_errors"] == 0
                assert producer.counters["pump_errors"] == 0
                done.set_result(None)
                await receive(ws, w.Bye)
            except Exception as exc:
                if not done.done():
                    done.set_exception(exc)
                else:
                    raise

        async with serve(hub, "127.0.0.1", 0, ping_interval=None, open_timeout=None) as server:
            producer.connect_hub(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/stream")
            try:
                await done
            finally:
                release.set()
                await asyncio.to_thread(producer.close)

    try:
        asyncio.run(check())
    finally:
        release.set()
        producer.close()


@pytest.mark.parametrize("local", [False, True], ids=["hub-close", "producer-pong-timeout"])
def test_native_reconnect_after_close_or_pong_timeout(local):
    nio = nio_module.Server(-1, "t" * 32, json.dumps(IDENTITY), "{}", [], 4, 16,
                            1000, 100, 300)

    async def check():
        reconnected = asyncio.get_running_loop().create_future()
        attempts = 0

        async def hub(ws):
            nonlocal attempts
            attempts += 1
            attempt = attempts
            try:
                await welcome(ws)
                await receive(ws, w.Views)
                if attempt == 1:
                    if local:
                        ping = await receive(ws, w.Ping)
                        await ws.send(w.encode(w.Pong((ping.nonce + 1) & 0xFFFFFFFF)))
                        try:
                            await receive(ws, w.Ping)
                        except ConnectionClosed as closed:
                            assert closed.rcvd.code == w.CLOSE_IDLE_TIMEOUT
                            assert closed.rcvd.reason == "The peer did not answer the ping."
                        else:
                            raise AssertionError("An unmatched PONG allowed another PING.")
                    else:
                        await ws.close(w.CLOSE_IDLE_TIMEOUT, "idle")
                else:
                    reconnected.set_result(None)
                    await receive(ws, w.Bye)
            except Exception as exc:
                # The server only logs a handler error, thus the test gets it here.
                if not reconnected.done():
                    reconnected.set_exception(exc)
                raise

        async with serve(hub, "127.0.0.1", 0, ping_interval=None, open_timeout=None) as server:
            nio.connect_upstream(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/stream",
                                 json.dumps(IDENTITY))
            try:
                await reconnected
                state = nio.upstream()
                assert state["connected"] and state["connects"] == 2
            finally:
                await asyncio.to_thread(nio.disconnect_upstream)

    try:
        asyncio.run(check())
    finally:
        nio.close()


async def gil_probe(ws):
    await ws.send(w.encode(w.Control(1, "pause")))
    for nonce in range(6):
        ping = await receive(ws, w.Ping)
        await ws.send(w.encode(w.Pong(ping.nonce)))
        await ws.send(w.encode(w.Ping(100 + nonce)))
        await receive(ws, w.Pong, lambda message: message.nonce == 100 + nonce)


async def gil_probe_hub():
    done = asyncio.get_running_loop().create_future()

    async def hub(ws):
        try:
            await welcome(ws)
            await receive(ws, w.Views)
            await gil_probe(ws)
            done.set_result(None)
        except Exception as exc:
            if not done.done():
                done.set_exception(exc)

    async with serve(hub, "127.0.0.1", 0, ping_interval=None, close_timeout=1, open_timeout=None) as server:
        print(server.sockets[0].getsockname()[1], flush=True)
        await done


async def gil_probe_viewer(url):
    async with connect(url, ping_interval=None, close_timeout=1, open_timeout=None) as ws:
        await ws.send(w.encode(w.Hello("viewer", CAPS)))
        await receive(ws, w.Views)
        print("ready", flush=True)
        await gil_probe(ws)


@pytest.mark.skipif(os.name != "posix", reason="The GIL probe uses POSIX waitpid.")
@pytest.mark.parametrize("upstream", [False, True], ids=["direct-viewer", "hub"])
def test_native_heartbeats_do_not_need_the_gil(upstream):
    nio = nio_module.Server(-1 if upstream else 0, "t" * 32, json.dumps(IDENTITY), "{}", [], 4, 16,
                            1000, 100, 500)
    nio.enable_controls(True)
    args = ["--gil-probe"] if upstream else [
        "--gil-probe-viewer", f"ws://127.0.0.1:{nio.port}/v3/stream?token={'t' * 32}"]
    child = subprocess.Popen([sys.executable, __file__, *args],
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
    try:
        port = child.stdout.readline().strip()
        if not (port.isdecimal() if upstream else port == "ready"):
            child.terminate()
            err = child.communicate()[1]
            pytest.fail(err.decode() if isinstance(err, bytes) else err)
        waitpid = ctypes.PyDLL(None).waitpid
        waitpid.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        waitpid.restype = ctypes.c_int
        status = ctypes.c_int()
        if upstream:
            nio.connect_upstream(f"ws://127.0.0.1:{port}/stream", json.dumps(IDENTITY))
        assert waitpid(child.pid, ctypes.byref(status), 0) == child.pid
        child.returncode = os.waitstatus_to_exitcode(status.value)
        assert child.returncode == 0, child.stderr.read()
        messages = nio.control(0)
        requests = [w.decode(frame) for kind, _, frame in messages if kind == "msg"]
        assert len(requests) == 1 and requests[0].request_id == 1
        if upstream:
            assert nio.upstream()["connects"] == 1
    finally:
        if child.poll() is None:
            child.terminate()
        child.communicate()
        nio.close()


if __name__ == "__main__" and sys.argv[1:] == ["--gil-probe"]:
    asyncio.run(gil_probe_hub())
elif __name__ == "__main__" and sys.argv[1:2] == ["--gil-probe-viewer"]:
    asyncio.run(gil_probe_viewer(sys.argv[2]))
