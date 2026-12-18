"""caliper.serve(): the network route over wire protocol v3 (caliper/_net.py,
_net_ring.py, _net_dataview.py), tested with a websockets client and the codec
caliper/_wire.py. MPS cases skip without an MPS device."""
from __future__ import annotations

import ast
import asyncio
import gc
import json
import os
import select
import socket
import subprocess
import sys
import threading
import time
import types
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import caliper
from caliper import _net, _wire as w
from net_helpers import RawViewer, close_viewer, confirm_attachment

PKG = Path(caliper.__file__).resolve().parent
websockets = pytest.importorskip("websockets")
from websockets.asyncio.client import connect  # noqa: E402
from websockets.exceptions import ConnectionClosed  # noqa: E402

MPS = torch.backends.mps.is_available()
DEVICES = ["cpu", pytest.param("mps", marks=pytest.mark.skipif(not MPS, reason="no MPS device"))]

try:
    from caliper import _netio  # noqa: F401
    NATIVE = True
except ImportError:
    NATIVE = False
# Every test with a server runs on both senders: the native one (caliper._netio,
# when it is built) and the pure-Python one.
MODES = ["python", pytest.param("native", marks=pytest.mark.skipif(
    not NATIVE, reason="caliper._netio is not built (python scripts/build_netio.py)"))]


@pytest.fixture(params=MODES)
def mode(request, monkeypatch):
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.setenv("CALIPER_NETIO", "1" if request.param == "native" else "0")
    return request.param


@pytest.fixture
def server(mode):
    s = caliper.serve(port=0)
    assert (type(s).__name__ == "NativeServer") == (mode == "native")
    yield s
    s.close()


def run(coro):
    return asyncio.run(coro)


async def _pump_until(event, pump):
    """Drive training on this thread while the event loop receives the result."""
    result = asyncio.ensure_future(event)
    loop = asyncio.get_running_loop()
    failed = loop.create_future()

    def step():
        if result.done() or failed.done():
            return
        try:
            pump()
        except BaseException as exc:
            failed.set_result(exc)
        else:
            loop.call_soon(step)

    loop.call_soon(step)
    try:
        done, _ = await asyncio.wait((result, failed), return_when=asyncio.FIRST_COMPLETED)
        if failed in done:
            raise failed.result()
        return result.result()
    finally:
        failed.cancel()
        if not result.done():
            result.cancel()
        await asyncio.gather(result, return_exceptions=True)


class Client:
    """A viewer: HELLO, then everything decoded; helpers to wait for a type. The connection
    ends at the VIEWS that confirms the attachment (net_helpers.confirm_attachment)."""

    def __init__(self, server, origin=None, url=None, max_queue=16, *, answer_ping=True):
        self.url = url or server.stream_url
        self.origin = origin
        self.max_queue = max_queue
        self.answer_ping = answer_ping
        self.ws = None
        self.inbox: list = []
        self.views: set = set()               # names in the last VIEWS received

    async def __aenter__(self):
        kw = {"origin": self.origin} if self.origin else {}
        self.ws = await connect(self.url, max_size=None, compression=None, ping_interval=None,
                                open_timeout=None, close_timeout=None, max_queue=self.max_queue,
                                **kw)
        await self.send(w.Hello("viewer", software={"name": "test", "version": "0"}))
        self.welcome = await self.expect(w.Welcome)
        await confirm_attachment(self)
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def close(self):
        await close_viewer(self.ws)

    async def send(self, msg):
        await self.ws.send(w.encode(msg))

    async def recv_frame(self):
        frame = await self.ws.recv()
        m = w.decode(frame)
        if isinstance(m, w.Views):
            self.views = {v["name"] for v in m.views}
        if type(m) is w.Ping and self.answer_ping:
            await self.send(w.Pong(m.nonce))
        return m, len(frame)

    async def recv(self):
        m, _ = await self.recv_frame()
        return m

    async def expect(self, cls, pred=lambda m: True, pump=None):
        """Return the first matching message and keep earlier messages in order."""
        for i, m in enumerate(self.inbox):
            if isinstance(m, cls) and pred(m):
                return self.inbox.pop(i)

        async def receive():
            while True:
                m = await self.recv()
                if isinstance(m, cls) and pred(m):
                    return m
                self.inbox.append(m)

        if pump is None:
            return await receive()
        return await _pump_until(receive(), pump)

    async def subscribe(self, sub, view, data_view=None, max_rate=None, pump=None):
        if view not in self.views:
            await self.expect(w.Views, pred=lambda m: any(v["name"] == view for v in m.views),
                              pump=pump)
        await self.send(w.Subscribe(sub, view, 100 + sub, max_rate, data_view))
        return await self.expect(w.ViewReply, pred=lambda m: m.request_id == 100 + sub, pump=pump)


def _http(port, path, headers, method="GET"):
    """A raw HTTP/1.1 request; returns (status, headers dict, body)."""
    with socket.create_connection(("127.0.0.1", port), timeout=None) as s:
        lines = [f"{method} {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in headers.items()]
        s.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        data = b""
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
            if b"\r\n\r\n" in data:
                head, _, body = data.partition(b"\r\n\r\n")
                hdrs = {}
                for line in head.decode().split("\r\n")[1:]:
                    k, _, v = line.partition(":")
                    hdrs[k.strip().lower()] = v.strip()
                n = int(hdrs.get("content-length", "-1"))
                if n < 0 or len(body) >= n:
                    break
    status = int(head.split()[1])
    return status, hdrs, body


UPGRADE = {"Upgrade": "websocket", "Connection": "Upgrade", "Sec-WebSocket-Version": "13",
           "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ=="}


# ---------------------------------------------------------------------------
# import and hot-path hygiene
# ---------------------------------------------------------------------------
def test_import_caliper_loads_neither_torch_nor_websockets():
    code = ("import sys, caliper; "
            "bad = [m for m in ('torch', 'websockets', 'caliper._net') if m in sys.modules]; "
            "sys.exit(repr(bad) if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(PKG.parent)},
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


FORBIDDEN = {"item", "cpu", "numpy", "tolist", "synchronize"}


@pytest.mark.parametrize("module", ["_net_ring.py", "_net_dataview.py"])
def test_training_thread_code_never_reads_back(module):
    """The training-thread side of serve() (the ring and the data view engine)
    calls no .item(), .cpu(), .numpy(), .tolist() or synchronize()."""
    tree = ast.parse((PKG / module).read_text())
    bad = [(n.lineno, n.func.attr) for n in ast.walk(tree)
           if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
           and n.func.attr in FORBIDDEN]
    assert bad == [], f"{module}: {bad}"


def test_no_viewer_means_no_work(server):
    assert not server.transport.attached()
    t = torch.randn(64, 64)
    assert caliper.show(t, name="idle") is False
    caliper.series(1.0, name="idle_s")                  # retained, not sent
    assert "idle" not in server.stats()["views"]         # never reached the ring


def test_serve_twice_and_close(server):
    assert caliper.serve() is server
    assert caliper._server is server and _net.current_server() is server
    assert server.url == f"http://127.0.0.1:{server.port}/?token={server.token}"
    assert server.stream_url == f"ws://127.0.0.1:{server.port}/v3/stream?token={server.token}"
    assert len(server.token) >= w.TOKEN_MIN
    server.close()
    assert server.closed and caliper._server is None and _net.current_server() is None
    assert caliper._series_tap is None
    s2 = caliper.serve()
    assert s2 is not server and s2.port != 0
    s2.close()


def test_context_manager(mode):
    with caliper.serve() as s:
        assert not s.closed
    assert s.closed and caliper._server is None


def test_serve_writes_its_stream_file_for_the_app(mode, tmp_path, monkeypatch):
    """serve() publishes a private discovery record and updates its views."""
    data = tmp_path / "data"
    monkeypatch.setenv("CALIPER_DATA_DIR", str(data))
    assert _net.app_data_dir() == str(data)
    s = caliper.serve()
    try:
        name = s.session if sys.platform == "linux" else str(os.getpid())
        path = data / "streams" / f"{name}.json"
        assert list((data / "streams").glob("*.json")) == [path]
        assert path.stat().st_mode & 0o777 == 0o600
        assert (data / "streams").stat().st_mode & 0o777 == 0o700
        info = json.loads(path.read_text())
        assert info["version"] == (2 if sys.platform == "linux" else 1)
        assert info["pid"] == os.getpid()
        assert info["host"] == socket.gethostname()
        assert info["session"] == s.session
        assert info["script"] == s.identity["script"]
        assert info["start_unix_ms"] == s.identity["start_unix_ms"]
        assert info["port"] == s.port
        # The same token as the printed link, and nothing more: the stream URL on
        # loopback, and the server's own control setting.
        assert info["stream_url"] == s.stream_url
        assert info["stream_url"].startswith(f"ws://127.0.0.1:{s.port}/v3/stream?token=")
        assert info["control"] is True
        fields = {"version", "pid", "host", "session", "script", "start_unix_ms", "port",
                  "stream_url", "control", "views"}
        if sys.platform == "linux":
            fields.update(("boot_id", "net_ns"))
            assert info["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            assert info["net_ns"] == Path("/proc/thread-self/ns/net").stat().st_ino
        assert set(info) == fields
        # A new view reaches the file from the pump thread (a series registers
        # its view at once; a heatmap only once a viewer is attached).
        published = threading.Event()
        write = s._stream_file.write

        def record_write(views=None):
            ok = write(views)
            if views is not None and "loss_s" in views:
                published.set()
            return ok

        monkeypatch.setattr(s._stream_file, "write", record_write)
        caliper.series(1.0, name="loss_s")
        published.wait()
        assert "loss_s" in json.loads(path.read_text())["views"]
        assert not list((data / "streams").glob("*.tmp.*"))
    finally:
        s.close()
    assert not path.exists()
    s = caliper.serve(control=False)
    try:
        name = s.session if sys.platform == "linux" else str(os.getpid())
        path = data / "streams" / f"{name}.json"
        assert list((data / "streams").glob("*.json")) == [path]
        assert json.loads(path.read_text())["control"] is False
    finally:
        s.close()
    assert not path.exists()


def test_stream_file_is_never_written_through_a_shared_folder(mode, tmp_path, monkeypatch, capfd):
    """A streams/ folder that others may enter (a shared or pre-made data
    folder) gets no stream file: a link planted at the temporary name must
    not receive the token. The script says why, without the token."""
    data = tmp_path / "data"
    streams = data / "streams"
    streams.mkdir(parents=True)
    os.chmod(streams, 0o777)
    target = tmp_path / "planted-target"
    target.write_text("untouched\n")
    os.symlink(target, streams / f"{os.getpid()}.json.tmp.{os.getpid()}")
    monkeypatch.setenv("CALIPER_DATA_DIR", str(data))
    s = caliper.serve()
    try:
        assert target.read_text() == "untouched\n"
        assert not list(streams.glob("*.json"))
        err = capfd.readouterr().err
        assert "the stream file is not written" in err and "0700" in err
        assert s.token not in err
    finally:
        s.close()


@pytest.mark.skipif(sys.platform == "linux", reason="fixed temporary name belongs to version 1")
def test_stream_file_replaces_a_leftover_without_following_it(mode, tmp_path, monkeypatch):
    """In a folder of this user's alone, a leftover at the temporary name is
    removed and the file is made new, never written through."""
    data = tmp_path / "data"
    streams = data / "streams"
    streams.mkdir(parents=True, mode=0o700)
    os.chmod(streams, 0o700)
    target = tmp_path / "leftover-target"
    target.write_text("untouched\n")
    os.symlink(target, streams / f"{os.getpid()}.json.tmp.{os.getpid()}")
    monkeypatch.setenv("CALIPER_DATA_DIR", str(data))
    s = caliper.serve()
    try:
        path = streams / f"{os.getpid()}.json"
        assert path.is_file() and not path.is_symlink()
        assert path.stat().st_mode & 0o777 == 0o600
        assert json.loads(path.read_text())["stream_url"] == s.stream_url
        assert target.read_text() == "untouched\n"
    finally:
        s.close()


@pytest.fixture
def linux_stream_record(tmp_path, monkeypatch):
    monkeypatch.setenv("CALIPER_DATA_DIR", str(tmp_path))
    server = types.SimpleNamespace(identity={"id": "clp-fixture", "script": "train.py", "start_unix_ms": 1},
                                   port=54321, stream_url="ws://127.0.0.1:54321/v3/stream?token=fixture",
                                   control=False)
    record = _net.StreamFile(server, _net._stream_scope())
    assert record.write(())
    try:
        yield record
    finally:
        record.remove()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux owner locks")
def test_stream_file_locks_both_inodes_before_replacement(linux_stream_record, monkeypatch):
    import fcntl

    record = linux_stream_record
    path = Path(record.path)
    replace = os.replace
    checked = []

    def check_replace(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
        if dst == path.name:
            # The version 1 reader skips this name before it tests a PID.
            assert src.startswith(f"{path.stem}.tmp.v2.")
            assert ".json.tmp." not in src and not src.endswith(".json")
            for name, directory in ((src, src_dir_fd), (dst, dst_dir_fd)):
                with os.fdopen(os.open(name, os.O_RDWR, dir_fd=directory), "rb") as current:
                    with pytest.raises(BlockingIOError):
                        fcntl.flock(current, fcntl.LOCK_EX | fcntl.LOCK_NB)
            checked.append(dst)
        return replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    monkeypatch.setattr(os, "replace", check_replace)
    assert record.write(("second",))
    assert checked == [path.name]
    assert json.loads(path.read_text())["views"] == ["second"]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux record names and ownership")
def test_stream_file_collision_and_unowned_replacement(linux_stream_record, tmp_path):
    record = linux_stream_record
    original = Path(record.path)
    other = _net.StreamFile(record.server, _net._stream_scope())
    try:
        assert other.path == record.path
        assert other.write(("other",))
        assert other.path != record.path
        assert json.loads(original.read_text())["views"] == []
        assert json.loads(Path(other.path).read_text())["views"] == ["other"]
    finally:
        other.remove()
    assert not Path(other.path).exists()
    assert original.exists()

    replacement = tmp_path / "replacement"
    replacement.write_text("other owner's file")
    replacement.replace(original)
    assert not record.write(("update",))
    record.remove()
    assert original.read_text() == "other owner's file"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux owner locks and fork")
def test_stream_file_fork_child_releases_the_descriptor(linux_stream_record):
    import errno
    import fcntl
    import signal

    record = linux_stream_record
    path = Path(record.path)
    with record._lock:
        fd = record._fd
        assert fd is not None
        pid = os.fork()
        if pid == 0:
            signal.alarm(5)
            code = 1
            try:
                record.remove()
                if not record.write(("fork child",)):
                    try:
                        os.fstat(fd)
                    except OSError as e:
                        code = int(e.errno != errno.EBADF)
            finally:
                os._exit(code)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
    with path.open("r+b") as current:
        with pytest.raises(BlockingIOError):
            fcntl.flock(current, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert json.loads(path.read_text())["views"] == []
    record.remove()
    assert not path.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux network namespace identity")
def test_stream_file_without_network_identity_leaves_serve_working(mode, tmp_path, monkeypatch):
    monkeypatch.setenv("CALIPER_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(_net, "_stream_scope", lambda: None)
    with caliper.serve() as server:
        assert not server.closed and server.url.startswith("http://127.0.0.1:")
        assert not list((tmp_path / "streams").glob("*.json"))


def test_stream_file_failure_leaves_serve_working(mode, tmp_path, monkeypatch):
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    monkeypatch.setenv("CALIPER_DATA_DIR", str(blocked))      # streams/ cannot be made under a file
    s = caliper.serve()
    try:
        assert not s.closed and s.url.startswith("http://127.0.0.1:")
    finally:
        s.close()


# ---------------------------------------------------------------------------
# the upgrade and the handshake
# ---------------------------------------------------------------------------
def _upgrade(server, path=None, host=None, origin=None):
    h = dict(UPGRADE, Host=host or f"127.0.0.1:{server.port}")
    if origin is not None:
        h["Origin"] = origin
    return _http(server.port, path or f"/v3/stream?token={server.token}", h)[0]


def test_upgrade_accepted_from_loopback_origins(server):
    assert _upgrade(server) == 101
    assert _upgrade(server, host=f"localhost:{server.port}") == 101
    assert _upgrade(server, host=f"LOCALHOST:{server.port}") == 101
    for origin in ("null", f"http://127.0.0.1:{server.port}", "http://127.0.0.1:8888",
                   "http://localhost:8888", "https://localhost", "http://[::1]:8888",
                   "vscode-webview://1abc2def"):
        assert _upgrade(server, origin=origin) == 101, origin


def test_jupyterlab_origin(server):
    """A WebSocket from a JupyterLab page carries its page's origin."""
    async def go():
        async with Client(server, origin="http://127.0.0.1:8888") as c:
            assert c.welcome.role == "producer"
    run(go())


@pytest.mark.parametrize("path", ["/v3/stream", "/v3/stream?token=", "/v3/stream?token=wrong",
                                  "/v3/stream?tok=x"])
def test_bad_token_403(server, path):
    assert _upgrade(server, path=path) == 403


def test_token_compared_whole(server):
    assert _upgrade(server, path=f"/v3/stream?token={server.token[:-1]}") == 403
    assert _upgrade(server, path=f"/v3/stream?token={server.token}x") == 403


@pytest.mark.parametrize("host", ["evil.example", "127.0.0.1", "127.0.0.1:1", "localhost",
                                  "attacker.test:{port}", "0.0.0.0:{port}"])
def test_bad_host_403(server, host):
    assert _upgrade(server, host=host.format(port=server.port)) == 403


@pytest.mark.parametrize("origin", ["https://evil.example", "http://127.0.0.1.evil.example",
                                    "http://localhost:8888/path", "http://user@localhost",
                                    "file://", "vscode-webview://", ""])
def test_bad_origin_403(server, origin):
    assert _upgrade(server, origin=origin) == 403


def test_other_paths_404(server):
    h = {"Host": f"127.0.0.1:{server.port}"}
    assert _http(server.port, "/v3/other", h)[0] == 404
    assert _http(server.port, "/../etc/passwd", h)[0] == 404


@pytest.mark.parametrize("method", ["POST", "HEAD", "PUT", "OPTIONS"])
def test_only_get(server, method):
    h = {"Host": f"127.0.0.1:{server.port}", "Content-Length": "0"}
    st, hdrs, _ = _http(server.port, "/", h, method)
    assert st == 405 and hdrs["allow"] == "GET"


def test_producer_refused_4002(server):
    async def go():
        async with connect(server.stream_url, max_size=None, open_timeout=None,
                           close_timeout=None, ping_interval=None) as ws:
            await ws.send(w.encode(w.Hello("producer", session={
                "id": "clp-1-abc", "script": "x", "pid": 1, "start_unix_ms": 1})))
            m = w.decode(await ws.recv())
            assert isinstance(m, w.Error) and m.fatal
            with pytest.raises(ConnectionClosed):
                await ws.recv()
            return ws.close_code
    assert run(go()) == w.CLOSE_ROLE_REFUSED


def test_wrong_major_4001(server):
    async def go():
        async with connect(server.stream_url, max_size=None, open_timeout=None,
                           close_timeout=None, ping_interval=None) as ws:
            b = bytearray(w.encode(w.Hello("viewer")))
            b[4] = 4
            await ws.send(bytes(b))
            with pytest.raises(ConnectionClosed):
                await ws.recv()
            return ws.close_code
    assert run(go()) == w.CLOSE_UNSUPPORTED_MAJOR


def test_text_message_1003(server):
    async def go():
        async with Client(server) as c:
            await c.ws.send("hello")
            with pytest.raises(ConnectionClosed):
                while True:
                    await c.ws.recv()
            return c.ws.close_code
    assert run(go()) == w.CLOSE_UNSUPPORTED_DATA


def test_first_message_must_be_hello(server):
    async def go():
        async with connect(server.stream_url, max_size=None, open_timeout=None,
                           close_timeout=None, ping_interval=None) as ws:
            await ws.send(w.encode(w.Ping(1)))
            with pytest.raises(ConnectionClosed):
                while True:
                    await ws.recv()
            return ws.close_code
    assert run(go()) == w.CLOSE_PROTOCOL_ERROR


def test_handshake_timeout_4003(mode, monkeypatch):
    monkeypatch.setattr(w, "HANDSHAKE_TIMEOUT_MS", 300)
    server = caliper.serve()

    async def go():
        async with connect(server.stream_url, max_size=None, open_timeout=None,
                           close_timeout=None, ping_interval=None) as ws:
            with pytest.raises(ConnectionClosed):
                await ws.recv()
            return ws.close_code, ws.close_reason
    try:
        assert run(go()) == (w.CLOSE_HANDSHAKE_TIMEOUT, "The peer did not complete the handshake.")
    finally:
        server.close()


@pytest.mark.parametrize("wrong_nonce", [False, True], ids=["no-reply", "wrong-nonce"])
def test_only_matching_pong_keeps_the_connection(mode, monkeypatch, wrong_nonce):
    monkeypatch.setattr(w, "PING_INTERVAL_MS", 1000)
    monkeypatch.setattr(w, "PONG_TIMEOUT_MS", 3000)
    server = caliper.serve()

    async def go():
        async with Client(server, answer_ping=False) as c:
            first = await c.expect(w.Ping)
            await c.send(w.Pong(first.nonce))
            second = await c.expect(w.Ping)
            assert second.nonce != first.nonce
            if wrong_nonce:
                await c.send(w.Pong(first.nonce))
            with pytest.raises(ConnectionClosed):
                await c.expect(w.Ping)
            return c.ws.close_code, c.ws.close_reason
    try:
        assert run(go()) == (w.CLOSE_IDLE_TIMEOUT, "The peer did not answer the ping.")
    finally:
        server.close()


def test_handshake_sessions_views_ping(server):
    async def go():
        async with Client(server) as c:
            assert c.welcome.session["id"] == server.session
            assert w.CAP_EVENTS in c.welcome.capabilities
            ss = await c.expect(w.Sessions)
            assert [s["id"] for s in ss.sessions] == [server.session]
            assert ss.sessions[0]["state"] == "live"
            v = await c.expect(w.Views)
            assert v.session == server.session
            await c.send(w.Ping(77))
            assert (await c.expect(w.Pong)).nonce == 77
            await c.send(w.Attach("clp-0-nope"))
            err = await c.expect(w.Error)
            assert err.code == w.ERR_UNKNOWN_SESSION
            await c.send(w.Attach(None))
            # The VIEWS of the detachment, and not a list that the server sent before it.
            v = await c.expect(w.Views, pred=lambda m: m.session is None)
            assert v.views == []
            assert not server.transport.attached()
    run(go())


# ---------------------------------------------------------------------------
# static files
# ---------------------------------------------------------------------------
def test_viewer_page_without_assets(mode, monkeypatch, tmp_path):
    monkeypatch.setenv("CALIPER_WEB_DIR", str(tmp_path))            # an empty folder
    with caliper.serve() as server:
        st, h, body = _http(server.port, "/", {"Host": f"127.0.0.1:{server.port}"})
        assert st == 200 and h["content-type"].startswith("text/html")
        assert b"not built" in body and h["cache-control"] == "no-store"
        assert _http(server.port, "/caliper-view.js", {"Host": f"127.0.0.1:{server.port}"})[0] == 404


def test_static_files_from_assets(mode, monkeypatch, tmp_path):
    files = {"index.html": b"<!doctype html><p>page", "caliper-view.js": b"export {}",
             "views.wasm": b"\0asm\1\0\0\0", "fonts/a.woff2": b"wOF2"}
    for name, body in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(body)
    (tmp_path / ".hidden").write_bytes(b"secret")
    monkeypatch.setenv("CALIPER_WEB_DIR", str(tmp_path))
    types_ = {"html": "text/html; charset=utf-8", "js": "text/javascript; charset=utf-8",
              "wasm": "application/wasm", "woff2": "font/woff2"}
    with caliper.serve() as server:
        host = {"Host": f"127.0.0.1:{server.port}"}
        for path, name in [("/", "index.html"), ("/?token=x", "index.html"),
                           ("/caliper-view.js", "caliper-view.js"), ("/views.wasm", "views.wasm"),
                           ("/fonts/a.woff2", "fonts/a.woff2")]:
            st, h, body = _http(server.port, path, host)
            assert st == 200 and body == files[name], path
            assert h["content-type"] == types_[name.rsplit(".", 1)[1]]
            assert h["cache-control"] == "no-store"
            assert "access-control-allow-origin" not in h
        st, h, _ = _http(server.port, "/views.wasm", dict(host, Origin="http://127.0.0.1:8888"))
        assert st == 200 and h["access-control-allow-origin"] == "http://127.0.0.1:8888"
        assert h["vary"] == "Origin"
        st, h, _ = _http(server.port, "/views.wasm", dict(host, Origin="https://evil.example"))
        assert st == 200 and "access-control-allow-origin" not in h
        assert _http(server.port, "/missing.js", host)[0] == 404
        assert _http(server.port, "/.hidden", host)[0] == 404
        assert _http(server.port, "/../x", host)[0] == 404
        assert _http(server.port, "/", {"Host": "evil.example"})[0] == 403


# ---------------------------------------------------------------------------
# the message flow of each kind
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
def test_heatmap_pooled_to_budget(server, device):
    W = torch.randn(700, 1000, device=device)
    show = lambda: caliper.show(W, name="w", rate=0)  # noqa: E731

    async def go():
        async with Client(server) as c:
            r = await c.subscribe(1, "w", pump=show)
            assert r.data_view == {"source": "data", "index": {}, "reduce": {},
                                   "budget": {"max_extent": 512, "pool": "mean"}}
            s = await c.expect(w.Snapshot, pump=show)
            a = s.data.array()
            assert s.kind == w.Kind.HEATMAP and a.shape == (512, 512) and a.dtype == np.float32
            ref = F.adaptive_avg_pool2d(W.cpu()[None, None], (512, 512))[0, 0].numpy()
            assert np.allclose(a, ref, atol=1e-5)
            assert s.axes == [{"dim": "row", "start": 0, "step": 1, "count": 700, "size": 512},
                              {"dim": "col", "start": 0, "step": 1, "count": 1000, "size": 512}]
            lo, hi = s.stats                     # the whole tensor's range (docs/python/caliper-lib-api.md)
            full = [pytest.approx(W.min().cpu().item()), pytest.approx(W.max().cpu().item())]
            assert [lo, hi] == full
            assert s.flags == w.SNAP_AUTO_VMIN | w.SNAP_AUTO_VMAX and s.data_view == r.data_view
            # a new budget through VIEW_REQUEST
            await c.send(w.ViewRequest(9, 1, "w", {"budget": {"max_extent": 100, "pool": "max"}}))
            rr = await c.expect(w.ViewReply, pred=lambda m: m.request_id == 9, pump=show)
            assert rr.data_view["budget"] == {"max_extent": 100, "pool": "max"}
            s = await c.expect(w.Snapshot, pump=show, pred=lambda m: m.data.shape == (100, 100))
            ref = F.adaptive_max_pool2d(W.cpu()[None, None], (100, 100))[0, 0].numpy()
            assert np.array_equal(s.data.array(), ref)
            assert s.stats == full
            # a zoom keeps the colour range of the whole tensor, as the engine's slow path does
            await c.send(w.ViewRequest(10, 1, "w", {"index": {"row": [100, 200], "col": [0, 400, 4]}}))
            rr = await c.expect(w.ViewReply, pred=lambda m: m.request_id == 10, pump=show)
            s = await c.expect(w.Snapshot, pump=show, pred=lambda m: m.data_view == rr.data_view)
            assert np.array_equal(s.data.array(), W.cpu().numpy()[100:200, 0:400:4])
            assert s.stats == full
    run(go())


@pytest.mark.parametrize("device", DEVICES)
def test_mosaic_range_leaves_out_the_padding(server, device):
    x = torch.rand(10, 6, 5, device=device) + 2.0          # 10 channels: a 4x3 mosaic, 2 cells NaN
    show = lambda: caliper.show(x, name="mosaic", rate=0)  # noqa: E731

    async def go():
        async with Client(server) as c:
            await c.subscribe(1, "mosaic", pump=show)
            s = await c.expect(w.Snapshot, pump=show)
            a = s.data.array()
            assert np.isnan(a).any() and a.shape == (18, 20)
            assert s.stats == pytest.approx([float(np.nanmin(a)), float(np.nanmax(a))])
    run(go())


@pytest.mark.parametrize("device", DEVICES)
def test_image(server, device):
    img = torch.rand(3, 600, 300, device=device)
    show = lambda: caliper.show(img, name="img", rate=0)  # noqa: E731

    async def go():
        async with Client(server) as c:
            r = await c.subscribe(1, "img", pump=show)
            assert r.data_view["budget"] == {"max_extent": 512}
            s = await c.expect(w.Snapshot, pump=show)
            a = s.data.array()
            assert s.kind == w.Kind.IMAGE and a.shape == (512, 300, 4) and a.dtype == np.uint8
            assert (a[..., 3] == 255).all()
    run(go())


@pytest.mark.parametrize("device", DEVICES)
def test_points_sampled_with_their_labels(server, device):
    n = 250_000
    z = torch.randn(n, 3, device=device)
    labels = (torch.arange(n, device=device) % 7).float()
    pts = lambda: caliper.points(z, labels, name="emb", classes=7, rate=0)  # noqa: E731

    async def go():
        async with Client(server) as c:
            r = await c.subscribe(1, "emb", pump=pts)
            assert r.data_view["budget"] == {"max_points": 100_000}
            s = await c.expect(w.Snapshot, pump=pts)
            d, aux = s.data.array(), s.aux.array()
            assert d.shape == (100_000, 3) and aux.shape == (100_000,)
            rows = np.arange(100_000, dtype=np.int64) * n // 100_000
            assert np.array_equal(d, z.cpu().numpy()[rows])
            assert np.array_equal(aux, (rows % 7).astype(np.float32))      # same rows
            assert s.points_dims == 3 and s.label_count == 7
            assert s.stats[2] == pytest.approx(d[:, 0].min()) and s.stats[7] == pytest.approx(d[:, 2].max())
            # the stride sample is stable while N does not change
            s2 = await c.expect(w.Snapshot, pump=pts, pred=lambda m: m.seq > s.seq)
            assert np.array_equal(s2.data.array(), d)
            await c.send(w.ViewRequest(5, 1, "emb", {"budget": {"max_points": 1000}}))
            await c.expect(w.ViewReply, pred=lambda m: m.request_id == 5, pump=pts)
            s3 = await c.expect(w.Snapshot, pump=pts, pred=lambda m: m.data.shape[0] == 1000)
            assert s3.axes == [{"dim": "point", "start": 0, "step": 1, "count": n, "size": 1000}]
    run(go())


@pytest.mark.parametrize("device", DEVICES)
def test_points_2d_compact(server, device):
    z = torch.randn(500, 2, device=device)
    pts = lambda: caliper.points(z, name="p2", rate=0)  # noqa: E731

    async def go():
        async with Client(server) as c:
            await c.subscribe(1, "p2", pump=pts)
            s = await c.expect(w.Snapshot, pump=pts)
            assert s.data.array().shape == (500, 2) and s.aux is None and s.points_dims == 2
            assert np.array_equal(s.data.array(), z.cpu().numpy())
    run(go())


@pytest.mark.parametrize("device", DEVICES)
def test_histogram(server, device):
    x = torch.randn(10_000, device=device)
    hist = lambda: caliper.histogram(x, name="h", bins=32, rate=0)  # noqa: E731

    async def go():
        async with Client(server) as c:
            await c.subscribe(1, "h", pump=hist)
            s = await c.expect(w.Snapshot, pump=hist)
            a = s.data.array()
            assert s.kind == w.Kind.HISTOGRAM and a.shape == (32,) and a.sum() == 10_000
            assert s.stats[0] == pytest.approx(x.min().cpu().item())
            assert s.axes == []
    run(go())


@pytest.mark.parametrize("device", DEVICES)
def test_series_backfill_for_a_late_subscriber(server, device):
    # values appended before any viewer connected are retained
    for i in range(3000):
        caliper.series(float(i), name="loss")
    vals = torch.arange(3000, 5000, dtype=torch.float32, device=device)
    for v in vals:
        caliper.series(v, name="loss")                    # 0-d device tensors
    caliper.series(vals[:5], name="loss")                  # one call, five values

    async def go():
        async with Client(server) as c:
            await c.expect(w.Views)
            caliper.flush()                                # the last gathered chunk
            r = await c.subscribe(1, "loss")
            assert r.data_view == {"budget": {"max_backfill": _net.SERIES_RETAIN}}
            got = []
            while sum(len(x) for x in got) < 5005:
                m = await c.expect(w.Series)
                assert m.start == sum(len(x) for x in got) and m.view == "loss"
                got.append(m.values.array().copy())
            allv = np.concatenate(got)
            expect = np.concatenate([np.arange(5000), np.arange(3000, 3005)]).astype(np.float32)
            assert np.array_equal(allv, expect) and m.total == 5005
            # then deltas: new values follow at the next index
            caliper.series(42.0, name="loss")
            m = await c.expect(w.Series)
            assert m.start == 5005 and m.values.array().tolist() == [42.0]
            # a second subscriber with a limited backfill
            await c.send(w.Subscribe(2, "loss", 2, None, {"budget": {"max_backfill": 10}}))
            m = await c.expect(w.Series, pred=lambda m: m.sub == 2)
            assert m.start == 5006 - 10 and len(m.values.array()) == 10
    run(go())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_series_with_cuda_default(server, device):
    # A series chunk is host memory, whatever the caller's default device is.
    vals = torch.arange(8, dtype=torch.float32, device=device)
    with torch.device("cuda:0"):
        for v in vals[:4]:
            caliper.series(v, name="loss")                # 0-d tensors
        caliper.series(vals[4:], name="loss")             # one call, four values
        caliper.series([8.0, 9.0], name="loss")           # a list becomes a tensor on the default device

    async def go():
        async with Client(server) as c:
            await c.expect(w.Views)
            with torch.device("cuda:0"):
                caliper.flush()
            await c.subscribe(1, "loss")
            got = []
            while sum(len(x) for x in got) < 10:
                m = await c.expect(w.Series)
                assert m.start == sum(len(x) for x in got) and m.view == "loss"
                got.append(m.values.array().copy())
            assert np.concatenate(got).tolist() == list(range(10))
    run(go())


@pytest.mark.parametrize("device", DEVICES)
def test_flush_sends_the_last_series_values_before_the_next_tick(server, device):
    # A loop appends a 0-d tensor at every step, and the values of the steps
    # since the last tick wait to be gathered. caliper.flush() right after the
    # loop, before the next tick is due, sends them without another call.
    vals = torch.arange(200, dtype=torch.float32, device=device)

    async def go():
        async with Client(server) as c:
            caliper.series(vals[0], name="share")
            await c.subscribe(1, "share")
            for v in vals[1:]:
                caliper.series(v, name="share")
            caliper.flush()
            got = []
            while sum(len(x) for x in got) < 200:
                m = await c.expect(w.Series)
                assert m.start == sum(len(x) for x in got)
                got.append(m.values.array().copy())
            assert np.array_equal(np.concatenate(got), np.arange(200, dtype=np.float32))
    run(go())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("inside_tick", [False, True])
def test_cuda_series_copy_records_completion_on_its_stream(inside_tick):
    from caliper._net_ring import NetRing

    ring = NetRing()
    ring.tap("loss", 0.0)
    series = ring.series["loss"]
    tick = ring._open_tick(time.perf_counter()) if inside_tick else None
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        values = torch.arange(9, device=device, dtype=torch.float32)
        ring._move(series, values, 9, device, [], tick)
    if tick is not None:
        ring._close_tick()
    chunk = series.q[-1]
    assert chunk.event is not None
    chunk.event.synchronize()
    assert chunk.ready()
    assert chunk.buf[:9].tolist() == list(range(9))


# ---------------------------------------------------------------------------
# requests that fail
# ---------------------------------------------------------------------------
def test_bad_requests(server):
    W = torch.randn(32, 32)
    show = lambda: caliper.show(W, name="w", rate=0)  # noqa: E731

    async def go():
        async with Client(server) as c:
            await c.expect(w.Views)
            await c.send(w.Subscribe(1, "nope", 1))
            r = await c.expect(w.ViewReply)
            assert r.error["code"] == w.ERR_UNKNOWN_VIEW
            await c.subscribe(2, "w", pump=show)
            for req in ({"index": {"row": [4, 0]}}, {"reduce": {"row": "mean"}},
                        {"source": "other"}, {"budget": {"max_extent": 0}}, {"tile": "row"}):
                await c.send(w.ViewRequest(7, 2, "w", req))
                r = await c.expect(w.ViewReply, pred=lambda m: m.request_id == 7)
                assert r.error["code"] == w.ERR_BAD_DATA_VIEW, req
            await c.send(w.ViewRequest(8, 99, "w", {}))
            r = await c.expect(w.ViewReply, pred=lambda m: m.request_id == 8)
            assert r.error["code"] == w.ERR_UNKNOWN_SUBSCRIPTION
            await c.send(w.Subscribe(3, "w", 3, None, {"index": {"row": 1}}))
            r = await c.expect(w.ViewReply, pred=lambda m: m.request_id == 3)
            assert r.error["code"] == w.ERR_BAD_DATA_VIEW
            # the subscription that failed does not exist; the good one still delivers
            s = await c.expect(w.Snapshot, pump=show)
            assert s.sub == 2
    run(go())


def test_remove_ends_subscriptions(server):
    W = torch.randn(16, 16)
    show = lambda: caliper.show(W, name="gone", rate=0)  # noqa: E731

    async def go():
        async with Client(server) as c:
            await c.subscribe(1, "gone", pump=show)
            await c.expect(w.Snapshot, pump=show)
            caliper.remove("gone")
            # Only a list after the snapshot can confirm removal. The inbox can
            # still hold the empty list from the initial attachment.
            while True:
                v = await c.recv()
                if isinstance(v, w.Views) and all(x["name"] != "gone" for x in v.views):
                    break
            assert v.session == server.session
            assert server.stats()["connections"][0]["subscriptions"] == 0
    run(go())


# ---------------------------------------------------------------------------
# flow control
# ---------------------------------------------------------------------------
def _rss_now_mb() -> float:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True,
                         text=True).stdout
    return int(out.strip()) / 1024


def _memory_now_mb():
    """The RSS and the physical footprint in MB, sampled together."""
    from footprint import footprint_mb
    return _rss_now_mb(), footprint_mb()


def _storage_check(server, monkeypatch):
    """Track the snapshots that the producer retains across training passes."""
    from caliper._net_ring import STAGE_SETS

    retained = _net.Retained
    live = weakref.WeakValueDictionary()

    def record(*args, **kwargs):
        item = retained(*args, **kwargs)
        live[id(item)] = item
        return item

    monkeypatch.setattr(_net, "Retained", record)

    def check(*names):
        gc.collect()
        with server.ring.lock:
            expected = set()
            for name in names:
                view = server.ring.views[name]
                group, = view.groups.values()
                assert set(view.retained) == {group.key}
                latest = view.retained[group.key]
                assert latest.seq == view.seq
                expected.add(id(latest))
                assert 0 < len(group.stages) <= STAGE_SETS
                assert not any(stage.busy for stage in group.stages)
            assert set(live) == expected
        # Keep the process samples for diagnosis. Allocation and reuse vary by host.
        print("RSS and physical footprint (MB)", _memory_now_mb())

    return check


async def _training_pass(train, *args):
    """Join the worker before the reader can close its subscriptions."""
    stopped = threading.Event()
    worker = asyncio.create_task(asyncio.to_thread(train, stopped, *args))
    try:
        await asyncio.shield(worker)
    finally:
        stopped.set()
        await worker


@pytest.mark.parametrize("device", DEVICES)
def test_slow_viewer_latest_wins(server, device, cadence, monkeypatch):
    """The writer can block while training continues. Only the latest offer waits."""
    W = torch.randn(1024, 1024, device=device)
    check = _storage_check(server, monkeypatch)

    def show():
        with server.ring.immediate_publish():
            assert caliper.show(W, name="big", rate=0)
        cadence()

    def train(stopped, pulse=None):
        for row in W:
            if stopped.is_set():
                return
            row.add_(1e-3)
            show()
            if pulse is not None:
                pulse()

    async def go():
        async with Client(server, max_queue=1) as c:
            caliper.show(W, name="big", rate=0)
            await subscribe_and_join(server, c, monkeypatch, 1, "big",
                                     data_view={"budget": {"max_extent": 1024}}, max_rate=240)
            show()
            latest = await c.expect(w.Snapshot)
            received = 1

            async def receive_snapshot():
                nonlocal received, latest
                while True:
                    msg = await c.recv()
                    if isinstance(msg, w.Snapshot):
                        assert msg.seq > latest.seq
                        latest = msg
                        received += 1
                        return

            async def drain():
                while True:
                    await receive_snapshot()

            async with asyncio.TaskGroup() as tasks:
                reader = tasks.create_task(drain())
                await _training_pass(train)
                reader.cancel()

            loop = asyncio.get_running_loop()

            def pulse():
                # A viewer can still send while its receive queue is full.
                asyncio.run_coroutine_threadsafe(c.send(w.Ping(0)), loop).result()

            c.ws.transport.pause_reading()
            try:
                await _wait_for_stall(server, show, replacements=1)
                initial, = server.stats()["connections"]
                check("big")
                for passes in (1, 2):
                    for _ in range(passes):
                        await _training_pass(train, pulse)
                    await _wait_for_stall(server, show, replacements=1)
                    check("big")
                stats = server.stats()
                stalled, = stats["connections"]
                assert stalled["superseded"] > initial["superseded"]
                # Account for every publication. The kernel can accept more
                # data even after the first write that blocks.
                sent = stalled["snapshots_sent"]
                pending = stats["producer"]["published"] - sent - stalled["superseded"]
                assert pending in (0, 1)
                seq_last = stats["views"]["big"]["seq"]
            finally:
                c.ws.transport.resume_reading()
            # Read the writes already in flight. No stale snapshot can
            # precede the latest one after these writes.
            while received < sent:
                await receive_snapshot()
            if pending:
                await receive_snapshot()
            assert latest.view == "big" and latest.seq == seq_last
    run(go())


def test_series_coalesced_never_dropped(server):
    async def go():
        async with Client(server) as c:
            caliper.series(0.0, name="s")
            start = time.monotonic()
            await c.subscribe(1, "s", max_rate=5)       # at most 5 messages a second
            n = 20_000
            for i in range(1, n):
                caliper.series(float(i), name="s")
            got = []
            while sum(len(x) for x in got) < n:
                m = await c.expect(w.Series)
                got.append(m.values.array().copy())
            elapsed = time.monotonic() - start
            assert np.array_equal(np.concatenate(got), np.arange(n, dtype=np.float32))
            # Coalesced: max_rate=5 lets at most one message go every 0.2 s, and every message
            # counted here went out after the subscription and arrived before the end.
            assert len(got) <= 1 + 5 * elapsed, (len(got), elapsed)
    run(go())


def test_two_viewers_share_a_group(server):
    W = torch.randn(64, 64)
    show = lambda: caliper.show(W, name="w", rate=0)  # noqa: E731

    async def go():
        async with Client(server) as a, Client(server) as b:
            await a.subscribe(1, "w", pump=show)
            await b.subscribe(5, "w", pump=show)
            sa = await a.expect(w.Snapshot, pump=show)
            sb = await b.expect(w.Snapshot, pump=show)
            assert (sa.sub, sb.sub) == (1, 5)
            assert server.stats()["views"]["w"]["groups"] == 1
    run(go())


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------
def test_events_reach_python(server):
    seen, threads = [], []
    delivered = threading.Event()

    @server.on_event
    def handler(ev):
        seen.append(ev)
        threads.append(threading.current_thread().name)
        if len(seen) == 2:
            delivered.set()

    async def go():
        async with Client(server) as c:
            await c.expect(w.Views)
            await c.send(w.Event("w", "select", {"rows": [1, 5], "cols": [0, 3]}, sub=1, seq=4))
            await c.send(w.Event("w", "pick", {"row": 2, "col": 1, "value": 0.5}))
            await c.send(w.Ping(1))
            await c.expect(w.Pong)
    run(go())
    delivered.wait()
    assert len(seen) == 2
    assert [e["type"] for e in seen] == ["select", "pick"]
    assert seen[0]["detail"] == {"rows": [1, 5], "cols": [0, 3]} and seen[0]["seq"] == 4
    assert set(threads) == {"caliper.events"}
    evs = server.events()
    assert [e["type"] for e in evs] == ["select", "pick"] and server.events() == []
    assert server.remove_event_handler(handler)


def test_event_handler_errors_do_not_stop_delivery(server):
    got = []
    delivered = threading.Event()
    server.on_event(lambda ev: 1 / 0)

    @server.on_event
    def record(ev):
        got.append(ev)
        if len(got) == 3:
            delivered.set()

    async def go():
        async with Client(server) as c:
            await c.expect(w.Views)
            for i in range(3):
                await c.send(w.Event("v", "hover", {"row": i, "col": 0}))
            await c.send(w.Ping(1))
            await c.expect(w.Pong)
    with pytest.warns(RuntimeWarning):
        run(go())
        delivered.wait()
        assert len(got) == 3


@pytest.fixture
def viewer_closed(server, monkeypatch):
    closed = threading.Event()
    close = _net.Link.close

    def record_close(link):
        close(link)
        if link.p is server.producer:
            closed.set()

    monkeypatch.setattr(_net.Link, "close", record_close)
    return closed


def test_event_queue_is_bounded(server, viewer_closed):
    async def go():
        async with Client(server) as c:
            await c.expect(w.Views)
            for i in range(w.MAX_QUEUED_EVENTS + 50):
                await c.send(w.Event("v", "hover", {"step": i}))
            await c.send(w.Ping(1))
            await c.expect(w.Pong)
    run(go())
    viewer_closed.wait()
    assert server.counters["connections"] == 1 and not server.producer.links
    evs = server.events()
    assert len(evs) == w.MAX_QUEUED_EVENTS and evs[-1]["detail"] == {"step": w.MAX_QUEUED_EVENTS + 49}


# ---------------------------------------------------------------------------
# shutdown
# ---------------------------------------------------------------------------
def test_close_with_a_viewer_connected(mode):
    server = caliper.serve()
    port = server.port
    W = torch.randn(32, 32)
    show = lambda: caliper.show(W, name="w", rate=0)  # noqa: E731

    async def go():
        async with Client(server) as c:
            await c.subscribe(1, "w", pump=show)
            await asyncio.get_running_loop().run_in_executor(None, caliper.close)
            bye = await c.expect(w.Bye)
            assert bye.reason == w.BYE_SHUTDOWN
            with pytest.raises(ConnectionClosed):
                while True:
                    await c.ws.recv()
            return c.ws.close_code
    assert run(go()) == w.CLOSE_GOING_AWAY
    assert server.closed and caliper._server is None
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=None).close()
    server._thread.join()
    assert not any(t.name == "caliper.net" and t.is_alive() for t in threading.enumerate())
    gc.collect()
    assert caliper.show(W, name="w") is False          # no route left


def test_viewer_disconnect_detaches(server, viewer_closed):
    async def go():
        async with Client(server) as c:
            await c.expect(w.Views)
            assert server.transport.attached()
    run(go())
    viewer_closed.wait()
    assert not server.transport.attached()


# ---------------------------------------------------------------------------
# stress: abrupt viewers, shutdown under load, floods, memory
# ---------------------------------------------------------------------------
DEV = "mps" if MPS else "cpu"


async def _write_blocked(server):
    """Check the writer independently of the snapshot rate."""
    if hasattr(server, "nio"):
        def probe():
            # A control frame has no subscription interval. On an existing
            # listener, listen() waits for the sender loop. stats() acquires
            # its lock after that loop has pumped every connection.
            conn, = server.stats()["connections"]
            if not conn["control_frames"]:
                assert server.nio.send(conn["id"], w.encode(w.Pong(0)))
            assert server.nio.listen(server.port) == server.port
            conns = server.stats()["connections"]
            assert conns, "viewer disconnected before shutdown"
            return bool(conns[0]["control_frames"])

        return await asyncio.to_thread(probe)

    async def paused():
        # The transport calls pause_writing when the writer must drain.
        conns = server._listener.conns
        assert conns, "viewer disconnected before shutdown"
        ws, = conns
        return ws.paused

    return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(paused(), server._loop))


async def _wait_for_stall(server, show, replacements):
    """Observe replacement while a socket write is blocked."""
    baseline = None
    while True:
        show()
        if not await _write_blocked(server):
            baseline = None
            continue
        conns = server.stats()["connections"]
        assert conns, "viewer disconnected during the stall"
        count = conns[0].get("superseded", 0)
        if baseline is None:
            baseline = count
        elif count - baseline >= replacements:
            return


def test_viewer_resets_in_the_middle_of_a_frame(server, monkeypatch):
    producer = server.producer
    join = producer.join
    disconnected = threading.Event()

    def subscribe_and_show(viewer, name, tensor, data_view=None, max_rate=None):
        def record_join(link, sub):
            join(link, sub)
            if sub.view == "big":
                close = link.close

                def record_close():
                    close()
                    disconnected.set()

                monkeypatch.setattr(link, "close", record_close)
            signal.sendall(b"J")

        viewer.send(w.Hello("viewer"))
        assert isinstance(viewer.next(), w.Welcome)
        viewer.expect(lambda m: isinstance(m, w.Views) and m.session == server.session, "attached VIEWS")
        caliper.show(tensor, name=name, rate=0)  # The first call registers the offer.
        viewer.expect(lambda m: isinstance(m, w.Views) and any(
            v["name"] == name and v["sources"] for v in m.views), f"VIEWS with {name}")
        ready, signal = socket.socketpair()
        with ready, signal, monkeypatch.context() as hooks:
            hooks.setattr(producer, "join", record_join)
            viewer.send(w.Subscribe(1, name, 1, max_rate=max_rate, data_view=data_view))
            reply = viewer.expect(lambda m: isinstance(m, w.ViewReply) and m.request_id == 1, "VIEW_REPLY")
            assert reply.error is None
            # VIEW_REPLY can precede the group join. Answer PINGs until the join completes.
            while ready not in select.select([ready, viewer.s], [], [])[0]:
                assert viewer.next() is not None, "closed before the group join"
            assert ready.recv(1) == b"J"
        assert server.ring.snapshot_subscriptions([name])
        with server.ring.immediate_publish():
            assert caliper.show(tensor, name=name, rate=0)

    big = torch.randn(2048, 2048, device=DEV)
    with RawViewer(server) as viewer:
        subscribe_and_show(viewer, "big", big, {"budget": {"max_extent": big.shape[0]}}, max_rate=240.0)
        viewer.reset_mid_snapshot()
        for _ in range(50):
            caliper.show(big, name="big", rate=0)

    disconnected.wait()
    connections = server.stats()["connections"]
    assert not connections

    small = torch.randn(64, 64, device=DEV)
    with RawViewer(server) as viewer:
        subscribe_and_show(viewer, "small", small)
        sn = viewer.expect(lambda m: isinstance(m, w.Snapshot) and m.view == "small" and m.sub == 1,
                           "the small snapshot")
        assert sn.data.array().shape == (64, 64)


def test_shutdown_with_frames_queued(server):
    port = server.port
    W = torch.randn(2048, 2048, device=DEV)
    show = lambda: caliper.show(W, name="big", rate=0)  # noqa: E731

    async def go():
        async with Client(server, max_queue=1) as c:
            await c.subscribe(1, "big", {"budget": {"max_extent": 2048}}, max_rate=240, pump=show)
            await c.expect(w.Snapshot, pump=show)
            c.ws.transport.pause_reading()
            try:
                await _wait_for_stall(server, show, replacements=1)
                # Close must return before the viewer resumes reads.
                await asyncio.to_thread(server.close)
            finally:
                c.ws.transport.resume_reading()
    run(go())
    assert server.closed and caliper._server is None
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=None).close()
    server._thread.join()
    assert not any(t.name == "caliper.net" and t.is_alive() for t in threading.enumerate())


def test_flood_of_control_messages(server, monkeypatch):
    """Training can proceed while a control request waits for processing."""
    W = torch.randn(64, 64, device=DEV)
    requests = range(5_000)
    rows = range(5_000)
    producer = server.producer
    subscribe = _net.Link.subscribe
    event = producer.event
    subscribe_entered = Future()
    release_subscribe = threading.Event()
    event_entered = Future()
    release_event = threading.Event()
    last_event = Future()

    def hold_subscribe(link, msg):
        if link.p is producer and msg.request_id == requests.start:
            # Pause before SUBSCRIBE takes any lock that training needs.
            subscribe_entered.set_result(None)
            release_subscribe.wait()
        subscribe(link, msg)

    def record_event(link, msg):
        if msg.detail == {"row": rows.start, "col": 0}:
            event_entered.set_result(None)
            release_event.wait()
        event(link, msg)
        if msg.detail == {"row": rows[-1], "col": 0}:
            last_event.set_result(None)

    def offer():
        # A flood checks snapshot acceptance independently of tick pacing.
        with caliper.LOCK, server.ring.immediate_publish():
            assert caliper.show(W, name="w", rate=0) is True

    async def go():
        async with Client(server, max_queue=4096) as c:
            caliper.show(W, name="w", rate=0)
            await subscribe_and_join(server, c, monkeypatch, 1, "w")

            async def receive():
                msg = await c.recv()
                assert not isinstance(msg, (w.Error, w.Bye)), msg
                return msg

            async def send_remaining(messages):
                for msg in messages:
                    await c.send(msg)

            async def offer_during_burst(tasks, messages, entered, release):
                try:
                    # Let the first callback enter before the burst can fill the queue.
                    await c.send(next(messages))
                    await asyncio.shield(asyncio.wrap_future(entered))
                    await c.send(next(messages))
                    tasks.create_task(send_remaining(messages))
                    await asyncio.to_thread(offer)
                finally:
                    release.set()

            async def read_subscription_replies():
                # Pending SUBSCRIBEs can fill the native input queue. Read each
                # reply before the EVENT burst so it can use the full queue.
                pending = set(requests)
                while pending:
                    msg = await receive()
                    if isinstance(msg, w.ViewReply):
                        pending.remove(msg.request_id)

            def event_messages():
                for i in rows:
                    yield w.Event("w", "hover", {"row": i, "col": 0})
                yield w.Ping(9)

            pong = asyncio.Event()

            async def read_during_events():
                while True:
                    msg = await receive()
                    if isinstance(msg, w.Pong):
                        assert msg.nonce == 9
                        pong.set()

            with monkeypatch.context() as hooks:
                hooks.setattr(_net.Link, "subscribe", hold_subscribe)
                hooks.setattr(producer, "event", record_event)
                async with asyncio.TaskGroup() as tasks:
                    tasks.create_task(read_subscription_replies())
                    subscriptions = (w.Subscribe(1 + i % 50, "w", i, 30.0) for i in requests)
                    await offer_during_burst(tasks, subscriptions, subscribe_entered, release_subscribe)

                async with asyncio.TaskGroup() as tasks:
                    reader = tasks.create_task(read_during_events())
                    await offer_during_burst(tasks, event_messages(), event_entered, release_event)
                    await pong.wait()
                    # The native sender can answer PING before Python processes the last EVENT.
                    await asyncio.shield(asyncio.wrap_future(last_event))
                    reader.cancel()
                assert [ev["detail"] for ev in server.events()] == [
                    {"row": i, "col": 0} for i in rows[-w.MAX_QUEUED_EVENTS:]
                ]

    run(go())


def test_memory_flat_long_run(server, cadence, monkeypatch):
    W = torch.randn(1024, 1024, device=DEV)
    Z = torch.randn(100_000, 3, device=DEV)
    L = torch.randint(0, 4, (100_000,), device=DEV).float()
    check = _storage_check(server, monkeypatch)
    views = ("w", "z", "loss")

    progress = 0

    def step():
        nonlocal progress
        W[progress % W.shape[0]].add_(1e-3)
        progress += 1
        caliper.show(W, name="w")
        caliper.points(Z, L, name="z", classes=4)
        caliper.series(float(progress), name="loss")
        cadence(wait=False)

    def train(stopped):
        for _ in W:
            if stopped.is_set():
                return
            step()
        # Let the pump finish the last tick even if it remains open.
        with server.ring.immediate_publish():
            pass
        cadence()

    async def go():
        async with Client(server, max_queue=1) as c:
            step()
            for sub, view in enumerate(views, 1):
                await subscribe_and_join(server, c, monkeypatch, sub, view)
            received = {}
            changed = asyncio.Event()

            async def drain():
                while True:
                    msg = await c.recv()
                    if isinstance(msg, w.Snapshot):
                        received[msg.view] = msg.seq
                    elif isinstance(msg, w.Series):
                        received[msg.view] = float(msg.values.array()[-1])
                    changed.set()

            async def train_and_drain():
                previous = server.stats()["views"]
                await _training_pass(train)
                stats = server.stats()["views"]
                for name in ("w", "z"):
                    assert stats[name]["seq"] > previous[name]["seq"]
                expected = {"w": stats["w"]["seq"], "z": stats["z"]["seq"], "loss": progress}
                while received != expected:
                    changed.clear()
                    await changed.wait()
                assert server.stats()["series"]["loss"] == progress
                check("w", "z")

            async with asyncio.TaskGroup() as tasks:
                reader = tasks.create_task(drain())
                await train_and_drain()  # warm-up
                for passes in (1, 2):
                    for _ in range(passes):
                        await train_and_drain()
                reader.cancel()

    run(go())


# ---------------------------------------------------------------------------
# caliper.connect(): the producer's connection to a hub (a fake hub built from
# the codec; the real hub is tested at integration)
# ---------------------------------------------------------------------------
class FakeHub:
    """A hub that accepts producers: WELCOME with an assigned session id
    (the proposal plus "-hub" the first time, the proposal afterwards), then
    records what arrives; tests drive it through call()."""

    def __init__(self, token="hubtoken-0123456789abcdefghij", *, hold_welcome=False):
        self.token = token
        self.hellos, self.msgs, self.closes = [], [], []
        self.msg_connections = []
        self.closed_connections = set()
        self.ws = None
        self.loop = asyncio.new_event_loop()
        self.ready = Future()
        self.changed = asyncio.Event()
        self.welcome_allowed = asyncio.Event()
        if not hold_welcome:
            self.welcome_allowed.set()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        self.ready.result()

    @property
    def url(self):
        return f"ws://127.0.0.1:{self.port}/v3/stream?token={self.token}"

    def _run(self):
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self._start())
        except Exception as exc:
            self.ready.set_exception(exc)
        else:
            self.ready.set_result(None)
            self.loop.run_forever()
        finally:
            self.loop.close()

    async def _start(self):
        from websockets.asyncio.server import serve

        async def handler(ws):
            if ws.request.path != f"/v3/stream?token={self.token}":
                await ws.close(4000)
                return
            hello = w.decode(await ws.recv())
            self.hellos.append(hello)
            self.changed.set()
            connection = len(self.hellos)
            try:
                sid = hello.session["id"]
                if connection == 1:
                    sid += "-hub"
                await self.welcome_allowed.wait()
                await ws.send(w.encode(w.Welcome("hub", [], {"name": "fake-hub", "version": "0"},
                                                 dict(hello.session, id=sid))))
                self.ws = ws
                async for frame in ws:
                    m = w.decode(frame)
                    self.msgs.append(m)
                    self.msg_connections.append(connection)
                    self.changed.set()
                    if type(m) is w.Ping:
                        await ws.send(w.encode(w.Pong(m.nonce)))
            except ConnectionClosed:
                pass
            finally:
                self.closes.append(ws.close_code)
                self.closed_connections.add(connection)
                self.changed.set()

        self.server = await serve(handler, "127.0.0.1", 0, compression=None, max_size=None,
                                  open_timeout=None, close_timeout=None, ping_interval=None)
        self.port = self.server.sockets[0].getsockname()[1]

    def call(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result()

    def send(self, msg):
        async def go():
            await self.ws.send(w.encode(msg))
        self.call(go())

    def drop(self, code=1011):
        async def go():
            await self.ws.close(code)
        self.call(go())

    def wait_hello(self):
        async def receive():
            while not self.hellos:
                self.changed.clear()
                await self.changed.wait()

        self.call(receive())

    def release_welcome(self):
        self.loop.call_soon_threadsafe(self.welcome_allowed.set)

    def wait_for(self, pred, pump=None, *, connection=None):
        async def receive():
            cursor = 0
            while True:
                for i, m in enumerate(self.msgs[cursor:], cursor):
                    if (connection is None or self.msg_connections[i] == connection) and pred(m):
                        return m
                assert connection not in self.closed_connections, (
                    f"hub connection {connection} closed before the expected message"
                )
                cursor = len(self.msgs)
                self.changed.clear()
                await self.changed.wait()

        if pump is None:
            return self.call(receive())

        async def go():
            pending = asyncio.run_coroutine_threadsafe(receive(), self.loop)
            return await _pump_until(asyncio.wrap_future(pending), pump)

        return run(go())

    def wait_closed(self):
        async def receive():
            while not self.closes:
                self.changed.clear()
                await self.changed.wait()

        self.call(receive())

    def close(self):
        async def go():
            self.welcome_allowed.set()
            self.server.close()
            await self.server.wait_closed()
        try:
            self.call(go())
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.t.join()


needs_native = pytest.mark.skipif(not NATIVE, reason="caliper.connect() needs caliper._netio")


@pytest.fixture
def hub(monkeypatch):
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.setenv("CALIPER_NETIO", "1")
    h = FakeHub()
    yield h
    caliper.close()
    h.close()


@needs_native
def test_connect_streams_to_a_hub(hub):
    conn = caliper.connect(hub.url)
    hub.wait_for(lambda m: isinstance(m, w.Views))
    assert conn.connected
    (hello,) = hub.hellos
    assert hello.role == "producer" and hello.session["pid"] == os.getpid()
    assert conn.session == hello.session["id"] + "-hub"              # the hub's assignment
    W = torch.randn(300, 200, device=DEV)
    show = lambda: caliper.show(W, name="w", rate=0)  # noqa: E731
    views = hub.wait_for(lambda m: isinstance(m, w.Views) and any(v["name"] == "w" for v in m.views),
                         pump=show)
    assert views.session == conn.session
    hub.send(w.Subscribe(7, "w", 70))
    reply = hub.wait_for(lambda m: isinstance(m, w.ViewReply) and m.request_id == 70, pump=show)
    assert reply.data_view["budget"]["max_extent"] == 512
    snap = hub.wait_for(lambda m: isinstance(m, w.Snapshot) and m.sub == 7, pump=show)
    assert snap.data.array().shape == (300, 200)
    assert np.allclose(snap.data.array(), W.cpu().numpy())
    for i in range(100):
        caliper.series(float(i), name="loss")
    hub.wait_for(lambda m: isinstance(m, w.Views) and any(v["name"] == "loss" for v in m.views))
    hub.send(w.Subscribe(8, "loss", 80))
    hub.wait_for(lambda m: isinstance(m, w.Series) and m.sub == 8
                 and m.start + len(m.values.array()) >= 100)
    vals = [x for m in hub.msgs if isinstance(m, w.Series) and m.sub == 8
            for x in m.values.array().tolist()]
    assert vals == [float(i) for i in range(100)]                   # the backfill
    s = _net.current_server() or _net._producer
    delivered = threading.Event()
    s.on_event(lambda ev: delivered.set())
    hub.send(w.Event("w", "pick", {"row": 3, "col": 4}, sub=7))
    delivered.wait()
    assert [e["detail"] for e in s.events()] == [{"row": 3, "col": 4}]
    assert caliper._server is None                                  # nothing listens for viewers


@needs_native
def test_connect_reconnects_and_resumes(hub, monkeypatch):
    conn = caliper.connect(hub.url)
    hub.wait_for(lambda m: isinstance(m, w.Views))
    assert conn.connected
    assigned = conn.session
    closed = threading.Event()
    closed_connections = []
    on_control = conn._p._on_control

    def record_close(kind, conn_id, frame):
        on_control(kind, conn_id, frame)
        if kind == "closed":
            closed_connections.append(conn_id)
            if len(closed_connections) == 2:
                closed.set()

    monkeypatch.setattr(conn._p, "_on_control", record_close)
    hub.drop()
    hub.wait_for(lambda m: isinstance(m, w.Views), connection=2)
    assert len(hub.hellos) == 2
    assert hub.hellos[1].session["id"] == assigned                  # proposes the assigned id
    assert conn.connected and conn.stats()["connects"] == 2
    hub.send(w.Bye(w.BYE_REPLACED, "another connection of this session"))
    closed.wait()
    assert conn.state == "replaced"
    # The client's loop sets "replaced" in the iteration that ends it, so no later
    # attempt follows, whatever the back-off: the attempt count stays.
    assert conn.stats()["attempts"] == 2 and len(hub.hellos) == 2


@needs_native
@pytest.mark.parametrize("listener", [False, True])
def test_hub_replacement_releases_pause_only_without_listener(hub, monkeypatch, listener):
    from caliper import _controls

    controls = _controls.Controls()
    monkeypatch.setattr(_controls, "CONTROLS", controls)
    monkeypatch.setattr(caliper, "_CTL", controls)
    connection = caliper.connect(hub.url)
    hub.wait_for(lambda message: isinstance(message, w.Views))
    server = caliper.serve(port=0) if listener else None

    announced = threading.Event()
    publish = controls._publish

    def record_publish(after_data=False):
        publish(after_data)
        if after_data:
            announced.set()

    monkeypatch.setattr(controls, "_publish", record_publish)
    controls.step()
    assert controls.pause()
    with ThreadPoolExecutor(max_workers=1) as executor:
        checkpoint = executor.submit(controls.step)
        try:
            announced.wait()
            assert not checkpoint.done()
            hub.send(w.Bye(w.BYE_REPLACED, "another connection of this session"))
            hub.wait_closed()
            if server is not None:
                with RawViewer(server) as viewer:
                    viewer.send(w.Hello("viewer", [w.CAP_CONTROLS], {"name": "test", "version": "0"}))
                    state = viewer.expect(lambda message: isinstance(message, w.Controls), "run controls")
                    assert state.run["state"] == w.RUN_PAUSED
                    viewer.send(w.Control(1, w.OP_RESUME))
                    result = viewer.expect(lambda message: isinstance(message, w.ControlReply), "resume reply")
                    assert result.request_id == 1 and result.status == w.STATUS_OK
            checkpoint.result()
            assert connection.state == "replaced"
            assert controls.state == w.RUN_RUNNING
        finally:
            controls._release()


@needs_native
def test_connect_never_blocks_training(monkeypatch):
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.setenv("CALIPER_NETIO", "1")
    W = torch.randn(64, 64, device=DEV)

    def training_calls():
        with caliper.LOCK:
            caliper.show(W, name="w")
            caliper.series(1.0, name="s")

    # Reserve a loopback port without a listener. Keep it unavailable throughout
    # both attempts, even if other tests bind ports on this host.
    with socket.socket() as unavailable:
        unavailable.bind(("127.0.0.1", 0))
        port = unavailable.getsockname()[1]
        try:
            conn = caliper.connect(f"ws://127.0.0.1:{port}/v3/stream?token=" + "x" * 32)
            while conn.stats()["attempts"] == 0:
                assert not conn.connected
            training_calls()
            completed = conn.stats()["attempts"]
            while True:
                state = conn.stats()
                assert state["state"] in ("connecting", "waiting") and not state["connected"]
                if state["attempts"] > completed:
                    break
        finally:
            caliper.close()

    hub = FakeHub()
    make_sender = _netio.Server

    async def connect_after_training():
        release = asyncio.Event()

        async def start(connect_upstream, url, identity):
            await release.wait()
            # Use the same lock as the normal caliper.connect call.
            with caliper.LOCK:
                connect_upstream(url, identity)

        class HeldSender:
            def __init__(self, *args, **kwargs):
                self.native = make_sender(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self.native, name)

            def connect_upstream(self, url, identity):
                tasks.create_task(start(self.native.connect_upstream, url, identity))

        async with asyncio.TaskGroup() as tasks:
            try:
                # Hold the start before the native handshake can run its clock.
                with monkeypatch.context() as hooks:
                    hooks.setattr(_netio, "Server", HeldSender)
                    conn = caliper.connect(hub.url)
                await asyncio.to_thread(training_calls)
                state = conn.stats()
                assert state["attempts"] == 0 and not state["connected"]
            finally:
                release.set()
        return conn

    try:
        conn = run(connect_after_training())
        hub.wait_for(lambda m: isinstance(m, w.Views), connection=1)
        assert conn.connected and conn.stats()["attempts"] == 1
    finally:
        try:
            caliper.close()
        finally:
            hub.close()


@needs_native
def test_connect_finds_the_hub(hub, monkeypatch, tmp_path):
    f = tmp_path / "hub.json"
    f.write_text(json.dumps({"pid": 1, "port": hub.port, "token": hub.token, "version": 1,
                             "stream_url": f"ws://127.0.0.1:{hub.port}/v3/stream",
                             "url": f"http://127.0.0.1:{hub.port}/?token={hub.token}"}))
    monkeypatch.setenv("CALIPER_HUB_FILE", str(f))
    monkeypatch.delenv("CALIPER_HUB_URL", raising=False)
    assert _net.hub_file() == str(f)
    assert _net.hub_stream_url() == hub.url
    monkeypatch.setenv("CALIPER_HUB_URL", f"http://localhost:{hub.port}/?token=abcdefghijklmnopqrstuvwx")
    assert _net.hub_stream_url() == f"ws://127.0.0.1:{hub.port}/v3/stream?token=abcdefghijklmnopqrstuvwx"
    assert _net.hub_stream_url(hub.url) == hub.url
    monkeypatch.delenv("CALIPER_HUB_URL")
    conn = caliper.connect()                                        # through the hub file
    hub.wait_for(lambda m: isinstance(m, w.Views))
    assert conn.connected
    monkeypatch.setenv("CALIPER_HUB_FILE", str(tmp_path / "missing.json"))
    with pytest.raises(RuntimeError, match="no hub runs"):
        _net.hub_stream_url()
    with pytest.raises(ValueError):
        _net.hub_stream_url("ws://example.com:7340/v3/stream?token=abc")


@needs_native
def test_serve_and_connect_share_one_producer(hub, monkeypatch):
    conn = caliper.connect(hub.url)
    if sys.platform == "linux":
        scope = _net._stream_scope()
        assert scope is not None
        monkeypatch.setattr(_net, "_stream_scope", lambda: None)
    server = caliper.serve()                                        # starts listening on the same producer
    hub.wait_for(lambda m: isinstance(m, w.Views))
    assert conn.connected and server is _net._producer
    if sys.platform == "linux":
        info = json.loads(Path(server._stream_file.path).read_text())
        assert (info["boot_id"], info["net_ns"]) == scope
    W = torch.randn(64, 64, device=DEV)
    show = lambda: caliper.show(W, name="w", rate=0)  # noqa: E731
    hub.wait_for(lambda m: isinstance(m, w.Views) and any(v["name"] == "w" for v in m.views), pump=show)
    hub.send(w.Subscribe(1, "w", 1))

    async def go():
        async with Client(server) as c:
            await c.subscribe(2, "w", pump=show)
            return await c.expect(w.Snapshot, pump=show)
    local = run(go())
    remote = hub.wait_for(lambda m: isinstance(m, w.Snapshot), pump=show)
    assert local.data.array().shape == remote.data.array().shape == (64, 64)
    assert server.stats()["views"]["w"]["groups"] == 1               # computed once for both
    caliper.close()
    hub.wait_closed()
    assert w.CLOSE_GOING_AWAY in hub.closes
    assert any(isinstance(m, w.Bye) and m.reason == w.BYE_SHUTDOWN for m in hub.msgs)


# ---------------------------------------------------------------------------
# ticks: the views of a step share one event
# ---------------------------------------------------------------------------
async def subscribe_and_join(server, client, monkeypatch, sub_id, name, pump=None, **options):
    """The native sender can send VIEW_REPLY before the pump joins the group."""
    loop = asyncio.get_running_loop()
    joined = asyncio.Event()
    join = server.producer.join

    def record_join(link, sub):
        join(link, sub)
        if sub.sub == sub_id and sub.view == name:
            loop.call_soon_threadsafe(joined.set)

    with monkeypatch.context() as hooks:
        hooks.setattr(server.producer, "join", record_join)
        reply = await client.subscribe(sub_id, name, pump=pump, **options)
        assert reply.error is None
        await joined.wait()


@pytest.fixture
def cadence(server, monkeypatch):
    """Set the time of each call. The pump still publishes real CPU and MPS data."""
    from caliper import _net_native, _net_ring
    from test_ring import _Clock

    ring = server.ring
    published = threading.Condition(ring.lock)
    deliver = server.producer.deliver
    clock = _Clock()
    clock.now = time.perf_counter()

    failures = []
    delivering = False

    def publish(pending):
        nonlocal delivering
        with published:
            delivering = True
        try:
            deliver(pending)
        except Exception as exc:
            failures.append(exc)
            raise
        finally:
            with published:
                delivering = False
                published.notify_all()

    def advance(interval=None, *, wait=True):
        # Only a closed tick has given its stages to the pump.
        if wait and ring.tick is None:
            with published:
                while not failures and (delivering or any(
                    stage.busy for view in ring.views.values()
                    for group in view.groups.values() for stage in group.stages
                )):
                    published.wait()
                if failures:
                    raise failures[0]
        clock.now += ring.tick_interval if interval is None else interval

    with monkeypatch.context() as hooks:
        hooks.setattr(server.producer, "deliver", publish)
        for module in (caliper, _net, _net_ring, _net_native):
            hooks.setattr(module, "time", clock)
        yield advance


@pytest.mark.parametrize("device", DEVICES)
def test_views_share_one_tick(server, device, cadence):
    W = torch.randn(256, 256, device=device)
    Z = torch.randn(2000, 2, device=device)
    loss = torch.zeros((), device=device)
    import caliper._net_ring as R
    events = 0
    if device == "mps":
        real = torch.mps.Event

        class Counted(real):
            def record(self, *a, **k):
                nonlocal events
                events += 1
                return super().record(*a, **k)

    def step():
        W.add_(1e-3)
        cadence(server.ring.tick_interval / 2)
        caliper.show(W, name="w")
        caliper.series(loss + 1, name="loss")
        caliper.points(Z, name="z")

    async def go():
        async with Client(server) as c:
            for i, v in enumerate(("w", "z", "loss")):
                await c.subscribe(i + 1, v, pump=step)
            await c.expect(w.Snapshot, pump=step, pred=lambda m: m.view == "z")
            ring = server.ring
            n0, k0 = ring.counters["taken"], ring.counters["ticks"]
            if device == "mps":
                R._torch().mps.Event = Counted
            try:
                # Offer twice per tick. The second call must respect the same rate.
                for _ in range(2 * int(R.DEFAULT_RATE_HZ)):
                    step()
                if ring.tick is not None:
                    step()
            finally:
                if device == "mps":
                    R._torch().mps.Event = real
            taken, ticks = ring.counters["taken"] - n0, ring.counters["ticks"] - k0
            assert ring.tick is None                    # the last step's tick closed itself
            seq = server.stats()["views"]["w"]["seq"]
            got = await c.expect(w.Snapshot, pred=lambda m: m.view == "w" and m.seq == seq)
            return taken, ticks, got
    taken, ticks, got = run(go())
    # w and z share the ticks (a tick lacks one only when the pump has not yet
    # freed its staging buffers, which a loaded machine can cause), and a tick serves each of
    # the two snapshot views at most once.
    assert ticks >= 10 and ticks <= taken <= 2 * ticks
    # The logical second can include a tick open at the start and a final partial tick.
    assert ticks <= R.DEFAULT_RATE_HZ + 2
    if device == "mps":
        # The tick's close records its one event (the series rides in it), and nothing else in
        # the window records one: a tick that took nothing records none.
        assert events <= ticks


@pytest.mark.parametrize("device", DEVICES)
def test_slower_rates_hold_with_ticks(server, device, cadence):
    """A view called with rate=30 alone, and a subscription with max_rate 20
    beside a view at the session's rate, keep to their rates."""
    A = torch.randn(64, 64, device=device)
    B_ = torch.randn(64, 64, device=device)
    alone = [True]

    def step():
        cadence()
        caliper.show(A, name="a", rate=30)
        if not alone[0]:
            caliper.show(B_, name="b")

    def take(n):
        """Record the group times of n takes and the other view's sequence change."""
        ring = server.ring
        a0, b0 = ring.views["a"].seq, ring.views["b"].seq if "b" in ring.views else 0
        times, last = [], a0
        while len(times) < n:
            step()
            v = ring.views["a"]
            if v.seq != last:
                last = v.seq
                with ring.lock:
                    times.append(max(g.last for g in v.groups.values()))
        b = (ring.views["b"].seq if "b" in ring.views else 0) - b0
        return min(y - x for x, y in zip(times, times[1:])), b

    async def go():
        async with Client(server) as c:
            await c.subscribe(1, "a", pump=step)
            await c.expect(w.Snapshot, pump=step, pred=lambda m: m.view == "a")
            gap_30, _ = take(15)
            alone[0] = False
            await c.subscribe(2, "b", pump=step)
            await c.send(w.Unsubscribe(1))
            await c.subscribe(3, "a", pump=step, max_rate=20)
            await c.expect(w.Snapshot, pump=step, pred=lambda m: m.sub == 3)
            gap_20, b = take(10)
            return gap_30, gap_20, b
    gap_30, gap_20, b = run(go())
    print(f"\nshortest gaps on the ring's times: {gap_30 * 1e3:.2f} ms at rate=30, "
          f"{gap_20 * 1e3:.2f} ms at max_rate=20; b took {b}")
    # The due rule of the ring (caliper/_net_ring.py, _group_due) on the ring's own times: a group
    # takes its next snapshot once its interval has passed, less a slack. Alone, view a opens
    # each tick itself, which allows 1 ms. Beside b at the session's rate, a can join a tick that
    # b holds open, which allows half a tick.
    assert gap_30 >= 1 / 30 - 0.001, gap_30
    assert gap_20 >= 1 / 20 - server.ring.tick_interval / 2, gap_20
    # b at the session's rate takes more snapshots than a at 20 a second meanwhile
    assert b >= 2 * 9, b


@pytest.mark.parametrize("device", DEVICES)
def test_late_view_resumes_after_a_pause(server, device, cadence):
    """A view called after the step's tick has closed is served again after
    the calls pause for longer than a second (an evaluation, say)."""
    A = torch.randn(64, 64, device=device)
    Z = torch.randn(500, 2, device=device)

    def step():
        cadence()
        caliper.show(A, name="first")
        caliper.points(Z, name="late")

    async def go():
        async with Client(server) as c:
            await c.subscribe(1, "first", pump=step)
            await c.subscribe(2, "late", pump=step)
            await c.expect(w.Snapshot, pump=step, pred=lambda m: m.sub == 2)
            ring = server.ring
            import caliper._net_ring as R
            # no view calls until the ring no longer counts the views as called lately
            cadence(R.OFFER_REFRESH_S + ring.tick_interval)
            n0, k0 = ring.views["late"].seq, ring.counters["ticks"]
            while ring.counters["ticks"] - k0 < 30:
                step()
            return ring.views["late"].seq - n0, ring.counters["ticks"] - k0
    late, ticks = run(go())
    assert late >= ticks - 2, (late, ticks)          # the late view is in every tick but the first


@pytest.mark.parametrize("device", DEVICES)
def test_calls_spread_in_a_step_share_a_tick(server, device, cadence, monkeypatch):
    """View calls made far apart in one step (longer than a tick), with a
    series call between them, still share that step's tick."""
    W = torch.randn(64, 64, device=device)
    Z = torch.randn(500, 2, device=device)
    loss = torch.zeros((), device=device)

    def step():
        cadence()
        caliper.show(W, name="w")
        tick = server.ring.tick
        cadence(2 * server.ring.tick_interval)           # more than one tick
        caliper.series(loss + 1, name="loss")
        cadence()
        caliper.points(Z, name="z")
        return tick

    async def go():
        async with Client(server) as c:
            # A subscription in the middle of a step can join z to the next w.
            # Offer all three views first. Start the next step after all joins.
            step()
            for i, v in enumerate(("w", "z", "loss")):
                await subscribe_and_join(server, c, monkeypatch, i + 1, v)
            step()
            await c.expect(w.Snapshot, pred=lambda m: m.view == "z")
            await c.expect(w.Series, pred=lambda m: m.sub == 3)
            ring = server.ring
            n0, k0 = ring.counters["taken"], ring.counters["ticks"]
            for _ in range(30):
                tick = step()
                assert tick is not None and ring.tick is None
                assert [p.view for p in tick.pending] == ["w", "z"]
                assert ring.series["loss"] in tick.served
            return ring.counters["taken"] - n0, ring.counters["ticks"] - k0
    taken, ticks = run(go())
    # a tick serves each of the two snapshot views at most once
    assert ticks >= 10 and ticks <= taken <= 2 * ticks, (taken, ticks)


@pytest.mark.parametrize("device", DEVICES)
def test_view_subscribed_while_a_series_ticks_alone(server, device, cadence, monkeypatch):
    """A view not called for a while is subscribed while a watched series, called
    first in each step, opens and closes ticks on its own; the view is then
    served from its next steps on. Each step is longer than a tick, so every
    series call opens one: a view called after the series used to be shut out
    of the ring by those ticks for good."""
    H = torch.randn(32, 32, device=device)
    loss = torch.zeros((), device=device)

    def series_only():
        cadence()
        caliper.series(loss + 1, name="loss")

    def step():
        series_only()
        caliper.show(H, name="h")

    async def go():
        async with Client(server) as c:
            step()                                       # both views exist
            await c.subscribe(1, "loss", pump=series_only)
            import caliper._net_ring as R
            ring = server.ring
            # h is not called until the ring no longer counts it as called lately
            cadence(R.OFFER_REFRESH_S + ring.tick_interval)
            series_only()
            await subscribe_and_join(server, c, monkeypatch, 2, "h", pump=series_only)
            n0 = server.ring.views["h"].seq
            for _ in range(15):
                step()
            return server.ring.views["h"].seq - n0
    served = run(go())
    assert served >= 10, served


# ---------------------------------------------------------------------------
# a viewer that sends and never reads
# ---------------------------------------------------------------------------
async def _overflow_with_sessions_held(server, show, attach, ping, monkeypatch):
    """Keep the writer in its first send after WELCOME while the reader fills the queue."""
    from websockets.asyncio.server import ServerConnection

    blocked = Future()
    release = Future()
    retired = Future()
    peak = 0
    send = ServerConnection.send

    with monkeypatch.context() as hooks:
        async def hold_sessions(ws, message, *args, **kwargs):
            if (ws in server._listener.conns and isinstance(message, bytes)
                    and w.decode_frame(message).type == w.MsgType.SESSIONS
                    and not blocked.done() and blocked.set_running_or_notify_cancel()):
                try:
                    link, = server.producer.links
                    handle = link.handle
                    close = link.close

                    def measure(frame):
                        nonlocal peak
                        peak = max(peak, len(link.control))
                        handle(frame)
                        peak = max(peak, len(link.control))

                    def record_close():
                        try:
                            close()
                        except BaseException as exc:
                            retired.set_exception(exc)
                            raise
                        retired.set_result(None)

                    hooks.setattr(link, "handle", measure)
                    hooks.setattr(link, "close", record_close)
                except BaseException as exc:
                    blocked.set_exception(exc)
                    raise
                blocked.set_result(None)
                await asyncio.shield(asyncio.wrap_future(release))
            return await send(ws, message, *args, **kwargs)

        hooks.setattr(ServerConnection, "send", hold_sessions)
        async with connect(server.stream_url, max_size=None, compression=None, ping_interval=None,
                           open_timeout=None, close_timeout=None, max_queue=1) as ws:
            writer = asyncio.wrap_future(blocked)
            try:
                await ws.send(w.encode(w.Hello("viewer", software={"name": "flood", "version": "0"})))
                assert isinstance(w.decode(await ws.recv()), w.Welcome)
                peer = asyncio.create_task(ws.recv())
                try:
                    done, _ = await asyncio.wait({writer, peer}, return_when=asyncio.FIRST_COMPLETED)
                    if writer in done:
                        writer.result()
                    if peer in done:
                        peer.result()
                        pytest.fail("The viewer received a frame before the SESSIONS hold.")
                finally:
                    peer.cancel()
                    await asyncio.gather(peer, return_exceptions=True)

                await ws.send(ping)
                with pytest.raises(ConnectionClosed) as ended:
                    while True:
                        show()
                        await ws.send(attach)
                assert ended.value.rcvd is not None and ended.value.rcvd.code == _net.CLOSE_OVERFLOW, ended.value
            finally:
                blocked.cancel()
                release.set_result(None)
                ws.transport.abort()
                await ws.wait_closed()
                await asyncio.gather(writer, return_exceptions=True)
                if not blocked.cancelled() and blocked.exception() is None:
                    await asyncio.wrap_future(retired)

    stats = server.stats()
    return peak, stats["producer"].get("overflow_closed", 0), len(stats["connections"])


def test_control_queue_is_bounded_for_a_peer_that_never_reads(server, mode, monkeypatch, request):
    """A viewer sends requests for an unknown session and PINGs. It reads no
    application data during the flood. The server closes with code 1008 at the
    queue cap, and training calls keep returning."""
    limit = _net.MAX_CONTROL_FRAMES
    W = torch.randn(64, 64)
    attach = w.encode(w.Attach("no-such-session"))
    ping = w.encode(w.Ping(7))

    async def go():
        viewer = Client(server, max_queue=1)
        retired = Future()
        peak = 0
        held = False
        welcomed = False
        peer_close = None
        close = _net.Link.close

        def show():
            return caliper.show(W, name="w", rate=0)

        def record_close(link):
            if link.p is not server.producer:
                return close(link)
            try:
                close(link)
            except BaseException as exc:
                retired.set_exception(exc)
                raise
            retired.set_result(None)

        def pending():
            nonlocal peak
            stats = server.stats()
            connections = stats["connections"]
            peak = max(peak, max((c["control_frames"] for c in connections), default=0))
            return bool(connections) and not retired.done() and not stats["producer"].get("overflow_closed", 0)

        async def flood():
            await viewer.ws.send(ping)
            while True:
                caliper.show(W, name="w")
                # Give the queue observer a turn even when send completes without a drain.
                await asyncio.create_task(viewer.ws.send(attach))

        with monkeypatch.context() as hooks:
            hooks.setattr(_net.Link, "close", record_close)
            async with connect(viewer.url, max_size=None, compression=None, ping_interval=None,
                               open_timeout=None, close_timeout=None, max_queue=viewer.max_queue) as ws:
                viewer.ws = ws
                try:
                    await ws.send(w.encode(w.Hello("viewer", software={"name": "flood", "version": "0"})))
                    viewer.welcome = await viewer.expect(w.Welcome)
                    welcomed = True
                    await confirm_attachment(viewer)
                    reply = await viewer.subscribe(1, "w", pump=show)
                    assert reply.error is None, reply.error
                    await viewer.expect(w.Snapshot, pump=show)

                    ws.transport.pause_reading()
                    try:
                        while pending():
                            show()
                            try:
                                held = await _write_blocked(server)
                            except (AssertionError, ValueError):
                                if server.stats()["connections"]:
                                    raise
                                break
                            if held:
                                break
                        if held and pending():
                            sending = asyncio.create_task(flood())
                            try:
                                while not sending.done() and pending():
                                    # Observe native pump rounds even if the client send waits.
                                    await asyncio.to_thread(server.nio.listen, server.port)
                                if sending.done():
                                    sending.result()
                            finally:
                                sending.cancel()
                                await asyncio.gather(sending, return_exceptions=True)
                    finally:
                        ws.transport.resume_reading()

                    while True:
                        await ws.recv()
                except ConnectionClosed as exc:
                    peer_close = exc
                finally:
                    if peer_close is None:
                        ws.transport.abort()
                    await ws.wait_closed()
                    # An early close may follow native ownership without a delivered WELCOME.
                    if welcomed or server.counters.get("connections", 0):
                        await asyncio.wrap_future(retired)

        stats = server.stats()
        n = stats["producer"].get("overflow_closed", 0)
        left = len(stats["connections"])
        received = peer_close.rcvd if peer_close is not None else None
        outcome = (f"peer close {received.code}: {received.reason}" if received
                   else f"socket close {viewer.ws.close_code}, peer close cause unknown")
        request.node.add_report_section(
            "call", "Native queue outcome",
            f"Retained control observed: {held}. Peak: {peak}. Overflows: {n}. Links left: {left}. {outcome}.")
        if n and not held:
            pytest.fail("The native link reached the cap before backpressure was observed.")
        if n and received and received.code != _net.CLOSE_OVERFLOW:
            pytest.fail(f"The native link reached the cap and reported a different close: {outcome}")
        return peak, n, left

    if mode == "python":
        peak, n, left = run(_overflow_with_sessions_held(
            server, lambda: caliper.show(W, name="w"), attach, ping, monkeypatch))
    else:
        peak, n, left = run(go())
    assert n == 1 and left == 0
    assert peak <= limit
    assert caliper.show(W, name="w") is False         # still returns at once, nothing attached


def test_producer_state_broadcasts_coalesce_without_overflow(server, mode):
    """Rapid producer-originated state broadcasts (CONTROLS, SELECTION per space,
    unrequested PROGRAM_STATE, and VIEWS) coalesce in place for a stalled viewer
    without triggering overflow_closed (1008), while the viewer receives the
    latest state once it resumes reading."""
    big = torch.randn(512, 512)

    async def go():
        ws = await connect(server.stream_url, max_size=None, compression=None, ping_interval=None,
                           open_timeout=None, close_timeout=None, max_queue=1)
        c = Client(server)
        c.ws = ws
        await c.send(w.Hello(
            "viewer",
            capabilities=[w.CAP_CONTROLS, w.CAP_SELECTION, w.CAP_PROGRAMS],
            software={"name": "slow", "version": "0"},
        ))
        # Complete handshake and wait for initial attachment before calling show().
        await c.expect(w.Views, pred=lambda m: m.session is not None)
        show = lambda: caliper.show(big, name="big", rate=0)  # noqa: E731
        reply = await c.subscribe(1, "big", max_rate=240.0, pump=show)
        assert reply.error is None

        # Stop reading on `ws` and fill its transport buffer until snapshots supersede.
        await _wait_for_stall(server, show, replacements=3)
        conns = server.stats()["connections"]
        assert conns and conns[0].get("superseded", 0) >= 3, conns
        conn_id = conns[0]["id"]
        link = next(iter(server.producer.links))

        frames = []
        for i in range(1, 151):
            frames.append((
                i,
                w.encode_frame(w.MsgType.CONTROLS, {
                    "run": {"state": "running", "step": i},
                    "params": [],
                    "actions": [],
                }),
                w.encode_frame(w.MsgType.SELECTION, {
                    "space": "samples", "items": [i], "truncated": False,
                }),
                w.encode_frame(w.MsgType.SELECTION, {
                    "space": "step", "items": [1000 + i], "truncated": False,
                }),
                w.encode_frame(w.MsgType.PROGRAM_STATE, {
                    "programs": [], "step": i,
                }),
            ))

        # Burst 150 CONTROLS, 150 SELECTIONs on two spaces, 150 unrequested PROGRAM_STATEs,
        # and VIEWS updates while the viewer is stalled.
        if mode == "native":
            for i, ctl, sel_a, sel_b, ps in frames:
                assert server.nio.send(conn_id, ctl)
                assert server.nio.send(conn_id, sel_a)
                assert server.nio.send(conn_id, sel_b)
                assert server.nio.send(conn_id, ps)
                if i % 10 == 0:
                    server.nio.set_views("[]", "")
        else:
            done = threading.Event()
            err = []

            def burst_on_loop():
                try:
                    for i, ctl, sel_a, sel_b, ps in frames:
                        assert link.push(ctl)
                        assert link.push(sel_a)
                        assert link.push(sel_b)
                        assert link.push(ps)
                        if i % 10 == 0:
                            link.queue_views()
                except BaseException as exc:
                    err.append(exc)
                finally:
                    done.set()

            server._loop.call_soon_threadsafe(burst_on_loop)
            done.wait()
            if err:
                raise err[0]

        stalled_stats = server.stats()
        assert stalled_stats["producer"].get("overflow_closed", 0) == 0
        assert len(stalled_stats["connections"]) == 1
        assert stalled_stats["connections"][0]["control_frames"] <= 16

        # Resume reading: viewer must receive the latest coalesced state for every broadcast type.
        last_ctl_step = None
        last_sel = {}
        last_ps_step = None
        while True:
            m = await c.recv()
            if isinstance(m, w.Controls):
                last_ctl_step = m.run.get("step")
            elif isinstance(m, w.Selection):
                last_sel[m.space] = list(m.items)
            elif isinstance(m, w.ProgramState) and m.request_id is None:
                last_ps_step = m.step
            if (last_ctl_step == 150 and last_sel.get("samples") == [150]
                    and last_sel.get("step") == [1150] and last_ps_step == 150):
                break
        await c.close()
        return last_ctl_step, last_sel, last_ps_step, server.stats()["producer"].get("overflow_closed", 0)

    ctl_step, sel, ps_step, overflow = run(go())
    assert ctl_step == 150
    assert sel == {"samples": [150], "step": [1150]}
    assert ps_step == 150
    assert overflow == 0


def test_link_preserves_requested_program_state_replies_while_coalescing_broadcasts():
    """PROGRAM_STATE replies carrying request_id are queued individually, whereas
    unrequested PROGRAM_STATE broadcasts coalesce in place."""
    import collections
    dummy_producer = types.SimpleNamespace(
        counters=collections.Counter(),
        views_msg=lambda ln: w.Views([], None),
    )
    ln = _net.Link(dummy_producer)
    ln.push(w.encode_frame(w.MsgType.PROGRAM_STATE, {"programs": [], "step": 1}))
    ln.push(w.encode_frame(w.MsgType.PROGRAM_STATE, {"programs": [], "step": 2}))
    ln.push(w.encode_frame(w.MsgType.PROGRAM_STATE, {"programs": [], "request_id": 11, "step": 3}))
    ln.push(w.encode_frame(w.MsgType.PROGRAM_STATE, {"programs": [], "request_id": 12, "step": 4}))
    ln.push(w.encode_frame(w.MsgType.PROGRAM_STATE, {"programs": [], "step": 5}))
    out = []
    while True:
        frame, _ = ln.next_frame(0.0)
        if frame is None:
            break
        out.append(w.decode(frame))
    assert len(out) == 3
    assert out[0].request_id is None and out[0].step == 5
    assert out[1].request_id == 11 and out[1].step == 3
    assert out[2].request_id == 12 and out[2].step == 4


# ---------------------------------------------------------------------------
# the frame limit
# ---------------------------------------------------------------------------
def test_largest_views_fit_one_frame():
    """What resolution accepts encodes in one frame with a long head: a heatmap
    at the largest payload accepted, points at LIMIT_MAX_POINTS with labels
    and a histogram at MAX_BINS; one cell more than the heatmap does not."""
    from caliper import _dataview as dv
    names = {"index": {"layer" * 12 + str(i): [0, 4096, 1] for i in range(6)}}  # metadata of some size
    rows = w.MAX_PAYLOAD_BYTES // 4 // 4096
    cases = [(w.Kind.HEATMAP, np.zeros((rows, 4096), np.float32), None),
             (w.Kind.POINTS, np.zeros((w.LIMIT_MAX_POINTS, 3), np.float32),
              np.zeros(w.LIMIT_MAX_POINTS, np.float32)),
             (w.Kind.HISTOGRAM, np.zeros(w.MAX_BINS, np.float32), None)]
    for kind, data, aux in cases:
        _, n = w.encode_parts(w.Snapshot(1, "v" * 63, 2**40, 2**60, kind, names, data, aux=aux,
                                         stats=[1e30] * w.MAX_STATS))
        assert n <= w.MAX_FRAME_BYTES, (kind, n)
    view = {"id": 1, "name": "w", "kind": 1, "default": {},
            "sources": [{"name": "data", "dtype": "f32",
                         "dims": [{"name": "row", "size": 4096}, {"name": "col", "size": 4096}]}]}
    with pytest.raises(dv.DataViewError, match="ask for a smaller max_extent, at most 4063 here"):
        dv.resolve(view, {"budget": {"max_extent": 4096}})
    assert dv.resolve(view, {"budget": {"max_extent": 4031}})["budget"]["max_extent"] == 4031


def test_a_view_too_large_for_a_frame_is_refused(server):
    """max_extent 4096 on a 4096 by 4096 weight is refused with bad_data_view,
    and the connection goes on: the same subscription with a smaller budget
    gets its snapshots."""
    W = torch.zeros(4096, 4096)
    show = lambda: caliper.show(W, name="w", rate=0)  # noqa: E731

    async def go():
        async with Client(server) as c:
            r = await c.subscribe(1, "w", {"budget": {"max_extent": 4096}}, pump=show)
            assert r.error is not None and r.error["code"] == w.ERR_BAD_DATA_VIEW, r.error
            assert "ask for a smaller max_extent, at most 4063 here" in r.error["message"]
            r = await c.subscribe(1, "w", {"budget": {"max_extent": 1024}}, pump=show)
            assert r.error is None
            s = await c.expect(w.Snapshot, pump=show, pred=lambda m: m.sub == 1)
            return s.data.shape
    assert run(go()) == (1024, 1024)


def test_a_snapshot_over_the_frame_limit_is_not_sent(server, mode, monkeypatch):
    """A snapshot that cannot be encoded (only possible past resolution, so it
    is handed to the native sender directly here) is counted and dropped, not
    sent as an empty message, and the connection goes on."""
    if mode != "native":
        pytest.skip("the native sender's publish() is the path past resolution")
    W = torch.randn(32, 32)
    show = lambda: caliper.show(W, name="w", rate=0)  # noqa: E731
    big = np.zeros(w.MAX_FRAME_BYTES // 4 + 1, np.float32)

    async def go():
        async with Client(server) as c:
            await c.subscribe(1, "w", pump=show)
            await c.expect(w.Snapshot, pump=show, pred=lambda m: m.sub == 1)
            caliper.show(W, name="oversize", rate=0)
            joined = asyncio.Event()
            loop = asyncio.get_running_loop()
            join = server.producer.join

            def record_join(link, sub):
                join(link, sub)
                if sub.view == "oversize":
                    loop.call_soon_threadsafe(joined.set)

            with monkeypatch.context() as hooks:
                hooks.setattr(server.producer, "join", record_join)
                reply = await c.subscribe(2, "oversize")
                assert reply.error is None
                await joined.wait()
            v = server.ring.views["oversize"]
            gid = next(iter(v.groups.values())).__dict__["gid"]
            failed = server.stats()["producer"]["encode_failed"]
            server.nio.publish(gid, "oversize", 10_000, 0, int(w.Kind.HEATMAP), "[]", "", 0, 0,
                               0.0, 1.0, 0, 0,
                               0, -1, int(w.DType.F32), [big.size, 1], big.ctypes.data, big.nbytes, 0, 0,
                               "", False, 0, 0)
            # The native sender serves the least recently sent subscription first.
            # Sub 2 has never sent a frame, so it precedes a new snapshot from sub 1.
            seq = server.ring.views["w"].seq
            await c.expect(w.Snapshot, pump=show, pred=lambda m: m.sub == 1 and m.seq > seq)
            assert server.stats()["producer"]["encode_failed"] == failed + 1
            assert not any(isinstance(m, w.Snapshot) and m.sub == 2 for m in c.inbox)
    run(go())


# ---------------------------------------------------------------------------
# the session token stays out of reprs, errors and logs
# ---------------------------------------------------------------------------
def test_the_token_is_not_in_a_repr_or_an_error(server):
    tok = server.token
    assert tok in server.url                          # serve() prints the link by design
    for text in (repr(server), str(server)):
        assert tok not in text and "token=..." in text
    with pytest.raises(ValueError) as e:              # a link connect() cannot use
        caliper.connect(f"ftp://127.0.0.1:1/v3/stream?token={tok}")
    assert tok not in str(e.value)

    import logging
    import caliper._net_native as NN

    class Stub:                                       # a hub connection whose native error quotes the link
        def upstream(self):
            return {"state": "waiting", "connected": False, "session": "", "url": "",
                    "error": f"not a ws:// URL: wss://127.0.0.1:1/v3/stream?token={tok}", "attempts": 1,
                    "connects": 0}
    hub = NN.HubConnection(types.SimpleNamespace(nio=Stub(), identity={"id": "x"}),
                           f"ws://127.0.0.1:1/v3/stream?token={tok}")
    assert tok not in repr(hub) and tok not in str(hub.stats())

    seen = []

    class Keep(logging.Handler):
        def emit(self, record):
            seen.append(self.format(record))
    h = Keep()
    log = logging.getLogger("caliper.net")
    log.addHandler(h)
    old = log.level
    log.setLevel(logging.DEBUG)
    try:
        log.info("GET %s", f"/v3/stream?token={tok}")
        try:
            raise RuntimeError(f"rejected ws://127.0.0.1:1/v3/stream?token={tok}")
        except RuntimeError:
            log.debug("connection failed", exc_info=True)
    finally:
        log.removeHandler(h)
        log.setLevel(old)
    assert len(seen) == 2 and not any(tok in s for s in seen), seen


# ---------------------------------------------------------------------------
# the native sender's lifetime
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not NATIVE, reason="caliper._netio is not built")
def test_native_close_from_two_threads_joins_once():
    """close() from two threads at once (the script's close() and caliper.close()
    at exit, say) joins the native threads once and returns in both."""
    from caliper import _netio
    for _ in range(20):
        nio = _netio.Server(0, "t" * 32, json.dumps({"id": "clp-1-aaaaaa", "script": "x", "pid": 1,
                                                       "start_unix_ms": 1}), "{}", [], 4, 4096,
                            10_000, 10_000, 30_000)
        barrier = threading.Barrier(3)
        done = []

        def close():
            barrier.wait()
            nio.close()
            done.append(1)
        ts = [threading.Thread(target=close) for _ in range(3)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert len(done) == 3 and not any(t.is_alive() for t in ts)
        del nio                                       # the destructor's close() after both


@pytest.mark.skipif(not NATIVE, reason="caliper._netio is not built")
def test_native_listen_after_close_fails_at_once():
    """listen() on a closed native server raises instead of waiting for a loop
    that has exited."""
    from caliper import _netio
    nio = _netio.Server(-1, "t" * 32, json.dumps({"id": "clp-1-aaaaaa", "script": "x", "pid": 1,
                                                   "start_unix_ms": 1}), "{}", [], 4, 4096,
                        10_000, 10_000, 30_000)
    nio.close()
    out = []

    def listen():
        try:
            nio.listen(0)
            out.append("listened")
        except RuntimeError as e:
            out.append(str(e))
    t = threading.Thread(target=listen, daemon=True)
    t.start()
    t.join()
    assert out == ["listen: the server is closed"]


def test_the_python_sender_counts_its_time_for_the_cadence():
    # The shared cadence counts the sender thread's time between two passes as part of a pass
    # (ring.publish_s); the Python sender adds its pump's thread time as the native one does.
    from caliper._net_ring import NetRing
    ring = NetRing()
    calls = []

    def pump_once():
        calls.append(1)
        if len(calls) > 1:
            raise asyncio.CancelledError
        end = time.thread_time() + 0.005
        while time.thread_time() < end:
            pass
        return True

    srv = types.SimpleNamespace(producer=types.SimpleNamespace(pump_once=pump_once), ring=ring,
                                counters={"pump_errors": 0})
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_net.NetServer._pump(srv))
    assert ring.publish_s >= 0.005 and srv.counters["pump_errors"] == 0
