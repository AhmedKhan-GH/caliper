"""What the viewer helpers of the test_net*.py files share: the end of a connection, and the wait
for the entry of a view in VIEWS.

A viewer learns that it is attached only from VIEWS (docs/reference/wire-protocol.md, Session
Choice): the server sends WELCOME, then attaches the viewer and sends the VIEWS that confirms the
attachment. caliper drops a producer call while no viewer is attached, so a call made between
WELCOME and that VIEWS can be lost. Thus a viewer helper's connection ends at that VIEWS, not at
WELCOME.

The first VIEWS is not the whole list of views either. The producer sends the list again whenever
it changes (docs/reference/data-messages.md), and the ring lists a new view before its sources. A
test that reads an entry waits for a VIEWS that lists the view in the form it needs, and finds the
entry by the name of the view."""
from __future__ import annotations

import asyncio
import base64
import os
import socket
import struct

import numpy as np

from caliper import _wire as w


class RawViewer:
    """A viewer on a bare socket with a small receive buffer."""

    def __init__(self, server, rcvbuf=64 << 10):
        self.s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.close_code = None
        try:
            self.s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
            self.s.connect(("127.0.0.1", server.port))
            key = base64.b64encode(os.urandom(16)).decode()
            self.s.sendall((f"GET /v3/stream?token={server.token} HTTP/1.1\r\n"
                            f"Host: 127.0.0.1:{server.port}\r\n"
                            f"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                            "Sec-WebSocket-Version: 13\r\n\r\n").encode())
            head = bytearray()
            while not head.endswith(b"\r\n\r\n"):
                head += self._read(1)
            assert b" 101 " in head.split(b"\r\n")[0]
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def send(self, msg) -> None:
        payload = w.encode(msg)
        n = len(payload)
        if n < 126:
            hdr = bytes((0x82, 0x80 | n))
        elif n < 65536:
            hdr = struct.pack("!BBH", 0x82, 0x80 | 126, n)
        else:
            hdr = struct.pack("!BBQ", 0x82, 0x80 | 127, n)
        mask = os.urandom(4)
        m = np.frombuffer(mask * (n // 4 + 1), np.uint8)[:n]
        self.s.sendall(hdr + mask + (np.frombuffer(payload, np.uint8) ^ m).tobytes())

    def _read(self, n: int) -> bytes:
        out = bytearray(n)
        rest = memoryview(out)
        while rest:
            count = self.s.recv_into(rest)
            if not count:
                raise ConnectionError("the server closed the socket")
            rest = rest[count:]
        return bytes(out)

    def _binary_size(self) -> int | None:
        """Read up to the next binary frame's payload or the close frame."""
        while True:
            b0, b1 = self._read(2)
            assert not b1 & 0x80, "masked server frame"
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack("!H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack("!Q", self._read(8))[0]
            op = b0 & 0x0F
            if op == 0x8:
                payload = self._read(n)
                self.close_code = struct.unpack("!H", payload[:2])[0] if n >= 2 else 1005
                return None
            if op in (0x9, 0xA):
                self._read(n)
                continue
            assert op == 0x2 and b0 & 0x80, f"opcode {op}"
            return n

    def _decode(self, payload: bytes):
        msg = w.decode(payload)
        if type(msg) is w.Ping:
            self.send(w.Pong(msg.nonce))
        return msg

    def next(self):
        """Read the next wire message or return None on a WebSocket close frame."""
        n = self._binary_size()
        return None if n is None else self._decode(self._read(n))

    def expect(self, pred, what: str):
        while True:
            m = self.next()
            assert m is not None, f"closed with {self.close_code} waiting for {what}"
            if pred(m):
                return m

    def reset_mid_snapshot(self) -> None:
        while (n := self._binary_size()) is not None:
            assert n >= w.HEADER.size
            header = self._read(w.HEADER.size)
            magic, major, _, kind, _, frame_size, *_ = w.HEADER.unpack(header)
            assert magic == w.MAGIC and major == w.MAJOR and frame_size == n
            if kind == w.MsgType.SNAPSHOT:
                halfway = n // 2
                assert halfway >= len(header)
                self._read(halfway - len(header))
                self.s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                self.close()
                return
            self._decode(header + self._read(n - len(header)))
        raise ConnectionError(f"closed with {self.close_code} before the snapshot")

    def close(self) -> None:
        self.s.close()


async def close_viewer(ws, failed=False):
    """Ends the connection of a test client. A client that did not read every frame can hold more
    than ``max_queue`` frames, and then websockets pauses its reads. ``close()`` then never reads
    the Close frame of the server or the end of the connection. Thus the helper reads and drops
    the remaining frames while the close runs. After a failed check the peer need not read or
    answer a Close frame, and the helper aborts the connection."""
    from websockets.exceptions import ConnectionClosed   # the tests that close a client have websockets

    if failed:
        ws.transport.abort()
        await ws.wait_closed()
        return
    closing = asyncio.ensure_future(ws.close())
    try:
        try:
            async for _ in ws:
                pass
        except ConnectionClosed:
            pass
        await closing
    except BaseException:
        # A cancellation or a second reader leaves nothing to read the queue, thus the close
        # cannot complete. The abort ends the connection, and close() then returns.
        ws.transport.abort()
        raise


async def confirm_attachment(viewer) -> w.Views:
    """Wait for the VIEWS that confirms the attachment of ``viewer`` after its WELCOME: the first
    VIEWS with a session. The message stays in ``viewer.inbox``, in its place, for a test that
    reads the handshake. ``viewer.expect(cls, pred=...)`` removes and returns the first match, and
    receives no more messages once it has one."""
    kept = list(viewer.inbox)
    m = await viewer.expect(w.Views, pred=lambda m: m.session is not None)
    viewer.inbox.insert(next((i for i, x in enumerate(kept) if x is m), len(viewer.inbox)), m)
    return m


def complete(entry: dict) -> bool:
    """Whether a VIEWS entry describes its view in full. A scene or a series does so once it is
    listed, because its sources are always empty. Any other view does so once it lists its
    sources."""
    return entry["kind"] in (w.Kind.SCENE, w.Kind.SERIES) or bool(entry["sources"])


async def views_entry(viewer, name: str, pred=complete, pump=None) -> dict:
    """The entry of view ``name`` in the first VIEWS that lists it with ``pred`` true. ``pump``
    runs while the viewer waits, for a helper whose expect() takes one."""
    kw = {} if pump is None else {"pump": pump}
    m = await viewer.expect(w.Views, pred=lambda m: any(v["name"] == name and pred(v) for v in m.views),
                            **kw)
    return next(v for v in m.views if v["name"] == name)
