"""Python caliper.audio() API, Condition 3 off-gate proofs, and Wire 3.2 round-trip tests."""
from __future__ import annotations

import asyncio
import math
import os
import subprocess
import sys
import time as _time
from pathlib import Path

import numpy as np
import pytest
import torch

import caliper
from caliper import _audio
from caliper import _wire as w

ROOT = Path(__file__).resolve().parents[2]
PKG_PARENT = ROOT / "python"

websockets = pytest.importorskip("websockets")
from websockets.asyncio.client import connect  # noqa: E402


# ---------------------------------------------------------------------------
# Condition 3: Torch Tensor subclass trap proving zero device work when off
# ---------------------------------------------------------------------------
_ALLOWED_META_FUNCS = frozenset({
    torch.Tensor.is_floating_point,
    torch.Tensor.dim,
    torch.Tensor.size,
})
_ALLOWED_GETSETS = frozenset({"dtype", "ndim", "shape"})


class DeviceTrapTensor(torch.Tensor):
    """A torch.Tensor subclass that fails the test on any device sync, copy, or readback."""

    @staticmethod
    def __new__(cls, shape, dtype=torch.float32):
        base = torch.empty(shape, dtype=dtype)
        return torch.Tensor._make_subclass(cls, base, require_grad=False)

    def cpu(self, *args, **kwargs):
        raise AssertionError("device work executed while audio is off (.cpu)")

    def to(self, *args, **kwargs):
        raise AssertionError("device work executed while audio is off (.to)")

    def detach(self, *args, **kwargs):
        raise AssertionError("device work executed while audio is off (.detach)")

    def numpy(self, *args, **kwargs):
        raise AssertionError("device work executed while audio is off (.numpy)")

    def item(self, *args, **kwargs):
        raise AssertionError("device work executed while audio is off (.item)")

    def tolist(self, *args, **kwargs):
        raise AssertionError("device work executed while audio is off (.tolist)")

    def contiguous(self, *args, **kwargs):
        raise AssertionError("device work executed while audio is off (.contiguous)")

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func in _ALLOWED_META_FUNCS:
            return super().__torch_function__(func, types, args, kwargs or {})
        self_obj = getattr(func, "__self__", None)
        if getattr(func, "__name__", None) == "__get__" and getattr(self_obj, "__name__", None) in _ALLOWED_GETSETS:
            return super().__torch_function__(func, types, args, kwargs or {})
        raise AssertionError(f"device work executed while audio is off ({func!r})")


class _AudioClient:
    """Minimal Wire 3.2 viewer client for end-to-end audio tests."""

    def __init__(self, url: str, capabilities: list[str]):
        self.url = url
        self.capabilities = capabilities
        self.ws = None
        self.inbox: list = []
        self.welcome = None
        self.views: list[dict] = []

    async def __aenter__(self):
        self.ws = await connect(
            self.url, max_size=None, compression=None, ping_interval=None, close_timeout=1,
            open_timeout=None,
        ).__aenter__()
        try:
            await self.send(w.Hello(w.ROLE_VIEWER, self.capabilities, {"name": "test", "version": "0"}))
            self.welcome = await self.expect(w.Welcome)
            await self.expect(w.Sessions)
            v = await self.expect(w.Views)
        except BaseException:
            self.ws.transport.abort()           # __aexit__ does not run after a failed handshake
            raise
        self.views = v.views
        return self

    async def __aexit__(self, *exc):
        if self.ws is not None:
            await self.ws.close()

    async def send(self, msg):
        await self.ws.send(w.encode(msg))

    async def recv(self):
        raw = await self.ws.recv()
        msg = w.decode(raw)
        if isinstance(msg, w.Views):
            self.views = msg.views
        return msg

    async def expect(self, cls, pred=lambda m: True):
        while True:
            for i, m in enumerate(self.inbox):
                if isinstance(m, cls) and pred(m):
                    return self.inbox.pop(i)
            self.inbox.append(await self.recv())


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CALIPER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.setenv("CALIPER_NETIO", "0")
    monkeypatch.delenv("CALIPER_AUDIO", raising=False)
    yield tmp_path
    caliper.close()


# ---------------------------------------------------------------------------
# Off-by-default behavior and validation matrix
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("env_val", [None, "0", "", "false", "true"])
def test_off_by_default_returns_false_without_routes(isolated_env, monkeypatch, env_val):
    if env_val is None:
        monkeypatch.delenv("CALIPER_AUDIO", raising=False)
    else:
        monkeypatch.setenv("CALIPER_AUDIO", env_val)

    mono = np.zeros(160, dtype=np.float32)
    stereo = np.zeros((160, 2), dtype=np.float64)
    # Even NaN is not inspected when audio is off (zero device/array traversal).
    with_nan = np.array([0.0, np.nan, np.inf], dtype=np.float32)

    assert caliper.audio("clip", mono, 16000) is False
    assert caliper.audio("clip_stereo", stereo, 48000, rate=10.0) is False
    assert caliper.audio("clip_nan", with_nan, 16000) is False
    assert len(caliper._routes) == 0


def test_off_by_default_server_omits_audio_capability(isolated_env, monkeypatch):
    monkeypatch.setenv("CALIPER_AUDIO", "0")
    s = caliper.serve(port=0)
    try:
        assert caliper.audio("clip", np.zeros(160, dtype=np.float32), 16000) is False
        assert "clip" not in s.stats()["views"]

        async def check():
            async with _AudioClient(s.stream_url, [w.CAP_AUDIO, w.CAP_TIMELINES]) as c:
                assert w.CAP_AUDIO not in c.welcome.capabilities
                assert c.views == []

        _run(check())
    finally:
        s.close()


def test_validation_matrix_runs_even_when_audio_is_off(isolated_env, monkeypatch):
    monkeypatch.setenv("CALIPER_AUDIO", "0")
    good = np.zeros(160, dtype=np.float32)

    # Bad names
    for bad_name in ("", "bad##name", "x" * 64, "é" * 32, 123, None):
        with pytest.raises((ValueError, TypeError)):
            caliper.audio(bad_name, good, 16000)

    # Bad sample_rate types and bounds
    for bad_sr_type in (True, False, 16000.0, "16000", None):
        with pytest.raises(TypeError):
            caliper.audio("clip", good, bad_sr_type)
    for bad_sr_val in (0, -16000, 7999, 192001):
        with pytest.raises(ValueError):
            caliper.audio("clip", good, bad_sr_val)

    # Bad rate
    with pytest.raises(TypeError):
        caliper.audio("clip", good, 16000, rate=True)
    for bad_rate in (-1.0, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            caliper.audio("clip", good, 16000, rate=bad_rate)

    # Non-floating NumPy dtypes -> TypeError
    for dtype in (np.int16, np.int32, np.uint8, np.bool_, np.complex64, np.complex128):
        with pytest.raises(TypeError):
            caliper.audio("clip", np.zeros(160, dtype=dtype), 16000)

    # Non-floating torch dtypes -> TypeError
    for dtype in (torch.int16, torch.int32, torch.uint8, torch.bool, torch.complex64):
        with pytest.raises(TypeError):
            caliper.audio("clip", torch.zeros(160, dtype=dtype), 16000)

    # Unsupported object types -> TypeError
    for bad_obj in ("audio", 42, {"a": 1}, None, [1, 2, 3]):
        with pytest.raises(TypeError):
            caliper.audio("clip", bad_obj, 16000)

    # Bad shapes: rank 0, rank 3, empty
    for bad_shape in ((), (2, 160, 1), (0,), (0, 1), (0, 2)):
        with pytest.raises(ValueError):
            caliper.audio("clip", np.zeros(bad_shape, dtype=np.float32), 16000)

    # Channels-first [2, 1600] and [1, 1600] -> ValueError mentioning .T
    for ch_first in ((2, 1600), (1, 1600)):
        with pytest.raises(ValueError, match=r"frames-first.*\.T"):
            caliper.audio("clip", np.zeros(ch_first, dtype=np.float32), 16000)

    # 3 channels or 0 channels -> ValueError
    for bad_ch in ((1600, 3), (1600, 0), (1600, 4)):
        with pytest.raises(ValueError, match=r"1 \(mono\) or 2 \(stereo\)"):
            caliper.audio("clip", np.zeros(bad_ch, dtype=np.float32), 16000)

    # Oversize frame budgets (> 64 MiB - 64 KiB = 67,043,328 bytes)
    # Use a lightweight __array_interface__ stub so we do not allocate >64 MiB.
    class _ShapeStub:
        def __init__(self, shape):
            self.__array_interface__ = {"shape": shape, "typestr": "<f4", "version": 3, "data": (0, False)}

    with pytest.raises(ValueError, match="exceeds"):
        caliper.audio("clip", _ShapeStub((w.AUDIO_MAX_FRAMES + 1,)), 16000)
    with pytest.raises(ValueError, match="exceeds"):
        caliper.audio("clip", _ShapeStub((w.AUDIO_MAX_FRAMES // 2 + 1, 2)), 16000)
    # Exact boundary fits without error and returns False when off.
    assert caliper.audio("clip", _ShapeStub((w.AUDIO_MAX_FRAMES,)), 16000) is False
    assert caliper.audio("clip", _ShapeStub((w.AUDIO_MAX_FRAMES // 2, 2)), 16000) is False


def test_nan_and_inf_rejected_when_enabled(isolated_env, monkeypatch):
    monkeypatch.setenv("CALIPER_AUDIO", "1")
    for bad in (
        np.array([0.0, np.nan, 0.25], dtype=np.float32),
        np.array([0.0, np.inf], dtype=np.float32),
        np.array([-np.inf, 0.0], dtype=np.float64),
        np.array([1e300], dtype=np.float64),  # overflows float32 to inf
        torch.tensor([0.0, float("nan")], dtype=torch.float32),
        torch.tensor([[0.0, float("inf")]], dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="finite"):
            caliper.audio("clip", bad, 16000)


# ---------------------------------------------------------------------------
# Condition 3: Zero-device-work proofs
# ---------------------------------------------------------------------------
def test_condition3_device_trap_tensor_zero_work_when_off(isolated_env, monkeypatch):
    monkeypatch.setenv("CALIPER_AUDIO", "0")

    trap_mono = DeviceTrapTensor((1600,), dtype=torch.float32)
    trap_stereo = DeviceTrapTensor((1600, 2), dtype=torch.float16)
    trap_bf16 = DeviceTrapTensor((1600, 1), dtype=torch.bfloat16)

    assert caliper.audio("mono", trap_mono, 16000) is False
    assert caliper.audio("stereo", trap_stereo, 48000) is False
    assert caliper.audio("bf16", trap_bf16, 8000) is False

    # Invalid shapes/dtypes/rates raise without triggering any device trap.
    with pytest.raises(ValueError, match=r"\.T"):
        caliper.audio("bad_layout", DeviceTrapTensor((2, 1600), dtype=torch.float32), 16000)
    with pytest.raises(TypeError):
        caliper.audio("bad_dtype", DeviceTrapTensor((1600,), dtype=torch.int16), 16000)
    with pytest.raises(ValueError):
        caliper.audio("bad_rate", trap_mono, 4000)


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() or torch.cuda.is_available()),
    reason="no MPS or CUDA accelerator available",
)
def test_condition3_real_accelerator_zero_sync_when_off(isolated_env, monkeypatch):
    monkeypatch.setenv("CALIPER_AUDIO", "0")
    dev_type = "mps" if torch.backends.mps.is_available() else "cuda"
    t = torch.randn((1600, 2), device=dev_type, dtype=torch.float32)

    def _boom(*args, **kwargs):
        raise AssertionError("accelerator sync or copy executed while audio is off")

    if dev_type == "mps":
        monkeypatch.setattr(torch.mps, "synchronize", _boom)
    else:
        monkeypatch.setattr(torch.cuda, "synchronize", _boom)
    monkeypatch.setattr(torch.Tensor, "cpu", _boom)
    monkeypatch.setattr(torch.Tensor, "to", _boom)

    assert caliper.audio("accel_clip", t, 16000) is False
    assert len(caliper._routes) == 0


def test_condition3_numpy_publishes_without_importing_torch(tmp_path):
    """Fresh subprocess with CALIPER_AUDIO=1: NumPy mono/stereo/float64/NaN checks never import torch."""
    code = r"""
import asyncio
import sys
import numpy as np
import caliper
from caliper import _wire as w
from websockets.asyncio.client import connect

assert "torch" not in sys.modules, "torch imported at startup"

# NaN / Inf rejection via NumPy only
for bad in (np.array([0.0, np.nan], dtype=np.float32), np.array([np.inf, 0.0], dtype=np.float64)):
    try:
        caliper.audio("bad", bad, 16000)
        raise AssertionError("expected ValueError for non-finite audio")
    except ValueError:
        pass
assert "torch" not in sys.modules, "torch imported during finiteness check"

s = caliper.serve(port=0)
try:
    mono = np.array([0.25, -0.5, 0.75, -0.25], dtype=np.float32)
    stereo_f64 = np.array([[0.5, -0.5], [-0.5, 0.5], [0.25, -0.25]], dtype=np.float64)
    assert caliper.audio("mono_np", mono, 16000) is True
    assert caliper.audio("stereo_np", stereo_f64, 48000) is True
    assert "torch" not in sys.modules, "torch imported during caliper.audio publish"

    async def verify():
        async with connect(s.stream_url, max_size=None, compression=None, ping_interval=None,
                           open_timeout=None) as ws:
            await ws.send(w.encode(w.Hello(w.ROLE_VIEWER, [w.CAP_AUDIO, w.CAP_TIMELINES])))
            welcome = w.decode(await ws.recv())
            assert isinstance(welcome, w.Welcome) and w.CAP_AUDIO in welcome.capabilities
            sessions = w.decode(await ws.recv())
            assert isinstance(sessions, w.Sessions)
            views = w.decode(await ws.recv())
            assert isinstance(views, w.Views)
            by_name = {v["name"]: v for v in views.views}
            assert by_name["mono_np"]["kind"] == 9 and by_name["mono_np"]["sample_rate"] == 16000
            assert by_name["stereo_np"]["kind"] == 9 and by_name["stereo_np"]["sample_rate"] == 48000
            await ws.send(w.encode(w.Subscribe(1, "mono_np", 1)))
            reply = w.decode(await ws.recv())
            assert isinstance(reply, w.ViewReply) and reply.data_view == {}
            snap = w.decode(await ws.recv())
            assert isinstance(snap, w.Snapshot) and snap.kind == w.Kind.AUDIO
            assert snap.sample_rate == 16000
            np.testing.assert_array_equal(snap.data.array(), mono.reshape(-1, 1))
            await ws.send(w.encode(w.Subscribe(2, "stereo_np", 2)))
            reply2 = w.decode(await ws.recv())
            assert isinstance(reply2, w.ViewReply) and reply2.data_view == {}
            snap2 = w.decode(await ws.recv())
            assert isinstance(snap2, w.Snapshot) and snap2.sample_rate == 48000
            np.testing.assert_array_equal(snap2.data.array(), stereo_f64.astype(np.float32))

    asyncio.run(verify())
    assert "torch" not in sys.modules, "torch imported during wire round-trip"
finally:
    s.close()
assert "torch" not in sys.modules, "torch imported at close"
print("OK_NO_TORCH")
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(PKG_PARENT),
        "CALIPER_AUDIO": "1",
        "CALIPER_DATA_DIR": str(tmp_path / "sub-data"),
        "CALIPER_SESSION": "0",
        "CALIPER_NETIO": "0",
        "CALIPER_TEST_RUN": "1",
    }
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "OK_NO_TORCH" in res.stdout


# ---------------------------------------------------------------------------
# End-to-end Wire 3.2 round-trip over caliper.serve()
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("netio", ["0", "1"], ids=["python_net", "native_netio"])
def test_e2e_wire_32_round_trip_gating_and_errors(isolated_env, monkeypatch, netio):
    if netio == "1":
        pytest.importorskip("caliper._netio")
    monkeypatch.setenv("CALIPER_NETIO", netio)
    monkeypatch.setenv("CALIPER_AUDIO", "1")
    s = caliper.serve(port=0)
    try:
        if netio == "1":
            assert type(s).__name__ == "NativeServer"
        else:
            assert type(s).__name__ == "NetServer"
        pcm = np.array([[0.5, -0.5], [0.25, -0.25], [-0.5, 0.5], [-0.25, 0.25]], dtype=np.float32)
        expected_rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))
        assert caliper.audio("speech_audio", pcm, 16000) is True

        async def scenario():
            # 1. Peer WITH "audio" and "timelines" capability sees kind 9 view and receives bit-exact PCM.
            async with _AudioClient(s.stream_url, [w.CAP_AUDIO, w.CAP_TIMELINES]) as audio_peer:
                assert w.CAP_AUDIO in audio_peer.welcome.capabilities
                # The hub can answer the attach before the producer's VIEWS with this view
                # reaches it. A later VIEWS then names the view.
                if not any(v["name"] == "speech_audio" for v in audio_peer.views):
                    await audio_peer.expect(
                        w.Views, pred=lambda m: any(v["name"] == "speech_audio" for v in m.views))
                entry = next(v for v in audio_peer.views if v["name"] == "speech_audio")
                assert entry["kind"] == int(w.Kind.AUDIO) == 9
                assert entry["sample_rate"] == 16000
                assert entry["default"] == {}
                assert entry["sources"] == [{
                    "name": "samples",
                    "dtype": "f32",
                    "dims": [{"name": "frame", "size": 4}, {"name": "channel", "size": 2}],
                }]

                # Non-empty data_view is refused with bad_data_view.
                await audio_peer.send(w.Subscribe(10, "speech_audio", 100, data_view={"source": "samples"}))
                bad_reply = await audio_peer.expect(w.ViewReply, pred=lambda m: m.request_id == 100)
                assert bad_reply.error is not None and bad_reply.error["code"] == w.ERR_BAD_DATA_VIEW

                # Valid empty data_view subscribes and delivers retained clip bit-exact.
                await audio_peer.send(w.Subscribe(1, "speech_audio", 101, data_view={}))
                ok_reply = await audio_peer.expect(w.ViewReply, pred=lambda m: m.request_id == 101)
                assert ok_reply.error is None and ok_reply.data_view == {}

                # Non-empty ViewRequest on an open audio subscription is also refused with bad_data_view.
                await audio_peer.send(w.ViewRequest(102, 1, "speech_audio", {"index": {"frame": [0, 2]}}))
                bad_vr = await audio_peer.expect(w.ViewReply, pred=lambda m: m.request_id == 102)
                assert bad_vr.error is not None and bad_vr.error["code"] == w.ERR_BAD_DATA_VIEW

                snap = await audio_peer.expect(w.Snapshot, pred=lambda m: m.sub == 1 and m.view == "speech_audio")
                assert snap.kind == w.Kind.AUDIO
                assert snap.sample_rate == 16000
                assert snap.data_view == {}
                assert snap.data.dtype == w.DType.F32 and snap.data.shape == (4, 2)
                np.testing.assert_array_equal(snap.data.array(), pcm)
                assert len(snap.stats) == 3
                assert snap.stats[0] == pytest.approx(-0.5)
                assert snap.stats[1] == pytest.approx(0.5)
                assert snap.stats[2] == pytest.approx(expected_rms, rel=1e-6)
                assert snap.stamp is not None and snap.stamp.shape == (2,)

                # Live update with torch.Tensor (float16 -> float32, new sample rate & mono shape)
                live_tensor = torch.tensor([0.125, -0.25, 0.5], dtype=torch.float16)
                assert caliper.audio("speech_audio", live_tensor, 48000) is True
                updated_views = await audio_peer.expect(
                    w.Views,
                    pred=lambda m: any(v["name"] == "speech_audio" and v["sample_rate"] == 48000 for v in m.views),
                )
                u_entry = next(v for v in updated_views.views if v["name"] == "speech_audio")
                assert u_entry["sources"][0]["dims"] == [{"name": "frame", "size": 3}, {"name": "channel", "size": 1}]
                snap2 = await audio_peer.expect(
                    w.Snapshot, pred=lambda m: m.sub == 1 and m.sample_rate == 48000
                )
                np.testing.assert_array_equal(snap2.data.array(), live_tensor.float().numpy().reshape(3, 1))

                # 2. Peer WITHOUT "audio" capability does not see kind 9 in VIEWS and gets unknown_view on SUBSCRIBE.
                async with _AudioClient(s.stream_url, [w.CAP_TIMELINES]) as plain_peer:
                    assert all(v["name"] != "speech_audio" for v in plain_peer.views)
                    await plain_peer.send(w.Subscribe(1, "speech_audio", 200))
                    refused = await plain_peer.expect(w.ViewReply, pred=lambda m: m.request_id == 200)
                    assert refused.error is not None and refused.error["code"] == w.ERR_UNKNOWN_VIEW

        _run(scenario())
    finally:
        s.close()


def test_rate_limit_and_no_route_when_enabled(isolated_env, monkeypatch):
    monkeypatch.setenv("CALIPER_AUDIO", "1")
    pcm = np.zeros((160, 1), dtype=np.float32)

    # Without serve() or connect(), returns False without opening local shared memory.
    assert caliper.audio("no_route", pcm, 16000) is False
    assert len(caliper._routes) == 0

    class Clock:
        """The time module with a perf_counter that the test sets, thus the rate limit is checked
        on known times and not on the speed of the calls."""
        now = 1000.0

        def perf_counter(self):
            return self.now

        def __getattr__(self, name):
            return getattr(_time, name)

    clock = Clock()
    monkeypatch.setattr(_audio, "time", clock)
    s = caliper.serve(port=0)
    try:
        assert caliper.audio("paced", pcm, 16000, rate=2.0) is True
        clock.now += 0.25                       # within the 0.5 s interval of 2 Hz
        assert caliper.audio("paced", pcm, 16000, rate=2.0) is False
        clock.now += 0.25                       # the interval ends
        assert caliper.audio("paced", pcm, 16000, rate=2.0) is True
        assert caliper.audio("unpaced", pcm, 16000, rate=0) is True
        assert caliper.audio("unpaced", pcm, 16000, rate=0) is True
    finally:
        s.close()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS device")
def test_mps_torch_tensor_publishes_when_enabled(isolated_env, monkeypatch):
    monkeypatch.setenv("CALIPER_AUDIO", "1")
    s = caliper.serve(port=0)
    try:
        # Non-contiguous MPS float16 transposed to frames-first [16, 2]
        src = torch.linspace(-0.5, 0.5, 32, device="mps", dtype=torch.float16).reshape(2, 16).T
        expected = src.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        assert caliper.audio("mps_clip", src, 24000) is True

        async def verify():
            async with _AudioClient(s.stream_url, [w.CAP_AUDIO]) as c:
                await c.send(w.Subscribe(1, "mps_clip", 1))
                reply = await c.expect(w.ViewReply)
                assert reply.error is None
                snap = await c.expect(w.Snapshot)
                assert snap.sample_rate == 24000
                np.testing.assert_array_equal(snap.data.array(), expected)
                assert snap.stamp is None  # peer did not announce "timelines"

        _run(verify())
    finally:
        s.close()
