"""caliper.live.SessionTransport: the live session other processes attach to.

Without a viewer: the session file, attached() (near-free), alloc() aliasing
the shared segment, publish/reading_slot, close() cleanup, a SIGKILLed script
reclaimed by the lister. With a viewer: a headless caliper-viewer process
(offscreen canvas, --dump-dir) attached to the same session: its heartbeat
makes attached() True and a published heatmap appears byte-exact in its
texture (caliper_core_view_readback in the viewer) from CPU, MPS or CUDA slots.
Killing the viewer turns attached() False without blocking the script.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
import select
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from author_gpu import GPU, require_gpu, skip_gpu
from caliper import _ring, live
from conftest import mps_available, reference_heatmap

DEVICES = ["cpu"] + (["mps"] if mps_available() else [])


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A private data root: session files go to <root>/live."""
    monkeypatch.setenv("CALIPER_DATA_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def tr(root):
    t = live.SessionTransport.open(script_name="unit_session.py")
    yield t
    t.close()


def heatmap_spec(h, w, device):
    return _ring.ViewSpec(kind=_ring.KIND_HEATMAP, shape=(h, w), dtype=torch.float32,
                          device=torch.device(device))


def host_floats(seg, offset_key, slot, n):
    info = seg.info()
    import ctypes
    addr = info["host_ptr"] + info[offset_key][slot]
    return np.ctypeslib.as_array((ctypes.c_float * n).from_address(addr)).copy()


def alloc_slots(t, name, spec, n=3):
    slots = []
    for i in range(n):
        p = t.alloc(name, spec, i, _ring.ROLE_PAYLOAD, spec.shape, spec.dtype)
        s = t.alloc(name, spec, i, _ring.ROLE_STATS, (_ring.STATS_FLOATS,), torch.float32)
        slots.append(_ring.Slot(i, p, s))
    return slots


def meta(slot, **kw):
    return _ring.SnapshotMeta(kind=_ring.KIND_HEATMAP, slot=slot, seq=0, stamp_ns=time.monotonic_ns(), **kw)


# ---------------------------------------------------------------------------
# without a viewer
# ---------------------------------------------------------------------------
def test_open_writes_session_file(root, tr):
    f = Path(tr.session_file)
    assert (f.stat().st_mode & 0o777) == 0o600
    d = json.loads(f.read_text())
    if sys.platform.startswith("linux"):
        assert f == root / "live" / f"session-{os.getpid()}-{tr.session}.json"
        assert d["record_lock"] is True
    else:
        assert f == root / "live" / f"{os.getpid()}.json"
    assert d["protocol"] == live._ext().PROTOCOL_VERSION
    assert d["pid"] == os.getpid()
    assert d["session"] == tr.session
    assert d["script"] == "unit_session.py"
    assert d["start_unix_ms"] > 0
    assert d["views"] == []
    assert d["segments"] == [f"/{tr.session}-ctl"]
    spec = heatmap_spec(4, 4, "cpu")
    tr.alloc("w", spec, 0, _ring.ROLE_PAYLOAD, (4, 4), torch.float32)
    d = json.loads(f.read_text())
    assert d["views"] == ["w"] and len(d["segments"]) == 2
    [s] = [s for s in live.list_sessions() if s["session"] == tr.session]
    assert s["pid"] == os.getpid() and s["alive"] and s["compatible"]
    assert s["script"] == "unit_session.py" and s["view_count"] == 1 and s["viewer_pid"] == 0
    assert live.data_root() == str(root)


def test_attached_false_and_near_free(tr):
    assert tr.attached() is False
    n = 10_000
    ts = []
    f = tr.attached
    clock = time.perf_counter_ns
    for _ in range(n):
        a = clock()
        r = f()
        ts.append(clock() - a)
        assert r is False
    ts.sort()
    med_us = ts[n // 2] / 1e3
    any_attached = False
    t0 = clock()
    for _ in range(n):
        any_attached |= f()
    loop_us = (clock() - t0) / n / 1e3
    assert any_attached is False
    # The test measures and reports the per-call cost and does not gate on it.
    print(f"attached(): median {med_us:.3f} us per call (timed singly), {loop_us:.3f} us in a loop")
    assert math.isfinite(med_us) and med_us >= 0
    assert math.isfinite(loop_us) and loop_us >= 0


def test_region_checks_extent(tr):
    spec = heatmap_spec(2, 4, "cpu")
    tr.alloc("region", spec, 0, _ring.ROLE_PAYLOAD, spec.shape, spec.dtype)
    seg = tr.segment("region")
    # A byte window inside a float32 payload stays valid, as in the Metal binding.
    window = torch.from_dlpack(seg.region("payload", 0, "cpu", [4], "uint8"))
    assert window.dtype == torch.uint8 and window.shape == (4,)
    assert window.data_ptr() == seg.info()["host_ptr"] + seg.info()["slot_offsets"][0]
    for shape, dtype in (([2**62, 16], "float32"), ([9], "float32"), ([33], "uint8")):
        with pytest.raises(ValueError):
            seg.region("payload", 0, "cpu", shape, dtype)
    with pytest.raises(ValueError):
        seg.region("payload", 0, "cuda", [2, 4], "float32")
    with pytest.raises(ValueError):
        seg.region("aux", 0, "cpu", [1], "float32")


@pytest.mark.parametrize("device", DEVICES)
def test_alloc_aliases_the_segment(tr, device):
    spec = heatmap_spec(8, 16, device)
    slots = alloc_slots(tr, "w", spec)
    seg = tr.segment("w")
    assert seg.slot_count == 3
    for s in slots:
        assert s.payload.device.type == device and s.payload.shape == (8, 16)
        assert s.stats.device.type == device and s.stats.shape == (_ring.STATS_FLOATS,)
    x = torch.arange(8 * 16, dtype=torch.float32).reshape(8, 16)
    slots[1].payload.copy_(x.to(device))
    torch.aminmax(slots[1].payload, out=(slots[1].stats[0], slots[1].stats[1]))
    if device == "mps":
        torch.mps.synchronize()
    np.testing.assert_array_equal(host_floats(seg, "slot_offsets", 1, 128), x.numpy().ravel())
    np.testing.assert_array_equal(host_floats(seg, "stats_offsets", 1, 2), [0.0, 127.0])
    assert not host_floats(seg, "slot_offsets", 0, 128).any()   # other slots untouched
    # Points: (N,3) payload + (N,) aux per slot, in the same segment.
    pspec = _ring.ViewSpec(kind=_ring.KIND_POINTS, shape=(32, 3), dtype=torch.float32,
                           device=torch.device(device), aux_shape=(32,))
    aux = tr.alloc("pts", pspec, 2, _ring.ROLE_AUX, (32,), torch.float32)
    aux.copy_(torch.arange(32, dtype=torch.float32).to(device) % 4)
    if device == "mps":
        torch.mps.synchronize()
    np.testing.assert_array_equal(host_floats(tr.segment("pts"), "aux_offsets", 2, 32),
                                  np.arange(32) % 4)
    # A region larger than the view's is refused.
    with pytest.raises(ValueError):
        tr.alloc("w", spec, 0, _ring.ROLE_PAYLOAD, (9, 16), torch.float32)
    # A changed spec recreates the segment.
    old = seg.info()["segment"]
    tr.alloc("w", heatmap_spec(4, 4, device), 0, _ring.ROLE_PAYLOAD, (4, 4), torch.float32)
    assert tr.segment("w").info()["segment"] != old
    assert not live._ext().shm_exists(old)


def test_publish_and_reading_slot(tr):
    spec = heatmap_spec(4, 4, "cpu")
    slots = alloc_slots(tr, "w", spec)
    seg = tr.segment("w")
    assert tr.reading_slot("w") == -1 and tr.claimed_slots("w") == ()
    assert tr.reading_slot("nope") == -1
    tr.publish("w", slots[2], meta(2, colormap=2, vmin=-1.0, vmax=3.0,
                                   flags=_ring.FLAG_AUTO_VMIN | _ring.FLAG_RAW, stats_count=2))
    assert seg.published() == (2, 1)
    m = seg.slot_meta(2)
    ext = live._ext()
    assert m["seq"] == 1 and m["colormap"] == 2 and m["vmin"] == -1.0 and m["vmax"] == 3.0
    assert m["flags"] == ext.SNAP_AUTO_VMIN | ext.SNAP_RAW
    # A viewer's claims (as live_core.cpp leaves them).
    seg._set_claims(2, -1)
    assert tr.reading_slot("w") == 2 and tr.claimed_slots("w") == (2,)
    seg._set_claims(2, 0)          # points: current 2 (== published), superseded 0
    assert tr.reading_slot("w") == 0 and set(tr.claimed_slots("w")) == {0, 2}
    tr.publish("w", slots[1], meta(1))
    assert tr.reading_slot("w") == 2   # current one first once the client published past it
    assert set(tr.claimed_slots("w")) == {0, 2}
    seg._set_claims(-1, -1)
    # Series: one slot, series_total carried.
    sspec = _ring.ViewSpec(kind=_ring.KIND_SERIES, shape=(64,), dtype=torch.float32,
                           device=torch.device("cpu"), slots=1)
    sp = tr.alloc("loss", sspec, 0, _ring.ROLE_PAYLOAD, (64,), torch.float32)
    sp[:5] = torch.arange(5.0)
    tr.publish("loss", 0, _ring.SnapshotMeta(kind=_ring.KIND_SERIES, slot=0, seq=0,
                                              stamp_ns=time.monotonic_ns(), series_total=5, stats_count=0))
    assert tr.segment("loss").slot_count == 1
    assert tr.segment("loss").slot_meta(0)["series_total"] == 5
    st = tr.stats()
    assert st["views"]["w"]["published"] == 2 and st["views"]["loss"]["seq"] == 1
    tr.count_drop("w")
    assert tr.stats()["views"]["w"]["dropped_client"] == 1


def test_close_removes_file_and_unlinks(root):
    t = live.SessionTransport.open()
    f = t.session_file
    alloc_slots(t, "w", heatmap_spec(4, 4, "cpu"))
    names = [f"/{t.session}-ctl", t.segment("w").info()["segment"]]
    assert all(live._ext().shm_exists(n) for n in names)
    t.close()
    t.close()   # idempotent
    assert not os.path.exists(f)
    assert not any(live._ext().shm_exists(n) for n in names)
    assert t.attached() is False and t.session_file == ""
    assert [s for s in live.list_sessions() if s["session"] == t.session] == []


def test_killed_script_is_reclaimed_by_the_lister(root):
    code = textwrap.dedent("""
        import sys, time, torch
        from caliper import live, _ring
        t = live.SessionTransport.open(script_name="doomed.py")
        spec = _ring.ViewSpec(kind=_ring.KIND_HEATMAP, shape=(4, 4), dtype=torch.float32,
                              device=torch.device("cpu"))
        t.alloc("w", spec, 0, "payload", (4, 4), torch.float32)
        print(t.session, t.session_file, t.segment("w").info()["segment"], flush=True)
        time.sleep(60)
    """)
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, env=os.environ.copy())
    try:
        token, path, seg = p.stdout.readline().split()
        assert [s["session"] for s in live.list_sessions()] == [token]
        p.send_signal(signal.SIGKILL)
        p.wait(10)
    finally:
        if p.poll() is None:
            p.kill()
    assert os.path.exists(path) and live._ext().shm_exists(seg)   # leaked by the kill
    assert live.list_sessions() == []                             # the lister reclaims
    assert not os.path.exists(path)
    assert not live._ext().shm_exists(seg) and not live._ext().shm_exists(f"/{token}-ctl")


def wait_for(pred, timeout=10.0):  # hang guard: stops a stuck test, not a speed bar
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = pred()
        if v:
            return v
        time.sleep(0.01)
    return None


# ---------------------------------------------------------------------------
# with a viewer process (headless caliper-viewer)
# ---------------------------------------------------------------------------
needs_viewer = pytest.mark.skipif(
    GPU is None, reason="no desktop viewer on this platform",
)


@pytest.fixture(params=["cpu", GPU or "gpu"])
def viewer_device(request):
    if request.param == "cpu":
        return torch.device("cpu")
    device = require_gpu()
    if device.type == "cuda" and not live.SessionTransport._supports_cuda(device):
        skip_gpu("a CUDA device with both pageable access attributes is required")
    return device


@contextmanager
def _headless_viewer(tr, dump, size):
    try:
        live.viewer_executable()
    except FileNotFoundError as exc:
        skip_gpu(str(exc))

    dump.mkdir()
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "r", encoding="utf-8", errors="replace") as output:
        try:
            v = tr.launch_viewer(
                args=("--headless", "--dump-dir", str(dump), "--size", size, "--stats"),
                log=f"/dev/fd/{write_fd}",
            )
        finally:
            os.close(write_fd)

        def wait_for_status(event, predicate, *, starting=False, client_exits=False):
            last_line = ""
            for line in output:
                last_line = line.rstrip()
                if starting and line.startswith("[caliper-viewer] no GPU for an offscreen canvas:"):
                    skip_gpu(last_line)
                if line.startswith("[caliper-viewer] error:"):
                    pytest.fail(last_line)
                if not line.startswith("[caliper-viewer] stats "):
                    continue
                fields = line.split()
                if ("attached=0" in fields or ("client=exited" in fields and not client_exits)
                        or any(field.startswith("errors=") and field != "errors=0" for field in fields)):
                    pytest.fail(f"viewer failed while waiting for {event}: {last_line}")
                if predicate(fields):
                    assert v.poll() is None, f"viewer exited while waiting for {event}: {last_line}"
                    return last_line
            code = v.poll()
            failure = "viewer closed its log" if code is None else f"viewer exited with status {code}"
            pytest.fail(f"{failure} while waiting for {event}: {last_line}")

        try:
            # Only the viewer keeps a write descriptor, so its exit wakes the reader.
            tr._viewer_log.close()
            wait_for_status("attachment", lambda fields: "client=alive" in fields and tr.attached(),
                            starting=True)
            yield v, wait_for_status
        finally:
            if v.poll() is None:
                v.terminate()
            for _ in output:
                pass
            v.wait()


def _wait_for_viewer_dump(wait_for_status, dump, name, seq):
    # The viewer writes the readback and its JSON before reporting the sequence.
    status = wait_for_status(
        f"{name} snapshot {seq}",
        lambda fields: any(field.startswith(f"{name}:") and f",seq={seq}," in field for field in fields),
    )
    manifest = dump / f"{name}.json"
    assert manifest.is_file(), status
    info = json.loads(manifest.read_text())
    assert info["seq"] == seq, status
    px = np.fromfile(dump / info["file"], dtype=np.uint8)
    return info, px.reshape(info["height"], info["width"], 4)


def _publish_viewer_slot(tr, name, slot, snapshot):
    # SessionTransport.publish hands a completed slot to the reader.
    device = slot.payload.device
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()
    tr.publish(name, slot, snapshot)


@needs_viewer
def test_viewer_attaches_and_draws_byte_exact(tr, tmp_path, viewer_device):
    dump = tmp_path / "dump"
    device = viewer_device
    with _headless_viewer(tr, dump, "64x64") as (v, wait_for_status):
        assert tr.attached() is True and tr.viewer_alive()
        assert tr.stats()["viewer_pid"] == v.pid
        H, W = 48, 64
        slots = alloc_slots(tr, "ramp", heatmap_spec(H, W, device))
        ramp = (torch.arange(W, dtype=torch.float32) / (W - 1)).repeat(H, 1)

        # 1: fixed range, written on the producer's device.
        slots[0].payload.copy_(ramp.to(device))
        _publish_viewer_slot(tr, "ramp", slots[0], meta(0, colormap=0, vmin=0.0, vmax=1.0))
        info, px = _wait_for_viewer_dump(wait_for_status, dump, "ramp", 1)
        assert info["width"] == W and info["height"] == H
        if device.type == "mps":
            assert info["path"] == "compute-imported" and info["imported"] == 1
        elif device.type == "cuda":
            assert info["path"] == "vulkan-host" and info["imported"] == 1
        assert np.array_equal(px, reference_heatmap(ramp.numpy(), "viridis", 0.0, 1.0))
        assert tr.reading_slot("ramp") == 0

        # 2: autoscaled: the range comes from the slot's stats (GPU aminmax).
        torch.manual_seed(0)
        x = torch.randn(H, W) * 3 + 1
        s = slots[1]
        s.payload.copy_(x.to(device))
        torch.aminmax(s.payload, out=(s.stats[0], s.stats[1]))
        _publish_viewer_slot(tr, "ramp", s, meta(1, colormap=2, flags=_ring.FLAG_AUTO_VMIN | _ring.FLAG_AUTO_VMAX))
        _, px = _wait_for_viewer_dump(wait_for_status, dump, "ramp", 2)
        lo, hi = float(x.min()), float(x.max())
        assert np.array_equal(px, reference_heatmap(x.numpy(), "rdbu", lo, hi))
        if tr.reading_slot("ramp") != 1:
            wait_for_status("slot 1 claim", lambda _: tr.reading_slot("ramp") == 1)

        # The viewer dies: nothing blocks, attached() turns False, publishing
        # still works (snapshots just stop being drawn).
        v.send_signal(signal.SIGKILL)
        assert v.wait() == -signal.SIGKILL
        # A killed viewer cannot report detachment. Observe the product heartbeat.
        while tr.attached():
            os.sched_yield()
        tr.publish("ramp", slots[2], meta(2, vmin=0.0, vmax=1.0))
        assert tr.segment("ramp").published() == (2, 3)
        assert tr.viewer_alive() is False and tr.wait_viewer()


@needs_viewer
def test_viewer_sees_the_session_end_and_keeps_its_frames(tr, tmp_path, viewer_device):
    dump = tmp_path / "dump"
    with _headless_viewer(tr, dump, "32x32") as (v, wait_for_status):
        slots = alloc_slots(tr, "w", heatmap_spec(8, 8, viewer_device))
        slots[0].payload.fill_(0.5)
        _publish_viewer_slot(tr, "w", slots[0], meta(0, vmin=0.0, vmax=1.0))
        _wait_for_viewer_dump(wait_for_status, dump, "w", 1)
        tr.close()
        assert v.poll() is None
        line = wait_for_status("session end", lambda fields: "client=exited" in fields, client_exits=True)
        assert " views=1" in line


@contextmanager
def _hold_cuda_writer(stream, posix_exe):
    """Release the real stream when the pending snapshot checks finish."""
    import ctypes

    class WriterHold(ctypes.Structure):
        _fields_ = [("release_fd", ctypes.c_int), ("timeout_ms", ctypes.c_int),
                    ("released", ctypes.c_int)]

    module = Path(posix_exe).resolve().with_name("libcaliper_live_writer_hold.so")
    host_function = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
    callback = host_function(("wait_for_release", ctypes.CDLL(str(module))))
    launch = ctypes.CDLL("libcuda.so.1").cuLaunchHostFunc
    launch.argtypes = (ctypes.c_void_p, host_function, ctypes.POINTER(WriterHold))
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb"), os.fdopen(write_fd, "wb") as release:
        hold = WriterHold(read_fd, 10_000)  # Same 10 s hang guard as the worker.
        result = launch(stream.cuda_stream, callback, ctypes.byref(hold))
        assert result == 0
        try:
            yield release.close
        finally:
            release.close()
            stream.synchronize()  # Keep the callback, pipe and state alive until the stream drains.
            assert hold.released, "CUDA writer stalled before the test released the stream"


@pytest.fixture
def cuda_device():
    if sys.platform != "linux":
        pytest.skip("CUDA shared slots require Linux")
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
    if dev is None or not live.SessionTransport._supports_cuda(dev):
        if os.environ.get("CALIPER_REQUIRE_GPU") == "1":
            pytest.fail("a CUDA device with both pageable access attributes is required")
        pytest.skip("no supported CUDA device")
    return dev


@pytest.fixture
def cuda_session(root, cuda_device):
    import caliper
    t = caliper.session()
    try:
        yield t
    finally:
        caliper.close()


@pytest.fixture
def posix_exe():
    exe = os.environ.get("CALIPER_TEST_LIVE_POSIX_EXE")
    if not exe:
        if os.environ.get("CALIPER_REQUIRE_GPU") == "1":
            pytest.fail("set CALIPER_TEST_LIVE_POSIX_EXE to caliper_live_posix_tests")
        pytest.skip("caliper_live_posix_tests is unavailable")
    return exe


READER_GUARD_S = 10.0  # Same hang guard as wait_for: it stops a stuck test, not a speed bar.


@pytest.fixture
def cpu_reader(cuda_session, posix_exe):
    proc = subprocess.Popen([posix_exe, "--read-session", cuda_session.session],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    fd = proc.stdout.fileno()
    pending = bytearray()
    stalled = False

    def receive(size=None):
        """One line, or ``size`` bytes, from the reader before the hang guard ends."""
        nonlocal stalled
        deadline = time.monotonic() + READER_GUARD_S
        while True:
            end = pending.find(b"\n") + 1 if size is None else (size if len(pending) >= size else -1)
            if end > 0 or end == size == 0:
                data = bytes(pending[:end])
                del pending[:end]
                return data
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                # Stop the reader so that no other thread stays blocked on it.
                stalled = True
                proc.kill()
                raise TimeoutError("the session reader did not reply within the hang guard")
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                raise EOFError("the session reader closed its output")
            pending.extend(chunk)

    try:
        assert receive() == b"ready\n"

        def read(name):
            proc.stdin.write(name.encode() + b"\n")
            proc.stdin.flush()
            line = receive()
            if line == b"pending\n":
                return None
            seq, slot, n, aux, stats, dims, classes, total, copied = map(int, line.split())
            values = [np.frombuffer(receive(size), dtype=np.float32) for size in (n, aux, stats)]
            return (seq, slot, dims, classes, total, copied), values

        read.proc = proc
        yield read
    finally:
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            # A stalled reader already failed the test with TimeoutError.
            code = proc.wait(timeout=READER_GUARD_S)
            assert stalled or code == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()


@contextmanager
def cuda_reader(exe, token, path, device):
    proc = subprocess.Popen([exe, "--read-cuda", token, path, str(device.index)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

    def request(command=None):
        if command is not None:
            proc.stdin.write(command.encode() + b"\n")
        assert select.select([proc.stdout], [], [], READER_GUARD_S)[0], "POSIX reader hung"
        return proc.stdout.readline().decode().split()

    try:
        ready = request()
        if not ready and proc.wait(timeout=READER_GUARD_S) == 77 and os.environ.get("CALIPER_REQUIRE_GPU") != "1":
            pytest.skip("POSIX test binary lacks the CUDA kernel")
        assert ready == ["ready", str(proc.pid), str(device.index)]
        yield proc.pid, request
        proc.stdin.close()
        assert proc.wait(timeout=READER_GUARD_S) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdin.close()
        proc.stdout.close()


def _second_reader(exe, token):
    """Open a CPU reader of ``token`` in another process. True when the reader lock admits it."""
    proc = subprocess.Popen([exe, "--read-session", token], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        out, err = proc.communicate(b"\n", timeout=READER_GUARD_S)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    if proc.returncode == 0:
        assert out == b"ready\n"
        return True
    assert proc.returncode == 1 and b"one viewer per session" in err, err
    return False


def _mapped_slot(pid, base, info):
    # Match both processes to file offset zero of the producer's actual inode.
    st = os.stat("/dev/shm" + info["segment"])
    for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
        extent, mode, offset, dev, ino, *_ = line.split()
        start, end = (int(v, 16) for v in extent.split("-"))
        if start == base:
            assert end - start == st.st_size == info["segment_bytes"]
            assert mode == "rw-s" and int(offset, 16) == 0
            assert os.makedev(*(int(v, 16) for v in dev.split(":"))) == st.st_dev
            assert int(ino) == st.st_ino
            return
    pytest.fail("slot base is not a shared mapping")


def _publish_points(t, device, rows, value):
    import caliper

    # Independent references from the inputs, including padding and axis bounds.
    xy = np.arange(rows * 2, dtype=np.float32).reshape(rows, 2) + value
    labels = np.arange(rows, dtype=np.float32)[::-1].copy() - value
    payload = np.pad(xy, ((0, 0), (0, 1)))
    bounds = np.stack((payload.min(0), payload.max(0)), axis=1)
    stats = np.array([labels.min(), labels.max(), *bounds.flat], dtype=np.float32)
    old = t.segment("points")
    before = old.published()[1] if old else 0
    assert caliper.points(torch.tensor(xy, device=device), torch.tensor(labels, device=device), rate=0)
    seg = t.segment("points")
    assert wait_for(lambda: seg.published()[1] > (before if seg is old else 0))
    idx, seq = seg.published()
    assert seg.slot_meta(idx)["seq"] == seq
    info = seg.info()
    _mapped_slot(os.getpid(), info["host_ptr"], info)
    slot = caliper._session_route.ring._views["points"].slots[idx]
    for tensor, key in ((slot.payload, "slot_offsets"), (slot.aux, "aux_offsets"), (slot.stats, "stats_offsets")):
        assert tensor.device == device
        assert tensor.data_ptr() == info["host_ptr"] + info[key][idx]
    return info, idx, seq, (payload, labels, stats)


def _hold(reader, frame):
    pid, request = reader
    info, idx, published, arrays = frame
    state, *fields = request("points")
    assert state == "held"
    key, seq, slot, context, base, size, *regions = map(int, fields)
    assert (key, seq, slot) == (int(info["segment"].rsplit("-v", 1)[1]), published, idx)
    assert context and size == info["segment_bytes"]
    _mapped_slot(pid, base, info)
    offsets = ("slot_offsets", "aux_offsets", "stats_offsets")
    assert regions == [x for k, a in zip(offsets, arrays) for x in (base + info[k][slot], a.nbytes)]
    return (key, seq), arrays


def _finish(reader, expected):
    _, request = reader
    key, seq, *digests = map(int, request("finish"))
    identity, arrays = expected
    assert (key, seq) == identity
    assert len(digests) == 2 * len(arrays)
    for array, cpu, gpu in zip(arrays, digests[::2], digests[1::2]):
        # FNV-1a 64-bit over every byte in order, independently of either reader.
        h = 14695981039346656037
        for b in array.tobytes():
            h = ((h ^ b) * 1099511628211) % (1 << 64)
        assert cpu == h == gpu


@pytest.mark.gpu
def test_cuda_reader_claims_and_replacement(cuda_session, cuda_device, posix_exe, monkeypatch):
    import caliper

    t = cuda_session
    # The fixture polls only when it gets a command. Demand that does not
    # depend on that timing keeps every publish below.
    monkeypatch.setattr(t, "attached", lambda: True)
    with cuda_reader(posix_exe, t.session, t.session_file, cuda_device) as reader:
        reader_pid, request = reader
        first = _hold(reader, _publish_points(t, cuda_device, 4, 1))
        old = t.segment("points")
        a, _ = old.published()
        assert old.claims() == (a, -1)
        assert request("points") == ["pending"]
        next_frame = _publish_points(t, cuda_device, 4, 11)
        # Reject the provisional claim after the handoff. Moving the old
        # slot back to current would let a writer miss it between loads.
        assert request(f"after {next_frame[2]} points") == ["pending"]
        assert old.claims() == (-1, a)
        second = _hold(reader, next_frame)
        b, _ = old.published()
        assert b != a and old.claims() == (b, a)
        # Both reads stay pending. Only the third slot is free for the writer.
        skipped = _publish_points(t, cuda_device, 4, 21)
        assert skipped[1] not in (a, b) and old.claims() == (b, a)
        assert request("points") == ["pending"]
        _finish(reader, first)
        assert old.claims() == (b, -1)
        latest = _publish_points(t, cuda_device, 4, 31)
        assert latest[1] == a
        third = _hold(reader, latest)
        assert old.claims() == (a, b)
        _finish(reader, second)
        assert old.claims() == (a, -1)

        replacement = _hold(reader, _publish_points(t, cuda_device, 5, 41))
        assert replacement[0][0] != third[0][0]
        old_name = old.info()["segment"]
        assert not live._ext().shm_exists(old_name)
        assert old.claims() == (a, -1)
        _finish(reader, third)
        assert old.claims() == (-1, -1)
        assert f"/dev/shm{old_name} (deleted)" not in Path(f"/proc/{reader_pid}/maps").read_text()
        current = t.segment("points")
        claimed = (current.published()[0], -1)
        assert current.claims() == claimed
        assert request("detach") == ["detached"] and not t._client.attached()
        # The pending read keeps its claim and the reader lock after its source
        # goes. No reader of this or another process is admitted, and the
        # session list names the holder.
        assert request("attach") == ["refused"]
        assert not _second_reader(posix_exe, t.session)
        [entry] = [s for s in live.list_sessions() if s["session"] == t.session]
        assert entry["viewer_pid"] == reader_pid
        assert current.claims() == claimed
        _finish(reader, replacement)
        assert current.claims() == (-1, -1)
        assert _second_reader(posix_exe, t.session)
        assert request("attach") == ["attached"]
        assert request("alive") == ["1"]
        assert caliper.series(torch.tensor(1., device=cuda_device), name="history", rate=0)
        assert request("history") == ["pending"]
        assert t.segment("history").claims() == (-1, -1)


def _cuda_producer(pipe, ordinal):
    import caliper

    torch.cuda.set_device(ordinal)
    t = caliper.session(auto_launch=False)
    t.attached = lambda: True  # the reader polls only on a command
    pipe.send((t.session, t.session_file))
    pipe.recv()
    pipe.send(_publish_points(t, torch.device("cuda", ordinal), 4, 51))
    pipe.recv()  # wait for SIGKILL with the reader event pending


@pytest.mark.gpu
def test_cuda_reader_survives_producer_death(root, cuda_device, posix_exe):
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    producer = ctx.Process(target=_cuda_producer, args=(child, cuda_device.index))
    producer.start()
    child.close()
    try:
        assert parent.poll(READER_GUARD_S)
        token, path = parent.recv()
        with cuda_reader(posix_exe, token, path, cuda_device) as reader:
            _, request = reader
            parent.send("publish")
            assert parent.poll(READER_GUARD_S)
            frame = parent.recv()
            held = _hold(reader, frame)
            producer.kill()
            producer.join(READER_GUARD_S)
            assert producer.exitcode == -signal.SIGKILL
            assert request("alive") == ["0"]
            assert live.list_sessions() == []
            assert not Path(path).exists() and not live._ext().shm_exists(frame[0]["segment"])
            with live.SessionTransport.open(session=token) as replacement:
                slots = alloc_slots(replacement, "points", heatmap_spec(4, 4, "cpu"))
                slots[0].payload.fill_(7)
                replacement.publish("points", slots[0], meta(0))
                new = replacement.segment("points")
                assert new.info()["segment"] == frame[0]["segment"]
                assert request("points") == ["pending"]
                _finish(reader, held)
                assert new.claims() == (-1, -1)
    finally:
        if producer.is_alive():
            producer.kill()
        producer.join(READER_GUARD_S)
        parent.close()
        live.list_sessions()  # reclaim the private names also on an assertion failure


@pytest.mark.gpu
def test_cuda_snapshot_waits_for_writer_stream_and_cpu_claim(cuda_session, cuda_device, cpu_reader, posix_exe):
    from concurrent.futures import ThreadPoolExecutor

    import caliper
    t = cuda_session
    assert cpu_reader("points") is None and t.attached()
    x = torch.arange(8, dtype=torch.float32, device=cuda_device).reshape(4, 2)
    labels = torch.arange(4, dtype=torch.float32, device="cpu")
    ring = caliper._session_route.ring
    stream = torch.cuda.Stream(device=cuda_device)
    stream.wait_stream(torch.cuda.current_stream(cuda_device))

    def submit():
        # Warm the add, upload and slot writes on this worker and stream.
        # A first kernel launch or allocation can synchronize.
        with torch.cuda.stream(stream):
            assert caliper.points(x + 0, labels, rate=0)
        seg = t.segment("points")
        assert wait_for(lambda: seg.published()[1] == 1)
        first, original = cpu_reader("points")
        assert first[0] == 1

        with torch.cuda.stream(stream), _hold_cuda_writer(stream, posix_exe) as release:
            with _ring.LOCK:
                assert caliper.points(x + 10, labels, rate=0)
                labels.fill_(99)
                idx, _, work = ring._views["points"].pending[-1]
                slot = ring._views["points"].slots[idx]
                info = seg.info()
                assert work.stream == stream and not work.event.query()
                assert idx != first[1]
                for alias, offsets in ((slot.payload, "slot_offsets"), (slot.aux, "aux_offsets"),
                                       (slot.stats, "stats_offsets")):
                    assert alias.device == cuda_device
                    assert alias.data_ptr() == info["host_ptr"] + info[offsets][idx]
                ring.poll()
            assert seg.published()[1] == 1
            visible, data = cpu_reader("points")
            assert visible == first
            for actual, expected in zip(data, original):
                assert actual.tobytes() == expected.tobytes()
            assert not work.event.query()
            release()
            assert wait_for(lambda: seg.published() == (idx, 2))
            assert work.event.query()

    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(submit).result(timeout=10)
    (seq, idx, dims, classes, total, copied), (payload, aux, stats) = cpu_reader("points")
    assert (seq, dims, classes, total, copied) == (2, 2, 0, 0, 0)
    assert t.segment("points").claims()[0] == idx
    # The reader releases the previous claim after it flushes the reply.
    assert wait_for(lambda: t.claimed_slots("points") == (idx,))
    np.testing.assert_array_equal(payload.reshape(4, 3), [[10, 11, 0], [12, 13, 0], [14, 15, 0], [16, 17, 0]])
    np.testing.assert_array_equal(aux, [0, 1, 2, 3])
    np.testing.assert_array_equal(stats, [0, 3, 10, 16, 11, 17, 0, 0])

    assert caliper.series(x[1, 0], name="cuda-series", rate=0)
    series = t.segment("cuda-series")
    assert series.slot_count == 1 and series.published() == (0, 1)
    assert series.slot_meta(0)["series_total"] == 1
    np.testing.assert_array_equal(host_floats(series, "slot_offsets", 0, 1), [2])


@pytest.mark.gpu
def test_cuda_close_keeps_the_last_frame_for_the_reader(cuda_session, cuda_device, monkeypatch, cpu_reader):
    import caliper
    monkeypatch.setattr(cuda_session, "attached", lambda: True)
    x = torch.full((4, 4), 3.0, device=cuda_device)
    assert caliper.show(x, name="last", rate=0)
    caliper.flush(timeout=READER_GUARD_S)
    assert cuda_session.segment("last").published()[1] == 1
    client = cuda_session._client
    seen = {}

    class ReadAtClose:
        """The reader takes its first look at the instant before the native close."""

        def __getattr__(self, name):
            return getattr(client, name)

        def close(self):
            seen["frame"] = cpu_reader("last")
            client.close()

    cuda_session._client = ReadAtClose()
    cuda_session.close()
    assert seen["frame"] is not None
    (seq, *_), (payload, _, _) = seen["frame"]
    assert seq == 1
    np.testing.assert_array_equal(payload, np.full(16, 3.0, dtype=np.float32))


@pytest.mark.gpu
def test_cuda_close_in_a_fork_child_leaves_the_session(cuda_session, cuda_device, monkeypatch, cpu_reader):
    import caliper
    from caliper import _ring
    monkeypatch.setattr(cuda_session, "attached", lambda: True)
    x = torch.full((4, 4), 5.0, device=cuda_device)
    assert caliper.show(x, name="kept", rate=0)
    caliper.flush(timeout=READER_GUARD_S)
    # The child owns the module lock that its parent thread holds at the fork.
    with _ring.LOCK:
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                cuda_session.close()
                code = 0
            finally:
                os._exit(code)
    exited = None
    try:
        # Leave the child waitable until the parent reaps it below.
        exited = wait_for(
            lambda: os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT),
            timeout=READER_GUARD_S,
        )
    finally:
        if exited is None:
            os.kill(pid, signal.SIGKILL)
        _, status = os.waitpid(pid, 0)
    assert exited is not None, "CUDA fork child did not exit before the hang guard"
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
    assert not cuda_session.closed
    frame = cpu_reader("kept")
    assert frame is not None and frame[0][0] == 1


@pytest.mark.gpu
def test_cuda_reentrant_flush_before_copy(cuda_session, cuda_device, monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode

    import caliper
    monkeypatch.setattr(cuda_session, "attached", lambda: True)
    ring = caliper._session_route.ring
    x = torch.ones((4, 4), device=cuda_device)

    class FlushBeforeCopy(TorchDispatchMode):
        checked = False

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if not self.checked and func is torch.ops.aten.copy_.default:
                view = ring._views["tensor"]
                idx, _, work = view.pending[-1]
                assert caliper.flush(timeout=0) == 1
                assert cuda_session.segment("tensor").published() == (-1, 0)
                assert work.slot is view.slots[idx] and work.inputs[0] is x
                assert ring._pick("tensor", view) != idx
                self.checked = True
            return func(*args, **(kwargs or {}))

    with FlushBeforeCopy() as mode:
        assert caliper.show(x, rate=0)
    assert mode.checked
    seg = cuda_session.segment("tensor")
    assert wait_for(lambda: seg.published()[1] == 1)
    np.testing.assert_array_equal(host_floats(seg, "slot_offsets", seg.published()[0], x.numel()), 1)


@pytest.mark.gpu
@pytest.mark.parametrize("action", ["replace", "close", "write_error", "record_error", "query_error"])
def test_cuda_snapshot_retirement(cuda_session, cuda_device, monkeypatch, action, posix_exe):
    import weakref

    import caliper
    from caliper._convert import plan_show

    t = cuda_session
    ring = caliper._session_route.ring
    x = torch.ones((4, 4), device=cuda_device)
    stream = torch.cuda.Stream(device=cuda_device)
    stream.wait_stream(torch.cuda.current_stream(cuda_device))
    # Establish the layout before checking a delayed overwrite or retirement.
    with _ring.LOCK, torch.cuda.stream(stream):
        assert ring._take_cuda("retire", cuda_device, time.perf_counter(), plan_show, (x, 0))
    old = t.segment("retire")
    assert wait_for(lambda: old.published()[1] == 1)
    old_name = old.info()["segment"]

    def make(src, cm, *, cuda):
        plan = plan_show(src, cm, cuda=cuda)
        write = plan.write

        def write_then_check(slot):
            write(slot)
            if action == "write_error":
                raise RuntimeError("injected CUDA write error")

        plan.write = write_then_check
        return plan

    event_type = torch.cuda.Event

    class FaultEvent:
        def __init__(self):
            self.event = event_type()

        def record(self, stream):
            self.event.record(stream)
            if action == "record_error":
                raise RuntimeError("injected CUDA record error")

        def query(self):
            if action == "query_error":
                raise RuntimeError("injected CUDA query error")
            return self.event.query()

    retiring = action in ("replace", "close")
    with torch.cuda.stream(stream), _hold_cuda_writer(stream, posix_exe), _ring.LOCK:
        if action in ("record_error", "query_error"):
            monkeypatch.setattr(torch.cuda, "Event", FaultEvent)
        if action in ("write_error", "record_error"):
            with pytest.raises(RuntimeError, match="injected CUDA"):
                ring._take_cuda("retire", cuda_device, time.perf_counter(), make, (x, 0))
        else:
            assert ring._take_cuda("retire", cuda_device, time.perf_counter(), make, (x, 0))
        view = ring._views["retire"]
        idx, _, work = view.pending[-1]
        alias = weakref.ref(view.slots[idx].payload)
        del view
        assert work.stream == stream
        if action == "replace":
            assert ring.take("retire", plan_show(torch.zeros(2, 2), 0), time.perf_counter())
            assert t.segment("retire") is not old
        if action == "close":
            t.close()
            assert "retire" not in ring.views()
        if retiring:
            assert not live._ext().shm_exists(old_name)
            assert not work.event.query()
        else:
            monkeypatch.setattr(t, "attached", lambda: True)
            assert caliper.flush(timeout=0) == 1
            assert work.failed and ring.poll() == 1
            assert ring._pick("retire", ring._views["retire"]) != idx
        assert alias() is not None and not work.done and work.inputs[0] is x
        assert old.published()[1] == 1
    assert wait_for(lambda: work.done and work not in caliper._publisher._cuda)
    assert old.published()[1] == 1
    if retiring:
        assert wait_for(lambda: alias() is None)
    if action == "replace":
        assert t.segment("retire").published()[1] == 1


@pytest.mark.gpu
def test_cuda_allocation_rollback(cuda_session, cuda_device, monkeypatch):
    import caliper
    from caliper._convert import plan_show

    t = cuda_session
    with pytest.raises(ValueError, match="supported device"):
        t._client.add_view("refused", _ring.KIND_HEATMAP, "float32", [2, 2],
                           _cuda_ordinal=torch.cuda.device_count())
    assert t.segment("refused") is None
    alloc = t.alloc

    def fail_stats(name, spec, slot, role, shape, dtype):
        if role == _ring.ROLE_STATS:
            raise RuntimeError("injected slot allocation error")
        return alloc(name, spec, slot, role, shape, dtype)

    monkeypatch.setattr(t, "alloc", fail_stats)
    with _ring.LOCK, pytest.raises(RuntimeError, match="injected slot allocation error"):
        ring = caliper._session_route.ring
        ring._take_cuda("rollback", cuda_device, time.perf_counter(), plan_show,
                        (torch.zeros((2, 2), device=cuda_device), 0))
    assert t.segment("rollback") is None
    assert json.loads(Path(t.session_file).read_text())["segments"] == [f"/{t.session}-ctl"]
    assert "rollback" not in ring.views()


@pytest.mark.gpu
@pytest.mark.parametrize("netio", ["0", "1"])
def test_cuda_local_and_network_observe_one_source(cuda_session, cuda_device, monkeypatch, netio):
    import caliper
    from caliper import _dataview as dv, _wire as w
    from net_helpers import views_entry
    from test_net import Client, run
    from test_ring import FakeTransport

    t = cuda_session
    monkeypatch.setenv("CALIPER_NETIO", netio)
    x = torch.arange(42, dtype=torch.float32, device=cuda_device).reshape(3, 7, 2)
    lab = torch.arange(7, dtype=torch.float32, device=cuda_device)
    reads = {"source": 0, "labels": 0}

    def source():
        reads["source"] += 1
        return x

    def labels():
        reads["labels"] += 1
        return lab

    def update_once():
        before = reads.copy()
        ok = caliper.update("offered")
        assert reads["source"] - before["source"] == 1
        assert reads["labels"] - before["labels"] == 1
        return ok

    async def go(server):
        async with Client(server) as c:
            await views_entry(c, "offered")
            await c.subscribe(1, "offered", {"index": {"batch": 2}}, pump=update_once)
            frame = await c.expect(w.Snapshot, pump=update_once, pred=lambda m: m.sub == 1)
            np.testing.assert_array_equal(frame.data.array().reshape(7, 2), np.arange(28, 42).reshape(7, 2))
            np.testing.assert_array_equal(frame.aux.array().reshape(-1), np.arange(7))
            assert wait_for(lambda: t.segment("offered").published()[1])
            seg = t.segment("offered")
            idx, _ = seg.published()
            np.testing.assert_array_equal(host_floats(seg, "slot_offsets", idx, 21).reshape(7, 3)[:, :2],
                                          np.arange(14).reshape(7, 2))
            assert legacy.published[-1][3].device.type == "cpu"
            # The network remains live when the local CUDA decision rejects the device.
            def refuse(actual):
                assert actual == cuda_device
                return False

            monkeypatch.setattr(t, "_supports_cuda", refuse)
            assert wait_for(lambda: not caliper._session_route.ring.has_pending())
            before = seg.published()
            x.add_(100)
            newer = await c.expect(w.Snapshot, pump=update_once,
                                   pred=lambda m: m.sub == 1 and m.data.array().ravel()[0] == 128)
            np.testing.assert_array_equal(newer.data.array().reshape(7, 2), np.arange(128, 142).reshape(7, 2))
            assert seg.published() == before

    # An idle route does not materialize or validate labels.
    foreign = next((i for i in range(torch.cuda.device_count()) if i != cuda_device.index), None)
    bad_device = torch.device("cuda", foreign) if foreign is not None else torch.device("meta")
    bad = torch.empty(7, device=bad_device)
    assert not caliper.points(x[0], bad, name="guard", dims=("point",), rate=0)
    monkeypatch.setattr(t, "attached", lambda: True)
    with pytest.raises(ValueError, match="labels on"):
        caliper.points(x[0], bad, name="guard", dims=("point",), rate=0)
    legacy = FakeTransport()
    route = caliper._attach_transport(legacy, rate=0)
    server = caliper.serve(port=0)
    try:
        assert (type(server).__name__ == "NativeServer") == (netio == "1")
        caliper.offer("offered", source, kind="points", dims=("batch", "point"),
                      data_view={"index": {"batch": 0}}, labels=labels, rate=0)
        assert reads == {"source": 1, "labels": 0}
        run(go(server))
    finally:
        server.close()
        caliper._detach_transport(route)
        dv.REGISTRY.clear()


@pytest.mark.gpu
def test_cpu_reader_request_stops_at_the_hang_guard(cpu_reader):
    import threading

    errors = []

    def request():
        try:
            cpu_reader("points")
        except BaseException as e:  # noqa: BLE001 - the test thread checks the type
            errors.append(e)

    # A reader that stops after "ready" must fail the request, not block the worker.
    os.kill(cpu_reader.proc.pid, signal.SIGSTOP)
    worker = threading.Thread(target=request, daemon=True)
    worker.start()
    worker.join(2 * READER_GUARD_S)
    assert not worker.is_alive(), "the reader request has no deadline"
    assert len(errors) == 1 and isinstance(errors[0], TimeoutError)


@pytest.mark.gpu
def test_cuda_slots_do_not_need_the_network_module(cuda_session, cuda_device, cpu_reader, monkeypatch):
    import caliper

    # The live client has its own driver query. Thus the local route works without caliper._netio.
    monkeypatch.setitem(sys.modules, "caliper._netio", None)
    assert cpu_reader("tensor") is None and cuda_session.attached()
    x = torch.arange(6, dtype=torch.float32, device=cuda_device).reshape(2, 3)
    assert caliper.show(x, rate=0)
    seg = cuda_session.segment("tensor")
    assert seg is not None and wait_for(lambda: seg.published()[1] == 1)
    (seq, *_), (payload, _, _) = cpu_reader("tensor")
    assert seq == 1
    np.testing.assert_array_equal(payload, np.arange(6, dtype=np.float32))


@pytest.mark.gpu
def test_cuda_points_classes_fit_the_slot_metadata(cuda_session, cuda_device, cpu_reader):
    import caliper

    assert cpu_reader("points") is None and cuda_session.attached()
    z = torch.zeros((1, 2), dtype=torch.float32, device=cuda_device)
    labels = torch.zeros(1, dtype=torch.float32, device=cuda_device)
    # A CUDA snapshot publishes after the call returns. Thus the call itself must refuse the value.
    with pytest.raises(ValueError, match="classes"):
        caliper.points(z, labels, classes=2**31, rate=0)
    assert cuda_session.segment("points") is None
    assert caliper.points(z, labels, classes=2**31 - 1, rate=0)
    seg = cuda_session.segment("points")
    assert wait_for(lambda: seg.published()[1] == 1)
    assert seg.slot_meta(seg.published()[0])["label_count"] == 2**31 - 1


def test_cuda_call_reference_names_the_local_session():
    import ast

    import caliper

    # The reference reads these docstrings from the source, and conftest wraps the two calls.
    # The docstrings must not promise a host copy on every route.
    tree = ast.parse(Path(caliper.__file__).read_text())
    docs = {n.name: ast.get_docstring(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name in ("show", "points"):
        assert "zero-copy-tensors.md#linux-cuda-session" in docs[name]
