"""The window transport with its render thread (caliper.window(offscreen=True):
the real render thread on an offscreen canvas): the producer never blocks, MPS
snapshots never touch the host, the slot rule never shows a torn frame."""
import math
import time

import caliper
import numpy as np
import pytest
import torch
from caliper import _ring
from window_wait import wait_drawn

from conftest import live_views_or_skip, reference_heatmap, requires_mps


@pytest.fixture(scope="module")
def win():
    w = caliper.window(512, 512, offscreen=True)
    yield w
    caliper.close()


@requires_mps
def test_calls_never_block_on_queued_gpu_work(win, monkeypatch, mps_hold):
    live_views_or_skip()
    x = torch.rand(2048, 2048, device="mps")
    z = torch.randn(4096, 3, device="mps")
    y = torch.randint(0, 8, (4096,), device="mps")
    loss = torch.tensor(0.25, device="mps")
    calls = [("nb_x", lambda: caliper.show(x, "nb_x", vmin=0, vmax=1, rate=0)),
             ("nb_xa", lambda: caliper.show(x, "nb_xa", rate=0)),
             ("nb_p", lambda: caliper.points(z, y, "nb_p", classes=8, rate=0)),
             ("nb_h", lambda: caliper.histogram(x, "nb_h", rate=0)),
             ("nb_s", lambda: caliper.series(loss, "nb_s", rate=0))]
    for _, fn in calls:                    # create the views, complete their first snapshots
        fn()
    torch.mps.synchronize()
    wait_drawn(win)

    def boom(*args, **kw):
        raise AssertionError("host sync / readback on the snapshot path")

    results = {}
    with monkeypatch.context() as m:
        m.setattr(torch.mps, "synchronize", boom)
        for attr in ("item", "cpu", "numpy", "tolist"):
            m.setattr(torch.Tensor, attr, boom)
        for name, fn in calls:
            def call(name=name, fn=fn):
                took = fn()
                with caliper.LOCK:
                    pending = bool(win.ring._views[name].pending)
                return took, pending

            results[name] = mps_hold(call)
    # The native controller releases the stream only after the call reports its return.
    # A host sync or readback also raises through boom.
    for name, (took, pending) in results.items():
        assert took is True, name
        assert pending, f"{name}: the snapshot completed behind the closed MPS gate"
    torch.mps.synchronize()
    wait_drawn(win)
    st = win.stats()
    assert st["errors"] == 0, st["last_error"]
    ref = reference_heatmap(x.cpu().numpy(), "viridis", 0.0, 1.0)
    assert np.array_equal(caliper.view_readback("nb_x"), ref)


@requires_mps
def test_no_host_copy_for_mps(win):
    x = torch.rand(1024, 1024, device="mps")
    for auto in (False, True):
        name = f"hc{int(auto)}"
        kw = {} if auto else dict(vmin=0.0, vmax=1.0)
        assert caliper.show(x, name, rate=0, **kw)
        wait_drawn(win, name)
        allocated = torch.mps.current_allocated_memory()
        # Exercise the ring through slot reuse. Every accepted snapshot reaches the renderer.
        for _ in range(win.ring.nslots + 1):
            x.mul_(1.0)
            assert caliper.show(x, name, rate=0, **kw)
            wait_drawn(win, name)
            info = caliper.view_info(name)
            assert info["path"] == "compute-imported" and info["imported"] is True
            assert info["copies"] == 0 and info["copy_bytes"] == 0, info
        assert torch.mps.current_allocated_memory() == allocated


@requires_mps
def test_no_torn_or_stale_frames(win):
    """A's detector: every snapshot is a uniform tensor of value k shown over
    [0, 255], so a readback that holds two values is torn and one whose value
    was never published was rewritten under the reader."""
    lut = {int(c): i for i, c in enumerate(caliper.colormap_lut("viridis"))}
    ring = win.ring
    cur_k = [0]
    slot_k, published = {}, set()
    real_pick, real_publish = ring._pick, win.transport.publish

    def pick(name, v):
        idx = real_pick(name, v)
        if name == "T" and idx is not None:
            slot_k[idx] = cur_k[0]
        return idx

    def publish(name, slot, meta):
        if name == "T":
            published.add(slot_k.get(slot.index))
        real_publish(name, slot, meta)

    ring._pick = pick
    win.transport.publish = publish
    try:
        W = torch.zeros(1024, 1024, device="mps")
        checks = torn = wrong = snaps = it = 0

        def check_readback() -> bool:
            nonlocal checks, torn, wrong
            try:
                rb = caliper.view_readback("T")
            except RuntimeError:     # published, not yet applied by the render thread
                return False
            vals = np.unique(rb.view(np.uint32).ravel())
            checks += 1
            if len(vals) > 1:
                torn += 1
            elif lut.get(int(vals[0])) not in published:
                wrong += 1
            return True

        # 256 steps with stride 7 (gcd(7, 256) == 1) visit every colormap level once.
        for step_i in range(256):
            cur_k[0] = (cur_k[0] + 7) % 256
            W.fill_(float(cur_k[0]))
            snaps += bool(caliper.show(W, "T", vmin=0, vmax=255, rate=0))
            it += 1
            if (step_i + 1) % 8 == 0:
                torch.mps.synchronize()      # back-pressure, like a loop's periodic .item()
                if published:
                    check_readback()
        assert snaps > 0, "the ring took no snapshot"
        torch.mps.synchronize()
        wait_drawn(win, "T")
        assert check_readback(), win.stats()["last_error"]
    finally:
        ring._pick = real_pick
        win.transport.publish = real_publish
    print(f"{it} iterations, {snaps} snapshots, {len(published)} values published, "
          f"{checks} readbacks: {torn} torn, {wrong} never published")
    assert checks > 0 and snaps > 0
    assert torn == 0 and wrong == 0


class _Clock:
    """The time module with a perf_counter that the test sets, so that the rate limit is checked
    on a known sequence of calls and times rather than on how fast the machine makes the calls."""
    now = 1000.0

    def perf_counter(self):
        return self.now

    def __getattr__(self, name):
        return getattr(time, name)


def test_default_rate_is_60hz(win, monkeypatch):
    x = torch.rand(64, 64)
    clock = _Clock()
    monkeypatch.setattr(caliper, "time", clock)
    taken = 0
    full0 = win.ring.counters["ring_full"]
    for _ in range(500):                         # 500 calls, 1 ms apart: 0.5 s
        taken += bool(caliper.show(x, "rate60"))
        clock.now += 0.001
    # At 60 Hz the test clock allows a take at call 0 and then at every 17th call (17 ms is the
    # first whole millisecond past 1/60 s): 30 takes in 500 calls. A due call that finds every
    # slot of the ring busy (the render thread's claims) is dropped and moves the later takes
    # one call on, thus each drop can cost one take at the end of the window.
    every = math.ceil(1e3 / _ring.DEFAULT_RATE_HZ)
    dropped = win.ring.counters["ring_full"] - full0
    assert 1 + (499 - dropped) // every <= taken <= 1 + 499 // every, (taken, dropped)


@requires_mps
def test_claims_follow_the_kind_rules(win):
    live_views_or_skip()
    z = torch.randn(256, 2, device="mps")
    caliper.points(z, name="cl_p", rate=0)
    caliper.show(torch.rand(32, 32, device="mps"), "cl_h", rate=0)
    torch.mps.synchronize()
    wait_drawn(win, "cl_p")
    wait_drawn(win, "cl_h")
    v = win.ring._views["cl_p"]
    assert win.transport.claimed_slots("cl_p") == [v.published]   # points: current stays claimed
    h = win.ring._views["cl_h"]
    assert win.transport.claimed_slots("cl_h") == [h.published]   # heatmap: the hover reads the current one


@requires_mps
def test_a_paused_view_keeps_the_claim_on_the_payload_it_shows(win):
    live_views_or_skip()
    first = torch.rand(32, 32, device="mps")
    caliper.show(first, "keep_h", rate=0)
    torch.mps.synchronize()
    wait_drawn(win, "keep_h")
    v = win.ring._views["keep_h"]
    shown = v.published
    assert win.transport.claimed_slots("keep_h") == [shown]
    win.core.live_set_paused(True)
    try:
        # More snapshots than the ring has slots: without the claim, the ring writes the shown slot.
        for _ in range(win.ring.nslots + 1):
            caliper.show(torch.rand(32, 32, device="mps"), "keep_h", rate=0)
            torch.mps.synchronize()
            wait_drawn(win, "keep_h")
            assert win.transport.claimed_slots("keep_h") == [shown]
        torch.mps.synchronize()
        assert torch.equal(v.slots[shown].payload.cpu(), first.cpu())
    finally:
        win.core.live_set_paused(False)
    caliper.show(torch.rand(32, 32, device="mps"), "keep_h", rate=0)
    torch.mps.synchronize()
    wait_drawn(win, "keep_h")
    assert win.transport.claimed_slots("keep_h") == [v.published]


def test_stats_report_frames_and_latency(win):
    caliper.show(torch.rand(16, 16), "st", rate=0)
    wait_drawn(win)
    st = win.stats()
    for k in ("frames", "published", "superseded", "drawn", "errors", "max_frame_gap_ms",
              "latency_ms", "deferred_takes", "ring"):
        assert k in st, k
    assert st["published"] >= 1 and st["latency_ms"]
    assert caliper.stats()["window"]["ring"]["taken"] >= 1


def test_run_without_a_real_window_just_runs(win):
    assert caliper.run(lambda a, b=0: a + b, 2, b=3) == 5
