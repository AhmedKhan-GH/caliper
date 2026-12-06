"""The step stamps of snapshots end to end, on both senders of caliper.serve(), with a websockets viewer.

See design/instrument-interface.md, section Step History, and test_step_stamps.py for the frames.
"""
from __future__ import annotations

import asyncio
import time

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("websockets")

import caliper  # noqa: E402
from caliper import _wire as w  # noqa: E402
# The fixtures of the two senders and the controls, and the viewer and loop of the controls tests.
from test_net_controls import CAPS, Loop, Viewer, ctl, make_server, mode, run, server  # noqa: E402,F401


def test_a_kept_value_has_the_step_it_was_taken_at(server, ctl):
    """To a viewer that announces "timelines", both senders declare the timelines in VIEWS and
    stamp each SNAPSHOT with the run's step of the view call that took it. Under the shared
    cadence the snapshots come from pass steps and arrive steps later, so the step at arrival
    would be wrong: each heatmap holds the step it was taken at, and its stamp names that step."""
    from caliper import _programs

    def body(i):
        caliper.show(torch.full((4, 4), float(ctl.n)), name="h")

    async def go():
        async with Viewer(server, caps=CAPS + [w.CAP_TIMELINES]) as v:
            assert w.CAP_TIMELINES in v.welcome.capabilities
            with Loop(body=body, delay=0.0005):
                views = await v.expect(w.Views, lambda m: "h" in {x["name"] for x in m.views})
                assert views.timelines[0] == {"name": "step", "kind": "sequence"}
                assert views.timelines[1]["name"] == "time"
                await v.send(w.Subscribe(1, "h", 1))
                kept = []
                for _ in range(6):
                    m = await v.expect(w.Snapshot, lambda m: m.view == "h")
                    step, wall = m.stamp.array().tolist()
                    # A fast machine delivers a snapshot steps after it was taken, and a slow one can
                    # deliver it within its own step. The run goes on in both cases, so wait for it to
                    # pass the step: the kept value must still hold the step it was taken at.
                    deadline = time.monotonic() + 30  # hang guard
                    while ctl.n <= step and time.monotonic() < deadline:
                        await asyncio.sleep(0.002)
                    kept.append((step, ctl.n))
                    assert set(m.data.array().ravel().tolist()) == {float(step)}, (step, m.data.array())
                    assert wall > 0
                assert _programs._VIEWS["ring"] is server.ring    # the passes of the cadence took them
                assert all(now > step for step, now in kept), kept
    run(go())


def test_series_points_carry_their_own_steps_under_slow_report_rate(server, ctl, monkeypatch):
    """Under a slow CONTROLS report rate and a fast training pace, each float and tensor series
    value reaches a timelines viewer with the exact step of its caliper.series call, while a viewer
    without timelines receives the same values with no stamps."""
    from caliper import _controls as C
    monkeypatch.setattr(C, "RUN_REPORT_S", 3600.0)

    def body(_i):
        step_val = float(ctl.n)
        caliper.series(step_val, "f_loss")
        caliper.series(torch.tensor(step_val), "t_loss")

    async def collect_series(viewer, name, count):
        vals = []
        stamps = []
        frames = 0
        while len(vals) < count:
            m = await viewer.expect(w.Series, lambda m: m.view == name)
            frames += 1
            chunk = m.values.array().tolist()
            assert m.start == len(vals), (name, m.start, len(vals))
            vals.extend(chunk)
            if m.stamps is not None:
                assert m.stamp is None
                arr = m.stamps.array()
                assert arr.shape == (len(chunk), 2)
                stamps.extend(arr.tolist())
            else:
                assert m.stamp is None
                stamps.append(None)
        return vals, stamps, frames

    async def go():
        async with Viewer(server, caps=CAPS + [w.CAP_TIMELINES]) as v_tl, \
                Viewer(server, caps=CAPS) as v_plain:
            assert w.CAP_TIMELINES in v_tl.welcome.capabilities
            # Step 0 before the first caliper.step() call records step 0.
            caliper.series(0.0, "f_loss")
            caliper.series(torch.tensor(0.0), "t_loss")
            for viewer in (v_tl, v_plain):
                await viewer.expect(w.Views, lambda m: {"f_loss", "t_loss"} <= {x["name"] for x in m.views})
                await viewer.send(w.Subscribe(1, "f_loss", 1))
                await viewer.send(w.Subscribe(2, "t_loss", 2))
            with Loop(body=body, delay=0.0005):
                target = 40
                tl_f, tl_f_stamps, _ = await collect_series(v_tl, "f_loss", target)
                tl_t, tl_t_stamps, _ = await collect_series(v_tl, "t_loss", target)
                pl_f, pl_f_stamps, _ = await collect_series(v_plain, "f_loss", target)
                pl_t, pl_t_stamps, _ = await collect_series(v_plain, "t_loss", target)

            for label, vals, stamps in (("f_loss", tl_f, tl_f_stamps), ("t_loss", tl_t, tl_t_stamps)):
                assert len(stamps) == len(vals) and all(s is not None for s in stamps), (label, stamps[:5])
                assert vals[:target] == [float(k) for k in range(target)], (label, vals[:10])
                assert [s[0] for s in stamps[:target]] == list(range(target)), (label, stamps[:10])
                assert all(s[1] > 0 for s in stamps[:target]), (label, stamps[:5])

            assert pl_f[:target] == [float(k) for k in range(target)]
            assert pl_t[:target] == [float(k) for k in range(target)]
            assert all(s is None for s in pl_f_stamps)
            assert all(s is None for s in pl_t_stamps)
            controls_seen = [m for m in v_tl.seen if isinstance(m, w.Controls)]
            assert len(controls_seen) <= 3, controls_seen

    run(go())

