"""The tests of the tensor output and the params op of the PROGRAM message in the script.

See design/instrument-interface.md, sections Tensor Output and Program Parameters.
"""
from __future__ import annotations

import pytest
import torch

import caliper
from caliper import _programs as P
from test_programs import MPS, _train, run  # noqa: F401

try:
    from caliper import _producer
    ABI = int(getattr(_producer, "ABI_VERSION", 0))
except ImportError:
    ABI = 0

pytestmark = pytest.mark.skipif(
    not (MPS and ABI >= 2),
    reason="needs the MPS device and caliper._producer with ABI version 2 (tensor output and params)")

# Four numbers of the weight, scaled and shifted by the uniform params.
AFFINE = """struct Params { scale: f32, bias: f32 }
@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(4)
fn affine(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= 4u) { return; }
    out[id.x] = w[id.x] * params.scale + params.bias;
}
"""

DECL = {"inputs": [{"var": "w", "source": "live:fc.weight"}],
        "output": {"kind": "tensor", "shape": [2, 2]},
        "params": {"scale": 2.0, "bias": 0.5}, "workgroups": [1, 1, 1]}

LARGE_TENSOR = """@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(256)
fn fill(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= 1048576u) { return; }
    out[i] = w[i & 3u] + f32(i) * 0.00390625;
}
"""


def test_a_tensor_program_publishes_its_array_and_reads_new_params_at_the_next_pass(run):
    net, opt, _, shown = run
    item = P.install("t", DECL, AFFINE, sha256="ab")
    assert item["state"] == "compiled", item["error"]
    assert item["kind"] == "tensor"
    w = net.fc.weight.detach().cpu().flatten()[:4]   # the weight the pass reads: before the update
    _train(net, opt, 1)
    name, out = shown[-1]
    assert name == "program.t" and out.shape == (2, 2) and out.dtype == torch.float32
    torch.testing.assert_close(out.cpu().flatten(), w * 2.0 + 0.5, atol=1e-5, rtol=1e-5)

    sha = P.status()[0]["sha256"]
    P.set_params("t", {"scale": -1.0})               # no compile: the same program and hash
    assert P.status()[0]["sha256"] == sha == "ab"
    w = net.fc.weight.detach().cpu().flatten()[:4]
    _train(net, opt, 1, first=1)
    out = shown[-1][1]
    torch.testing.assert_close(out.cpu().flatten(), w * -1.0 + 0.5, atol=1e-5, rtol=1e-5)
    P.remove("t")
    assert shown[-1] == ("removed", "program.t")


def test_finish_preserves_a_parameter_bound_programs_step_value(run, monkeypatch):
    import threading
    import types

    net, opt, _, shown = run
    P.install("t", DECL, AFFINE, sha256="ab")
    _train(net, opt, 1)
    name, before = shown[-1]
    assert name == "program.t"
    before = before.clone()
    P.set_params("t", {"scale": -1.0})

    called = threading.Event()
    service = P.PausedPrograms.service
    def serviced(*args, **kwargs):
        try:
            return service(*args, **kwargs)
        finally:
            called.set()
    monkeypatch.setattr(P.PausedPrograms, "service", serviced)
    finished = types.SimpleNamespace(stopping=False)
    ctl = caliper._CTL
    ctl.n = 0
    monkeypatch.setattr(ctl, "can_run_paused", lambda: True)
    monkeypatch.setattr(ctl, "wait_paused_fence", lambda fence: True)
    thread = threading.Thread(target=ctl._wait, kwargs={"finished_run": finished})
    try:
        thread.start()
        assert called.wait(10)                    # hang guard
        assert P.status()[0]["runs"] == 1
        assert len(shown) == 1
        torch.testing.assert_close(shown[-1][1], before)
    finally:
        finished.stopping = True
        with ctl.lock:
            ctl.cond.notify_all()
        thread.join(10)                           # hang guard
    assert not thread.is_alive()


def test_finish_runs_the_held_steps_programs_before_the_finished_state(run, monkeypatch):
    """Rule G2: a program that did not run at the run's last step takes its pass there before the
    run announces its finished state, so that the finished state follows the program's output."""
    import threading
    import time
    import types
    from caliper import _controls

    net, opt, _, shown = run
    P.install("t", DECL, AFFINE, sha256="ab")
    _train(net, opt, 1)
    ran = P.status()[0]["runs"]
    ctl = caliper._CTL
    ctl.n = 5                                     # the last step, at which the program did not run
    announced = []
    monkeypatch.setattr(ctl, "_publish", lambda after_data=False: announced.append(
        (ctl._run_obj()["state"], len(shown))))
    monkeypatch.setattr(ctl, "can_run_paused", lambda: True)
    monkeypatch.setattr(ctl, "wait_paused_fence", lambda fence: True)
    finished = types.SimpleNamespace(stopping=False)
    thread = threading.Thread(target=ctl._wait, kwargs={"finished_run": finished})
    published = len(shown)
    try:
        thread.start()
        deadline = time.monotonic() + 10           # hang guard
        while not any(s == _controls.RUN_FINISHED for s, _ in announced) and time.monotonic() < deadline:
            time.sleep(0.01)
        first = next(n for s, n in announced if s == _controls.RUN_FINISHED)
        assert first == published + 1              # the held step's output came first
        assert P.status()[0]["runs"] == ran + 1
    finally:
        finished.stopping = True
        with ctl.lock:
            ctl.cond.notify_all()
        thread.join(10)                           # hang guard
    assert not thread.is_alive()


def _held_state_announcements(run, monkeypatch, start, *, last_step=None, before=None):
    """Run ``start()`` (which leaves the run pausing) and the wait of the pause on a thread, with a
    program whose last run is at ``last_step`` (default: before the held step 5); ``before()``
    runs first. Returns the outputs published before, the outputs published when the paused state
    was first announced, and the program's new runs. Only can_run_paused is stubbed, because no
    viewer is attached here; the fence and the output drain are the library's own."""
    import threading
    import time
    from caliper import _controls

    net, opt, _, shown = run
    P.install("t", DECL, AFFINE, sha256="ab")
    _train(net, opt, 1)
    ran = P.status()[0]["runs"]
    ctl = caliper._CTL
    ctl.n = 5                                     # the held step
    if last_step is not None:
        P._PROGS["t"].last_step = last_step
    announced = []
    monkeypatch.setattr(ctl, "_publish", lambda after_data=False: announced.append(
        (ctl._run_obj()["state"], len(shown))))
    monkeypatch.setattr(ctl, "can_run_paused", lambda: True)
    if before is not None:
        before()
    published = len(shown)
    thread = threading.Thread(target=start)
    try:
        thread.start()
        deadline = time.monotonic() + 10           # hang guard
        while not any(s == _controls.RUN_PAUSED for s, _ in announced) and time.monotonic() < deadline:
            time.sleep(0.01)
        first = next(n for s, n in announced if s == _controls.RUN_PAUSED)
        return published, first, P.status()[0]["runs"] - ran
    finally:
        with ctl.lock:
            ctl.state = _controls.RUN_RUNNING
            ctl.cond.notify_all()
        thread.join(10)                           # hang guard
        assert not thread.is_alive()


def _pause():
    from caliper import _controls

    ctl = caliper._CTL
    with ctl.lock:
        ctl.state = _controls.RUN_PAUSING
    ctl._wait()


def test_a_pause_announces_its_state_after_the_held_steps_programs(run, monkeypatch):
    """A paused run announces its state only after the programs of the held step ran, so a reader
    that sees the paused state reads the held step's output, as a debugger reports stopped only
    when the state of the stop is complete (rule G2 at a pause)."""
    published, first, runs = _held_state_announcements(run, monkeypatch, _pause)
    assert runs == 1 and first == published + 1   # the held step's output came first


def test_a_single_step_announces_its_pause_after_the_held_steps_programs(run, monkeypatch):
    """One step in the stepping state, then paused: the same order holds, because the step's
    checkpoint pauses through the same wait."""
    from caliper import _controls

    ctl = caliper._CTL

    def single_step():
        with ctl.lock:
            ctl.state = _controls.RUN_STEPPING
            ctl.steps_left = 1
        ctl.checkpoint()

    published, first, runs = _held_state_announcements(run, monkeypatch, single_step)
    assert runs == 1 and first == published + 1


def test_a_pause_waits_for_an_output_drain_on_another_thread(run, monkeypatch):
    """When another thread drains program output at the moment the run pauses, the first try to
    run the held step's programs returns early; the pause tries again, as its wait loop does, and
    still announces its state after their output."""
    import threading

    def drain_for_a_while():
        P._OUTPUT_DRAINING = True
        threading.Timer(0.2, lambda: setattr(P, "_OUTPUT_DRAINING", False)).start()

    try:
        published, first, runs = _held_state_announcements(run, monkeypatch, _pause,
                                                           before=drain_for_a_while)
    finally:
        P._OUTPUT_DRAINING = False
    assert runs == 1 and first == published + 1


def test_a_pause_after_the_held_steps_programs_ran_runs_them_not_again(run, monkeypatch):
    """A pause that comes in the hold of a paced run, after the programs of the step ran, keeps
    their output and runs them not again, as a finish does."""
    published, first, runs = _held_state_announcements(run, monkeypatch, _pause, last_step=5)
    assert runs == 0 and first == published


def test_an_interrupt_before_the_paused_state_releases_the_run(run, monkeypatch):
    """An interrupt while the held step's programs run, before the paused state is announced,
    releases the run, so it does not read pausing while the training goes on."""
    import pytest as _pytest
    from caliper import _controls, _programs_step

    net, opt, _, _shown = run
    P.install("t", DECL, AFFINE, sha256="ab")
    _train(net, opt, 1)
    ctl = caliper._CTL
    ctl.n = 5
    monkeypatch.setattr(ctl, "can_run_paused", lambda: True)

    def interrupted(self, controls):
        raise KeyboardInterrupt

    monkeypatch.setattr(_programs_step.PausedPrograms, "service", interrupted)
    with _pytest.raises(KeyboardInterrupt):
        _pause()
    assert ctl.state == _controls.RUN_RUNNING


def test_a_tensor_program_supports_more_than_four_axes(run):
    net, opt, _, shown = run
    decl = {"inputs": [{"var": "w", "source": "live:fc.weight"}],
            "output": {"kind": "tensor", "shape": [2, 1, 2, 1, 1]},
            "params": {"scale": 2.0, "bias": 0.5}, "workgroups": [1, 1, 1]}
    item = P.install("t5", decl, AFFINE, sha256="r5")
    assert item["state"] == "compiled", item["error"]
    w = net.fc.weight.detach().cpu().flatten()[:4]
    _train(net, opt, 1)
    name, out = shown[-1]
    assert name == "program.t5" and out.shape == (2, 1, 2, 1, 1) and out.dtype == torch.float32
    torch.testing.assert_close(out.cpu().flatten(), w * 2.0 + 0.5, atol=1e-5, rtol=1e-5)
    P.remove("t5")
    assert shown[-1] == ("removed", "program.t5")


def test_a_tensor_program_supports_more_than_one_million_elements(run):
    net, opt, _, shown = run
    decl = {"inputs": [{"var": "w", "source": "live:fc.weight"}],
            "output": {"kind": "tensor", "shape": [1024, 1024]},
            "workgroups": [4096, 1, 1],
            "limits": {"time_ms": 50.0, "memory_mb": 64}}
    item = P.install("tbig", decl, LARGE_TENSOR, sha256="big")
    assert item["state"] == "compiled", item["error"]
    w = net.fc.weight.detach().cpu().flatten()[:4]
    _train(net, opt, 1)
    name, out = shown[-1]
    assert name == "program.tbig" and out.shape == (1024, 1024) and out.dtype == torch.float32
    flat = out.cpu().flatten()
    for idx in (0, 1, 1000000, 1048575):
        expected = (w[idx & 3] + torch.tensor(idx * 0.00390625, dtype=torch.float32)).item()
        assert flat[idx].item() == pytest.approx(expected, abs=1e-4)
    P.remove("tbig")
    assert shown[-1] == ("removed", "program.tbig")
