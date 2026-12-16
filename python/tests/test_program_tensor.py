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
    import time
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
        while not called.is_set() and thread.is_alive():
            time.sleep(0.01)
        assert called.is_set(), "the wait ended before it served the programs"
        assert P.status()[0]["runs"] == 1
        assert len(shown) == 1
        torch.testing.assert_close(shown[-1][1], before)
    finally:
        finished.stopping = True
        with ctl.lock:
            ctl.cond.notify_all()
        thread.join()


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
        while not any(s == _controls.RUN_FINISHED for s, _ in announced) and thread.is_alive():
            time.sleep(0.01)
        assert any(s == _controls.RUN_FINISHED for s, _ in announced), "the wait ended first"
        first = next(n for s, n in announced if s == _controls.RUN_FINISHED)
        assert first == published + 1              # the held step's output came first
        assert P.status()[0]["runs"] == ran + 1
    finally:
        finished.stopping = True
        with ctl.lock:
            ctl.cond.notify_all()
        thread.join()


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
        while not any(s == _controls.RUN_PAUSED for s, _ in announced) and thread.is_alive():
            time.sleep(0.01)
        assert any(s == _controls.RUN_PAUSED for s, _ in announced), "the wait ended first"
        first = next(n for s, n in announced if s == _controls.RUN_PAUSED)
        return published, first, P.status()[0]["runs"] - ran
    finally:
        with ctl.lock:
            ctl.state = _controls.RUN_RUNNING
            ctl.cond.notify_all()
        thread.join()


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
    from caliper import _programs_step

    service = _programs_step.PausedPrograms.service
    first_try = []

    def drain_ends_after_the_first_try(self, controls):
        service(self, controls)
        if not first_try:
            first_try.append((set(self.ran), set(self.tried)))
            P._OUTPUT_DRAINING = False                # the other thread's drain ends

    monkeypatch.setattr(_programs_step.PausedPrograms, "service", drain_ends_after_the_first_try)
    try:
        published, first, runs = _held_state_announcements(
            run, monkeypatch, _pause, before=lambda: setattr(P, "_OUTPUT_DRAINING", True))
    finally:
        P._OUTPUT_DRAINING = False
    assert first_try == [(set(), set())]              # the first try returned early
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


def _waiting_input(monkeypatch):
    """Program t's input exists and has no tensor, as a gradient after zero_grad(set_to_none=True)."""
    from caliper import _programs_step
    from caliper._programs_types import _Waiting

    refresh = _programs_step._refresh

    def waits(p):
        if p.id == "t":
            raise _Waiting()
        refresh(p)

    monkeypatch.setattr(_programs_step, "_refresh", waits)


def test_a_pause_with_a_program_whose_input_waits_announces(run, monkeypatch):
    """A program that cannot run at the held step, because its input has no tensor, does not hold
    the paused state: it was tried with the fence and the output drain free."""
    published, first, runs = _held_state_announcements(
        run, monkeypatch, _pause, before=lambda: _waiting_input(monkeypatch))
    assert runs == 0 and first == published


def test_a_program_that_raises_at_every_try_does_not_hold_the_pause(run, monkeypatch):
    """A try that raises is a try: the paused state is announced after it."""
    from caliper import _programs_step

    def raises(*args, **kwargs):
        raise ValueError("a program that fails at each try")

    published, first, runs = _held_state_announcements(
        run, monkeypatch, _pause,
        before=lambda: monkeypatch.setattr(_programs_step, "_run_programs", raises))
    assert runs == 0 and first == published


def _finish_announcements(run, monkeypatch, before=None):
    """The wait of a finish on a thread, with a program that did not run at the last step 5: the
    outputs published before, the outputs published when the finished state was first announced,
    the program's new runs and the tries of the held step's programs before the announcement."""
    import threading
    import time
    import types
    from caliper import _controls, _programs_step

    net, opt, _, shown = run
    P.install("t", DECL, AFFINE, sha256="ab")
    _train(net, opt, 1)
    ran = P.status()[0]["runs"]
    ctl = caliper._CTL
    ctl.n = 5
    announced = []
    tries = []
    service = _programs_step.PausedPrograms.service
    monkeypatch.setattr(_programs_step.PausedPrograms, "service",
                        lambda self, controls: (tries.append(1), service(self, controls)))
    monkeypatch.setattr(ctl, "_publish", lambda after_data=False: announced.append(
        (ctl._run_obj()["state"], len(shown), len(tries))))
    monkeypatch.setattr(ctl, "can_run_paused", lambda: True)
    if before is not None:
        before()
    finished = types.SimpleNamespace(stopping=False)
    with ctl.lock:
        ctl.state = _controls.RUN_FINISHED
    thread = threading.Thread(target=ctl._wait, kwargs={"finished_run": finished})
    published = len(shown)
    try:
        thread.start()
        while not any(a[0] == _controls.RUN_FINISHED for a in announced) and thread.is_alive():
            time.sleep(0.01)
        assert any(a[0] == _controls.RUN_FINISHED for a in announced), "the wait ended first"
        _, first, before_announce = next(a for a in announced if a[0] == _controls.RUN_FINISHED)
        return published, first, P.status()[0]["runs"] - ran, before_announce
    finally:
        finished.stopping = True
        with ctl.lock:
            ctl.cond.notify_all()
        thread.join()


def test_a_finish_with_a_program_whose_input_waits_announces(run, monkeypatch):
    """The finish shares the held-step loop: a program whose input waits does not hold the
    finished state."""
    published, first, runs, _ = _finish_announcements(run, monkeypatch,
                                                      before=lambda: _waiting_input(monkeypatch))
    assert runs == 0 and first == published


def test_a_finish_without_an_early_return_announces_after_one_try(run, monkeypatch):
    """With the output drain free and no request at the fence, the finish runs the held step's
    programs in one try and announces, as before the held-step loop."""
    published, first, runs, tries = _finish_announcements(run, monkeypatch)
    assert runs == 1 and first == published + 1 and tries == 1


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
