"""The facade of GPU programs (caliper._programs) over the producer runtime (caliper._producer).

The cadence formula and the refusals of a declaration run anywhere. The passes need an MPS device
and the native module, and they publish through stand-ins of ``caliper.scene`` and
``caliper.show``, thus no server and no viewer runs. A test that starts ``caliper.watch(model,
optimizer)`` runs in its own process with the shared-memory session off.
"""
from __future__ import annotations

import gc
import io
import math
import os
import re
import subprocess
import sys
import warnings

import pytest
import torch

import caliper
from caliper import _programs as P

MPS = torch.backends.mps.is_available()
try:
    import caliper._producer  # noqa: F401
    NATIVE = True
except ImportError:
    NATIVE = False
needs_device = pytest.mark.skipif(not (MPS and NATIVE), reason="needs MPS and caliper._producer")

NATIVE_DEVICES = [
    pytest.param("mps", marks=pytest.mark.skipif(not MPS, reason="needs a Mac MPS device")),
    pytest.param("cuda", marks=pytest.mark.skipif(
        sys.platform != "linux" or not torch.cuda.is_available(), reason="needs a Linux CUDA device")),
]


@pytest.fixture(params=NATIVE_DEVICES)
def native_device(request):
    # A supported GPU must load the installed native module. Its absence is a failure.
    from caliper import _producer
    assert _producer.ABI_VERSION == P.PRODUCER_ABI
    return torch.device(request.param)


def _native_tensor(value, device):
    value = torch.as_tensor(value)
    if device.type == "cuda":
        return P._cuda_empty(tuple(value.shape), dtype=value.dtype, device=device).copy_(value)
    return value.to(device)


@pytest.fixture
def native_run(native_device, monkeypatch):
    shown = []
    monkeypatch.setattr(caliper, "show", lambda tensor, name="tensor", **kw: shown.append(tensor))
    monkeypatch.setattr(caliper, "remove", lambda name: None)
    model = torch.nn.Module()
    model.register_buffer("payload", _native_tensor(torch.arange(16, dtype=torch.float32), native_device))
    P.attach(model, None)
    yield model, shown
    P.detach()
    runtime = P._STATE["rt"]
    if runtime is not None:
        runtime.close()
    P._STATE["rt"] = None
    shown.clear()
    P.listeners.clear()
    P._CAD.reset()
    if native_device.type == "cuda":
        from caliper import _producer
        gc.collect()
        _producer.collect_cuda()


COPY_TENSOR = """@group(0) @binding(0) var<storage, read> payload: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(16)
fn copy_values(@builtin(global_invocation_id) id: vec3<u32>) {
    out[id.x] = payload[id.x];
}
"""


def _install_copy():
    declaration = {"inputs": [{"var": "payload", "source": "live:payload"}],
                   "output": {"kind": "tensor", "shape": [16]}}
    installed = P.install("copy_values", declaration, COPY_TENSOR)
    assert installed["state"] == "compiled", installed
    return P._PROGS["copy_values"]


# One point for each row of w: x the row, y the row's norm, z the step of the frame uniform.
ROW_NORMS = """struct CaliperFrame { step: u32, pass_index: u32, max_count: u32, width: u32,
                     height: u32, time_s: f32, every: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> positions: array<f32>;
@group(0) @binding(2) var<storage, read_write> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> count: atomic<u32>;
@group(0) @binding(4) var<uniform> caliper: CaliperFrame;
@compute @workgroup_size(64)
fn norms(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.x;
    if (row >= ROWSu) { return; }
    var s = 0.0;
    for (var c = 0u; c < COLSu; c++) { let v = w[row * COLSu + c]; s += v * v; }
    let i = atomicAdd(&count, 1u);
    positions[i * 3u] = f32(row);
    positions[i * 3u + 1u] = sqrt(s);
    positions[i * 3u + 2u] = f32(caliper.step);
    values[i] = sqrt(s);
}
"""

PIXELS = """@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;
@compute @workgroup_size(8, 8)
fn paint(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= 8u || id.y >= 4u) { return; }
    let v = clamp(abs(w[id.y * 8u + id.x]), 0.0, 1.0);
    pixels[id.y * 8u + id.x] = pack4x8unorm(vec4<f32>(v, 0.0, 1.0 - v, 1.0));
}
"""


def _row_norms(rows, cols):
    return ROW_NORMS.replace("ROWS", str(rows)).replace("COLS", str(cols))


def _geometry(rows, every=None, time_ms=None, writes=False, source="live:fc.weight"):
    decl = {"inputs": [{"var": "w", "source": source}],
            "output": {"kind": "geometry", "panel": "p", "part": "points", "max_count": rows,
                       "arrays": ["positions", "values"]},
            "limits": {}}
    if every:
        decl["limits"]["every"] = every
    if time_ms:
        decl["limits"]["time_ms"] = time_ms
    src = _row_norms(rows, 8)
    if writes:
        src = src.replace("var<storage, read> w", "var<storage, read_write> w")
    return decl, src


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(8, 4)
        self.out = torch.nn.Linear(4, 1)

    def forward(self, x):
        return self.out(torch.relu(self.fc(x)))


class FakeScene:
    space = "3d"

    def __init__(self, calls):
        self.calls = calls

    def points(self, path, positions, **kw):
        self.calls.append(("points", path, positions.clone(), {k: v for k, v in kw.items()}))
        return True

    def lines(self, path, positions, **kw):
        self.calls.append(("lines", path, positions.clone(), kw))
        return True

    def clear(self, path="", **kw):
        self.calls.append(("clear", path))
        return True


@pytest.fixture
def run(monkeypatch):
    """A model on MPS attached to the facade, and stand-ins of the publish path."""
    calls, shown = [], []
    monkeypatch.setattr(P, "SHARE", 1e6)             # N = 1: a pass on each due step
    monkeypatch.setattr(P, "N_MIN", 1)
    monkeypatch.setattr(caliper, "scene", lambda name="scene", **kw: FakeScene(calls))
    monkeypatch.setattr(caliper, "show", lambda t, name="tensor", **kw: shown.append((name, t.clone())))
    monkeypatch.setattr(caliper, "remove", lambda name: shown.append(("removed", name)))
    torch.manual_seed(0)
    net = Net().to("mps") if MPS else Net()
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    P.attach(net, opt)
    yield net, opt, calls, shown
    P.detach()
    rt = P._STATE["rt"]
    if rt is not None:
        rt.close()
    P._STATE["rt"] = None
    P.listeners.clear()
    P._CAD.reset()


def _train(net, opt, steps, first=0):
    x = torch.randn(16, 8, device=next(net.parameters()).device)
    for i in range(first, first + steps):
        loss = net(x).square().mean()
        opt.zero_grad()
        loss.backward()
        caliper.step(i)            # the checkpoint of watch(model, optimizer): before the update
        opt.step()


class Sim:
    """A training loop on a fake clock, as torch's MPS queue runs it.

    The training thread queues the GPU work of a step in ``cpu`` seconds and goes on without a
    wait. The GPU gets the queued work only at a mark (a commit of the queue) and runs each step in
    ``gpu`` seconds, in order. A pass waits for the queue and then runs ``pass_s`` seconds, of which
    ``pass_gpu`` on the GPU. ``passes`` can give the time of single passes, for an outlier.
    """

    def __init__(self, cpu, gpu, pass_s, pass_gpu=None, item=False):
        self.item = item        # the loop waits for the GPU at each step, as loss.item() does
        self.records = 0
        self.t = 0.0            # the training thread's clock
        self.gpu_free = 0.0     # when the GPU finishes the work it has
        self.queued = 0.0       # GPU work queued since the last mark
        self.cpu, self.gpu, self.pass_s = cpu, gpu, pass_s
        self.pass_gpu = pass_s / 4 if pass_gpu is None else pass_gpu
        self.passes = {}        # pass number -> its time, else pass_s
        self.ran = 0
        self.sleeps = 0

    def clock(self):
        return self.t

    def sleep(self, s):
        self.sleeps += 1
        self.t += max(s, 1e-6)

    def event(self):
        return SimEvent(self)

    def train(self, steps, first=0):
        for k in range(first, first + steps):
            self.t += self.cpu              # forward and backward of step k, optimizer of k - 1
            self.queued += self.gpu
            if self.item:                   # torch commits the queue and waits for it
                self.gpu_free = max(self.gpu_free, self.t) + self.queued
                self.queued = 0.0
                self.t = self.gpu_free
            P.at_step(k)

    def run(self, handles, step, time_s, every):
        p = self.passes.get(self.ran, self.pass_s)
        self.ran += 1
        self.gpu_free = max(self.gpu_free, self.t) + self.pass_gpu
        self.t += p
        return {"ran": 1}


class SimEvent:
    def __init__(self, sim):
        self.sim, self.at = sim, float("inf")

    def record(self):
        s = self.sim
        s.records += 1
        s.gpu_free = max(s.gpu_free, s.t) + s.queued
        s.queued = 0.0
        self.at = s.gpu_free

    def query(self):
        return self.sim.t >= self.at


class SimRuntime:
    def __init__(self, sim):
        self.sim = sim

    def run(self, handles, step, time_s, every):
        return self.sim.run(handles, step, time_s, every)

    def status(self, h):
        return {"state": "running", "last_pass_ms": 0.05}

    def remove(self, h):
        pass

    def release(self, h):
        pass

    def stats(self):
        return {}

    def close(self):
        pass


@pytest.fixture
def sim(monkeypatch):
    """The facade with one program over the fake clock of a Sim: no device and no native module."""
    from caliper import _adapter

    made = {}

    def make(cpu, gpu, pass_s, **kw):
        s = Sim(cpu, gpu, pass_s, **kw)
        monkeypatch.setattr(P, "_clock", s.clock)
        monkeypatch.setattr(_adapter, "time", type("T", (), {"sleep": staticmethod(s.sleep)}))
        monkeypatch.setitem(P._STATE, "rt", SimRuntime(s))
        monkeypatch.setitem(P._STATE, "marks", _adapter.StepMarks(s.event, size=64))
        monkeypatch.setitem(P._STATE, "step", None)
        for k, v in (("dense", True), ("drained", 0), ("short", 0), ("long", 0), ("switches", 0),
                     ("interp", False)):
            monkeypatch.setitem(P._STATE, k, v)
        monkeypatch.setattr(P, "_outputs", lambda rt, p: {})
        monkeypatch.setattr(P, "_publish", lambda p, outs: None)
        P._CAD.reset()
        p = P._Program("sim", {"output": {"kind": "pixels", "width": 1, "height": 1}}, "", None, "")
        p.handle, p.state = 1, "compiled"
        P._PROGS["sim"] = p
        P._set_active()
        made["p"] = p
        return s

    yield make
    for pid in list(P._PROGS):
        P._PROGS.pop(pid, None)
    P._STATE["interp"] = False
    P._set_active()
    P._CAD.reset()
    P.listeners.clear()


def _bounds(cost_ms, late_ms, step_ms):
    """The range of N for a true overhead ``cost_ms`` that the facade may see late by ``late_ms``."""
    low = math.ceil(cost_ms / (0.04 * step_ms))
    return low, math.ceil((cost_ms + late_ms) / (0.04 * step_ms)) * (1 + P.CHANGE) + 1


def test_the_cadence_converges_on_a_gpu_bound_run(sim):
    # The GPU is the slower side: b is the GPU's step, and a pass costs its own time plus the time
    # that the training thread needs to queue the next step, while the GPU idles. The middle mark of
    # a cycle is seen up to one step of the training thread late, which makes D larger by up to
    # twice that step: at most 0.60 ms here.
    s = sim(cpu=0.30e-3, gpu=0.42e-3, pass_s=0.10e-3)
    s.train(3000)
    st = P.stats()
    # The fake clock makes the run deterministic, thus the test pins the exact b that it gives:
    # below the GPU's 0.42 ms, because the late middle mark also makes b smaller.
    assert st["step_ms"] == 0.4163124999964213
    assert 0.40 <= st["cost_ms"] <= 0.40 + 0.60
    low, high = _bounds(0.40, 0.60, 0.42)            # 24 and 75
    assert low <= st["every"] <= high
    # Once N rests, it is at least ceil(D / (SHARE * b)), thus the share D / (N * b) is at most SHARE.
    assert st["every"] >= P._CAD.want and st["overhead_share"] <= P.SHARE
    item = P.status()[0]
    assert item["every"] == st["every"] and item["state"] == "running"
    assert item["step_ms"] == st["step_ms"] and item["last_cost_ms"] == st["cost_ms"]
    # Passes a second on the fake clock: one cycle lasts exactly N base steps and the overhead of
    # its pass.
    cycle_ms = item["every"] * item["step_ms"] + item["last_cost_ms"]
    assert item["passes_per_s"] == 1e3 / cycle_ms


def test_the_cadence_converges_on_a_cpu_bound_run(sim):
    # The training thread is the slower side: b is its step, and a pass costs the wait for the
    # step's GPU work and the pass, which the thread would otherwise have spent queuing.
    s = sim(cpu=1.0e-3, gpu=0.5e-3, pass_s=0.2e-3)
    s.train(2000)
    st = P.stats()
    # The exact values of the deterministic fake clock: b is the thread's step of 1.0 ms, with the
    # rounding of the clock's sums, and D comes out 0.0007 ms above the 0.5 + 0.2 ms.
    assert st["step_ms"] == 0.9999999999998899
    assert st["cost_ms"] == 0.7006666666624639
    low, high = _bounds(0.7, 0.0, 1.0)               # 18 and 23.5
    assert low <= st["every"] <= high


def test_a_loop_that_waits_at_each_step_gets_sparse_marks(sim):
    # As with loss.item() at each step: torch's queue is empty at each checkpoint, a mark there
    # only adds a command buffer, and the facade times the steps with its own clock.
    s = sim(cpu=0.9e-3, gpu=0.4e-3, pass_s=0.5e-3, item=True)
    s.train(400)
    assert not P._STATE["dense"]
    records = s.records
    s.train(1600, first=400)
    st = P.stats()
    # The exact values of the deterministic fake clock: the step of 0.9 + 0.4 ms and the pass of
    # 0.5 ms, each with the rounding of the clock's sums.
    assert st["step_ms"] == 1.3000000000000789
    assert st["cost_ms"] == 0.500000000000167
    low, high = _bounds(0.5, 0.0, 1.3)               # 10 and 13.5
    assert low <= st["every"] <= high
    passes = 1600 / st["every"]
    # Sparse mode records a mark every P.SPARSE steps plus two marks per pass (the step before
    # the pass and the pass step, python/caliper/_programs_cadence.py:267), and + 2 covers
    # partial-cycle boundary rounding across the 1600-step window.
    assert s.records - records <= 1600 / P.SPARSE + 2 * passes + 2


def test_a_step_without_a_pass_never_waits(sim):
    s = sim(cpu=0.30e-3, gpu=0.42e-3, pass_s=0.10e-3)
    s.train(200)
    passes = []
    for k in range(200, 600):
        before, ran = s.sleeps, s.ran
        s.train(1, first=k)
        if s.ran == ran:
            assert s.sleeps == before, k              # no wait on a step without a pass
        else:
            passes.append(k)
    assert len(passes) == 9                          # the simulated run passes at 214, 261, ... 590
    assert all(b - a >= P.N_MIN for a, b in zip(passes, passes[1:]))


def test_a_pass_runs_at_the_next_checkpoint_when_the_step_numbers_jump(sim):
    # The checkpoint before a step decides that the step is a pass. When the script numbers its
    # next step higher (a loop that skips numbers, a resumed count), that pass runs at the next
    # checkpoint whatever its number, and the cadence counts it there.
    s = sim(cpu=0.30e-3, gpu=0.42e-3, pass_s=0.10e-3)
    s.train(200)
    for k in range(200, 600):
        s.train(1, first=k)
        if P._STATE["pass"] is not None:
            break
    assert P._STATE["pass"] == k + 1
    ran = s.ran
    s.train(1, first=k + 50)
    assert s.ran == ran + 1
    assert P._CAD.last_pass == k + 50 and k + 1 not in P._CAD.passes


def test_the_cadence_follows_a_step_time_that_changes(sim):
    s = sim(cpu=0.30e-3, gpu=0.42e-3, pass_s=0.10e-3)
    s.train(3000)
    before = P.stats()["every"]
    s.gpu = 0.84e-3                                  # the step time doubles
    s.train(4000, first=3000)
    st = P.stats()
    assert st["step_ms"] == 0.840000000005503        # exact on the fake clock: the GPU's new step
    low, high = _bounds(0.40, 0.60, 0.84)            # 12 and 38
    assert low <= st["every"] <= high and st["every"] < before


def test_one_slow_pass_does_not_move_the_cadence(sim):
    s = sim(cpu=0.30e-3, gpu=0.42e-3, pass_s=0.10e-3)
    s.train(3000)
    before = P.stats()
    s.passes[s.ran] = 50e-3                          # the next pass takes 50 ms once
    runs = s.ran
    k = 3000
    while s.ran < runs + 3:                          # that pass and the two after it
        s.train(1, first=k)
        k += 1
    st = P.stats()
    assert st["every"] == before["every"]
    # D is the mean of the last COST_SAMPLES cycles without the largest and the smallest
    # (_Cadence.cost_s). On the fake clock every normal cycle gives the same D, bit for bit, with
    # the same rounding of the clock's sums. The slow pass's cycle is the largest, thus the mean
    # drops it, and before and after the slow pass the mean is the same sum of the same six values.
    assert st["cost_ms"] == before["cost_ms"]


def test_the_cadence_moves_by_bounded_factors(sim):
    s = sim(cpu=0.30e-3, gpu=0.42e-3, pass_s=2.0e-3)
    seen = []
    k = 0
    while len(seen) < 6:
        ran = s.ran
        s.train(1, first=k)
        k += 1
        if s.ran > ran and P._CAD.n is not None and (not seen or seen[-1] != P._CAD.n):
            seen.append(P._CAD.n)
    assert all(b <= math.ceil(a * P.GROW) for a, b in zip(seen, seen[1:])), seen


def test_a_pass_over_the_budget_at_the_ceiling_warns_without_stopping(sim, monkeypatch):
    monkeypatch.setattr(P, "CEILING_S", 0.01)        # at most 24 steps of 0.42 ms between passes
    s = sim(cpu=0.30e-3, gpu=0.42e-3, pass_s=2.0e-3)
    seen = []
    P.listeners.append(seen.append)
    s.train(3000)
    item = P.status()[0]
    assert item["state"] == "running" and item["error"] is None
    assert item["warning"] is not None and item["warning"]["code"] == "program.over_budget"
    assert item["passes_per_s"] is not None and item["overhead_share"] > 0.04
    assert re.search(r"more than the ceiling of 2[4-7] steps", item["warning"]["message"])
    assert seen and seen[-1]["warning"]["code"] == "program.over_budget"
    assert P.ACTIVE                                  # the warning does not stop the program
    runs = s.ran
    s.train(200, first=3000)
    assert s.ran > runs
    # Once the pass cost falls back inside the budget, the warning clears.
    s.pass_s = 0.01e-3
    s.gpu = 5.0e-3
    s.train(2000, first=3200)
    assert P.status()[0]["state"] == "running" and P.status()[0]["warning"] is None


def test_builtin_library_piece_gets_no_over_budget_warning_or_stop(sim, monkeypatch):
    monkeypatch.setattr(P, "CEILING_S", 0.01)
    s = sim(cpu=0.30e-3, gpu=0.42e-3, pass_s=2.0e-3)
    lib = P._PROGS["sim"]
    lib.kind = "piece"
    lib.piece = {"name": "attribution_graph", "version": 1, "hash": "sha256:" + "0" * 64, "from": "library"}
    ws = P._Program("ws", {}, "", None, "")
    ws.kind = "piece"
    ws.piece = {"name": "custom_graph", "version": 1, "hash": "sha256:" + "1" * 64, "from": "workspace"}
    ws.handle, ws.state = 2, "compiled"
    P._PROGS["ws"] = ws
    s.train(3000)
    by_id = {x["id"]: x for x in P.status()}
    assert by_id["sim"]["state"] == "running" and by_id["sim"]["error"] is None
    assert by_id["sim"]["warning"] is None
    assert by_id["ws"]["state"] == "running" and by_id["ws"]["error"] is None
    assert by_id["ws"]["warning"] is not None and by_id["ws"]["warning"]["code"] == "program.over_budget"


def test_interpretability_run_skips_training_overhead_and_times_only_program_work(sim, monkeypatch):
    from caliper import _controls

    monkeypatch.setattr(P, "CEILING_S", 0.01)
    s = sim(cpu=0.30e-3, gpu=0.42e-3, pass_s=2.0e-3)
    controls = _controls.Controls()
    controls.interpretation_service = type("Svc", (), {"owner": object(), "pending": False})()
    monkeypatch.setattr(_controls, "CONTROLS", controls)
    adapter = type("A", (), {"framework_done": staticmethod(lambda: None)})()
    monkeypatch.setattr(P, "_torch_adapter", lambda: adapter)
    # Long idle and retrace pauses between hosted boundaries must not pollute pass cost or cadence.
    for k in range(60):
        if k in (10, 20, 35, 45):
            s.t += 20.0
        s.t += 1.0e-3
        P.at_step(k)
    item = P.status()[0]
    assert item["state"] == "running" and item["error"] is None and item["warning"] is None
    assert item["step_ms"] is None and item["overhead_share"] is None
    assert item["every"] == P.N_MIN
    assert item["last_cost_ms"] == 1.9999999999977072  # exact on the fake clock: the pass of 2.0 ms


def test_capture_publishes_every_step_without_warmup_or_cadence_gaps(sim, monkeypatch):
    s = sim(cpu=0.30e-3, gpu=0.42e-3, pass_s=2.0e-3)
    adapter = type("A", (), {"framework_done": staticmethod(lambda: None)})()
    monkeypatch.setattr(P, "_torch_adapter", lambda: adapter)
    published = []
    monkeypatch.setattr(P, "_publish", lambda p, outs: published.append(p.last_step))
    P._PROGS["sim"].every_min = 10
    P._PROGS["sim"].time_ms = 0.01
    for step in range(1, 52):
        s.t += 0.01
        P.at_step(step, capture=True)
        P.at_step(step, capture=True)  # A repeated boundary does not duplicate the version.
    assert published == list(range(1, 52))
    item = P.status()[0]
    assert item["runs"] == 51 and item["every"] == 1
    assert item["error"] is None and item["warning"] is None
    assert item["step_ms"] is None and item["overhead_share"] is None


def test_new_pause_at_the_same_step_publishes_a_new_result(sim, monkeypatch):
    from types import SimpleNamespace

    loop = sim(cpu=0.0003, gpu=0.0004, pass_s=0.002)
    adapter = SimpleNamespace(framework_fence=lambda: None)
    controls = SimpleNamespace(wait_paused_fence=lambda event: True, can_run_paused=lambda: True)
    monkeypatch.setattr(P, "_torch_adapter", lambda: adapter)
    seen = []
    monkeypatch.setattr(P, "_publish_output", lambda p, outs: seen.append(loop.ran))
    first = P.PausedPrograms(7)
    first.service(controls)
    first.service(controls)
    assert seen == [1]

    second = P.PausedPrograms(7)
    with monkeypatch.context() as busy:
        busy.setattr(P, "_OUTPUT_DRAINING", True)
        second.service(controls)
        assert seen == [1] and not P._OUTPUT_EVENTS
    second.service(controls)
    assert seen == [1, 2]


def test_control_work_in_step_does_not_inflate_pass_cost(sim):
    s = sim(cpu=0.30e-3, gpu=0.42e-3, pass_s=0.10e-3)
    s.train(1000)
    # Simulate a 5 s pause or action inside c.step() in the middle of a training run.
    s.t += 5.0
    P.at_step(1000, control_work=True)
    s.train(2000, first=1001)
    item = P.status()[0]
    assert item["state"] == "running" and item["warning"] is None
    # Exact on the fake clock: after control work, the cadence measures the GPU's 0.42 ms step.
    assert item["step_ms"] == 0.4200000000052291
    # The injected 5.0 s (5,000 ms) pause in s.t above does not enter pass cost, so last_cost_ms
    # stays well below 5.0 ms (pass_s is 0.1 ms).
    assert item["last_cost_ms"] < 5.0


def test_a_lost_device_stops_builtin_library_pieces_when_no_new_runtime_can_be_made(sim, monkeypatch):
    s = sim(cpu=0.30e-3, gpu=0.42e-3, pass_s=0.10e-3)
    lib = P._PROGS["sim"]
    lib.kind = "piece"
    lib.piece = {"name": "attribution_graph", "version": 1, "hash": "sha256:" + "0" * 64, "from": "library"}

    def lost(*args):
        raise RuntimeError("program.device_lost", "The GPU device was lost during a pass of sim.", 0, 0)

    monkeypatch.setattr(P._STATE["rt"], "run", lost)
    monkeypatch.setitem(P._STATE, "mod", _NoRuntime())
    s.train(5)
    item = P.status()[0]
    assert item["state"] == "stopped" and item["error"]["code"] == "program.device_lost"
    assert item["warning"] is None and not P.ACTIVE


def test_a_declared_every_above_the_need_is_not_over_budget(sim, monkeypatch):
    monkeypatch.setattr(P, "CEILING_S", 0.01)
    s = sim(cpu=0.30e-3, gpu=0.42e-3, pass_s=2.0e-3)
    P._PROGS["sim"].every_min = 400                  # passes rarer than the 137 steps the cost needs
    s.train(6000)
    assert P.status()[0]["state"] == "running" and P.status()[0]["warning"] is None


def test_step_marks_report_each_completion_in_order():
    from caliper._adapter import StepMarks

    class Ev:
        def __init__(self):
            self.done = False

        def record(self):
            self.done = False

        def query(self):
            return self.done

    m = StepMarks(Ev, size=4)
    m.record(0, 1.0)
    m.record(1, 2.0)
    assert m.poll(2.5) == [] and m.pending() == 2
    m._ring[0].done = True
    assert m.poll(3.0) == [(0, 2.5, 3.0)]            # pending at 2.5, complete at 3.0
    m.record(2, 3.5)
    m.record(3, 4.0)
    m.record(4, 4.5)                                 # the ring is full: mark 1 is dropped
    assert m.pending() == 3
    for e in m._ring:
        e.done = True
    assert [s for s, _, _ in m.poll(5.0)] == [2, 3, 4]
    m.clear()
    assert m.pending() == 0


def test_a_declaration_is_refused_before_any_pass(monkeypatch):
    monkeypatch.setitem(P._STATE, "model", Net())
    try:
        decl, src = _geometry(4)
        item = P.install("g", decl, src, scene=None)
        assert item["state"] == "refused" and item["error"]["code"] == "program.bad_target"
        item = P.install("g", decl, src, scene="s")       # a CPU tensor cannot be imported in place
        assert item["state"] == "refused" and item["error"]["code"] == "program.import_refused"
        decl, src = _geometry(4, source="live:nothing.here")
        item = P.install("g", decl, src, scene="s")
        assert item["state"] == "refused" and item["error"]["code"] == "program.unknown_input"
        decl["limits"]["time_ms"] = 60
        assert P.install("g", decl, src, scene="s")["error"]["code"] == "program.over_limits"
        assert set(item) == {"id", "kind", "state", "every", "every_min", "last_pass_ms", "median_pass_ms",
                             "last_cost_ms", "step_ms", "overhead_share", "passes_per_s", "last_step", "runs",
                             "memory_bytes", "memory_limit_bytes", "error", "warning", "sha256"}
        P.remove("g")
        assert P.status() == [] and not P.ACTIVE
    finally:                                         # one failure leaves no program for the next test
        if any(i["id"] == "g" for i in P.status()):
            P.remove("g")


def test_the_runtime_loads_only_at_the_first_program():
    code = ("import sys, os, torch, caliper\n"
            "net = torch.nn.Linear(4, 2); opt = torch.optim.SGD(net.parameters(), lr=0.1)\n"
            "h = caliper.watch(net, opt)\n"
            "a = 'caliper._producer' in sys.modules or caliper._programs.loaded()\n"
            "h.remove(); caliper.close()\n"
            "s = caliper._server\n"
            "s is not None and s.close()\n"
            "print(a)\n")
    env = dict(os.environ, CALIPER_SESSION="0", CALIPER_NETIO="0", CALIPER_AGENT_OFFLINE="1")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                         timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "False"


@needs_device
@pytest.mark.parametrize("resume", [False, True], ids=["seeded", "restored"])
def test_mnist_initial_probe_can_be_imported_when_the_stream_starts(tmp_path, monkeypatch, resume):
    from types import SimpleNamespace

    from caliper import _controls, _dataview, _managed
    from caliper.examples import mnist

    device = torch.device("mps")
    inputs = torch.linspace(-0.4, 1.2, 4 * 28 * 28).reshape(4, 1, 28, 28).to(device)
    labels = torch.arange(4, device=device)
    monkeypatch.setattr(mnist, "load_mnist", lambda *_: ([], [], None))
    monkeypatch.setattr(mnist, "make_probe", lambda *_: (inputs, labels, None))

    controls = _controls.Controls()
    monkeypatch.setattr(caliper, "_CTL", controls)
    monkeypatch.setattr(_controls, "CONTROLS", controls)
    monkeypatch.setenv(_managed.ENV_DIR, str(tmp_path))
    monkeypatch.setenv(_managed.ENV_LINK, str(tmp_path / "link.txt"))
    monkeypatch.delenv(_managed.ENV_RESUME, raising=False)
    monkeypatch.setattr(_managed, "watch_parent", lambda: None)
    monkeypatch.setattr(caliper, "scene", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(caliper, "finish", lambda: None)

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(1)
        model = mnist.Net().to(device).eval()
        if resume:
            model.fc2.bias.add_(torch.arange(10, device=device) / 3)
            checkpoint = tmp_path / "checkpoint.pt"
            checkpoint.write_bytes(_managed.TORCH.state(
                model, extra={"format": _managed.FORMAT, "step": 8, "finished": True}))
            monkeypatch.setenv(_managed.ENV_RESUME, str(checkpoint))
        expected = model(inputs)

    checked = False

    def serve():
        nonlocal checked
        if not checked:
            decl = {"inputs": [{"var": "w", "source": "live:probe.logits"}],
                    "output": {"kind": "pixels", "width": 8, "height": 4, "format": "rgba8unorm"}}
            item = P.install("probe_start", decl, PIXELS)
            assert item["state"] == "compiled", item["error"]
            torch.testing.assert_close(P._resolve("probe.logits"), expected)
            assert controls.n == (8 if resume else 0)
            P.remove("probe_start")
            checked = True
        return SimpleNamespace(url="http://127.0.0.1:1/")

    def train(*_args, probe_logits, **_kwargs):
        assert checked
        torch.testing.assert_close(probe_logits, expected)
        return {"steps": 0, "elapsed_s": 0.0, "train_loss": 0.0, "test_loss": 0.0, "test_acc": 0.0}

    monkeypatch.setattr(caliper, "serve", serve)
    monkeypatch.setattr(mnist, "train", train)
    try:
        assert mnist.main(["--mode", "none", "--device", "mps", "--seed", "1"]) == 0
    finally:
        _dataview.REGISTRY.clear()
        P.detach()
        if P._STATE["rt"] is not None:
            P._STATE["rt"].close()
            P._STATE["rt"] = None


@needs_device
def test_a_geometry_program_reads_the_weight_in_place_and_publishes_its_points(run):
    net, opt, calls, _ = run
    seen = []
    P.listeners.append(seen.append)
    decl, src = _geometry(4)
    item = P.install("norms", decl, src, scene="s", sha256="abc")
    assert item["state"] == "compiled", item["error"]
    assert P.loaded() and P.ACTIVE
    assert item["memory_bytes"] == 4 * 12 + 4 * 4 + 4 + 4 * 8 * 4
    assert item["memory_limit_bytes"] == 64 << 20 and item["sha256"] == "abc"
    assert P.status()[0]["runs"] == 0 and not calls
    w = net.fc.weight.detach().clone()               # the weight the pass reads: before the update
    _train(net, opt, 1)
    st = P.status()[0]
    assert st["state"] == "running" and st["runs"] == 1 and st["last_step"] == 0
    assert st["every"] >= 1 and st["step_ms"] is None
    assert st["last_pass_ms"] is not None and st["last_pass_ms"] >= 0
    kind, path, pos, kw = calls[-1]
    assert kind == "points" and path == "programs/norms"
    assert pos.shape == (4, 3) and pos.device.type == "mps"
    pos = pos.cpu()
    rows = pos[:, 0].long()
    assert sorted(rows.tolist()) == [0, 1, 2, 3]
    torch.testing.assert_close(pos[:, 1], w.norm(dim=1).cpu()[rows], rtol=1e-5, atol=1e-6)
    assert torch.all(pos[:, 2] == 0)
    torch.testing.assert_close(kw["values"].cpu(), pos[:, 1])
    assert [s["state"] for s in seen] == ["compiled", "running"]
    # The optimizer changed the weight in place: the same import reads the new values.
    _train(net, opt, 4, first=1)
    st = P.status()[0]
    assert st["runs"] == 5 and st["every"] == 1
    stats = P.stats()
    assert stats["imports_in_place"] == 1 and stats["bytes_copied"] == 0
    assert stats["output_bytes_copied"] == 0 and stats["outputs_exported"] >= 2 * st["runs"]
    w = net.fc.weight.detach().cpu()
    last = calls[-1][2].cpu()
    assert float(last[0, 2]) == st["last_step"]
    P.remove("norms")
    assert ("clear", "programs/norms") == calls[-1]
    assert P.status() == [] and not P.ACTIVE and P.stats()["imports"] == 0


@needs_device
def test_the_cadence_measures_a_real_run(monkeypatch):
    """Without stand-ins for the cadence, a run on MPS measures b and D and sets N from them."""
    monkeypatch.setattr(caliper, "scene", lambda name="scene", **kw: FakeScene([]))
    net = Net().to("mps")
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    P.attach(net, opt)
    try:
        decl, src = _geometry(4)
        assert P.install("norms", decl, src, scene="s")["state"] == "compiled"
        _train(net, opt, 400)
        st = P.status()[0]
        assert st["state"] == "running" and st["runs"] >= 3
        assert st["step_ms"] > 0 and st["last_cost_ms"] is not None
        assert P.N_MIN <= st["every"] <= P._CAD.ceiling
        assert st["overhead_share"] == pytest.approx(
            st["last_cost_ms"] / (P._CAD.n * st["step_ms"]))
        assert P._STATE["marks"].pending() < P._STATE["marks"].SIZE
    finally:
        P.detach()
        if P._STATE["rt"] is not None:
            P._STATE["rt"].close()
            P._STATE["rt"] = None
        P._CAD.reset()


@needs_device
def test_an_input_declared_read_write_is_refused_and_never_runs(run):
    net, opt, calls, _ = run
    decl, src = _geometry(4, writes=True)
    item = P.install("bad", decl, src, scene="s")
    assert item["state"] == "refused" and item["error"]["code"] == "program.writes_input"
    _train(net, opt, 3)
    assert P.status()[0]["runs"] == 0 and not calls and not P.ACTIVE


@needs_device
def test_a_pixels_program_reaches_the_live_view(run):
    net, opt, _, shown = run
    decl = {"inputs": [{"var": "w", "source": "live:fc.weight"}],
            "output": {"kind": "pixels", "width": 8, "height": 4, "format": "rgba8unorm"}}
    assert P.install("img", decl, PIXELS)["state"] == "compiled"
    w = net.fc.weight.detach().cpu().flatten()       # the weight the pass reads: before the update
    _train(net, opt, 1)
    name, img = shown[-1]
    assert name == "program.img" and img.shape == (4, 8, 4) and img.dtype == torch.uint8
    v = w.abs().clamp(0, 1).view(4, 8)
    torch.testing.assert_close(img[..., 0].cpu().float(), (v * 255).round(), atol=1, rtol=0)
    assert torch.all(img[..., 3] == 255)
    P.remove("img")
    assert shown[-1] == ("removed", "program.img")


@needs_device
def test_the_declared_every_is_a_floor(run):
    net, opt, _, _ = run
    decl, src = _geometry(4, every=5)
    P.install("slow", decl, src, scene="s")
    steps = []
    for i in range(30):
        if i == 1:
            # Install between two passes of the first program.
            P.install("late", decl, src, scene="s")
        _train(net, opt, 1, first=i)
        items = {item["id"]: item for item in P.status()}
        if items["slow"]["last_step"] == i:
            steps.append(i)
        if i == 1:
            assert items["late"]["last_step"] == i and items["late"]["runs"] == 1
    assert steps[0] == 0 and len(steps) >= 3
    assert all(b - a >= 5 for a, b in zip(steps, steps[1:]))
    assert P.status()[0]["every_min"] == 5 and P.status()[0]["every"] >= 5


@needs_device
def test_a_program_over_its_time_limit_runs_at_a_lower_rate_and_training_continues(run):
    """A program whose real passes take longer than its stated time_ms is not stopped by the time
    limit: it keeps running and publishing at a lower rate, and its status says so in words
    (program.slow_pass), as a browser gives a page whose frame work runs long fewer frames. The
    case first measures the slow pass, then states a time_ms of a third of it, so that the lower rate
    is about one pass in 3 and the case sees several passes at it."""
    net, opt, calls, _ = run
    seen = []
    P.listeners.append(seen.append)
    loop = "c < 8u; c++) { let v = w[row * 8u + c];"
    decl, src = _geometry(4, time_ms=50)
    assert loop in src
    src = src.replace(loop, "c < 200000u; c++) { let v = w[row * 8u + c % 8u];")   # a long pass
    P.install("slow", decl, src, scene="s")
    _train(net, opt, P.PACED_SAMPLES)
    median = P.status()[0]["median_pass_ms"]
    assert median is not None and median > 0
    decl["limits"]["time_ms"] = max(P.TIME_MS_MIN, median / 3)
    P.install("slow", decl, src, scene="s")          # the same program with a wish of a third of its pass
    before = len(calls)
    i, steps = _runs_until(net, opt, "slow", P.PACED_SAMPLES + 4, first=100, limit=400)
    st = P.status()[0]
    assert st["state"] == "running" and st["error"] is None and P.ACTIVE, st
    assert st["warning"]["code"] == "program.slow_pass"
    assert "runs at a lower rate" in st["warning"]["message"]
    assert st["every"] > P._CAD.period(st["every_min"])
    assert st["runs"] >= P.PACED_SAMPLES + 4          # it keeps running at the lower rate
    assert len(calls) - before >= P.PACED_SAMPLES + 4  # and publishes its points at each pass
    assert steps[-1] - steps[-2] > 1                 # passes further apart than every step
    assert not any(e.get("state") == "stopped" for e in seen)


@needs_device
def test_one_cold_first_pass_does_not_lower_the_rate(run):
    """The median of PACED_SAMPLES passes decides the rate: a first pass of 50 ms against a wish of
    4 ms, then fast passes, never lowers it and never warns."""
    net, opt, _, _ = run
    decl, src = _geometry(4, time_ms=4)
    P.install("p", decl, src, scene="s")
    times = [50.0]
    _pass_times(times)
    i, _ = _runs_until(net, opt, "p", 1, first=0)
    times[0] = 1.0
    i, _ = _runs_until(net, opt, "p", P.PACED_SAMPLES + 1, first=i)
    item = next(x for x in P.status() if x["id"] == "p")
    assert item["warning"] is None and item["every"] == P._CAD.period(item["every_min"]), item


@needs_device
def test_a_slow_program_is_warned_only_when_its_rate_drops_below_its_every(run):
    """With passes of 9 ms against a wish of 4 ms, one cadence pass in 3 is still more often than a
    declared every of 50 steps: the rate does not drop, thus no warning and no badge."""
    net, opt, _, _ = run
    decl, src = _geometry(4, every=50, time_ms=4)
    P.install("p", decl, src, scene="s")
    _pass_times([9.0])
    i, _ = _runs_until(net, opt, "p", P.PACED_SAMPLES + 1, first=0, limit=400)
    item = next(x for x in P.status() if x["id"] == "p")
    assert item["state"] == "running" and item["warning"] is None, item
    assert item["every"] == P._CAD.period(50)


def test_a_program_rate_and_warning_follow_cadence_changes_between_passes(sim):
    loop = sim(cpu=0.0003, gpu=0.0004, pass_s=0.002)
    p = P._PROGS["sim"]
    p.state = "running"
    p.last_step = 0
    p.last_attempt = 0
    p.every_min = 50
    p.time_ms = 4.0
    p.pass_ms.extend([9.0] * P.PACED_SAMPLES)
    p.slow_every = 3

    P._CAD.n = 25
    loop.train(1, first=1)
    assert p.every == 75
    assert p.warning["code"] == "program.slow_pass"

    P._CAD.n = 10
    loop.train(1, first=2)
    assert p.every == 50
    assert p.warning is None
    assert loop.ran == 0


def test_a_time_limit_below_the_apps_least_is_refused(monkeypatch):
    monkeypatch.setitem(P._STATE, "model", Net())
    decl, src = _geometry(4, time_ms=1e-320)
    try:
        item = P.install("tiny", decl, src, scene="s")
        assert item["state"] == "refused" and item["error"]["code"] == "program.over_limits", item
        assert item["error"]["message"] == f"limits.time_ms is from {P.TIME_MS_MIN:g} to {P.TIME_MS_MAX:g}."
    finally:
        if any(i["id"] == "tiny" for i in P.status()):
            P.remove("tiny")


def test_a_producer_module_of_another_abi_is_refused_with_both_versions(monkeypatch):
    _producer = pytest.importorskip("caliper._producer")
    monkeypatch.setattr(_producer, "ABI_VERSION", P.PRODUCER_ABI - 1)
    monkeypatch.setitem(P._STATE, "rt", None)
    monkeypatch.setitem(P._STATE, "mod", None)
    with pytest.raises(P._Refused) as e:
        P._runtime()
    assert e.value.error["code"] == "program.unavailable"
    assert f"has ABI {P.PRODUCER_ABI - 1}" in e.value.error["message"]
    assert f"needs ABI {P.PRODUCER_ABI}" in e.value.error["message"]


def test_a_held_step_run_keeps_the_slow_rate_in_the_status(sim, monkeypatch):
    """After the held step's run at a pause, a slow program's every agrees with its warning."""
    from types import SimpleNamespace

    loop = sim(cpu=0.0003, gpu=0.0004, pass_s=0.002)
    prog = P._PROGS["sim"]
    prog.time_ms = 4.0
    monkeypatch.setattr(P._STATE["rt"], "status", lambda h: {"state": "running", "last_pass_ms": 9.0})
    loop.train(400)
    item = P.status()[0]
    assert item["warning"] is not None and item["warning"]["code"] == "program.slow_pass", item
    adapter = SimpleNamespace(framework_fence=lambda: None)
    controls = SimpleNamespace(wait_paused_fence=lambda event: True, can_run_paused=lambda: True)
    monkeypatch.setattr(P, "_torch_adapter", lambda: adapter)
    monkeypatch.setattr(P, "_publish_output", lambda p, outs: None)
    held = P.PausedPrograms(10000)
    held.service(controls)
    held.service(controls)
    item = P.status()[0]
    assert item["warning"]["code"] == "program.slow_pass"
    assert item["every"] == P._CAD.period(P._program_every(prog)) and item["every"] > 1, item


class _Reported:
    """The runtime, whose status reports the GPU time of a pass from ``times[0]``, so that the
    slowness of a program is deterministic, not a load on the machine."""

    def __init__(self, rt, times):
        self._rt, self._times = rt, times

    def __getattr__(self, name):
        return getattr(self._rt, name)

    def status(self, handle):
        st = dict(self._rt.status(handle))
        if st.get("last_pass_ms") is not None:
            st["last_pass_ms"] = self._times[0]
        return st


def _pass_times(times):
    """Report the pass times of ``times`` from now on; the ``run`` fixture closes the runtime."""
    P._STATE["rt"] = _Reported(P._runtime(), times)


def _runs_until(net, opt, pid, runs, first, limit=2000):
    """Train until program ``pid`` has run ``runs`` more times; returns the next step and the steps
    between its last two runs."""
    start = next(i["runs"] for i in P.status() if i["id"] == pid)
    steps = []
    i = first
    while i < first + limit:
        _train(net, opt, 1, first=i)
        item = next(x for x in P.status() if x["id"] == pid)
        if item["last_step"] == i:
            steps.append(i)
        i += 1
        if item["runs"] >= start + runs:
            break
    return i, steps


@needs_device
def test_a_slow_program_lowers_its_rate_and_gets_it_back_when_it_is_fast(run):
    """With passes of 9 ms against a stated time_ms of 4, the program runs one cadence pass in
    ceil(9 / 4) = 3; once the median of its last PACED_SAMPLES passes is within its wish again, its
    rate and its status come back."""
    net, opt, _, _ = run
    decl, src = _geometry(4, time_ms=4)
    P.install("p", decl, src, scene="s")
    times = [9.0]
    _train(net, opt, 1)
    _pass_times(times)
    i, _ = _runs_until(net, opt, "p", P.PACED_SAMPLES, first=1)
    item = next(x for x in P.status() if x["id"] == "p")
    n = P._CAD.n or P._CAD.n_min()
    assert item["state"] == "running" and item["warning"]["code"] == "program.slow_pass"
    assert "one pass in 3" in item["warning"]["message"] and item["every"] == P._CAD.period(3 * n)
    i, steps = _runs_until(net, opt, "p", 2, first=i)
    assert steps[-1] - steps[-2] >= 3 * n            # one pass in 3 of the cadence
    times[0] = 1.0
    i, _ = _runs_until(net, opt, "p", P.PACED_SAMPLES // 2 + 1, first=i)
    item = next(x for x in P.status() if x["id"] == "p")
    assert item["warning"] is None and item["every"] == P._CAD.period(item["every_min"])


@needs_device
def test_a_program_without_a_stated_time_is_not_slowed_or_stopped_by_its_pass_times(run):
    """A program with no stated time_ms has no wish of its own: pass times of 500 ms neither lower its
    rate nor stop it by the time limit; it follows the cadence share alone."""
    net, opt, _, _ = run
    decl, src = _geometry(4)
    assert "time_ms" not in decl["limits"]
    P.install("q", decl, src, scene="s")
    _train(net, opt, 1)
    _pass_times([500.0])
    i, _ = _runs_until(net, opt, "q", P.PACED_SAMPLES + 2, first=1)
    item = next(x for x in P.status() if x["id"] == "q")
    assert item["state"] == "running" and item["warning"] is None and item["error"] is None
    assert item["every"] == P._CAD.period(item["every_min"])


@needs_device
def test_a_gradient_input_waits_for_the_first_backward_pass(run):
    net, opt, calls, _ = run
    decl, src = _geometry(4, source="live:fc.weight.grad")
    item = P.install("g", decl, src, scene="s")
    assert item["state"] == "waiting"
    _train(net, opt, 1)
    st = P.status()[0]
    assert st["state"] == "running" and st["runs"] == 1 and calls


LINES = """@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> positions: array<f32>;
@group(0) @binding(2) var<storage, read_write> colors: array<u32>;
@group(0) @binding(3) var<storage, read_write> count: atomic<u32>;
@compute @workgroup_size(64)
fn segments(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.x;
    if (row >= 4u) { return; }
    let i = atomicAdd(&count, 2u);
    for (var k = 0u; k < 2u; k++) {
        positions[(i + k) * 3u] = f32(row);
        positions[(i + k) * 3u + 1u] = w[row * 8u + k];
        positions[(i + k) * 3u + 2u] = 0.0;
        colors[i + k] = pack4x8unorm(vec4<f32>(1.0, 0.5, 0.0, 1.0));
    }
}
"""


@needs_device
def test_outputs_pass_the_argument_checks_of_the_real_scene_calls(monkeypatch):
    """The real caliper.scene checks the outputs' shapes and types, attached or not."""
    from caliper import _scene
    monkeypatch.setattr(P, "SHARE", 1e6)
    monkeypatch.setattr(P, "N_MIN", 1)
    net = Net().to("mps")
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    P.attach(net, opt)
    try:
        decl, src = _geometry(4)
        P.install("pts", decl, src, scene="progtest")
        decl = {"inputs": [{"var": "w", "source": "live:fc.weight"}],
                "output": {"kind": "geometry", "panel": "p", "part": "lines", "max_count": 8,
                           "arrays": ["positions", "colors"]}}
        P.install("seg", decl, LINES, scene="progtest")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _train(net, opt, 2)
        assert not [w for w in caught if "program" in str(w.message)], [str(w.message) for w in caught]
        assert [s["runs"] for s in P.status()] == [2, 2]
        assert not any(k[0] == "publish" for k in P._WARNED)
    finally:
        P.detach()
        if P._STATE["rt"] is not None:
            P._STATE["rt"].close()
            P._STATE["rt"] = None
        P._CAD.reset()
        _scene.forget("progtest")


@needs_device
def test_programs_that_share_a_moving_gradient_both_keep_running(run):
    net, opt, calls, _ = run
    decl, src = _geometry(4, source="live:fc.weight.grad")
    assert P.install("a", decl, src, scene="s")["state"] == "waiting"
    assert P.install("b", decl, src, scene="s")["state"] == "waiting"
    _train(net, opt, 4)             # zero_grad sets the gradient to None each step
    st = P.status()
    assert [s["state"] for s in st] == ["running", "running"], st
    assert [s["runs"] for s in st] == [4, 4]          # steps 0 to 3
    assert P.stats()["imports"] == 1                 # the older imports were released


class _FailsAPass:
    """The real runtime, whose next pass the driver ends with an error, as a Metal command buffer
    that ends with a GPU page fault."""

    TEXT = ("The GPU ended a pass of p with an error: status error, error MTLCommandBufferErrorDomain 3: "
            "an injected page fault. The program runs again at its next pass.")

    def __init__(self, rt):
        self._rt, self.failed = rt, False

    def run(self, *args, **kw):
        if not self.failed:
            self.failed = True
            return {"wall_ms": 0.1, "gpu_ms": None, "ran": 0, "stopped": 0, "failed": 1}
        return self._rt.run(*args, **kw)

    def status(self, handle):
        st = dict(self._rt.status(handle))
        st["failed_passes"] = 1
        st["last_failure"] = self.TEXT
        return st

    def __getattr__(self, name):
        return getattr(self._rt, name)


@needs_device
def test_a_failed_pass_is_an_error_of_that_pass_and_the_program_runs_again(run):
    net, opt, _, _ = run
    seen = []
    P.listeners.append(seen.append)
    decl, src = _geometry(4)
    P.install("p", decl, src, scene="s")
    _train(net, opt, 2)
    runs = P.status()[0]["runs"]
    P._STATE["rt"] = _FailsAPass(P._STATE["rt"])
    _train(net, opt, 1, first=10)                    # the driver ends this pass with an error
    st = P.status()[0]
    assert st["state"] == "running" and st["runs"] == runs and st["last_step"] == 1, st
    assert st["error"]["code"] == "program.pass_failed"
    assert st["failed_passes"] == 1 and st["last_failure"] == dict(st["error"], occurrence=1)
    assert "MTLCommandBufferErrorDomain 3" in st["error"]["message"]
    assert any((e.get("error") or {}).get("code") == "program.pass_failed" for e in seen)
    _train(net, opt, 1, first=11)                    # the next pass runs and clears the error
    st = P.status()[0]
    assert st["state"] == "running" and st["error"] is None and st["runs"] == runs + 1, st
    assert st["last_step"] == 11
    assert st["failed_passes"] == 1 and st["last_failure"]["code"] == "program.pass_failed"


class _LosesDevice:
    """The real runtime, whose next pass loses the device, as a Metal command buffer that ends
    with an access-revoked error does."""

    def __init__(self, rt):
        self._rt, self.lost = rt, False

    def run(self, *args, **kw):
        if not self.lost:
            self.lost = True
            raise RuntimeError("program.device_lost", "The GPU device was lost during a pass of p.", 0, 0, 7)
        return self._rt.run(*args, **kw)

    def __getattr__(self, name):
        return getattr(self._rt, name)


def test_a_first_pass_failure_retries_at_the_next_scheduled_pass(sim):
    loop = sim(cpu=0.0003, gpu=0.0004, pass_s=0.002)
    p = P._PROGS["sim"]
    p.every_min = 50
    P._STATE["rt"] = _FailsAPass(P._STATE["rt"])

    loop.train(1)
    assert p.state == "running" and p.failed_passes == 1
    assert p.last_step is None and p.error["code"] == "program.pass_failed"
    loop.train(49, first=1)
    assert loop.ran == 0
    assert p.error["code"] == "program.pass_failed"

    loop.train(100, first=50)
    assert p.runs >= 1 and p.last_step >= 50
    assert p.error is None


def test_a_program_waits_for_the_previous_output_to_drain_before_reusing_its_buffers(sim, monkeypatch):
    loop = sim(cpu=0.0003, gpu=0.0004, pass_s=0.002)
    with monkeypatch.context() as drain:
        drain.setattr(P, "_OUTPUT_DRAINING", True)
        loop.train(1)
        assert loop.ran == 0
    loop.train(1, first=1)
    assert loop.ran == 1


class _NoRuntime:
    """A producer module whose runtimes cannot be made, as on a machine that lost its only GPU."""

    def Runtime(self):                               # noqa: N802 - the module's class name
        raise RuntimeError("program.unavailable", "This machine has no Metal device.", 0, 0, 5)

    def reaping(self):
        return 0


@needs_device
def test_a_lost_device_gives_a_new_runtime_and_the_programs_run_again(run):
    net, opt, calls, _ = run
    seen = []
    P.listeners.append(seen.append)
    interval = P.EVERY_MAX
    decl, src = _geometry(4, every=interval)
    P.install("p", decl, src, scene="s")
    _train(net, opt, 1)
    st = P.status()[0]
    assert st["state"] == "running" and st["last_step"] == 0 and st["runs"] == 1, st
    assert len(calls) == 1

    old_runtime = P._STATE["rt"]
    P._STATE["rt"] = _LosesDevice(old_runtime)
    _train(net, opt, 2, first=interval - 1)          # place the pass, then lose the device
    st = P.status()[0]
    assert st["state"] == "waiting" and st["error"]["code"] == "program.device_lost", st
    assert st["last_step"] == 0 and st["runs"] == 1 and len(calls) == 1, st
    failure = dict(st["error"], occurrence=1)
    assert st["failed_passes"] == 1 and st["last_failure"] == failure, st
    new_runtime = P._STATE["rt"]
    assert new_runtime is not None and new_runtime is not old_runtime
    assert not isinstance(new_runtime, _LosesDevice)
    assert any((e.get("error") or {}).get("code") == "program.device_lost" for e in seen)

    recovery_step = 2 * interval
    _train(net, opt, 2, first=recovery_step - 1)     # place the pass, then run on the new runtime
    st = P.status()[0]
    assert P._STATE["rt"] is new_runtime
    assert st["state"] == "running" and st["error"] is None and st["last_step"] == recovery_step, st
    assert st["failed_passes"] == 1 and st["last_failure"] == failure and st["runs"] == 2, st
    assert len(calls) == 2
    kind, path, positions, _ = calls[-1]
    assert (kind, path) == ("points", "programs/p")
    assert positions.shape == (4, 3) and torch.all(positions[:, 2] == recovery_step)


@needs_device
def test_a_lost_device_stops_every_program_when_no_new_runtime_can_be_made(run, monkeypatch):
    net, opt, _, _ = run
    decl, src = _geometry(4)
    P.install("p", decl, src, scene="s")
    _train(net, opt, 2)
    P._STATE["rt"] = _LosesDevice(P._STATE["rt"])
    monkeypatch.setitem(P._STATE, "mod", _NoRuntime())
    _train(net, opt, 1, first=10)
    st = P.status()[0]
    assert st["state"] == "stopped" and st["error"]["code"] == "program.device_lost", st
    assert not P.ACTIVE


@needs_device
def test_activation_hooks_leave_the_model_when_the_last_program_stops(run, monkeypatch):
    net, opt, _, _ = run
    decl, src = _geometry(4, source="live:fc.act")
    P.install("acts", decl, src, scene="s")
    assert set(P._ACT_HOOKS) == {"fc"} and len(net.fc._forward_hooks) == 1
    _train(net, opt, 2)
    assert P.status()[0]["state"] == "running"
    P._STATE["rt"] = _LosesDevice(P._STATE["rt"])
    monkeypatch.setitem(P._STATE, "mod", _NoRuntime())   # no new runtime: every program stops
    _train(net, opt, 1, first=50)
    st = P.status()[0]
    assert st["state"] == "stopped" and st["error"]["code"] == "program.device_lost"
    # The program stays installed, stopped; nothing reads the module's output any more.
    assert not P._ACT_HOOKS and not P._ACTS and not net.fc._forward_hooks


def test_activation_hooks_stay_while_another_program_needs_them(monkeypatch):
    net = Net()
    P.attach(net, None)
    try:
        for pid in ("a", "b"):
            p = P._Program(pid, {"inputs": [{"var": "w", "source": "live:fc.act"}],
                                 "output": {"kind": "pixels", "width": 1, "height": 1}}, "", None, "")
            with pytest.raises(P._Waiting):
                P._resolve("fc.act")                 # registers the hook, as a compile does
            p.state = "waiting"
            P._PROGS[pid] = p
        with P._LOCK:
            P._set_active()
        assert len(net.fc._forward_hooks) == 1
        with P._LOCK:
            P._PROGS["a"].state = "refused"
            P._set_active()
        assert len(net.fc._forward_hooks) == 1       # b still reads fc's output
        with P._LOCK:
            P._PROGS["b"].state = "stopped"
            P._set_active()
        assert not net.fc._forward_hooks and not P._ACT_HOOKS
    finally:
        P._PROGS.clear()
        P.detach()


SPIN = """@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> spin: array<f32>;
@group(0) @binding(2) var<storage, read_write> positions: array<f32>;
@group(0) @binding(3) var<storage, read_write> count: atomic<u32>;
@compute @workgroup_size(1)
fn run(@builtin(global_invocation_id) id: vec3<u32>) {
    var s = w[0];
    let n = u32(spin[0]);
    for (var k = 0u; k < n; k++) { s = s * 0.999999 + w[k % 8u]; }
    let i = atomicAdd(&count, 1u);
    positions[i * 3u] = s;
    positions[i * 3u + 1u] = 0.0;
    positions[i * 3u + 2u] = 0.0;
}
"""


@needs_device
def test_a_long_pass_holds_its_step_until_the_gpu_ends_it_and_the_program_keeps_running(run):
    """Caliper has no clock of its own for a pass: the step with a pass of about 1 s returns when
    the GPU ends it, the program keeps running, and the next steps keep the rate of the steps
    before it."""
    import time
    from caliper import _producer
    net, opt, calls, _ = run

    def timed(first, steps):
        out = []
        for i in range(first, first + steps):
            t = time.perf_counter()
            _train(net, opt, 1, first=i)
            out.append(time.perf_counter() - t)
        return out

    timed(0, 3)                                      # MPS warms up
    baseline = timed(3, 5)                           # steps without a program
    # Use a probe long enough that first dispatch costs do not dominate the measurement.
    probe_iterations = 10_000_000
    net.register_buffer("spin", torch.tensor([probe_iterations, 0.0, 0.0, 0.0], device="mps"))
    decl = {"inputs": [{"var": "w", "source": "live:fc.weight"}, {"var": "spin", "source": "live:spin"}],
            "output": {"kind": "geometry", "panel": "p", "part": "points", "max_count": 1,
                       "arrays": ["positions"]},
            "limits": {"every": 10000}, "workgroups": [1, 1, 1]}
    assert P.install("spin", decl, SPIN, scene="s")["state"] == "compiled"
    _train(net, opt, 1, first=10)
    st = P.status()[0]
    assert st["state"] == "running" and st["last_pass_ms"]
    assert len(calls) == 1
    target_ms = 1000.0
    net.spin[0] = min(2e9, probe_iterations * target_ms / st["last_pass_ms"])
    # Use the stored float32 count and the measured probe time to predict the long pass.
    pass_s = net.spin[0].item() / probe_iterations * st["last_pass_ms"] / 1e3
    torch.mps.synchronize()

    _train(net, opt, 1, first=19999)                  # place the pass at the next checkpoint
    before = timed(20000, 1)                         # the long pass, every 10000 steps: its step waits for it
    st = P.status()[0]
    after = timed(20001, 10)                         # every 10000: no pass in these steps
    assert st["state"] == "running" and st["error"] is None, st
    assert st["last_step"] == 20000 and st["last_pass_ms"] >= 800, st
    assert before[0] >= 0.8 * pass_s, (before, pass_s)
    assert sorted(after)[5] < 10 * sorted(baseline)[2] + 0.1, (after, baseline)
    assert len(calls) == 2
    assert _producer.reaping() == 0


class _Counting:
    """The real runtime, counting its compiles and its binds of new storage."""

    def __init__(self, rt):
        self._rt, self.programs, self.rebinds = rt, 0, 0

    def program(self, *args, **kw):
        self.programs += 1
        return self._rt.program(*args, **kw)

    def rebind(self, *args, **kw):
        self.rebinds += 1
        return self._rt.rebind(*args, **kw)

    def __getattr__(self, name):
        return getattr(self._rt, name)


@needs_device
def test_a_gradient_in_new_storage_at_each_step_binds_again_without_a_compile(run):
    net, opt, calls, _ = run
    decl, src = _geometry(4, source="live:fc.weight.grad")
    assert P.install("g", decl, src, scene="s")["state"] == "waiting"
    _train(net, opt, 1)             # the first compile, at the first pass
    counting = P._STATE["rt"] = _Counting(P._STATE["rt"])
    _train(net, opt, 6, first=20)
    assert counting.programs == 0, "a pass compiled the program again"
    st = P.status()[0]
    assert st["state"] == "running" and st["runs"] == 7
    norms = net.fc.weight.grad.norm(dim=1).cpu()      # the gradient that the last pass read
    pos = calls[-1][2].cpu()
    for row, norm in zip(pos[:, 0].tolist(), pos[:, 1].tolist()):
        assert norm == pytest.approx(float(norms[int(row)]), rel=1e-4)
    assert P.stats()["imports"] == 1


# ---- the tensor output, the params and the operator kind (no device) -----------------------------
class FakeRuntime:
    """The native runtime as far as a program without inputs touches it."""

    def __init__(self):
        self.programs, self.sets, self.removed, self.fail = [], [], [], False

    def program(self, pid, wgsl, inputs, kind, **kw):
        self.programs.append((pid, kind, kw))
        return len(self.programs)

    def set_params(self, handle, params):
        if self.fail:
            raise RuntimeError("program.params_mismatch", "Params has no field nope.", 0, 0, 3)
        self.sets.append((handle, params))

    def status(self, h):
        return {"state": "compiled", "memory_bytes": 4096}

    def remove(self, h):
        self.removed.append(h)

    def release(self, h):
        pass


@pytest.fixture
def fake_rt(monkeypatch):
    rt = FakeRuntime()
    monkeypatch.setitem(P._STATE, "rt", rt)
    yield rt
    for item in P.status():
        P.remove(item["id"])
    P.listeners.clear()


def _tensor(shape=(2, 3), **extra):
    decl = {"output": {"kind": "tensor", "shape": list(shape)}, "limits": {}}
    decl.update(extra)
    return decl


@pytest.mark.parametrize("shape", [[], [0], [2, -1], "2x3", None, [2.5], [True]])
def test_a_tensor_output_with_a_bad_shape_is_refused(fake_rt, shape):
    decl = {"output": {"kind": "tensor", "shape": shape}}
    item = P.install("t", decl, "")
    assert item["state"] == "refused" and item["error"]["code"] == "program.output_mismatch"
    assert fake_rt.programs == []


@pytest.mark.parametrize("shape", [[1, 2, 3, 4, 5], [1001, 1001]])
def test_a_tensor_output_beyond_four_axes_or_one_million_elements_compiles(fake_rt, shape):
    decl = {"output": {"kind": "tensor", "shape": shape}}
    item = P.install("t", decl, "src")
    assert item["state"] == "compiled"
    assert fake_rt.programs[-1][2]["tensor_shape"] == shape


def test_a_tensor_program_compiles_with_its_shape_and_start_values(fake_rt):
    item = P.install("t", _tensor((2, 3), params={"level": 0.5, "k": 2}), "src", sha256="ab")
    assert item["state"] == "compiled" and item["kind"] == "tensor" and item["sha256"] == "ab"
    (pid, kind, kw), = fake_rt.programs
    assert (pid, kind) == ("t", "tensor")
    assert kw["tensor_shape"] == [2, 3] and kw["params"] == [("level", 0.5), ("k", 2.0)]
    P.install("t2", _tensor((4,)), "src")
    assert "params" not in fake_rt.programs[-1][2]


def test_set_params_stores_and_reaches_the_runtime_without_a_compile(fake_rt):
    P.install("t", _tensor(params={"level": 0.5}), "src", sha256="ab")
    before = P.status()[0]
    P.set_params("t", {"level": 0.75, "k": 3})
    assert fake_rt.sets == [(1, [("level", 0.75), ("k", 3.0)])]
    assert len(fake_rt.programs) == 1 and fake_rt.removed == []     # no compile again
    after = P.status()[0]
    assert after["sha256"] == "ab" and after["state"] == before["state"] and after["error"] is None
    assert P._PROGS["t"].params == {"level": 0.75, "k": 3.0}
    P.set_params("none", {"level": 1})                              # an unknown id does nothing
    assert len(fake_rt.sets) == 1


def test_stored_params_are_the_start_values_of_a_compile_again(fake_rt):
    P.install("t", _tensor(params={"level": 0.5}), "src")
    P.set_params("t", {"level": 0.9})
    p = P._PROGS["t"]
    P._compile(p)
    assert fake_rt.programs[-1][2]["params"] == [("level", 0.9)]


def test_a_name_that_params_lacks_shows_an_error_and_keeps_the_values(fake_rt):
    seen = []
    P.listeners.append(seen.append)
    P.install("t", _tensor(params={"level": 0.5}), "src")
    fake_rt.fail = True
    P.set_params("t", {"nope": 1})
    assert P._PROGS["t"].params == {"level": 0.5}
    assert P.status()[0]["error"]["code"] == "program.params_mismatch"
    assert seen[-1]["error"]["code"] == "program.params_mismatch"


def test_a_builtin_program_reports_the_kind_operator(fake_rt):
    item = P.install("operator.terrain.0", _tensor((8, 8), builtin="surface@1"), "src")
    assert item["kind"] == "operator" and P._PROGS["operator.terrain.0"].kind == "tensor"
    assert P.install("plain", _tensor((8, 8)), "src")["kind"] == "tensor"


def test_a_tensor_output_is_shown_in_its_shape(monkeypatch, fake_rt):
    shown = []
    monkeypatch.setattr(caliper, "show", lambda t, name="tensor", **kw: shown.append((name, t.clone())))
    P.install("t", _tensor((2, 3)), "src")
    P._publish(P._PROGS["t"], {"out": torch.arange(6.0), "count": 6})
    name, t = shown[-1]
    assert name == "program.t" and t.shape == (2, 3) and t[1, 2] == 5


@pytest.mark.gpu
def test_native_contiguous_reshape_rebinds_and_square_transpose_is_refused(native_run):
    model, shown = native_run
    model.payload = model.payload.reshape(2, 8)
    program = _install_copy()
    P.at_step(0, capture=True)
    first = program.bound["payload"]
    counting = P._STATE["rt"] = _Counting(P._STATE["rt"])
    model.payload = model.payload.reshape(4, 4)
    assert model.payload.data_ptr() == first.key[0]
    P.at_step(1, capture=True)
    assert program.state == "running", program.error
    assert counting.programs == 0 and counting.rebinds == 1
    assert program.bound["payload"].key != first.key
    torch.testing.assert_close(shown[-1].cpu(), torch.arange(16, dtype=torch.float32))
    runs = program.runs
    model.payload = model.payload.T
    assert model.payload.shape == (4, 4) and not model.payload.is_contiguous()
    P.at_step(2, capture=True)
    assert program.state == "refused" and program.error["code"] == "program.import_refused"
    assert program.runs == runs


@pytest.mark.gpu
@pytest.mark.parametrize("native_device", [NATIVE_DEVICES[1]], indirect=True)
@pytest.mark.parametrize("paused", [False, True], ids=["normal", "paused"])
def test_cuda_writer_stream_finishes_after_refresh_on_first_use_rebind_and_cache_reuse(
        native_run, monkeypatch, paused):
    from types import SimpleNamespace

    model, shown = native_run
    program = _install_copy()
    stream = torch.cuda.Stream(device=model.payload.device)
    written = torch.cuda.Event()
    trace = []
    value = [1.0]
    resolve = P._resolve
    synchronize = torch.cuda.synchronize
    runtime = P._STATE["rt"]

    def resolve_after_framework_wait(name):
        tensor = resolve(name)
        if name == "payload":
            with torch.cuda.stream(stream):
                tensor.fill_(value[0])
                written.record()
            trace.append("resolved")
        return tensor

    def synchronize_inputs(device=None):
        synchronize(device)
        trace.append("synchronized")

    class CheckedRuntime:
        def __getattr__(self, name):
            return getattr(runtime, name)

        def run(self, *args):
            assert "resolved" in trace
            assert trace[-1] == "synchronized", trace
            assert written.query(), "native dispatch preceded the CUDA writer event"
            return runtime.run(*args)

    monkeypatch.setattr(P, "_resolve", resolve_after_framework_wait)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize_inputs)
    P._STATE["rt"] = CheckedRuntime()
    controls = SimpleNamespace(wait_paused_fence=lambda event: True, can_run_paused=lambda: True)
    handles = []
    for step in range(3):
        if step == 1:
            model.payload = _native_tensor(torch.zeros(16), model.payload.device)
        value[0] = float(1 + 4 * step)
        trace.clear()
        if paused:
            P.PausedPrograms(step).service(controls)
        else:
            P.at_step(step, capture=True)
        assert program.state == "running", program.error
        handles.append(program.bound["payload"].handle)
        torch.testing.assert_close(shown[-1].cpu(), torch.full((16,), value[0]))
    assert handles[0] != handles[1] and handles[1] == handles[2]
    assert program.runs == 3


@pytest.mark.gpu
@pytest.mark.parametrize("native_device", [NATIVE_DEVICES[1]], indirect=True)
def test_cuda_pause_cancellation_after_input_completion_withholds_dispatch(native_run, monkeypatch):
    from types import SimpleNamespace

    _model, shown = native_run
    program = _install_copy()
    cancelled = [False]
    synchronize = torch.cuda.synchronize

    def cancel_after_completion(device=None):
        synchronize(device)
        cancelled[0] = True

    monkeypatch.setattr(torch.cuda, "synchronize", cancel_after_completion)
    controls = SimpleNamespace(wait_paused_fence=lambda event: True,
                               can_run_paused=lambda: not cancelled[0])
    P.PausedPrograms(0).service(controls)
    assert cancelled[0]
    assert program.runs == 0 and not shown


@pytest.mark.gpu
@pytest.mark.parametrize("native_device", [NATIVE_DEVICES[1]], indirect=True)
def test_cuda_outputs_keep_their_values_after_next_pass_removal_and_runtime_close(native_run):
    model, shown = native_run
    _install_copy()
    P.at_step(0, capture=True)
    first = shown[-1]
    model.payload.fill_(7)
    P.at_step(1, capture=True)
    second = shown[-1]
    assert first.device.type == second.device.type == "cuda"
    assert first.data_ptr() != second.data_ptr()
    torch.testing.assert_close(first.cpu(), torch.arange(16, dtype=torch.float32))
    torch.testing.assert_close(second.cpu(), torch.full((16,), 7.0))
    P.remove("copy_values")
    torch.testing.assert_close(first.square().cpu(), torch.arange(16, dtype=torch.float32).square())
    P._STATE["rt"].close()
    torch.testing.assert_close(second.square().cpu(), torch.full((16,), 49.0))


@pytest.mark.gpu
@pytest.mark.parametrize("native_device", [NATIVE_DEVICES[1]], indirect=True)
def test_ordinary_cuda_allocation_is_refused_without_a_payload_copy(native_run):
    model, shown = native_run
    model.payload = torch.arange(16, dtype=torch.float32, device="cuda")
    declaration = {"inputs": [{"var": "payload", "source": "live:payload"}],
                   "output": {"kind": "tensor", "shape": [16]}}
    installed = P.install("ordinary", declaration, COPY_TENSOR)
    assert installed["state"] == "refused", installed
    assert installed["error"]["code"] == "program.import_refused"
    P.at_step(0, capture=True)
    assert not shown and installed["runs"] == 0


@pytest.mark.gpu
@pytest.mark.parametrize("native_device", [NATIVE_DEVICES[1]], indirect=True)
def test_cuda_scoped_pool_reads_actual_weights_through_updates_and_checkpoint_restore(
        native_device, monkeypatch):
    from caliper import _producer

    shown = []
    monkeypatch.setattr(caliper, "show", lambda tensor, name="tensor", **kw: shown.append(tensor))
    monkeypatch.setattr(caliper, "remove", lambda name: None)
    allocator_backend = torch.cuda.memory.get_allocator_backend()
    ordinary_before = torch.empty(16, device=native_device)
    with pytest.raises(RuntimeError, match="program.import_refused"):
        _producer.cuda_generation(ordinary_before)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        net = Net()
    initialized = {name: value.detach().clone() for name, value in net.state_dict().items()}
    with P._cuda_pool(native_device):
        net.to(native_device)
    for name, value in net.state_dict().items():
        assert torch.equal(value.cpu(), initialized[name])
    assert all(_producer.cuda_generation(value) > 0 for value in net.parameters())
    ordinary_after = torch.empty(16, device=native_device)
    with pytest.raises(RuntimeError, match="program.import_refused"):
        _producer.cuda_generation(ordinary_after)
    assert torch.cuda.memory.get_allocator_backend() == allocator_backend

    optimizer = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
    parameter = net.fc.weight
    identity = (id(parameter), parameter.data_ptr(), parameter.untyped_storage().data_ptr(),
                parameter.storage_offset(), _producer.cuda_generation(parameter))
    inputs = torch.linspace(-1, 1, 16 * 8, device=native_device).reshape(16, 8)
    targets = torch.linspace(-0.5, 0.5, 16, device=native_device).reshape(16, 1)
    P.attach(net, optimizer)
    declaration = {"inputs": [{"var": "w", "source": "live:fc.weight"}],
                   "output": {"kind": "tensor", "shape": [4, 8]}}
    source = COPY_TENSOR.replace("payload", "w").replace("@workgroup_size(16)", "@workgroup_size(32)")
    try:
        installed = P.install("pooled_weight", declaration, source)
        assert installed["state"] == "compiled", installed
        program = P._PROGS["pooled_weight"]
        imported = program.bound["w"].handle
        counting = P._STATE["rt"] = _Counting(P._STATE["rt"])

        def read_weight(step):
            assert net.fc.weight is parameter and P._resolve("fc.weight") is parameter
            assert (id(parameter), parameter.data_ptr(), parameter.untyped_storage().data_ptr(),
                    parameter.storage_offset(), _producer.cuda_generation(parameter)) == identity
            P.at_step(step, capture=True)
            assert program.state == "running", program.error
            assert program.runs == step + 1 and program.bound["w"].handle == imported
            assert program.bound["w"].key[0] == parameter.untyped_storage().data_ptr()
            assert torch.equal(shown[-1].cpu(), parameter.detach().cpu())
            assert counting.programs == 0 and counting.rebinds == 0

        def update():
            optimizer.zero_grad()
            (net(inputs) - targets).square().mean().backward()
            optimizer.step()

        read_weight(0)
        update()
        assert not torch.equal(parameter.detach().cpu(), initialized["fc.weight"])
        read_weight(1)
        checkpoint = io.BytesIO()
        torch.save({"model": net.state_dict(), "optimizer": optimizer.state_dict()}, checkpoint)
        restored_weight = parameter.detach().cpu().clone()
        update()
        read_weight(2)
        expected = {name: value.detach().cpu().clone() for name, value in net.state_dict().items()}
        checkpoint.seek(0)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        assert torch.equal(parameter.detach().cpu(), restored_weight)
        read_weight(3)
        update()
        read_weight(4)
        assert all(torch.equal(value.cpu(), expected[name]) for name, value in net.state_dict().items())
        assert P.stats()["imports_in_place"] == 1 and P.stats()["bytes_copied"] == 0
        assert torch.cuda.memory.get_allocator_backend() == allocator_backend
    finally:
        P.detach()
        runtime = P._STATE["rt"]
        if runtime is not None:
            runtime.close()
        P._STATE["rt"] = None
        shown.clear()
        P.listeners.clear()
        P._CAD.reset()
        del optimizer, parameter, net
        gc.collect()
        _producer.collect_cuda()
