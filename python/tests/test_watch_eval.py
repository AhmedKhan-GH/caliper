"""Tests for read-only model evaluation (run.eval) on watched PyTorch models."""
from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import pathlib
import re
import statistics
import struct
import subprocess
import sys
import threading
import time
import types

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import caliper
from caliper import _ablate
from caliper import _controls as C
from caliper import _interpret_protocol as protocol
from caliper import _programs
from caliper import _publish
from caliper import _scene
from caliper import _watch_eval as WE
from caliper import _watch_run as R
from caliper import _wire as w
from caliper._adapter import TORCH
from caliper._env_gen import CALIPER_MNIST_DATA_DIR, CALIPER_NETIO, CALIPER_SESSION
from caliper.examples.mnist import MNIST_MEAN, MNIST_STD, Net as MnistNet
from test_dataview import FakeTransport
from test_net_controls import CAPS, Viewer, run, until

try:
    from caliper import _netio  # noqa: F401
    NATIVE = True
except ImportError:
    NATIVE = False

EVAL_CAPS = CAPS + [w.CAP_INTERPRETATION]
RAW_CHUNK_BYTES = 3072  # 3072 raw bytes -> 4096 base64 characters


def _encode_eval_params(tensor: torch.Tensor, *, chunk_bytes: int = RAW_CHUNK_BYTES) -> dict:
    arr = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype="<f4")
    raw = arr.tobytes()
    chunks = [
        base64.b64encode(raw[i:i + chunk_bytes]).decode("ascii")
        for i in range(0, len(raw), chunk_bytes)
    ]
    return {"shape": [int(d) for d in tensor.shape], "data_b64": chunks}


def _eval_request(tensor: torch.Tensor, *, chunk_bytes: int = RAW_CHUNK_BYTES) -> dict:
    return {
        "version": 1,
        "method": protocol.EVAL_METHOD,
        "params": _encode_eval_params(tensor, chunk_bytes=chunk_bytes),
    }


def _untile(snapshot: w.Snapshot) -> np.ndarray:
    assert snapshot.tile is not None
    assert len(snapshot.axes) == 3
    channels = snapshot.axes[0]["size"]
    height = snapshot.axes[1]["size"]
    width = snapshot.axes[2]["size"]
    cols = snapshot.tile["cols"]
    grid = snapshot.data.array()
    out = np.empty((channels, height, width), dtype=np.float32)
    for idx in range(channels):
        r, c = divmod(idx, cols)
        out[idx] = grid[r * height:(r + 1) * height, c * width:(c + 1) * width]
    return out


@pytest.fixture
def eval_env(monkeypatch):
    """Fresh Controls and server environment (pure-Python sender for wire round-trips)."""
    caliper.close()
    monkeypatch.setenv(CALIPER_SESSION, "0")
    monkeypatch.setenv(CALIPER_NETIO, "0")
    c = C.Controls()
    monkeypatch.setattr(C, "CONTROLS", c)
    monkeypatch.setattr(caliper, "_CTL", c)
    monkeypatch.setattr(C, "WAIT_POLL_S", 0.05)
    monkeypatch.setattr(caliper, "_auto_tried", False)
    _publish._clear()
    yield c
    with c.lock:
        c.state = C.RUN_RUNNING
        c.cond.notify_all()
    if c.eval_service is not None:
        c.eval_service.detach()
    server = caliper._server
    if server is not None:
        server.close()
    caliper.close()
    _publish._clear()
    _scene.forget(R.SCENE_NAME)


# ---------------------------------------------------------------------------
# 1. Wire protocol validation for run.eval
# ---------------------------------------------------------------------------
def test_protocol_valid_eval_payloads():
    assert protocol.EVAL_METHOD == "run.eval"
    assert protocol.EVAL_METHOD in protocol.READ_METHODS
    assert protocol.EVAL_METHOD in protocol.METHODS
    assert protocol.EVAL_INPUT_ELEMENTS_MAX == 4194304
    assert protocol.EVAL_B64_ELEMENTS_MAX == 16384
    assert protocol.EVAL_INPUT_RANK_MAX == 8
    assert protocol.EVAL_B64_CHUNKS_MAX == 22

    # 28x28 = 784 floats -> 3136 bytes -> 2 base64 chunks
    mnist_x = torch.linspace(-1.0, 1.0, 784).reshape(1, 1, 28, 28)
    req_mnist = _eval_request(mnist_x)
    assert len(req_mnist["params"]["data_b64"]) == 2
    assert protocol.request(req_mnist)
    msg = w.Control(1, "interpret", interpretation=req_mnist)
    decoded = w.decode(w.encode(msg))
    assert decoded == msg

    # Max payload: 16,384 floats -> 65,536 bytes -> 22 chunks (21*3072 + 1024)
    max_x = torch.arange(16384, dtype=torch.float32).reshape(128, 128)
    req_max = _eval_request(max_x)
    assert len(req_max["params"]["data_b64"]) == 22
    assert all(len(c) <= protocol.MAX_STRING for c in req_max["params"]["data_b64"])
    assert protocol.request(req_max)
    decoded_max = w.decode(w.encode(w.Control(2, "interpret", interpretation=req_max)))
    assert decoded_max.interpretation == req_max

    # Rank 8 boundary
    rank8 = torch.zeros((1, 1, 1, 1, 2, 2, 2, 2), dtype=torch.float32)
    assert protocol.request(_eval_request(rank8))


def test_protocol_rejects_invalid_eval_payloads():
    one_float = base64.b64encode(struct.pack("<f", 1.5)).decode("ascii")
    nan_float = base64.b64encode(struct.pack("<f", float("nan"))).decode("ascii")
    inf_float = base64.b64encode(struct.pack("<f", float("inf"))).decode("ascii")
    ninf_float = base64.b64encode(struct.pack("<f", float("-inf"))).decode("ascii")
    over_max = torch.zeros(16385, dtype=torch.float32)

    bad_params = [
        {},
        {"shape": [1]},
        {"data_b64": [one_float]},
        {"shape": [1], "data_b64": [one_float], "extra": 1},
        {"shape": [], "data_b64": [one_float]},
        {"shape": [0], "data_b64": [one_float]},
        {"shape": [-1], "data_b64": [one_float]},
        {"shape": [True], "data_b64": [one_float]},
        {"shape": [1.0], "data_b64": [one_float]},
        {"shape": [1] * 9, "data_b64": [one_float]},
        {"shape": [16385], "data_b64": [one_float]},
        _encode_eval_params(over_max),
        {"shape": [129, 128], "data_b64": [one_float]},
        {"shape": [1], "data_b64": []},
        {"shape": [23], "data_b64": [one_float] * 23},
        {"shape": [1], "data_b64": [""]},
        {"shape": [1], "data_b64": ["A" * 4097]},
        {"shape": [1], "data_b64": ["===="]},
        {"shape": [1], "data_b64": ["not!valid!b64"]},
        {"shape": [1], "data_b64": [one_float + "\n"]},
        {"shape": [1], "data_b64": ["é==="]},
        {"shape": [2], "data_b64": [one_float]},
        {"shape": [1], "data_b64": [one_float, one_float]},
        {"shape": [1], "data_b64": [base64.b64encode(b"\x00\x00\x00").decode("ascii")]},
        {"shape": [1], "data_b64": [nan_float]},
        {"shape": [1], "data_b64": [inf_float]},
        {"shape": [1], "data_b64": [ninf_float]},
    ]
    for params in bad_params:
        req = {"version": 1, "method": protocol.EVAL_METHOD, "params": params}
        assert not protocol.request(req), f"unexpectedly accepted {params!r}"
        with pytest.raises(w.MessageError):
            w.encode(w.Control(1, "interpret", interpretation=req))


# ---------------------------------------------------------------------------
# 2. Strict read-only state isolation
# ---------------------------------------------------------------------------
class MixedStateModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 4, 3, padding=1),
            nn.BatchNorm2d(4),
            nn.ReLU(),
        )
        self.drop = nn.Dropout(0.5)
        self.head = nn.Linear(4 * 8 * 8, 5)

    def forward(self, x):
        h = self.encoder(x)
        h = self.drop(h)
        return self.head(h.flatten(1))


def test_strict_readonly_isolation(eval_env):
    torch.manual_seed(123)
    model = MixedStateModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    # Set mixed train/eval modes: encoder stays eval, batchnorm + drop + head stay train.
    model.train()
    model.encoder[0].eval()

    fake = FakeTransport()
    route = caliper._attach_transport(fake, rate=0)
    handle = caliper.watch(model, optimizer, activations=True, groups=False)
    try:
        # Run 2 real training steps so optimizer state, BN stats, grads, and views are populated.
        for _ in range(2):
            train_x = torch.randn(4, 1, 8, 8)
            out = model(train_x)
            loss = out.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Run one more backward pass without optimizer.step() to leave live .grad tensors.
        train_x = torch.randn(4, 1, 8, 8)
        loss = model(train_x).square().mean()
        optimizer.zero_grad()
        loss.backward()
        assert caliper.flush(timeout=math.inf) == 0

        # Arm scene color recording and install an active ablation hook + shape recorder.
        handle._run.armed = True
        handle._run.means = [None] * len(handle._run.means)
        ablation = _ablate.ablate(model, "encoder.0")
        shapes_before = dict(_ablate._shapes.get(model, {}))
        record_off = _ablate.record_shapes(model)
        _ablate._shapes[model].clear()
        _ablate._shapes[model].update(shapes_before)

        # Snapshot every piece of mutable state before run.eval.
        modes_before = [(n, m.training) for n, m in model.named_modules()]
        bn = model.encoder[1]
        bn_mean_before = bn.running_mean.clone()
        bn_var_before = bn.running_var.clone()
        bn_tracked_before = bn.num_batches_tracked.clone()
        params_before = {n: p.detach().clone() for n, p in model.named_parameters()}
        grads_before = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
        opt_state_before = {
            k: {sk: sv.clone() if isinstance(sv, torch.Tensor) else sv for sk, sv in v.items()}
            for k, v in optimizer.state_dict()["state"].items()
        }
        loss_count_before = TORCH.loss[0]
        loss_val_before = TORCH.loss[1].clone()
        train_act_updates_before = len([p for p in fake.published if p["name"] == "head.act"])
        hooks_before = sum(len(m._forward_hooks) for m in model.modules())

        # Capture RNG stream reference before run.eval.
        rng_snapshot = torch.random.get_rng_state()
        expected_rand = torch.randn(12)
        torch.random.set_rng_state(rng_snapshot)

        # Submit and execute run.eval twice on the same input (verifies deterministic Dropout).
        eval_x = torch.randn(1, 1, 8, 8)
        torch.random.set_rng_state(rng_snapshot)

        replies = []
        svc = eval_env.eval_service
        assert svc is not None
        svc.submit(_eval_request(eval_x), lambda *args: replies.append(args))
        assert svc.step(eval_env.n) == 1
        out_first = _publish._TENSORS["eval.output"].clone()

        svc.submit(_eval_request(eval_x), lambda *args: replies.append(args))
        assert svc.step(eval_env.n) == 1
        out_second = _publish._TENSORS["eval.output"].clone()

        assert len(replies) == 2
        assert replies[0][0] == "ok" and replies[1][0] == "ok"
        assert torch.equal(out_first, out_second)
        assert ablation.calls == 0

        # Verify 100% state preservation BEFORE running any reference forward pass.
        assert [(n, m.training) for n, m in model.named_modules()] == modes_before
        assert torch.equal(bn.running_mean, bn_mean_before)
        assert torch.equal(bn.running_var, bn_var_before)
        assert torch.equal(bn.num_batches_tracked, bn_tracked_before)
        for n, p in model.named_parameters():
            assert torch.equal(p.detach(), params_before[n])
            assert torch.equal(p.grad.detach(), grads_before[n])
        for k, state in optimizer.state_dict()["state"].items():
            for sk, sv in state.items():
                ref = opt_state_before[k][sk]
                if isinstance(sv, torch.Tensor):
                    assert torch.equal(sv, ref)
                else:
                    assert sv == ref
        assert TORCH.loss[0] == loss_count_before
        assert torch.equal(TORCH.loss[1], loss_val_before)
        assert torch.equal(torch.randn(12), expected_rand)
        assert len([p for p in fake.published if p["name"] == "head.act"]) == train_act_updates_before
        assert all(m is None for m in handle._run.means)
        assert dict(_ablate._shapes.get(model, {})) == shapes_before
        assert sum(len(m._forward_hooks) for m in model.modules()) == hooks_before

        # Verify output matches clean unablated eval forward (ablation was suspended).
        with _ablate.suspend(model), torch.no_grad():
            saved = [(m, m.training) for m in model.modules()]
            model.eval()
            ref_out = model(eval_x)
            for m, was in saved:
                m.train(was)
        assert torch.allclose(out_first, ref_out, atol=1e-6)
        assert ablation.calls == 0

        ablation()
        record_off()
    finally:
        handle.remove()
        caliper._detach_transport(route)


def test_shared_submodule_training_mode_preserved(eval_env):
    class Branch(nn.Module):
        def __init__(self, shared: nn.Module):
            super().__init__()
            self.shared = shared
            self.proj = nn.Linear(4, 4)

        def forward(self, x):
            return self.proj(self.shared(x))

    class SharedSubmoduleNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = nn.Dropout(0.5)
            self.first = Branch(self.shared)
            self.second = Branch(self.shared)

        def forward(self, x):
            return self.first(x) + self.second(x)

    model = SharedSubmoduleNet()
    model.train()
    model.shared.eval()
    assert model.training is True
    assert model.first.training is True
    assert model.second.training is True
    assert model.shared.training is False

    modes_before = [(m, m.training) for m in model.modules()]
    with caliper.watch(model, activations=False, groups=False):
        replies = []
        eval_env.eval_service.submit(_eval_request(torch.ones(1, 4)), lambda *a: replies.append(a))
        assert eval_env.eval_service.step(1) == 1
        assert replies[0][0] == "ok"

    assert model.shared.training is False
    assert [(m, m.training) for m in model.modules()] == modes_before


def test_paused_eval_does_not_mutate_programs_cadence(eval_env, monkeypatch):
    model = nn.Sequential(nn.Linear(4, 3))
    with caliper.watch(model, activations=False, groups=False):
        with eval_env.lock:
            eval_env.state = C.RUN_PAUSED
        at_step_calls = []
        monkeypatch.setattr(_programs, "ACTIVE", True)
        monkeypatch.setattr(_programs, "at_step", lambda *a, **kw: at_step_calls.append((a, kw)))
        state_step_before = _programs._STATE["step"]
        state_pass_before = _programs._STATE["pass"]

        replies = []
        eval_env.eval_service.submit(_eval_request(torch.ones(1, 4)), lambda *a: replies.append(a))
        assert eval_env.eval_service.step(5) == 1
        assert replies[0][0] == "ok"
        assert replies[0][1]["step"] == 5
        assert at_step_calls == []
        assert _programs._STATE["step"] == state_step_before
        assert _programs._STATE["pass"] == state_pass_before


# ---------------------------------------------------------------------------
# 3. Coalescing, bounds, error recovery, and watch handle invariants
# ---------------------------------------------------------------------------
def test_coalescing_runs_once_on_newest_and_replies_to_all(eval_env):
    calls = []

    class ArgmaxNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 10, bias=False)
            with torch.no_grad():
                self.fc.weight.copy_(torch.eye(10))

        def forward(self, x):
            calls.append(x.detach().clone())
            return self.fc(x)

    model = ArgmaxNet()
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        svc = eval_env.eval_service
        assert svc is not None
        assert len(handle) == 3  # inference capabilities + programs + interventions only

        replies = []
        acked = []
        for idx in range(10):
            x = torch.zeros(1, 10)
            x[0, idx] = 5.0
            status, res = svc.submit(
                _eval_request(x),
                lambda st, payload, err, i=idx: replies.append((i, st, payload, err)),
                acknowledge=lambda i=idx: acked.append(i),
            )
            assert status == "queued" and res is None
        assert acked == list(range(10))
        assert svc.pending is True

        assert svc.step(7) == 1
        assert svc.pending is False
        assert len(calls) == 1
        assert calls[0][0, 9].item() == 5.0
        assert len(replies) == 10
        for idx, st, payload, err in replies:
            assert st == "ok" and err is None
            assert payload["prediction"] == 9
            assert payload["step"] is None  # controls.state == RUN_NONE before first checkpoint
    finally:
        handle.remove()
    assert eval_env.eval_service is None


def test_waiter_cap_closed_refusal_and_shape_error_recovery(eval_env):
    model = nn.Sequential(nn.Linear(4, 3))
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        svc = eval_env.eval_service
        good_req = _eval_request(torch.ones(1, 4))
        bad_req = _eval_request(torch.ones(1, 7))

        # Shape mismatch returns interpret.bad_request and leaves service healthy.
        err_replies = []
        svc.submit(bad_req, lambda *args: err_replies.append(args))
        svc.step(1)
        assert err_replies[0][0] == "error"
        assert err_replies[0][2]["code"] == "interpret.bad_request"

        ok_replies = []
        svc.submit(good_req, lambda *args: ok_replies.append(args))
        svc.step(2)
        assert ok_replies[0][0] == "ok"

        # Fill waiter cap (256), 257th raises Refused(INTERPRET_BUSY).
        cap_replies = []
        for _ in range(WE.EVAL_WAITERS_MAX):
            svc.submit(good_req, lambda *args: cap_replies.append(args))
        with pytest.raises(WE.Refused) as exc_info:
            svc.submit(good_req, lambda *args: cap_replies.append(args))
        assert exc_info.value.code == "interpret.busy"

        # Closing fails waiting requests with interpret.closed and rejects new submissions.
        handle.remove()
        assert len(cap_replies) == WE.EVAL_WAITERS_MAX
        assert all(r[0] == "error" and r[2]["code"] == "interpret.closed" for r in cap_replies)
        with pytest.raises(WE.Refused) as closed_exc:
            svc.submit(good_req, lambda *args: None)
        assert closed_exc.value.code == "interpret.closed"
    finally:
        handle.remove()


def test_special_model_outputs_dtypes_and_module_cap(eval_env):
    # 1. Binary logit output + float64 weights + dict output
    class BinaryDictModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(3, 1).double()
            with torch.no_grad():
                self.fc.weight.fill_(1.0)
                self.fc.bias.fill_(0.0)

        def forward(self, x):
            return {"logits": self.fc(x), "aux": x}

    m1 = BinaryDictModel()
    with caliper.watch(m1, activations=False, groups=False):
        replies = []
        eval_env.eval_service.submit(_eval_request(torch.ones(1, 3)), lambda *a: replies.append(a))
        eval_env.eval_service.step(1)
        assert replies[0][0] == "ok"
        assert replies[0][1]["prediction"] == 1
        assert _publish._TENSORS["eval.output"].dtype == torch.float32
        assert _publish._TENSORS["eval.probs"].dtype == torch.float32
        assert math.isclose(_publish._TENSORS["eval.probs"].item(), torch.sigmoid(torch.tensor(3.0)).item(), rel_tol=1e-5)

    # 2. Already-normalized softmax output is not double-softmaxed
    class SoftmaxModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.fc.weight.copy_(torch.eye(4))

        def forward(self, x):
            return F.softmax(self.fc(x), dim=-1)

    m2 = SoftmaxModel()
    with caliper.watch(m2, activations=False, groups=False):
        x = torch.tensor([[0.0, 2.0, 0.0, 0.0]])
        replies = []
        eval_env.eval_service.submit(_eval_request(x), lambda *a: replies.append(a))
        eval_env.eval_service.step(1)
        expected = F.softmax(x, dim=-1)
        assert torch.allclose(_publish._TENSORS["eval.probs"], expected, atol=1e-5)
        assert replies[0][1]["prediction"] == 1

    # 3. Model with >60 leaf modules caps eval sources at <= 64
    class DeepNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(70)])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    m3 = DeepNet()
    with caliper.watch(m3, activations=False, groups=False):
        replies = []
        eval_env.eval_service.submit(_eval_request(torch.ones(1, 4)), lambda *a: replies.append(a))
        eval_env.eval_service.step(1)
        assert replies[0][0] == "ok"
        assert len(replies[0][1]["sources"]) == 64  # input, output, probabilities, paired classification + 60 acts
        assert len(replies[0][1]["sources"]) <= 64


def test_single_sample_views_survive_batch_evaluation(eval_env):
    model = MnistNet()
    with caliper.watch(model, activations=False, groups=False):
        replies = []
        single = torch.linspace(-0.4, 2.5, 784).reshape(1, 1, 28, 28)
        eval_env.eval_service.submit(_eval_request(single), lambda *a: replies.append(a))
        eval_env.eval_service.step(1)
        assert replies[-1][0] == "ok"
        names = [
            "input", "output", "probs", "classification", "conv1.act", "conv2.act",
            "dropout1.act", "dropout2.act", "fc1.act", "fc2.act",
        ]
        kept = {name: _publish._TENSORS[f"eval.single.{name}"].clone() for name in names}
        assert not any(name.startswith("eval.single.") for name in replies[-1][1]["sources"])

        batch = torch.cat((single, torch.full_like(single, 1.75)))
        eval_env.eval_service.submit(_eval_request(batch), lambda *a: replies.append(a))
        eval_env.eval_service.step(2)
        assert replies[-1][0] == "ok"
        assert _publish._TENSORS["eval.classification"].shape == (2, 795)
        for name, expected in kept.items():
            assert torch.equal(_publish._TENSORS[f"eval.single.{name}"], expected)


# ---------------------------------------------------------------------------
# 4. Immediate snapshot delivery while paused + MNIST Net + latency
# ---------------------------------------------------------------------------
def test_paused_eval_immediate_snapshots_and_mnist_net(eval_env):
    torch.manual_seed(7)
    model = MnistNet()
    optimizer = torch.optim.Adadelta(model.parameters(), lr=1.0)
    # Exact watch call from python/caliper/examples/mnist.py
    handle = caliper.watch(model, optimizer, activations=False, groups=False)
    server = caliper._server
    assert server is not None

    stop = threading.Event()
    train_steps = 0

    def loop():
        nonlocal train_steps
        while not stop.is_set():
            x = torch.randn(4, 1, 28, 28)
            y = torch.randint(0, 10, (4,))
            out = model(x)
            loss = F.nll_loss(out, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_steps += 1
            time.sleep(0.002)

    thread = threading.Thread(target=loop, daemon=True)

    async def go():
        async with Viewer(server, EVAL_CAPS) as v:
            assert w.CAP_INTERPRETATION in v.welcome.capabilities
            thread.start()
            await v.state(lambda m: m.run["state"] == "running")

            # Pause training and confirm step stops advancing.
            pause_reply = await v.control("pause")
            assert pause_reply.status == "ok"
            paused_state = await v.state(lambda m: m.run["state"] == "paused")
            paused_step = paused_state.run["step"]
            assert isinstance(paused_step, int) and paused_step >= 1
            steps_at_pause = train_steps

            # Send FIRST run.eval while paused (before eval.* views exist yet).
            x1 = torch.linspace(-0.4, 2.5, 784, dtype=torch.float32).reshape(1, 1, 28, 28)
            rid1 = 101
            await v.send(w.Control(rid1, "interpret", interpretation=_eval_request(x1)))
            q1 = await v.expect(w.ControlReply, lambda m: m.request_id == rid1)
            assert q1.status == "queued"
            r1 = await v.expect(w.ControlReply, lambda m: m.request_id == rid1 and m.status != "queued")
            assert r1.status == "ok", r1.error
            assert r1.result["step"] == paused_step
            assert r1.result["input_shape"] == [1, 1, 28, 28]
            assert r1.result["output_shape"] == [1, 10]
            assert isinstance(r1.result["prediction"], int) and 0 <= r1.result["prediction"] <= 9
            expected_sources = [
                "eval.input", "eval.output", "eval.probs", "eval.classification",
                "eval.conv1.act", "eval.conv2.act", "eval.dropout1.act",
                "eval.dropout2.act", "eval.fc1.act", "eval.fc2.act",
            ]
            assert r1.result["sources"] == expected_sources

            # Verify eval.probs sums to 1.0 despite MnistNet returning F.log_softmax.
            probs1 = _publish._TENSORS["eval.probs"]
            assert probs1.shape == (1, 10)
            assert float(probs1.sum().item()) == pytest.approx(1.0, abs=1e-5)

            # Wait for VIEWS listing eval.* and subscribe to key views while still paused.
            wanted = ["eval.input", "eval.output", "eval.probs", "eval.classification", "eval.conv1.act", "eval.conv2.act"]
            await v.expect(w.Views, lambda m: set(wanted) <= {entry["name"] for entry in m.views})
            sub_ids = {name: i + 1 for i, name in enumerate(wanted)}
            for name, sid in sub_ids.items():
                await v.send(w.Subscribe(sid, name, 200 + sid, max_rate=1000.0))
                vr = await v.expect(w.ViewReply, lambda m, s=sid: m.sub == s)
                assert vr.error is None, vr.error

            # First snapshots arrive immediately via subscription republish without advancing step.
            first_snaps = {}
            for name, sid in sub_ids.items():
                first_snaps[name] = await v.expect(w.Snapshot, lambda m, s=sid: m.sub == s)
            assert first_snaps["eval.input"].data.shape == (28, 28)
            assert first_snaps["eval.output"].data.shape == (1, 10)
            assert first_snaps["eval.probs"].data.shape == (1, 10)
            paired = first_snaps["eval.classification"].data.array()
            assert paired.shape == (1, 795)
            np.testing.assert_array_equal(paired[:, 1:785], x1.reshape(1, -1).numpy())
            np.testing.assert_allclose(paired[:, 785:], probs1.numpy(), rtol=0, atol=1e-7)
            assert float(first_snaps["eval.probs"].data.array().sum()) == pytest.approx(1.0, abs=1e-5)

            # Verify conv1 and conv2 tiled mosaics untile cleanly with zero NaNs.
            conv1_untiled = _untile(first_snaps["eval.conv1.act"])
            assert conv1_untiled.shape == (32, 26, 26)
            assert np.isfinite(conv1_untiled).all()
            conv2_untiled = _untile(first_snaps["eval.conv2.act"])
            assert conv2_untiled.shape == (64, 24, 24)
            assert np.isfinite(conv2_untiled).all()
            assert eval_env.n == paused_step and train_steps == steps_at_pause

            # Send SECOND run.eval while already subscribed & paused: measure end-to-end latency.
            x2 = torch.full((1, 1, 28, 28), 1.75, dtype=torch.float32)
            t0 = time.perf_counter()
            rid2 = 102
            await v.send(w.Control(rid2, "interpret", interpretation=_eval_request(x2)))
            q2 = await v.expect(w.ControlReply, lambda m: m.request_id == rid2)
            assert q2.status == "queued"
            r2 = await v.expect(w.ControlReply, lambda m: m.request_id == rid2 and m.status != "queued")
            assert r2.status == "ok", r2.error
            second_snaps = {}
            for name, sid in sub_ids.items():
                prev_seq = first_snaps[name].seq
                second_snaps[name] = await v.expect(
                    w.Snapshot, lambda m, s=sid, ps=prev_seq: m.sub == s and m.seq > ps
                )
            paused_ms = (time.perf_counter() - t0) * 1000.0
            assert np.allclose(second_snaps["eval.input"].data.array(), 1.75, atol=1e-5)

            # Verify conv1 untiled activations match a clean forward pass of conv1 on x2.
            with torch.no_grad():
                expected_conv1 = model.conv1(x2)[0].numpy()
            assert np.allclose(_untile(second_snaps["eval.conv1.act"]), expected_conv1, atol=1e-5)
            assert eval_env.n == paused_step and train_steps == steps_at_pause

            # Measure single-eval round-trip latency across 10 calls on MNIST Net.
            latencies_ms = []
            for k in range(10):
                xk = torch.full((1, 1, 28, 28), 0.1 * k, dtype=torch.float32)
                rid = 200 + k
                t_start = time.perf_counter()
                await v.send(w.Control(rid, "interpret", interpretation=_eval_request(xk)))
                await v.expect(w.ControlReply, lambda m, r=rid: m.request_id == r and m.status == "queued")
                rep = await v.expect(w.ControlReply, lambda m, r=rid: m.request_id == r and m.status != "queued")
                latencies_ms.append((time.perf_counter() - t_start) * 1000.0)
                assert rep.status == "ok"
            median_ms = statistics.median(latencies_ms)
            print(f"\nMNIST Net paused run.eval round-trip: median={median_ms:.2f} ms, "
                  f"paused_with_5_snapshots={paused_ms:.2f} ms")

            # Unregistered interpretation method still returns interpret.unsupported without [interp].
            await v.send(w.Control(300, "interpret", interpretation={
                "version": 1, "method": "trace.status", "params": {}
            }))
            unsup = await v.expect(w.ControlReply, lambda m: m.request_id == 300)
            assert unsup.status == "error" and unsup.error["code"] == "interpret.unsupported"

            assert (await v.control("resume")).status == "ok"
            await until(lambda: train_steps > steps_at_pause + 2)

    try:
        run(go())
    finally:
        stop.set()
        eval_env._release()
        if thread.is_alive():
            thread.join()
        handle.remove()


def test_readonly_viewer_can_run_eval_and_rgb_input_tiles(eval_env):
    class RgbNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)
            self.fc = nn.Linear(4 * 8 * 8, 3)

        def forward(self, x):
            return self.fc(F.relu(self.conv(x)).flatten(1))

    model = RgbNet()
    server = caliper.serve(port=0, control=False)
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        async def go():
            async with Viewer(server, EVAL_CAPS) as v:
                assert v.welcome.control is False
                assert w.CAP_INTERPRETATION in v.welcome.capabilities

                rgb = torch.randn(1, 3, 8, 8)
                await v.send(w.Control(1, "interpret", interpretation=_eval_request(rgb)))
                q = await v.expect(w.ControlReply, lambda m: m.request_id == 1)
                assert q.status == "queued"

                # Step on run thread executes eval even on read-only server.
                caliper.step()
                r = await v.expect(w.ControlReply, lambda m: m.request_id == 1 and m.status != "queued")
                assert r.status == "ok", r.error
                assert r.result["input_shape"] == [1, 3, 8, 8]

                await v.expect(w.Views, lambda m: "eval.input" in {e["name"] for e in m.views})
                await v.send(w.Subscribe(1, "eval.input", 11))
                await v.expect(w.ViewReply, lambda m: m.sub == 1)
                caliper.step()
                snap = await v.expect(w.Snapshot, lambda m: m.sub == 1)
                untiled = _untile(snap)
                assert untiled.shape == (3, 8, 8)
                assert np.allclose(untiled, rgb[0].numpy(), atol=1e-5)

        run(go())
    finally:
        handle.remove()
        server.close()


@pytest.mark.skipif(not NATIVE, reason="caliper._netio is not built")
def test_native_handshake_tracks_watch_eval_capability(monkeypatch):
    from websockets.sync.client import connect
    from caliper._net_native import NativeServer

    caliper.close()
    monkeypatch.setenv(CALIPER_SESSION, "0")
    owner = C.Controls()
    monkeypatch.setattr(C, "CONTROLS", owner)
    monkeypatch.setattr(caliper, "_CTL", owner)
    server = NativeServer(port=0)

    def announced():
        with connect(server.stream_url, open_timeout=None, close_timeout=1, compression=None) as ws:
            ws.send(w.encode(w.Hello("viewer", EVAL_CAPS, {"name": "test", "version": "0"})))
            welcome = w.decode(ws.recv())
            assert isinstance(welcome, w.Welcome)
            return w.CAP_INTERPRETATION in welcome.capabilities

    try:
        assert not announced()
        m1 = nn.Linear(4, 2)
        h1 = caliper.watch(m1, activations=False, groups=False)
        try:
            assert announced()
            m2 = nn.Linear(4, 2)
            h2 = caliper.watch(m2, activations=False, groups=False)
            try:
                assert announced()
                h1.remove()
                assert announced(), "removing superseded watch must keep current eval capability"
            finally:
                h2.remove()
        finally:
            h1.remove()
        assert not announced()
    finally:
        server.close()
        caliper.close()


def test_watch_handle_hook_count_and_3d_shapes(eval_env):
    class ThreeLayerNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 6, 3, padding=1)
            self.fc1 = nn.Linear(6 * 8 * 8, 16)
            self.fc2 = nn.Linear(16, 3)

        def forward(self, x):
            x = F.max_pool2d(F.relu(self.conv1(x)), 2)
            return self.fc2(F.relu(self.fc1(x.flatten(1))))

    net = ThreeLayerNet()
    h = caliper.watch(net, activations=True, gradients=True)
    try:
        # 3 activation forward hooks + 3 intervention shape hooks;
        # 3 activation + 3 grad + inference capabilities + programs + interventions handles.
        assert sum(len(m._forward_hooks) for m in net.modules()) == 6
        assert len(h) == 9
    finally:
        h.remove()
    assert sum(len(m._forward_hooks) for m in net.modules()) == 0

    # 3-D (B, P, F) sequence layer activation and 3-D (C, H, W) inputs
    class SeqNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 6)
            self.out = nn.Linear(6, 3)

        def forward(self, x):
            h = self.proj(x)
            return self.out(h.mean(dim=1))

    fake = FakeTransport()
    route = caliper._attach_transport(fake, rate=0)
    seq_model = SeqNet()
    with caliper.watch(seq_model, activations=False, groups=False):
        replies = []
        eval_env.eval_service.submit(_eval_request(torch.randn(2, 5, 4)), lambda *a: replies.append(a))
        eval_env.eval_service.step(1)
        assert replies[0][0] == "ok"
        proj_pub = fake.last("eval.proj.act")
        assert proj_pub is not None
        assert tuple(proj_pub["payload"].shape) == (5, 6)
    caliper._detach_transport(route)


def test_coexistence_with_interpretation_service_and_ack_order(eval_env, monkeypatch):
    from caliper import _net_controls

    class StubInterp:
        def __init__(self):
            self.pending = False
            self.failure = None
            self.stop_exception = ()

        def submit(self, metadata, reply, *, acknowledge=None):
            return "ok", {"state": "idle", "method": metadata["method"]}

        def step(self, step=None):
            return 0

    sent_statuses = []
    acknowledged = threading.Event()
    original_send = _net_controls.ControlsPort._send

    def spy_send(port, link, frame):
        msg = w.decode(frame)
        original_send(port, link, frame)
        if isinstance(msg, w.ControlReply) and msg.op == "interpret":
            sent_statuses.append((msg.request_id, msg.status))
            if msg.request_id == 1 and msg.status == "queued":
                acknowledged.set()

    monkeypatch.setattr(_net_controls.ControlsPort, "_send", spy_send)

    model = nn.Sequential(nn.Linear(4, 3))
    eval_env.interpretation_service = StubInterp()
    server = caliper.serve(port=0)
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        orig_submit = eval_env.eval_service.submit

        def submit_and_step(*args, **kwargs):
            res = orig_submit(*args, **kwargs)
            assert acknowledged.is_set(), "STATUS_QUEUED must be sent before step completes"
            worker = threading.Thread(target=eval_env.eval_service.step, args=(1,))
            worker.start()
            worker.join()
            return res

        monkeypatch.setattr(eval_env.eval_service, "submit", submit_and_step)

        async def go():
            async with Viewer(server, EVAL_CAPS) as v:
                assert w.CAP_INTERPRETATION in v.welcome.capabilities
                await v.send(w.Control(1, "interpret", interpretation=_eval_request(torch.ones(1, 4))))
                first = await v.expect(w.ControlReply, lambda m: m.request_id == 1)
                second = await v.expect(w.ControlReply, lambda m: m.request_id == 1)
                assert first.status == "queued"
                assert second.status == "ok" and second.result["output_shape"] == [1, 3]

                # Other methods still route to interpretation_service.
                await v.send(w.Control(2, "interpret", interpretation={
                    "version": 1, "method": "trace.status", "params": {}
                }))
                st_reply = await v.expect(w.ControlReply, lambda m: m.request_id == 2)
                assert st_reply.status == "ok" and st_reply.result == {"state": "idle", "method": "trace.status"}

        run(go())
        assert [s for rid, s in sent_statuses if rid == 1] == ["queued", "ok"]
        handle.remove()
        # interpretation_service is still attached, so CAP_INTERPRETATION remains announced.
        assert w.CAP_INTERPRETATION in _net_controls.capabilities(True)
    finally:
        handle.remove()
        eval_env.interpretation_service = None
        server.close()
    assert w.CAP_INTERPRETATION not in _net_controls.capabilities(True)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS device")
def test_mnist_net_on_mps_preserves_rng_and_publishes(eval_env):
    torch.manual_seed(0)
    device = torch.device("mps")
    model = MnistNet().to(device)
    optimizer = torch.optim.Adadelta(model.parameters(), lr=1.0)
    handle = caliper.watch(model, optimizer, activations=False, groups=False)
    try:
        x_train = torch.randn(4, 1, 28, 28, device=device)
        y_train = torch.randint(0, 10, (4,), device=device)
        loss = F.nll_loss(model(x_train), y_train)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        mps_rng_before = torch.mps.get_rng_state()
        expected = torch.randn(8, device=device)
        torch.mps.set_rng_state(mps_rng_before)

        x_eval = torch.randn(1, 1, 28, 28)
        svc = eval_env.eval_service
        replies = []
        # Warm up once, then measure median of 10 evals on MPS.
        svc.submit(_eval_request(x_eval), lambda *a: replies.append(a))
        svc.step(eval_env.n)
        assert replies[-1][0] == "ok"
        assert _publish._TENSORS["eval.probs"].device.type == "mps"
        assert float(_publish._TENSORS["eval.probs"].sum().item()) == pytest.approx(1.0, abs=1e-5)
        assert torch.equal(torch.randn(8, device=device), expected)

        times_ms = []
        for _ in range(10):
            t0 = time.perf_counter()
            svc.submit(_eval_request(x_eval), lambda *a: replies.append(a))
            svc.step(eval_env.n)
            torch.mps.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        print(f"\nMNIST Net MPS direct eval latency: median={statistics.median(times_ms):.2f} ms")
    finally:
        handle.remove()


@pytest.mark.skipif(not NATIVE, reason="caliper._netio is not built")
def test_native_server_paused_eval_roundtrip(monkeypatch):
    caliper.close()
    monkeypatch.setenv(CALIPER_SESSION, "0")
    monkeypatch.setenv(CALIPER_NETIO, "1")
    owner = C.Controls()
    monkeypatch.setattr(C, "CONTROLS", owner)
    monkeypatch.setattr(caliper, "_CTL", owner)
    monkeypatch.setattr(C, "WAIT_POLL_S", 0.05)
    monkeypatch.setattr(caliper, "_auto_tried", False)
    _publish._clear()

    torch.manual_seed(11)
    model = MnistNet()
    optimizer = torch.optim.Adadelta(model.parameters(), lr=1.0)
    handle = caliper.watch(model, optimizer, activations=False, groups=False)
    server = caliper._server
    assert server is not None
    assert type(server).__name__ == "NativeServer"

    stop = threading.Event()
    train_steps = 0

    def loop():
        nonlocal train_steps
        while not stop.is_set():
            x = torch.randn(4, 1, 28, 28)
            y = torch.randint(0, 10, (4,))
            loss = F.nll_loss(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_steps += 1
            time.sleep(0.002)

    thread = threading.Thread(target=loop, daemon=True)

    async def go():
        async with Viewer(server, EVAL_CAPS) as v:
            assert w.CAP_INTERPRETATION in v.welcome.capabilities
            thread.start()
            await v.state(lambda m: m.run["state"] == "running")

            pause_reply = await v.control("pause")
            assert pause_reply.status == "ok"
            paused_state = await v.state(lambda m: m.run["state"] == "paused")
            paused_step = paused_state.run["step"]
            assert isinstance(paused_step, int) and paused_step >= 1
            steps_at_pause = train_steps

            x1 = torch.linspace(-0.4, 2.5, 784, dtype=torch.float32).reshape(1, 1, 28, 28)
            await v.send(w.Control(1, "interpret", interpretation=_eval_request(x1)))
            q1 = await v.expect(w.ControlReply, lambda m: m.request_id == 1)
            assert q1.status == "queued"
            r1 = await v.expect(w.ControlReply, lambda m: m.request_id == 1 and m.status != "queued")
            assert r1.status == "ok", r1.error
            assert r1.result["step"] == paused_step
            assert r1.result["input_shape"] == [1, 1, 28, 28]
            assert r1.result["output_shape"] == [1, 10]

            wanted = ["eval.input", "eval.probs", "eval.conv1.act"]
            await v.expect(w.Views, lambda m: set(wanted) <= {entry["name"] for entry in m.views})
            sub_ids = {name: i + 1 for i, name in enumerate(wanted)}
            for name, sid in sub_ids.items():
                await v.send(w.Subscribe(sid, name, 100 + sid, max_rate=1000.0))
                vr = await v.expect(w.ViewReply, lambda m, s=sid: m.sub == s)
                assert vr.error is None, vr.error

            first_snaps = {}
            for name, sid in sub_ids.items():
                first_snaps[name] = await v.expect(w.Snapshot, lambda m, s=sid: m.sub == s)
            assert first_snaps["eval.input"].data.shape == (28, 28)
            assert first_snaps["eval.probs"].data.shape == (1, 10)
            assert float(first_snaps["eval.probs"].data.array().sum()) == pytest.approx(1.0, abs=1e-5)
            conv1_first = _untile(first_snaps["eval.conv1.act"])
            assert conv1_first.shape == (32, 26, 26)
            assert np.isfinite(conv1_first).all()

            x2 = torch.full((1, 1, 28, 28), 1.25, dtype=torch.float32)
            await v.send(w.Control(2, "interpret", interpretation=_eval_request(x2)))
            q2 = await v.expect(w.ControlReply, lambda m: m.request_id == 2)
            assert q2.status == "queued"
            r2 = await v.expect(w.ControlReply, lambda m: m.request_id == 2 and m.status != "queued")
            assert r2.status == "ok", r2.error
            assert r2.result["step"] == paused_step

            second_snaps = {}
            for name, sid in sub_ids.items():
                prev_seq = first_snaps[name].seq
                second_snaps[name] = await v.expect(
                    w.Snapshot, lambda m, s=sid, ps=prev_seq: m.sub == s and m.seq > ps
                )
            assert np.allclose(second_snaps["eval.input"].data.array(), 1.25, atol=1e-5)
            with torch.no_grad():
                expected_conv1 = model.conv1(x2)[0].numpy()
            assert np.allclose(_untile(second_snaps["eval.conv1.act"]), expected_conv1, atol=1e-5)
            assert owner.n == paused_step and train_steps == steps_at_pause

            assert (await v.control("resume")).status == "ok"
            await until(lambda: train_steps > steps_at_pause + 1)

    try:
        run(go())
    finally:
        stop.set()
        owner._release()
        if thread.is_alive():
            thread.join()
        handle.remove()
        server.close()
        caliper.close()
        _publish._clear()
        _scene.forget(R.SCENE_NAME)


def test_unmodified_mnist_subprocess_paused_eval():
    pytest.importorskip("torchvision")
    from torchvision import datasets, transforms

    data_dir = pathlib.Path(
        os.environ.get(CALIPER_MNIST_DATA_DIR, str(pathlib.Path.home() / ".cache" / "caliper" / "mnist"))
    ).expanduser()
    raw_dir = data_dir / "MNIST" / "raw"
    required = (
        "train-images-idx3-ubyte",
        "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte",
        "t10k-labels-idx1-ubyte",
    )
    if not all((raw_dir / fname).is_file() for fname in required):
        pytest.skip("offline MNIST cache is not available")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MNIST_MEAN, MNIST_STD),
    ])
    test_set = datasets.MNIST(root=str(data_dir), train=False, download=False, transform=transform)
    digit0 = test_set[0][0].unsqueeze(0).to(torch.float32)
    digit1 = test_set[1][0].unsqueeze(0).to(torch.float32)
    assert tuple(digit0.shape) == (1, 1, 28, 28)

    python_root = str(pathlib.Path(caliper.__file__).resolve().parent.parent)
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        python_root + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else python_root
    )
    env[CALIPER_MNIST_DATA_DIR] = str(data_dir)
    env[CALIPER_SESSION] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    env.pop(CALIPER_NETIO, None)

    proc = subprocess.Popen(
        [
            sys.executable, "-m", "caliper.examples.mnist",
            "--mode", "app",
            "--steps", "1",
            "--probe-size", "16",
            "--device", "cpu",
            # The pace holds the only step until the pause of the viewer ends the hold, and the
            # script waits for the viewer without a limit. Thus the run cannot end before the pause.
            # The viewer pauses only inside the hold (see below). Thus the hold ends at the pause.
            "--pace", "1e9",
            "--wait", "inf",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    lines: list[str] = []
    stream_url_box: list[str] = []
    url_ready = threading.Event()
    url_re = re.compile(r"http://127\.0\.0\.1:(\d+)/\?token=([^\s]+)")

    def _read_stdout():
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)
            if not url_ready.is_set():
                match = url_re.search(line)
                if match:
                    port, token = match.group(1), match.group(2)
                    stream_url_box.append(f"ws://127.0.0.1:{port}{w.PATH}?{w.TOKEN_PARAM}={token}")
                    url_ready.set()

    reader = threading.Thread(target=_read_stdout, daemon=True)
    reader.start()

    try:
        while not url_ready.is_set():
            if proc.poll() is not None:
                reader.join()
                pytest.fail(f"mnist subprocess exited early ({proc.returncode}):\n{''.join(lines)}")
            url_ready.wait(0.05)

        stream_url = stream_url_box[0]

        async def go():
            async with Viewer(types.SimpleNamespace(stream_url=stream_url), EVAL_CAPS) as v:
                assert w.CAP_INTERPRETATION in v.welcome.capabilities
                running = await v.state(lambda m: m.run["state"] == "running")

                # A pause that arrives before the pause check of the checkpoint holds the run there.
                # The hold then starts after the resume, and the pace holds the step without an end.
                # A new value of lr applies at the next service of the run. The checkpoint serves the
                # run once, before its pause check. Thus the second of two new values applies inside
                # the hold, and the hold ends at the pause that follows it.
                lr = next(p for p in running.params if p["name"] == "lr")["value"]
                for value in (lr / 2, lr / 4):
                    assert (await v.control("set", name="lr", value=value)).status == "ok"
                    await v.state(lambda m, x=value: any(
                        p["name"] == "lr" and p["value"] == x and "pending" not in p
                        for p in m.params))

                pause_reply = await v.control("pause")
                assert pause_reply.status == "ok"
                paused_state = await v.state(lambda m: m.run["state"] == "paused")
                paused_step = paused_state.run["step"]
                assert isinstance(paused_step, int) and paused_step >= 1

                await v.send(w.Control(1, "interpret", interpretation=_eval_request(digit0)))
                q1 = await v.expect(w.ControlReply, lambda m: m.request_id == 1)
                assert q1.status == "queued"
                r1 = await v.expect(w.ControlReply, lambda m: m.request_id == 1 and m.status != "queued")
                assert r1.status == "ok", r1.error
                assert r1.result["step"] == paused_step
                assert r1.result["input_shape"] == [1, 1, 28, 28]
                assert r1.result["output_shape"] == [1, 10]
                assert isinstance(r1.result["prediction"], int) and 0 <= r1.result["prediction"] <= 9

                wanted = ["eval.probs", "eval.conv1.act"]
                await v.expect(w.Views, lambda m: set(wanted) <= {entry["name"] for entry in m.views})
                sub_ids = {name: i + 1 for i, name in enumerate(wanted)}
                for name, sid in sub_ids.items():
                    await v.send(w.Subscribe(sid, name, 100 + sid, max_rate=1000.0))
                    vr = await v.expect(w.ViewReply, lambda m, s=sid: m.sub == s)
                    assert vr.error is None, vr.error

                first_snaps = {}
                for name, sid in sub_ids.items():
                    first_snaps[name] = await v.expect(w.Snapshot, lambda m, s=sid: m.sub == s)
                assert first_snaps["eval.probs"].data.shape == (1, 10)
                probs0 = first_snaps["eval.probs"].data.array()
                assert np.isfinite(probs0).all()
                assert float(probs0.sum()) == pytest.approx(1.0, abs=1e-5)
                conv1_0 = _untile(first_snaps["eval.conv1.act"])
                assert conv1_0.shape == (32, 26, 26)
                assert np.isfinite(conv1_0).all()

                # Run a second eval while still paused and verify updated snapshots without advancing step.
                await v.send(w.Control(2, "interpret", interpretation=_eval_request(digit1)))
                q2 = await v.expect(w.ControlReply, lambda m: m.request_id == 2)
                assert q2.status == "queued"
                r2 = await v.expect(w.ControlReply, lambda m: m.request_id == 2 and m.status != "queued")
                assert r2.status == "ok", r2.error
                assert r2.result["step"] == paused_step

                for name, sid in sub_ids.items():
                    prev_seq = first_snaps[name].seq
                    snap = await v.expect(
                        w.Snapshot, lambda m, s=sid, ps=prev_seq: m.sub == s and m.seq > ps
                    )
                    if name == "eval.probs":
                        assert float(snap.data.array().sum()) == pytest.approx(1.0, abs=1e-5)
                    else:
                        conv1_1 = _untile(snap)
                        assert conv1_1.shape == (32, 26, 26)
                        assert np.isfinite(conv1_1).all()

                # Ensure no CONTROLS message advanced the step while paused.
                controls_while_paused = [
                    m for m in v.inbox if isinstance(m, w.Controls) and m.run.get("state") == "paused"
                ]
                for ctl_msg in controls_while_paused:
                    assert ctl_msg.run.get("step") == paused_step

                assert (await v.control("resume")).status == "ok"

        run(go())
        rc = proc.wait()
        reader.join()
        output = "".join(lines)
        assert rc == 0, f"mnist exited with {rc}:\n{output}"
        assert "steps=1" in output, output
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if reader.is_alive():
            reader.join()


def test_run_eval_binary_section_3x512x512_round_trip(eval_env):
    """A 3x512x512 RGB float32 input passes over Caliper Net v3.2 binary Section into PyTorch."""
    class TinyRgbNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, stride=4, padding=1)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.head = nn.Linear(4, 3)

        def forward(self, x):
            if x.ndim == 3:
                x = x.unsqueeze(0)
            h = F.relu(self.conv(x))
            return self.head(self.pool(h).flatten(1))

    torch.manual_seed(0)
    model = TinyRgbNet().eval()
    rgb = torch.linspace(-0.5, 0.5, 3 * 512 * 512, dtype=torch.float32).reshape(3, 512, 512)
    sec = w.Section.from_array("input", rgb.numpy())
    req = {
        "version": 1,
        "method": protocol.EVAL_METHOD,
        "params": {"shape": [3, 512, 512], "section": "input"},
    }
    assert protocol.request(req, section=sec)
    ctl_msg = w.Control(42, "interpret", interpretation=req, eval_section=sec)
    decoded_msg = w.decode(w.encode(ctl_msg))
    assert decoded_msg.interpretation == req
    assert decoded_msg.eval_section is not None
    assert decoded_msg.eval_section.shape == (3, 512, 512)
    assert len(decoded_msg.eval_section.data) == 3 * 512 * 512 * 4

    server = caliper.serve(port=0)
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        async def go():
            async with Viewer(server, EVAL_CAPS) as v:
                await v.send(ctl_msg)
                ack = await v.expect(w.ControlReply, lambda m: m.request_id == 42)
                assert ack.status == "queued"
                eval_env.eval_service.step(1)
                done = await v.expect(w.ControlReply, lambda m: m.request_id == 42)
                assert done.status == "ok"
                assert done.result["output_shape"] == [1, 3]

        run(go())
    finally:
        handle.remove()
        server.close()


def test_grayscale_batch_input_view_retains_every_sample():
    from caliper._watch_eval import _format_input_for_show

    batch = torch.arange(3 * 28 * 28, dtype=torch.float32).reshape(3, 1, 28, 28)
    view, options = _format_input_for_show(batch)
    assert view.shape == (3, 28, 28)
    assert torch.equal(view, batch[:, 0])
    assert options == {"dims": ("sample", "height", "width"), "data_view": {"tile": "sample"}}
    single, options = _format_input_for_show(batch[:1])
    assert single.shape == (28, 28)
    assert torch.equal(single, batch[0, 0])
    assert options == {}


def test_classification_snapshot_pairs_inputs_scores_and_model_step():
    x = torch.arange(3 * 784, dtype=torch.float32).reshape(3, 1, 28, 28)
    probabilities = torch.softmax(torch.arange(30, dtype=torch.float32).reshape(3, 10), dim=1)
    result = WE._classification_snapshot(x, probabilities, 123)
    assert result.shape == (3, 795)
    assert torch.equal(result[:, 0], torch.full((3,), 123.0))
    assert torch.equal(result[:, 1:785], x.reshape(3, -1))
    assert torch.equal(result[:, 785:], probabilities)
    assert WE._classification_snapshot(x, None, 123) is None
    assert WE._classification_snapshot(x, probabilities[:1], 123) is None
    assert torch.equal(WE._classification_snapshot(x, probabilities, None)[:, 0], torch.full((3,), -1.0))


# ---------------------------------------------------------------------------
# 5. Scores reply (reply, tag, expand) and the pace hold of caliper.watch
# ---------------------------------------------------------------------------
EVAL_REPLY_CASES = json.loads(
    (pathlib.Path(__file__).resolve().parents[2] / "tests/fixtures/wire_v3/eval_reply.json").read_text())


@pytest.mark.parametrize("case", EVAL_REPLY_CASES, ids=lambda c: c["name"])
def test_protocol_scores_reply_keys_match_shared_cases(case):
    req = case["request"]
    assert protocol.request(req) is case["accepted"]
    if case["accepted"]:
        assert w.decode(w.encode(w.Control(1, "interpret", interpretation=req))).interpretation == req
    else:
        with pytest.raises(w.MessageError):
            w.encode(w.Control(1, "interpret", interpretation=req))


class _RecordingClassifier(nn.Module):
    """Records each batch it sees and how many forward hooks its head carries during the pass."""

    def __init__(self, inputs: int, classes: int):
        super().__init__()
        self.head = nn.Linear(inputs, classes)
        self.batches = []
        self.head_hooks = []

    def forward(self, x):
        self.batches.append(x.detach().clone())
        self.head_hooks.append(len(self.head._forward_hooks))
        return self.head(x.flatten(1))


def _scores_request(x, **options):
    req = _eval_request(x)
    req["params"].update(options)
    return req


def _serve(svc, request, step):
    replies = []
    svc.submit(request, lambda *args: replies.append(args))
    assert svc.step(step) == 1
    assert len(replies) == 1 and replies[0][0] == "ok", replies
    return replies[0][1]


def test_scores_reply_occlusion_rows_tag_step_and_no_other_publication(eval_env):
    torch.manual_seed(3)
    model = _RecordingClassifier(2 * 5 * 6, 4)
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        with eval_env.lock:
            eval_env.state = C.RUN_RUNNING
        svc = eval_env.eval_service
        hooks = len(model.head._forward_hooks)              # the watch's own hooks
        x = torch.randn(1, 2, 5, 6)
        full = _serve(svc, _eval_request(x), 8)
        assert _serve(svc, _scores_request(x, reply="full"), 8) == full
        assert model.head_hooks[-1] == hooks + 1            # the full form hooks each picked module
        versions = {name: v for name, v in _publish._VERSIONS.items() if name != WE.REPLY_VIEW}

        # A newer request replaces the waiting one: both callers get the reply of tag 22.
        fill = -0.25
        expand = {"occlude": {"size": 2, "stride": 2, "fill": fill}}
        replies = []
        svc.submit(_scores_request(x, reply="scores", tag=21, expand=expand), lambda *a: replies.append(a))
        svc.submit(_scores_request(x, reply="scores", tag=22, expand=expand), lambda *a: replies.append(a))
        assert svc.step(9) == 1
        assert [r[0] for r in replies] == ["ok", "ok"] and replies[0][1] == replies[1][1]
        result = replies[0][1]
        assert model.head_hooks[-1] == hooks                # the scores form hooks nothing

        expected = [x.clone()]
        for oy in range(0, 5 - 2 + 1, 2):
            for ox in range(0, 6 - 2 + 1, 2):
                row = x.clone()
                row[:, :, oy:oy + 2, ox:ox + 2] = fill
                expected.append(row)
        expected = torch.cat(expected)
        assert torch.equal(model.batches[-1], expected)

        assert result == {"step": 9, "input_shape": [7, 2, 5, 6], "output_shape": [7, 4],
                          "prediction": result["prediction"], "sources": ["eval.reply"], "tag": 22}
        reply = _publish._TENSORS["eval.reply"]
        assert reply.shape == (7, 6) and reply.dtype == torch.float32
        assert torch.all(reply[:, 0] == 22) and torch.all(reply[:, 1] == 9)
        with torch.no_grad():
            np.testing.assert_allclose(reply[:, 2:].numpy(), torch.log_softmax(model.head(expected.flatten(1)), 1).numpy(),
                                       rtol=0, atol=1e-6)
        assert result["prediction"] == int(reply[0, 2:].argmax())
        assert {name: v for name, v in _publish._VERSIONS.items() if name != WE.REPLY_VIEW} == versions

        # Before the first checkpoint there is no model step: column 1 holds -1.
        with eval_env.lock:
            eval_env.state = C.RUN_NONE
        none = _serve(svc, _scores_request(x, reply="scores"), 0)
        assert none["step"] is None and none["tag"] == 0
        assert torch.all(_publish._TENSORS["eval.reply"][:, :2] == torch.tensor([0.0, -1.0]))
    finally:
        handle.remove()


def test_scores_reply_of_probability_output_takes_the_floored_log(eval_env):
    model = nn.Sequential(nn.Flatten(), nn.Linear(4, 3), nn.Softmax(dim=1))
    with torch.no_grad():
        model[1].weight.zero_()
        model[1].bias.copy_(torch.tensor([0.0, 0.0, -200.0]))
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        _serve(eval_env.eval_service, _scores_request(torch.ones(1, 4), reply="scores", tag=5), 1)
        scores = _publish._TENSORS["eval.reply"][0, 2:]
        assert scores[0].item() == pytest.approx(math.log(0.5), abs=1e-6)
        assert scores[2].item() == pytest.approx(math.log(1.17549435e-38), rel=1e-6)
    finally:
        handle.remove()


def test_scores_reply_affine_grid_order_and_signs(eval_env):
    model = _RecordingClassifier(28 * 28, 3)
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        x = torch.zeros(1, 1, 28, 28)
        x[0, 0, 13, 20] = 1.0                               # right of the center at 13.5, 13.5
        expand = {"affine": {"dx": [0, 3], "dy": [0, 2], "angles": [0, 90], "fill": 0.0}}
        result = _serve(eval_env.eval_service, _scores_request(x, reply="scores", tag=4, expand=expand), 1)
        assert result["input_shape"] == [9, 1, 28, 28]
        batch = model.batches[-1]
        assert torch.equal(batch[0], x[0])
        peaks = [divmod(int(row.argmax()), 28) for row in batch[1:]]
        # dx outer, dy middle, angles inner. +90 degrees turns the pixel counterclockwise as displayed,
        # to above the center, +dx moves it right and +dy moves it down.
        assert peaks == [(13, 20), (7, 13), (15, 20), (9, 13),
                         (13, 23), (7, 16), (15, 23), (9, 16)]
        assert all(float(row.max()) == pytest.approx(1.0, abs=1e-5) for row in batch[1:])
    finally:
        handle.remove()


def test_scores_reply_reaches_a_late_subscriber_while_paused(eval_env):
    torch.manual_seed(5)
    model = MnistNet()
    optimizer = torch.optim.Adadelta(model.parameters(), lr=1.0)
    handle = caliper.watch(model, optimizer, activations=False, groups=False)
    server = caliper._server
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            loss = F.nll_loss(model(torch.randn(4, 1, 28, 28)), torch.randint(0, 10, (4,)))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    thread = threading.Thread(target=loop, daemon=True)
    fill = (0.0 - MNIST_MEAN[0]) / MNIST_STD[0]
    request = _scores_request(torch.rand(1, 1, 28, 28), reply="scores", tag=530,
                              expand={"occlude": {"size": 6, "stride": 1, "fill": fill}})
    grid = {"dx": [-3, -1.5, 0, 1.5, 3], "dy": [-3, -1.5, 0, 1.5, 3],
            "angles": [-30 + 2 * i for i in range(31)], "fill": fill}
    affine = _scores_request(torch.rand(1, 1, 28, 28), reply="scores", tag=776, expand={"affine": grid})

    async def go():
        async with Viewer(server, EVAL_CAPS) as v:
            thread.start()
            await v.state(lambda m: m.run["state"] == "running")
            assert (await v.control("pause")).status == "ok"
            paused = (await v.state(lambda m: m.run["state"] == "paused")).run["step"]
            await v.send(w.Control(41, "interpret", interpretation=request))
            reply = await v.expect(w.ControlReply, lambda m: m.request_id == 41 and m.status != "queued")
            assert reply.status == "ok", reply.error
            assert reply.result["tag"] == 530 and reply.result["step"] == paused
            assert reply.result["sources"] == ["eval.reply"] and reply.result["input_shape"] == [530, 1, 28, 28]
            views = await v.expect(w.Views, lambda m: "eval.reply" in {e["name"] for e in m.views})
            assert not any(e["name"].startswith("eval.") and e["name"] != "eval.reply" for e in views.views)
            await v.send(w.Subscribe(1, "eval.reply", 301, max_rate=1000.0))
            assert (await v.expect(w.ViewReply, lambda m: m.sub == 1)).error is None
            first = await v.expect(w.Snapshot, lambda m: m.sub == 1)
            snap = first.data.array()
            assert snap.shape == (530, 12)
            assert np.all(snap[:, 0] == 530) and np.all(snap[:, 1] == paused)
            # A longer reply on the same subscription keeps every row.
            await v.send(w.Control(42, "interpret", interpretation=affine))
            reply = await v.expect(w.ControlReply, lambda m: m.request_id == 42 and m.status != "queued")
            assert reply.status == "ok", reply.error
            snap = (await v.expect(w.Snapshot, lambda m: m.sub == 1 and m.seq > first.seq)).data.array()
            assert snap.shape == (776, 12)
            assert np.all(snap[:, 0] == 776) and np.all(snap[:, 1] == paused)
            assert eval_env.n == paused
            assert (await v.control("resume")).status == "ok"

    try:
        run(go())
    finally:
        stop.set()
        eval_env._release()
        if thread.is_alive():
            thread.join()
        handle.remove()


def test_a_watch_that_fails_to_serve_leaves_no_pace(eval_env, monkeypatch):
    # caliper.watch(pace=) gives the cadence its pace only once the watch stands: a stream server that
    # does not start leaves the cadence without a pace.
    model = _RecordingClassifier(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    def no_server(*args, **kwargs):
        raise RuntimeError("no port")

    monkeypatch.setattr(caliper, "serve", no_server)
    with pytest.raises(RuntimeError, match="no port"):
        caliper.watch(model, optimizer, activations=False, groups=False, scene=False, pace=0.5)
    assert _programs._CAD.pace == 0.0


def test_pace_hold_serves_a_request_before_the_weights_change(eval_env):
    model = _RecordingClassifier(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(ValueError):
        caliper.watch(model, optimizer, activations=False, groups=False, scene=False, pace=-1.0)
    with pytest.raises(ValueError):
        caliper.watch(model, activations=False, groups=False, pace=1.0)
    # The hold outlasts every wait of this test; removing the watch ends it.
    handle = caliper.watch(model, optimizer, activations=False, groups=False, scene=False, pace=3600.0)
    assert _programs._CAD.pace == 3600.0               # the cadence's base step time
    stepped = threading.Event()
    weight = model.head.weight.detach().clone()

    def one_step():
        model(torch.ones(1, 4)).sum().backward()
        optimizer.step()
        stepped.set()

    thread = threading.Thread(target=one_step, daemon=True)
    try:
        thread.start()
        while eval_env.n < 1 and thread.is_alive():
            time.sleep(0.01)
        assert eval_env.n == 1
        replies = []
        done = threading.Event()
        eval_env.eval_service.submit(_scores_request(torch.ones(1, 4), reply="scores", tag=3),
                                     lambda *a: (replies.append(a), done.set()))
        with eval_env.lock:
            eval_env._update_busy()
            eval_env.cond.notify_all()
        done.wait()
        assert replies[0][0] == "ok" and replies[0][1]["step"] == 1 and replies[0][1]["tag"] == 3
        assert not stepped.is_set() and torch.equal(model.head.weight.detach(), weight)
        # A new rate set during the hold does not reach the optimizer once the watch is removed.
        handle._run.lr.set(0.5)
    finally:
        handle.remove()
        thread.join()
    assert stepped.is_set()
    assert _programs._CAD.pace == 0.0
    assert optimizer.param_groups[0]["lr"] == 0.1


def _bilinear(image: np.ndarray, rows: np.ndarray, cols: np.ndarray, fill: float) -> np.ndarray:
    """Sample ``image`` (C, H, W) at fractional pixel positions; a neighbor outside the image is ``fill``."""
    _, height, width = image.shape
    r0, c0 = np.floor(rows), np.floor(cols)
    out = np.zeros((image.shape[0],) + rows.shape)
    for dr, wr in ((0, 1 - (rows - r0)), (1, rows - r0)):
        for dc, wc in ((0, 1 - (cols - c0)), (1, cols - c0)):
            rr, cc = (r0 + dr).astype(int), (c0 + dc).astype(int)
            inside = (rr >= 0) & (rr < height) & (cc >= 0) & (cc < width)
            values = np.where(inside, image[:, np.clip(rr, 0, height - 1), np.clip(cc, 0, width - 1)], fill)
            out += wr * wc * values
    return out


def _reference_affine(image: np.ndarray, tx: float, ty: float, degrees: float, fill: float, pad: bool):
    """The two-step procedure of the reference code, computed apart from torch: pad by half the size, rotate
    about the center (tf.contrib.image.rotate), translate with the matrix [1, 0, -dx, 0, 1, -dy]
    (tf.contrib.image.transform), each step bilinear, then crop the center."""
    _, height, width = image.shape
    ph, pw = (height // 2, width // 2) if pad else (0, 0)
    canvas = np.pad(image, ((0, 0), (ph, ph), (pw, pw)), constant_values=fill)
    i, j = np.meshgrid(np.arange(canvas.shape[1], dtype=float), np.arange(canvas.shape[2], dtype=float),
                       indexing="ij")
    cy, cx = (canvas.shape[1] - 1) / 2, (canvas.shape[2] - 1) / 2
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    turned = _bilinear(canvas, s * (j - cx) + c * (i - cy) + cy, c * (j - cx) - s * (i - cy) + cx, fill)
    moved = _bilinear(turned, i - ty, j - tx, fill)
    return moved[:, ph:ph + height, pw:pw + width]


def test_scores_reply_affine_rows_match_two_bilinear_resamples(eval_env):
    # Engstrom and others' reference code pads, rotates about the center, translates and crops, each
    # resample bilinear; row 0 is the natural input.
    torch.manual_seed(11)
    height, width, fill = 9, 12, -0.3
    model = _RecordingClassifier(2 * height * width, 3)
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        x = torch.rand(1, 2, height, width)
        x[0, :, 0, width - 1] = 4.0                         # a bright corner, which a rotation moves out
        grid = {"dx": [1.5, -2.0], "dy": [0.5, 3.0], "angles": [0.0, 30.0], "fill": fill}
        _serve(eval_env.eval_service, _scores_request(x, reply="scores", expand={"affine": grid}), 1)
        batch = model.batches[-1].double().numpy()
    finally:
        handle.remove()
    image = x[0].double().numpy()
    points = [(tx, ty, a) for tx in grid["dx"] for ty in grid["dy"] for a in grid["angles"]]
    expected = [image] + [_reference_affine(image, tx, ty, a, fill, True) for tx, ty, a in points]
    np.testing.assert_allclose(batch, np.stack(expected), rtol=0, atol=1e-5)
    row = 1 + points.index((-2.0, 3.0, 30.0))
    # Without the padding, the corner that the rotation moved out of the frame does not come back.
    assert np.abs(batch[row] - _reference_affine(image, -2.0, 3.0, 30.0, fill, False)).max() > 0.1
    # One composed resample differs from two at a 1.5 pixel shift.
    _, _, h, w = x.shape
    i, j = np.meshgrid(np.arange(h, dtype=float), np.arange(w, dtype=float), indexing="ij")
    c, s = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    u, v = j - 1.5 - (w - 1) / 2, i - 0.5 - (h - 1) / 2
    composed = _bilinear(image, s * u + c * v + (h - 1) / 2, c * u - s * v + (w - 1) / 2, fill)
    assert np.abs(batch[1 + points.index((1.5, 0.5, 30.0))] - composed).max() > 1e-2


def test_scores_reply_refuses_more_rows_than_its_view_keeps(eval_env):
    model = nn.Sequential(nn.Flatten(), nn.Linear(1, 3))
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        svc = eval_env.eval_service
        grid = {"dx": list(range(64)), "dy": list(range(64)), "angles": [0], "fill": 0}   # 1 + 4,096 rows
        with pytest.raises(WE.Refused) as refused:
            svc.submit(_scores_request(torch.ones(1, 1, 1, 1), reply="scores", expand={"affine": grid}),
                       lambda *a: None)
        assert refused.value.code == "interpret.bad_request"
        assert "eval.reply" not in _publish._TENSORS
        full = _serve(svc, _eval_request(torch.ones(4097, 1)), 2)       # the full form has no row limit
        assert full["input_shape"] == [4097, 1]
    finally:
        handle.remove()


# ---------------------------------------------------------------------------
# 6. Requests by key: each key is one requester with its own waiting request and reply view
# ---------------------------------------------------------------------------
def _keyed(x, key, tag, **options):
    return _scores_request(x, reply="scores", tag=tag, key=key, **options)


def test_two_waiting_keys_are_served_at_one_checkpoint_with_one_step(eval_env):
    torch.manual_seed(13)
    model = _RecordingClassifier(4, 3)
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        with eval_env.lock:
            eval_env.state = C.RUN_RUNNING
        svc = eval_env.eval_service
        scan, land = torch.rand(2, 4), torch.rand(3, 4)
        replies = {}
        svc.submit(_keyed(scan, "scan", 1), lambda *a: replies.setdefault("scan", []).append(a))
        svc.submit(_keyed(land, "landscape", 2), lambda *a: replies.setdefault("landscape", []).append(a))
        assert svc.step(12) == 2
        # Both keys are served at this checkpoint, in the order in which they began to wait.
        assert [tuple(b.shape) for b in model.batches] == [(2, 4), (3, 4)]
        (scan_reply,), (land_reply,) = replies["scan"], replies["landscape"]
        assert scan_reply[0] == land_reply[0] == "ok"
        assert scan_reply[1]["step"] == land_reply[1]["step"] == 12
        assert scan_reply[1]["sources"] == ["eval.reply.scan"] and scan_reply[1]["tag"] == 1
        assert land_reply[1]["sources"] == ["eval.reply.landscape"] and land_reply[1]["tag"] == 2
        a, b = _publish._TENSORS["eval.reply.scan"], _publish._TENSORS["eval.reply.landscape"]
        assert a.shape == (2, 5) and b.shape == (3, 5)
        assert torch.all(a[:, :2] == torch.tensor([1.0, 12.0])) and torch.all(b[:, :2] == torch.tensor([2.0, 12.0]))
        with torch.no_grad():
            np.testing.assert_allclose(a[:, 2:].numpy(), torch.log_softmax(model.head(scan), 1).numpy(), rtol=0, atol=1e-6)
            np.testing.assert_allclose(b[:, 2:].numpy(), torch.log_softmax(model.head(land), 1).numpy(), rtol=0, atol=1e-6)
        assert "eval.reply" not in _publish._TENSORS
        assert svc.pending is False and svc.step(13) == 0
    finally:
        handle.remove()


def test_newer_request_replaces_the_waiting_request_of_its_own_key_only(eval_env):
    model = _RecordingClassifier(4, 3)
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        svc = eval_env.eval_service
        first, other, newer = torch.full((1, 4), 1.0), torch.full((2, 4), 2.0), torch.full((3, 4), 3.0)
        replies = []
        svc.submit(_keyed(first, "a", 1), lambda *r: replies.append(("a1",) + r))
        svc.submit(_keyed(other, "b", 2), lambda *r: replies.append(("b1",) + r))
        svc.submit(_keyed(newer, "a", 3), lambda *r: replies.append(("a2",) + r))
        assert svc.step(5) == 2
        # Key a keeps its place, the first to wait, and evaluates its newest input; key b is untouched.
        assert [b[0, 0].item() for b in model.batches] == [3.0, 2.0]
        tags = {name: (status, result["tag"], result["sources"]) for name, status, result, _ in replies}
        assert tags == {"a1": ("ok", 3, ["eval.reply.a"]), "a2": ("ok", 3, ["eval.reply.a"]),
                        "b1": ("ok", 2, ["eval.reply.b"])}
        assert torch.all(_publish._TENSORS["eval.reply.a"][:, 0] == 3)
        assert torch.all(_publish._TENSORS["eval.reply.b"][:, 0] == 2)
    finally:
        handle.remove()


def test_owned_full_evaluations_keep_identity_across_replacement_and_lanes(eval_env):
    model = _RecordingClassifier(4, 3)
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        with eval_env.lock:
            eval_env.state = C.RUN_RUNNING
        svc = eval_env.eval_service
        ink = torch.tensor([[0.0, -1.0, 0.5, 2.0]])
        old_id, new_id, morph_id = ("0" * 31 + digit for digit in ("1", "2", "3"))
        replies = {}
        for label, key, identity in (("old", "stroke", old_id), ("morph", "morph", morph_id),
                                     ("new", "stroke", new_id)):
            request = _scores_request(ink, reply="full", key=key, eval_id=identity)
            svc.submit(request, lambda *value, label=label: replies.setdefault(label, []).append(value))

        assert len(replies["old"]) == 1
        assert replies["old"][0][0] == "error"
        assert replies["old"][0][1] is None
        assert svc.step(20) == 2
        # Equal input and step leave the two ownership lanes and IDs distinct.
        assert all(torch.equal(batch, ink) for batch in model.batches)
        for label, key, identity in (("new", "stroke", new_id), ("morph", "morph", morph_id)):
            (status, result, error), = replies[label]
            view = f"eval.owned.{key}"
            single = f"eval.own1.{key}"
            assert (status, error, result["eval_id"], result["sources"]) == ("ok", None, identity, [view, single])
            frame = _publish._TENSORS[view].flatten()
            assert torch.equal(frame, _publish._TENSORS[single].flatten())
            length = int(frame[0])
            header = json.loads(bytes(frame[1:1 + length].to(torch.uint8).tolist()))
            assert header["id"] == identity and header["step"] == 20
            offset = 1 + length
            views = {}
            for name, shape in header["views"]:
                end = offset + math.prod(shape)
                views[name] = frame[offset:end].reshape(shape)
                offset = end
            assert torch.equal(views["input"], ink)
            assert torch.equal(views["classification"][0, 1:5], ink[0])
            assert torch.equal(views["head.act"], views["output"])
        assert not any(name.startswith("eval.single.") or name == "eval.classification"
                       for name in _publish._TENSORS)

        evidence_id = "0" * 31 + "4"
        evidence = _serve(svc, _scores_request(ink, reply="scores", key="evidence", tag=15,
                                              eval_id=evidence_id, parent_eval_id=new_id), 20)
        assert evidence["sources"] == ["eval.owned.evidence"]
        frame = _publish._TENSORS["eval.owned.evidence"].flatten()
        length = int(frame[0])
        header = json.loads(bytes(frame[1:1 + length].to(torch.uint8).tolist()))
        assert (header["id"], header["parent"], header["single"]) == (evidence_id, new_id, False)
        assert header["views"] == [["reply", [1, 5]]]
        assert frame[1 + length:3 + length].tolist() == [15.0, 20.0]

        single = _publish._TENSORS["eval.own1.stroke"].clone()
        batch_id = "0" * 31 + "5"
        batch = _serve(svc, _scores_request(ink.repeat(2, 1), reply="full", key="stroke", eval_id=batch_id), 20)
        assert batch["sources"] == ["eval.owned.stroke"]
        assert torch.equal(single, _publish._TENSORS["eval.own1.stroke"])
        assert not torch.equal(single, _publish._TENSORS["eval.owned.stroke"])
    finally:
        handle.remove()


@pytest.mark.parametrize(("state", "step", "expected_step"), [
    (C.RUN_RUNNING, 0, 0), (C.RUN_FINISHED, 19, 19), (C.RUN_NONE, 0, None),
])
def test_owned_full_occlusion_packs_one_frame_at_the_checkpoint(eval_env, state, step, expected_step):
    model = _RecordingClassifier(4, 10)
    model.train()
    model.head.eval()
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        with eval_env.lock:
            eval_env.state = state
        svc = eval_env.eval_service
        ink = torch.tensor([[[[-1.0, 0.5], [2.0, 3.0]]]])
        fill, tag = -0.25, 29
        expand = {"occlude": {"size": 1, "stride": 1, "fill": fill}}
        options = {"reply": "full", "tag": tag, "expand": expand, "key": "stroke", "eval_id": "a" * 32}
        rng = torch.random.get_rng_state()
        flags = [m.training for m in model.modules()]
        parameters = [p.detach().clone() for p in model.parameters()]
        hooks = len(model.head._forward_hooks)
        result = _serve(svc, _scores_request(ink, **options), step)
        assert torch.equal(torch.random.get_rng_state(), rng)
        assert [m.training for m in model.modules()] == flags
        assert all(torch.equal(before, after) for before, after in zip(parameters, model.parameters()))
        assert model.head_hooks == [hooks + 1, hooks]

        expected = ink.repeat(5, 1, 1, 1)
        for index in range(4):
            expected[index + 1, 0, index // 2, index % 2] = fill
        assert len(model.batches) == 2
        assert torch.equal(model.batches[0], ink)
        assert torch.equal(model.batches[1], expected)

        primary, single = result["sources"]
        assert (primary, single) == ("eval.owned.stroke", "eval.own1.stroke")
        packed = _publish._TENSORS[primary]
        packed_single = _publish._TENSORS[single]
        assert packed.data_ptr() == packed_single.data_ptr()
        flat = packed.flatten()
        length = int(flat[0])
        header = json.loads(bytes(flat[1:1 + length].to(torch.uint8).tolist()))
        assert header["id"] == result["eval_id"] == options["eval_id"]
        assert result["step"] == expected_step
        stamp = -1 if expected_step is None else expected_step
        assert (header["step"], header["single"]) == (stamp, True)
        assert "parent" not in header
        offset, views = 1 + length, {}
        for role, shape in header["views"]:
            end = offset + math.prod(shape)
            views[role] = flat[offset:end].reshape(shape)
            offset = end
        assert set(views) == {"input", "output", "probs", "classification", "head.act", "occlusion"}
        assert torch.equal(views["input"], ink[0, 0])
        assert torch.equal(views["head.act"], views["output"])
        table = views["occlusion"]
        assert table.shape == (5, 12)
        assert torch.all(table[:, 0] == tag) and torch.all(table[:, 1] == stamp)
        with torch.no_grad():
            expected_scores = torch.log_softmax(model.head(expected.flatten(1)), dim=-1)
        torch.testing.assert_close(table[:, 2:], expected_scores, rtol=0, atol=1e-6)
        torch.testing.assert_close(table[0, 2:].exp(), views["probs"][0], rtol=0, atol=1e-6)
        assert table[0, 2:].argmax().item() == result["prediction"]
        assert "eval.reply" not in _publish._TENSORS

        # A failed second forward keeps the last complete frame and restores state.
        def reject_batch(_module, args, _output):
            if args[0].shape[0] > 1:
                torch.rand(1)
                raise ValueError("test occlusion failure")

        hook = model.head.register_forward_hook(reject_batch)
        try:
            replies = []
            options["eval_id"] = "b" * 32
            svc.submit(_scores_request(ink, **options), lambda *args: replies.append(args))
            assert svc.step(step) == 1
            (status, payload, error), = replies
            assert (status, payload, error["code"]) == ("error", None, "interpret.bad_request")
            assert _publish._TENSORS[primary] is packed
            assert _publish._TENSORS[single] is packed_single
            assert torch.equal(torch.random.get_rng_state(), rng)
            assert [m.training for m in model.modules()] == flags
        finally:
            hook.remove()

        # An ordinary full result in the same lane has no occlusion role.
        plain = _serve(svc, _scores_request(ink, reply="full", key="stroke", eval_id="c" * 32), step)
        flat = _publish._TENSORS[plain["sources"][0]].flatten()
        length = int(flat[0])
        header = json.loads(bytes(flat[1:1 + length].to(torch.uint8).tolist()))
        assert all(role != "occlusion" for role, _shape in header["views"])
    finally:
        handle.remove()


@pytest.mark.parametrize("sender", [
    "python",
    pytest.param("native", marks=pytest.mark.skipif(not NATIVE, reason="caliper._netio is not built")),
])
def test_full_occlusion_sender_negotiation_and_refusal(eval_env, monkeypatch, sender):
    from websockets.exceptions import ConnectionClosed

    from caliper.interp._service import register_service, unregister_service

    monkeypatch.setenv(CALIPER_NETIO, "1" if sender == "native" else "0")
    other_service = register_service(controls=eval_env)
    server = caliper.serve(port=0)
    feature = w.CAP_EVAL_FULL_OCCLUDE
    caps = EVAL_CAPS + [feature, w.CAP_TIMELINES]
    ink = torch.zeros((1, 1, 28, 28))
    request = _scores_request(ink, reply="full", key="stroke", eval_id="a" * 32,
                              expand={"occlude": {"size": 6, "stride": 1, "fill": 0}})
    view = "eval.own1.stroke"

    async def check_caps(viewer, enabled):
        sessions = await viewer.expect(w.Sessions)
        assert w.CAP_INTERPRETATION in viewer.welcome.capabilities
        assert (feature in viewer.welcome.capabilities) == enabled
        assert (feature in sessions.sessions[0]["capabilities"]) == enabled

    async def pair(viewer, rid, metadata, section=None):
        await viewer.send(w.Control(rid, "interpret", interpretation=metadata, eval_section=section))
        return await viewer.expect(w.ControlReply, lambda msg: msg.request_id == rid)

    def assert_refused(reply):
        assert reply.status == "error"
        assert reply.error["code"] == "interpret.unsupported"

    async def go():
        async with Viewer(server, caps) as before:
            await check_caps(before, False)
            handle = caliper.watch(MnistNet(), activations=False, groups=False)
            try:
                service = eval_env.eval_service
                with eval_env.lock:
                    eval_env.state = C.RUN_RUNNING
                assert_refused(await pair(before, 1, request))
                async with Viewer(server, caps) as current, Viewer(server, EVAL_CAPS) as legacy:
                    await check_caps(current, True)
                    await check_caps(legacy, False)
                    assert_refused(await pair(legacy, 2, request))
                    ordinary = _eval_request(ink)
                    assert (await pair(legacy, 3, ordinary)).status == "queued"
                    assert service.step(18) == 1
                    assert (await legacy.expect(w.ControlReply, lambda msg: msg.request_id == 3)).status == "ok"

                    malformed = {**request, "params": {**request["params"], "tag": -1}}
                    await current.ws.send(w.encode_frame(w.MsgType.CONTROL, {
                        "request_id": 4, "op": "interpret", "interpretation": malformed,
                    }))
                    error = await current.expect(w.Error)
                    assert (error.in_reply_to, error.request_id, error.fatal) == (w.MsgType.CONTROL, 4, False)
                    assert not service.pending

                    legacy_failures = (
                        ({"op": "pause"}, "missing 'request_id'"),
                        ({"request_id": 8, "op": "interpret"}, "missing 'interpretation'"),
                        ({"request_id": 9, "op": "pause", "interpretation": request},
                         "interpretation requires op interpret"),
                    )
                    for meta, message in legacy_failures:
                        await current.ws.send(w.encode_frame(w.MsgType.CONTROL, meta))
                        assert await current.expect(w.Error) == w.Error(w.ERR_BAD_REQUEST, message)

                    assert (await pair(current, 5, request)).status == "queued"
                    assert service.step(19) == 1
                    first = await current.expect(w.ControlReply, lambda msg: msg.request_id == 5)
                    assert first.status == "ok" and first.result["eval_id"] == "a" * 32
                    await current.expect(w.Views, lambda msg: any(e["name"] == view for e in msg.views))
                    await current.send(w.Subscribe(1, view, 20))
                    assert (await current.expect(w.ViewReply, lambda msg: msg.sub == 1)).error is None

                    section_id = "b" * 32
                    params = {**request["params"], "eval_id": section_id, "section": "input"}
                    del params["data_b64"]
                    section = w.Section.from_array("input", ink.numpy())
                    assert (await pair(current, 6, {**request, "params": params}, section)).status == "queued"
                    assert service.step(20) == 1
                    result = await current.expect(w.ControlReply, lambda msg: msg.request_id == 6)
                    assert result.status == "ok" and result.result["eval_id"] == section_id

                    def header(snapshot):
                        data = snapshot.data.array().flatten()
                        return json.loads(bytes(data[1:1 + int(data[0])].astype(np.uint8)))

                    snapshot = await current.expect(w.Snapshot, lambda msg: msg.sub == 1
                                                    and header(msg)["id"] == section_id)
                    frame = header(snapshot)
                    assert frame["step"] == result.result["step"] == 20
                    assert dict(frame["views"])["occlusion"] == [530, 12]

                    async with Viewer(server, caps) as rejected:
                        await rejected.ws.send(w.encode_frame(w.MsgType.CONTROL, {
                            "request_id": True, "op": "interpret", "interpretation": malformed,
                        }))
                        with pytest.raises(ConnectionClosed) as closed:
                            await rejected.expect(w.Error)
                        assert closed.value.rcvd.code == w.CLOSE_PROTOCOL_ERROR
                    await current.send(w.Ping(42))
                    await current.expect(w.Pong, lambda msg: msg.nonce == 42)

                    service.close()
                    assert_refused(await pair(current, 7, request))
                    async with Viewer(server, caps) as after:
                        await check_caps(after, False)
            finally:
                handle.remove()

    try:
        run(go())
    finally:
        unregister_service(other_service, controls=eval_env)


@pytest.mark.parametrize("sender", [
    "python",
    pytest.param("native", marks=pytest.mark.skipif(not NATIVE, reason="caliper._netio is not built")),
])
@pytest.mark.parametrize(("state", "expected_step"), [(C.RUN_NONE, None), (C.RUN_RUNNING, 14)])
def test_full_occlusion_first_publication_keeps_the_evaluated_step(
    eval_env, monkeypatch, sender, state, expected_step,
):
    from websockets.asyncio.client import connect

    monkeypatch.setenv(CALIPER_NETIO, "1" if sender == "native" else "0")
    server = caliper.serve(port=0)
    handle = caliper.watch(_RecordingClassifier(4, 3), activations=False, groups=False)
    service = eval_env.eval_service
    with eval_env.lock:
        eval_env.state = state
        eval_env.n = 21
    view = "eval.own1.stroke"
    eval_id = "b" * 32
    ink = torch.zeros((1, 1, 2, 2))
    request = _scores_request(ink, reply="full", key="stroke", eval_id=eval_id,
                              expand={"occlude": {"size": 1, "stride": 1, "fill": 0}})

    async def receive(ws, kind, matches=lambda _: True):
        while True:
            msg = w.decode(await ws.recv())
            assert not isinstance(msg, w.Error), msg
            if isinstance(msg, kind) and matches(msg):
                return msg
            if isinstance(msg, w.Ping):
                await ws.send(w.encode(w.Pong(msg.nonce)))

    async def subscribe(ws, sub):
        await ws.send(w.encode(w.Subscribe(sub, view, sub)))
        reply = await receive(ws, w.ViewReply)
        assert (reply.sub, reply.view, reply.request_id, reply.error) == (sub, view, sub, None)
        with eval_env.cond:
            eval_env.cond.wait_for(lambda: service.pending)

    def check_snapshot(snapshot, sub):
        assert (snapshot.view, snapshot.sub) == (view, sub)
        assert snapshot.stamp is not None
        assert snapshot.stamp.array()[0] == (w.STAMP_ABSENT if expected_step is None else expected_step)
        data = snapshot.data.array().flatten()
        header = json.loads(bytes(data[1:1 + int(data[0])].astype(np.uint8)))
        assert (header["id"], header["step"]) == (eval_id, -1 if expected_step is None else expected_step)
        assert "occlusion" in dict(header["views"])

    async def go():
        async with connect(server.stream_url, max_size=None, compression=None, ping_interval=None,
                           open_timeout=None, close_timeout=None) as ws:
            caps = EVAL_CAPS + [w.CAP_EVAL_FULL_OCCLUDE, w.CAP_TIMELINES]
            await ws.send(w.encode(w.Hello("viewer", caps, {"name": "test", "version": "0"})))
            welcome = await receive(ws, w.Welcome)
            assert w.CAP_EVAL_FULL_OCCLUDE in welcome.capabilities
            await receive(ws, w.Views, lambda msg: msg.session is not None)

            # An ordinary result offers the lane before the first combined result exists.
            _serve(service, _scores_request(ink, reply="full", key="stroke", eval_id="a" * 32), 21)
            await receive(ws, w.Views, lambda msg: any(entry["name"] == view for entry in msg.views))
            await subscribe(ws, 1)
            await ws.send(w.encode(w.Control(3, "interpret", interpretation=request)))
            queued = await receive(ws, w.ControlReply)
            assert (queued.request_id, queued.status) == (3, "queued"), queued
            assert service.step(14) == 1

            first = reply = None
            while first is None or reply is None:
                msg = await receive(ws, (w.Snapshot, w.ControlReply))
                if isinstance(msg, w.Snapshot):
                    first = msg
                else:
                    reply = msg
                    assert (reply.request_id, reply.status) == (3, "ok"), reply
                    assert (reply.result["eval_id"], reply.result["step"]) == (eval_id, expected_step)
            check_snapshot(first, 1)

            with eval_env.lock:
                eval_env.n = 37
            await subscribe(ws, 2)
            assert service.step(37) == 0
            replay = await receive(ws, w.Snapshot, lambda msg: msg.sub == 2)
            check_snapshot(replay, 2)
            assert replay.seq > first.seq
            np.testing.assert_array_equal(replay.data.array(), first.data.array())

    try:
        asyncio.run(go())
    finally:
        handle.remove()


def test_owned_reply_cache_uses_publication_budget(eval_env, monkeypatch):
    from caliper import _programs

    model = _RecordingClassifier(4, 3)
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        with eval_env.lock:
            eval_env.state = C.RUN_RUNNING
        svc = eval_env.eval_service
        ink = torch.zeros((1, 4))
        first = _scores_request(ink, reply="full", key="stroke", eval_id="a" * 32)
        _serve(svc, first, 20)
        retained = _publish._TENSORS["eval.owned.stroke"]
        monkeypatch.setattr(_programs, "PUBLISHED_BYTES_MAX", retained.numel() * retained.element_size())

        # The two aliases of one reply share its allocation.
        _serve(svc, _scores_request(ink, reply="full", key="stroke", eval_id="b" * 32), 20)
        replies = []
        svc.submit(_scores_request(ink, reply="full", key="morph", eval_id="c" * 32),
                   lambda *reply: replies.append(reply))
        assert svc.step(20) == 1
        (status, result, error), = replies
        assert status == "error" and result is None
        assert error["code"] == "interpret.result_limit"
        assert "eval.owned.morph" not in _publish._TENSORS
        assert "eval.own1.morph" not in _publish._TENSORS
    finally:
        handle.remove()


def test_owned_reply_storage_follows_watch_replacement(eval_env, monkeypatch):
    from caliper import _programs
    from caliper.interp import publish

    model = _RecordingClassifier(4, 3)
    handles = [caliper.watch(model, activations=False, groups=False)]
    try:
        with eval_env.lock:
            eval_env.state = C.RUN_RUNNING
        ink = torch.zeros((1, 4))
        old = _serve(eval_env.eval_service, _scores_request(ink, reply="full", key="stroke", eval_id="a" * 32), 20)
        full, single = old["sources"]
        retained = _publish._TENSORS[full]
        limit = retained.numel() * retained.element_size()
        monkeypatch.setattr(_programs, "PUBLISHED_BYTES_MAX", limit)

        # A newer user publication may reuse the name of an old evaluation.
        custom = torch.tensor([1.0, 2.0])
        publish(full, custom)
        publish("user.samples", custom)
        handles.append(caliper.watch(model, activations=False, groups=False))
        assert single not in _publish._TENSORS
        assert torch.equal(_publish._TENSORS[full], custom)
        assert torch.equal(_publish._TENSORS["user.samples"], custom)
        replacement = _serve(eval_env.eval_service,
                             _scores_request(ink, reply="full", key="morph", eval_id="b" * 32), 20)
        assert all(name in _publish._TENSORS for name in replacement["sources"])

        other_model = _RecordingClassifier(4, 3)
        handles.append(caliper.watch(other_model, activations=False, groups=False))
        assert all(name not in _publish._TENSORS for name in replacement["sources"])
        new = _serve(eval_env.eval_service,
                     _scores_request(ink, reply="full", key="morph", eval_id="c" * 32), 20)
        assert new["eval_id"] != replacement["eval_id"]
        assert all(name in _publish._TENSORS for name in new["sources"])
    finally:
        for handle in reversed(handles):
            handle.remove()


def test_unkeyed_and_keyed_requests_do_not_replace_each_other(eval_env):
    model = _RecordingClassifier(4, 3)
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        with eval_env.lock:
            eval_env.state = C.RUN_RUNNING
        svc = eval_env.eval_service
        draw, scan = torch.full((1, 4), 1.0), torch.full((2, 4), 2.0)
        replies = []
        # Draw's full form waits beside a keyed scores request: both are served at this checkpoint, at one
        # step, each with its own reply.
        svc.submit(_eval_request(draw), lambda *r: replies.append(("draw",) + r))
        svc.submit(_keyed(scan, "scan", 4), lambda *r: replies.append(("scan",) + r))
        assert svc.step(6) == 2
        results = {name: result for name, status, result, _ in replies if status == "ok"}
        assert set(results) == {"draw", "scan"}
        assert results["draw"]["step"] == results["scan"]["step"] == 6
        assert "eval.input" in results["draw"]["sources"] and "eval.reply.scan" not in results["draw"]["sources"]
        assert results["scan"]["sources"] == ["eval.reply.scan"] and results["scan"]["input_shape"] == [2, 4]
        assert torch.equal(_publish._TENSORS["eval.input"], draw)
        assert "eval.reply" not in _publish._TENSORS

        # Without a key, a scores request is the same requester as the full form, as before keys.
        replies.clear()
        svc.submit(_eval_request(draw), lambda *r: replies.append(("draw",) + r))
        svc.submit(_scores_request(scan, reply="scores", tag=5), lambda *r: replies.append(("scores",) + r))
        assert svc.step(7) == 1
        assert [(name, result["sources"], result["tag"]) for name, _, result, _ in replies] == [
            ("draw", ["eval.reply"], 5), ("scores", ["eval.reply"], 5)]
    finally:
        handle.remove()


def test_waiting_keys_share_the_waiter_bound(eval_env):
    model = nn.Sequential(nn.Linear(4, 3))
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        svc = eval_env.eval_service
        x = torch.ones(1, 4)
        replies = []
        # The waiters of all keys together keep the bound: a new key and a waiting key are both refused.
        for i in range(WE.EVAL_WAITERS_MAX):
            svc.submit(_keyed(x, f"k{i % 2}", i), lambda *r: replies.append(r))
        for request in (_keyed(x, "late", 0), _keyed(x, "k0", 0), _eval_request(x)):
            with pytest.raises(WE.Refused) as refused:
                svc.submit(request, lambda *r: replies.append(r))
            assert refused.value.code == "interpret.busy"
        assert svc.step(3) == 2
        assert len(replies) == WE.EVAL_WAITERS_MAX and all(r[0] == "ok" for r in replies)
        newest = {"eval.reply.k0": WE.EVAL_WAITERS_MAX - 2, "eval.reply.k1": WE.EVAL_WAITERS_MAX - 1}
        assert all(r[1]["tag"] == newest[r[1]["sources"][0]] for r in replies)
    finally:
        handle.remove()


@pytest.mark.parametrize("evaluated_step", [0, 14, None])
def test_late_eval_reply_keeps_its_wire_step(eval_env, evaluated_step):
    server = caliper.serve(port=0)
    handle = caliper.watch(nn.Sequential(nn.Linear(4, 3)), activations=False, groups=False)
    service = eval_env.eval_service
    view = "eval.reply.cached"
    x = torch.ones(1, 4)
    with eval_env.lock:
        eval_env.state = C.RUN_RUNNING
        eval_env.n = -1 if evaluated_step is None else evaluated_step

    async def go():
        async with Viewer(server, EVAL_CAPS + [w.CAP_TIMELINES]) as viewer:
            async def evaluate(request_id, tag, step):
                await viewer.send(w.Control(request_id, "interpret", interpretation=_keyed(x, "cached", tag)))
                await viewer.expect(w.ControlReply, lambda m: m.request_id == request_id and m.status == "queued")
                await until(lambda: service.pending)
                assert service.step(eval_env.n) == 1
                reply = await viewer.expect(w.ControlReply, lambda m: m.request_id == request_id)
                assert reply.status == "ok", reply.error
                assert reply.result["step"] == step

            async def check_snapshot(tag, step):
                snapshot = await viewer.expect(w.Snapshot, lambda m: m.sub == 1)
                assert snapshot.stamp is not None
                assert snapshot.stamp.array()[0] == (w.STAMP_ABSENT if step is None else step)
                assert snapshot.data.array()[0, :2].tolist() == [tag, -1 if step is None else step]

            await evaluate(1, 101, evaluated_step)
            await viewer.expect(w.Views, lambda m: any(e["name"] == view for e in m.views))

            caliper.step(21)
            await viewer.send(w.Subscribe(1, view, 301, max_rate=1000.0))
            assert (await viewer.expect(w.ViewReply, lambda m: m.sub == 1)).error is None
            await until(lambda: service.pending)
            assert service.step(eval_env.n) == 0
            await check_snapshot(101, evaluated_step)

            await evaluate(2, 102, 21)
            await check_snapshot(102, 21)

    try:
        run(go())
    finally:
        handle.remove()


def test_full_eval_snapshots_are_replayed_only_by_the_service(eval_env):
    server = caliper.serve(port=0)
    handle = caliper.watch(nn.Sequential(nn.Linear(4, 3)), activations=False, groups=False)
    service = eval_env.eval_service
    view = "eval.output"
    x = torch.ones(1, 4)
    with eval_env.lock:
        eval_env.state = C.RUN_RUNNING

    def evaluate(tensor, step):
        replies = []
        service.submit(_eval_request(tensor), lambda *reply: replies.append(reply))
        assert service.step(step) == 1
        assert replies[0][0] == "ok", replies

    async def subscribe(viewer):
        await viewer.send(w.Subscribe(1, view, 301))
        assert (await viewer.expect(w.ViewReply, lambda m: m.sub == 1)).error is None

    async def go():
        async with Viewer(server, EVAL_CAPS) as viewer:
            evaluate(x, 4)
            await viewer.expect(w.Views, lambda m: any(entry["name"] == view for entry in m.views))
            await subscribe(viewer)
            await until(lambda: service.pending)
            assert service.step(5) == 0
            cached = await viewer.expect(w.Snapshot, lambda m: m.sub == 1)
            assert not server.ring.views[view].retained

            evaluate(x + 1, 6)
            await viewer.expect(w.Snapshot, lambda m: m.sub == 1 and m.seq > cached.seq)

        service.close()
        async with Viewer(server, EVAL_CAPS) as viewer:
            await subscribe(viewer)
            # The server offers the retained snapshot of the view in the handler that queues the
            # subscription reply, and the closed service replays nothing. Thus a view without a
            # retained snapshot sends no snapshot to the new subscription.
            with server.ring.lock:
                assert not server.ring.views[view].retained

    try:
        run(go())
    finally:
        handle.remove()


def test_keyed_replies_reach_late_subscribers_of_each_view_while_paused(eval_env):
    torch.manual_seed(5)
    model = MnistNet()
    optimizer = torch.optim.Adadelta(model.parameters(), lr=1.0)
    handle = caliper.watch(model, optimizer, activations=False, groups=False)
    server = caliper._server
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            loss = F.nll_loss(model(torch.randn(4, 1, 28, 28)), torch.randint(0, 10, (4,)))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    thread = threading.Thread(target=loop, daemon=True)
    fill = (0.0 - MNIST_MEAN[0]) / MNIST_STD[0]
    scan = _keyed(torch.rand(1, 1, 28, 28), "scan", 530, expand={"occlude": {"size": 6, "stride": 1, "fill": fill}})
    grid = {"dx": [-3, -1.5, 0, 1.5, 3], "dy": [-3, -1.5, 0, 1.5, 3],
            "angles": [-30 + 2 * i for i in range(31)], "fill": fill}
    land = _keyed(torch.rand(1, 1, 28, 28), "landscape", 776, expand={"affine": grid})
    names = {"eval.reply.scan": (530, 41), "eval.reply.landscape": (776, 42)}

    async def go():
        async with Viewer(server, EVAL_CAPS) as v:
            thread.start()
            await v.state(lambda m: m.run["state"] == "running")
            assert (await v.control("pause")).status == "ok"
            paused = (await v.state(lambda m: m.run["state"] == "paused")).run["step"]
            await v.send(w.Control(41, "interpret", interpretation=scan))
            await v.send(w.Control(42, "interpret", interpretation=land))
            replies = {}
            while len(replies) < 2:
                reply = await v.expect(w.ControlReply, lambda m: m.request_id in (41, 42) and m.status != "queued")
                replies[reply.request_id] = reply
            for name, (tag, rid) in names.items():
                assert replies[rid].status == "ok", replies[rid].error
                assert replies[rid].result["tag"] == tag and replies[rid].result["step"] == paused
                assert replies[rid].result["sources"] == [name]
            views = await v.expect(w.Views, lambda m: set(names) <= {e["name"] for e in m.views})
            assert "eval.reply" not in {e["name"] for e in views.views}
            # Both replies came before these subscriptions: each view keeps its own last reply.
            for sub, name in enumerate(names, start=1):
                await v.send(w.Subscribe(sub, name, 301, max_rate=1000.0))
                assert (await v.expect(w.ViewReply, lambda m, s=sub: m.sub == s)).error is None
            for sub, (name, (tag, _)) in enumerate(names.items(), start=1):
                snap = (await v.expect(w.Snapshot, lambda m, s=sub: m.sub == s)).data.array()
                assert snap.shape == (tag, 12)
                assert np.all(snap[:, 0] == tag) and np.all(snap[:, 1] == paused)
            assert (await v.control("resume")).status == "ok"

    try:
        run(go())
    finally:
        stop.set()
        eval_env._release()
        if thread.is_alive():
            thread.join()
        handle.remove()


def test_keys_of_one_checkpoint_publish_after_every_forward_pass_in_one_batch(eval_env):
    publications = []

    class Watcher(_RecordingClassifier):
        def forward(self, x):
            # What a reader can see while this checkpoint still evaluates.
            publications.append(sorted(n for n in _publish._TENSORS if n.startswith("eval.reply")))
            return super().forward(x)

    model = Watcher(4, 3)
    handle = caliper.watch(model, activations=False, groups=False)
    server = caliper._server or caliper.serve(port=0)
    batches = []

    async def go():
        async with Viewer(server, EVAL_CAPS):
            ring = caliper._routes[0].ring
            outer = ring.immediate_publish

            def counted(*args, **kwargs):
                if getattr(ring._immediate, "depth", 0) == 0:
                    batches.append(sorted(n for n in ring.views if n.startswith("eval.reply")))
                return outer(*args, **kwargs)

            ring.immediate_publish = counted
            try:
                svc = eval_env.eval_service
                replies = []
                svc.submit(_keyed(torch.rand(1, 4), "a", 1), lambda *r: replies.append(r))
                svc.submit(_keyed(torch.rand(2, 4), "b", 2), lambda *r: replies.append(r))
                assert svc.step(3) == 2
                assert [r[0] for r in replies] == ["ok", "ok"]
                assert {"eval.reply.a", "eval.reply.b"} <= set(_publish._TENSORS) & set(ring.views)
            finally:
                ring.immediate_publish = outer

    try:
        run(go())
    finally:
        handle.remove()
    # Neither key's reply is published while the other key's forward pass runs.
    assert publications == [[], []]
    # Both reply views go out in one immediate batch, after both passes.
    assert batches == [[]]


def test_a_new_key_past_the_view_limit_is_refused_and_harms_no_view_or_key(eval_env):
    model = _RecordingClassifier(4, 3)
    handle = caliper.watch(model, activations=False, groups=False)
    server = caliper._server or caliper.serve(port=0)
    x = torch.rand(1, 4)

    async def go():
        async with Viewer(server, EVAL_CAPS):
            ring = caliper._routes[0].ring
            svc = eval_env.eval_service
            replies = []
            svc.submit(_keyed(x, "first", 1), lambda *r: replies.append(r))
            assert svc.step(1) == 1 and replies[-1][0] == "ok"
            assert "eval.reply.first" in ring.views
            # Other views fill the session until one view is left of the limit (wire_max_views).
            for i in range(w.MAX_VIEWS - len(ring.views) - 1):
                caliper.show(torch.zeros(2), f"filler.{i}", rate=0)
            assert len(ring.views) == w.MAX_VIEWS - 1
            replies.clear()
            # A new key that waits takes the last view; the next new key is refused at once and plainly.
            svc.submit(_keyed(x, "last", 2), lambda *r: replies.append(("last",) + r))
            with pytest.raises(WE.Refused) as refused:
                svc.submit(_keyed(x, "over", 3), lambda *r: replies.append(("over",) + r))
            assert refused.value.code == "interpret.refused"
            assert str(w.MAX_VIEWS) in str(refused.value) and "wire_max_views" in str(refused.value)
            assert "eval.reply.over" in str(refused.value)
            # A key with its view, the waiting key and a request without a key are not harmed.
            svc.submit(_keyed(x, "first", 4), lambda *r: replies.append(("first",) + r))
            svc.submit(_scores_request(x, reply="scores", tag=6), lambda *r: replies.append(("unkeyed",) + r))
            assert svc.step(2) == 3
            assert sorted((name, status) for name, status, *_ in replies) == [
                ("first", "ok"), ("last", "ok"), ("unkeyed", "ok")]
            assert {"eval.reply.first", "eval.reply.last"} <= set(ring.views)
            assert "eval.reply.over" not in ring.views
            # Once the limit is reached, a new key is refused at once while no key waits.
            with pytest.raises(WE.Refused) as again:
                svc.submit(_keyed(x, "over", 5), lambda *r: None)
            assert again.value.code == "interpret.refused"

    try:
        run(go())
    finally:
        handle.remove()


def test_a_failed_publication_is_the_error_reply_of_its_key_only(eval_env, monkeypatch):
    model = _RecordingClassifier(4, 3)
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        svc = eval_env.eval_service
        publish_many = _publish._publish_many

        def refuse_bad(values):
            if "eval.reply.bad" in values:
                raise ValueError("publication 'eval.reply.bad' conflicts with a model tensor")
            return publish_many(values)

        monkeypatch.setattr(_publish, "_publish_many", refuse_bad)
        replies = {}
        svc.submit(_keyed(torch.rand(1, 4), "bad", 1), lambda *r: replies.setdefault("bad", r))
        svc.submit(_keyed(torch.rand(1, 4), "good", 2), lambda *r: replies.setdefault("good", r))
        # The publication follows every forward pass of the checkpoint; its failure is a reply, not a fault
        # of the run thread, as when each evaluation published inside its own request.
        assert svc.step(4) == 2
        assert replies["bad"][0] == "error" and "conflicts" in replies["bad"][2]["message"]
        assert replies["good"][0] == "ok" and replies["good"][1]["tag"] == 2
        assert "eval.reply.good" in _publish._TENSORS and "eval.reply.bad" not in _publish._TENSORS
    finally:
        handle.remove()


def test_a_waiting_key_whose_view_lost_its_room_is_refused_at_the_checkpoint(eval_env):
    model = _RecordingClassifier(4, 3)
    handle = caliper.watch(model, activations=False, groups=False)
    server = caliper._server or caliper.serve(port=0)
    x = torch.rand(1, 4)

    async def go():
        async with Viewer(server, EVAL_CAPS):
            ring = caliper._routes[0].ring
            svc = eval_env.eval_service
            for i in range(w.MAX_VIEWS - len(ring.views) - 1):
                caliper.show(torch.zeros(2), f"filler.{i}", rate=0)
            replies = []
            svc.submit(_keyed(x, "late", 1), lambda *r: replies.append(r))
            # Another view takes the last room while the key waits: the key is refused, and no pass runs.
            caliper.show(torch.zeros(2), "filler.last", rate=0)
            assert len(ring.views) == w.MAX_VIEWS
            passes = len(model.batches)
            assert svc.step(1) == 1
            assert replies[0][0] == "error" and replies[0][2]["code"] == "interpret.refused"
            assert "wire_max_views" in replies[0][2]["message"]
            assert len(model.batches) == passes and "eval.reply.late" not in ring.views

    try:
        run(go())
    finally:
        handle.remove()


@pytest.mark.parametrize("point", ["model_name", "subscriptions", "enter_batch", "leave_batch"])
def test_a_failure_of_the_publish_step_is_the_error_reply_of_every_key(eval_env, monkeypatch, point):
    from contextlib import contextmanager
    model = _RecordingClassifier(4, 3)
    handle = caliper.watch(model, activations=False, groups=False)
    server = caliper._server or caliper.serve(port=0)
    replies = []

    async def go():
        async with Viewer(server, EVAL_CAPS):
            ring = caliper._routes[0].ring
            outer = ring.immediate_publish
            if point == "model_name":
                monkeypatch.setattr(_publish, "_model_name",
                                    lambda *a: (_ for _ in ()).throw(RuntimeError("the model changed")))
            elif point == "subscriptions":
                monkeypatch.setattr(ring, "snapshot_subscriptions",
                                    lambda names: (_ for _ in ()).throw(RuntimeError("the ring closed")))
            else:
                @contextmanager
                def failing(*args, **kwargs):
                    if point == "enter_batch":
                        raise RuntimeError("the batch did not open")
                    with outer(*args, **kwargs):
                        yield
                    raise RuntimeError("the batch did not close")
                monkeypatch.setattr(ring, "immediate_publish", failing)
            svc = eval_env.eval_service
            svc.submit(_keyed(torch.rand(1, 4), "a", 1), lambda *r: replies.append(("a",) + r))
            svc.submit(_keyed(torch.rand(1, 4), "b", 2), lambda *r: replies.append(("b",) + r))
            # The failure reaches no caller as an exception of the run thread: every key gets an error reply.
            assert svc.step(3) == 2
            assert svc.pending is False

    try:
        run(go())
    finally:
        handle.remove()
    assert sorted(name for name, *_ in replies) == ["a", "b"]
    assert all(status == "error" and err["code"] == "interpret.bad_request" for _, status, _, err in replies)


def test_waiting_keys_keep_the_bound_of_the_host(eval_env):
    model = nn.Sequential(nn.Linear(4, 3))
    handle = caliper.watch(model, activations=False, groups=False)
    try:
        svc = eval_env.eval_service
        x = torch.ones(1, 4)
        replies = []
        # RunControls keeps at most this many keys in flight; the library lets no more keys wait.
        for i in range(WE.EVAL_KEYS_MAX):
            svc.submit(_keyed(x, f"k{i}", i), lambda *r: replies.append(r))
        for request in (_keyed(x, "late", 0), _eval_request(x)):     # a new key, and the key without a name
            with pytest.raises(WE.Refused) as refused:
                svc.submit(request, lambda *r: replies.append(r))
            assert refused.value.code == "interpret.busy"
            assert str(WE.EVAL_KEYS_MAX) in str(refused.value)
        svc.submit(_keyed(x, "k0", 99), lambda *r: replies.append(r))  # a waiting key still takes its newest
        assert svc.step(3) == WE.EVAL_KEYS_MAX
        assert len(replies) == WE.EVAL_KEYS_MAX + 1 and all(r[0] == "ok" for r in replies)
    finally:
        handle.remove()


def test_a_key_whose_view_name_is_taken_is_refused(eval_env):
    class Named(nn.Module):
        def __init__(self):
            super().__init__()
            self.reply = nn.Linear(4, 3)                 # its activation view is eval.reply.act

        def forward(self, x):
            return self.reply(x)

    handle = caliper.watch(Named(), activations=False, groups=False)
    server = caliper._server or caliper.serve(port=0)
    x = torch.ones(1, 4)

    async def go():
        async with Viewer(server, EVAL_CAPS):
            ring = caliper._routes[0].ring
            svc = eval_env.eval_service
            caliper.show(torch.zeros(2), "eval.reply.other", rate=0)
            assert "eval.reply.other" in ring.views
            for key, owner in (("act", "eval.reply.act"), ("other", "eval.reply.other")):
                with pytest.raises(WE.Refused) as refused:
                    svc.submit(_keyed(x, key, 1), lambda *r: None)
                assert refused.value.code == "interpret.refused"
                assert owner in str(refused.value) and "already" in str(refused.value)
            # The reply view of a key is its own: the next request of that key is not a collision.
            replies = []
            svc.submit(_keyed(x, "mine", 2), lambda *r: replies.append(r))
            assert svc.step(1) == 1 and replies[-1][0] == "ok"
            svc.submit(_keyed(x, "mine", 3), lambda *r: replies.append(r))
            assert svc.step(2) == 1 and replies[-1][0] == "ok" and replies[-1][1]["tag"] == 3

    try:
        run(go())
    finally:
        handle.remove()


def test_a_new_watch_keeps_the_reply_views_of_the_keys_that_answered_before(eval_env):
    server = caliper._server or caliper.serve(port=0)
    x = torch.ones(1, 4)

    async def go():
        async with Viewer(server, EVAL_CAPS):
            for watch_number in (1, 2):                  # a notebook runs caliper.watch again
                handle = caliper.watch(nn.Sequential(nn.Linear(4, 3)), activations=False, groups=False)
                try:
                    svc = eval_env.eval_service
                    replies = []
                    svc.submit(_keyed(x, "a", watch_number), lambda *r: replies.append(r))
                    assert svc.step(watch_number) == 1
                    assert replies[0][0] == "ok", (watch_number, replies[0])
                    assert replies[0][1]["sources"] == ["eval.reply.a"] and replies[0][1]["tag"] == watch_number
                finally:
                    handle.remove()
            assert "eval.reply.a" in caliper._routes[0].ring.views

    run(go())


def test_a_keyed_request_on_a_route_without_wire_views_is_served(eval_env):
    # A session or window route keeps its own snapshot ring, which the wire's view limit does not bound.
    route = caliper._attach_transport(FakeTransport(), rate=0)
    handle = caliper.watch(nn.Sequential(nn.Linear(4, 3)), activations=False, groups=False)
    try:
        svc = eval_env.eval_service
        replies = []
        svc.submit(_keyed(torch.ones(1, 4), "scan", 7), lambda *r: replies.append(r))
        assert svc.step(1) == 1
        assert replies[0][0] == "ok" and replies[0][1]["sources"] == ["eval.reply.scan"]
    finally:
        handle.remove()
        route.close()
