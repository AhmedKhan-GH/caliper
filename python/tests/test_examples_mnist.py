import hashlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


_BLOCK_TRANSFORMER_LENS = """
import sys

class _BlockTransformerLens:
    def __init__(self, inner):
        self._inner = inner

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformer_lens" or fullname.startswith("transformer_lens."):
            return None
        fn = getattr(self._inner, "find_spec", None)
        return None if fn is None else fn(fullname, path, target)

sys.meta_path = [_BlockTransformerLens(f) for f in sys.meta_path]
"""


def test_examples_mnist_help():
    out = subprocess.run(
        [sys.executable, "-m", "caliper.examples.mnist", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "usage:" in out.stdout.lower()
    assert "python -m caliper.examples.mnist" in out.stdout


def test_examples_mnist_help_without_interp_extra():
    code = _BLOCK_TRANSFORMER_LENS + """
import runpy

sys.argv = ["caliper.examples.mnist", "--help"]
try:
    runpy.run_module("caliper.examples.mnist", run_name="__main__")
except SystemExit as exc:
    assert exc.code == 0, exc.code
else:
    raise AssertionError("expected SystemExit(0) from --help")
assert "caliper.interp" not in sys.modules
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "usage:" in out.stdout.lower()


def test_import_caliper_does_not_import_examples():
    code = """
import sys
import caliper

assert "caliper.examples" not in sys.modules
assert "caliper.examples.mnist" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)


def test_robustness_is_repeatable_for_a_seed_and_a_step_and_names_its_draws():
    import torch
    from caliper.examples import mnist

    torch.manual_seed(0)
    model = mnist.Net()
    x = torch.randn(8, 1, 28, 28)
    y = torch.randint(0, 10, (8,))
    first = mnist.robustness(model, x, y, seed=1, step=5)
    model.eval()
    with torch.no_grad():
        logits = model(x)
    again = mnist.robustness(model, x, y, seed=1, step=5, logits=logits)
    assert first[:3] == again[:3]
    other = mnist.robustness(model, x, y, seed=1, step=6)
    natural, random_accuracy, worst_accuracy, draws = first
    assert draws.shape == (8, 5 * mnist.ROBUST_DRAWS)
    assert torch.equal(draws, again[3]) and not torch.equal(draws, other[3])
    stamped = mnist.stamp_robust_draws(draws, 5)
    assert stamped.shape == (8, 5 * mnist.ROBUST_DRAWS + 1)
    assert torch.equal(stamped[:, :-1], draws)
    assert torch.all(stamped[:, -1] == 5)
    # The draws stay inside the attack space of the paper.
    assert draws[:, 0::5].abs().max() <= mnist.ROBUST_SHIFT_MAX
    assert draws[:, 2::5].abs().max() <= mnist.ROBUST_ANGLE_MAX
    assert 0.0 <= natural <= 1.0 and 0.0 <= random_accuracy <= 1.0 and 0.0 <= worst_accuracy <= 1.0


def test_worst_of_ten_accuracy_equals_the_share_of_digits_whose_ten_draws_are_all_right():
    import torch
    from caliper.examples import mnist

    torch.manual_seed(2)
    model = mnist.Net()
    x = torch.randn(16, 1, 28, 28)
    y = torch.randint(0, 10, (16,))
    natural, random_accuracy, worst_accuracy, draws = mnist.robustness(model, x, y, seed=3, step=1)
    wrong = draws[:, 4::5]
    # The reference keeps a wrong transform whenever one exists, thus a digit is right only when all ten are right.
    assert worst_accuracy == pytest.approx((wrong.sum(dim=1) == 0).float().mean().item())
    assert random_accuracy == pytest.approx((1.0 - wrong[:, 0]).mean().item())


def test_the_kept_transform_follows_the_update_rule_of_the_reference_attack():
    import torch
    from caliper.examples import mnist

    loss = torch.tensor([
        [1.0, 3.0, 2.0],  # all right: the highest loss is kept
        [2.0, 1.5, 1.8],  # the first wrong transform is kept, and a later wrong one with a lower loss than the
                          # right one before it does not replace it (spatial_attack.py, perturb_grid)
        [0.5, 0.7, 2.5],  # wrong, then a wrong one with a loss above every loss so far replaces it
    ])
    correct = torch.tensor([
        [True, True, True],
        [True, False, False],
        [False, True, False],
    ])
    assert mnist.kept_transform(loss, correct).tolist() == [1, 1, 2]


def test_mnist_offers_the_untrained_probe_before_the_first_update(monkeypatch):
    import torch

    import caliper
    from caliper.examples import mnist

    inputs = torch.linspace(-0.4, 1.2, 2 * 28 * 28).reshape(2, 1, 28, 28)
    labels = torch.tensor([3, 7])
    batch = [(inputs, labels)]
    monkeypatch.setattr(mnist, "load_mnist", lambda *_: (batch, batch, None))
    monkeypatch.setattr(mnist, "make_probe", lambda *_: (inputs, labels, torch.zeros(128, 3)))

    offered = {}
    snapshots = {}
    model = None
    expected_logits = None

    def watch(watched, *_args, **_kwargs):
        nonlocal model, expected_logits
        model = watched
        with torch.no_grad():
            expected_logits = watched.eval()(inputs)
        watched.train()
        return SimpleNamespace(_run=None, remove=lambda: None)

    def offer(name, tensor, **_kwargs):
        offered[name] = tensor

    def update(name=None):
        names = offered if name is None else [name]
        for key in names:
            snapshots.setdefault(key, []).append(offered[key].clone())

    monkeypatch.setattr(caliper, "watch", watch)
    monkeypatch.setattr(caliper, "offer", offer)
    monkeypatch.setattr(caliper, "update", update)
    for name in ("show", "points", "series", "histogram", "finish", "close"):
        monkeypatch.setattr(caliper, name, lambda *_args, **_kwargs: None)

    assert mnist.main(["--mode", "none", "--steps", "1", "--device", "cpu"]) == 0
    assert set(snapshots) == {"probe.class_separation.labels", "probe.class_separation.images", "probe.class_separation.logits"}
    assert len(snapshots["probe.class_separation.labels"]) == len(snapshots["probe.class_separation.images"]) == 1
    assert len(snapshots["probe.class_separation.logits"]) == 2
    torch.testing.assert_close(snapshots["probe.class_separation.labels"][0], labels.int().unsqueeze(0))
    pixels = (inputs.flatten(1) * mnist.MNIST_STD[0] + mnist.MNIST_MEAN[0]).clamp(0, 1)
    torch.testing.assert_close(snapshots["probe.class_separation.images"][0], pixels)
    torch.testing.assert_close(snapshots["probe.class_separation.logits"][0], expected_logits)
    with torch.no_grad():
        torch.testing.assert_close(snapshots["probe.class_separation.logits"][1], model.eval()(inputs))
    assert not torch.equal(snapshots["probe.class_separation.logits"][0], snapshots["probe.class_separation.logits"][1])


def _run_cuda_mnist(case):
    """Run in the model process, where we can check the mappings before interpreter exit."""
    import os

    import torch
    from cuda.bindings import driver
    from torch.optim.optimizer import register_optimizer_step_pre_hook

    import caliper
    from caliper import _publish
    from caliper.examples import mnist

    names = set(_PROBE_INPUTS)
    addresses = {}
    publish = _publish._publish_many

    def memory_type(ptr):
        return driver.cuPointerGetAttribute(driver.CUpointer_attribute.CU_POINTER_ATTRIBUTE_MEMORY_TYPE, ptr)

    def observe(values, **kwargs):
        publish(values, **kwargs)
        for name in names.intersection(values):
            tensor = _publish._resolve(name)
            ptr = tensor.data_ptr()
            assert addresses.setdefault(name, ptr) == ptr
            assert memory_type(ptr) == (driver.CUresult.CUDA_SUCCESS, driver.CUmemorytype.CU_MEMORYTYPE_HOST)
        if names <= values.keys():
            assert torch.isnan(values["robust.draws"]).all()
            if case == "pace":
                publish({"probe.logits": replacement})

    _publish._publish_many = observe
    # Step 1 refreshes the probe. Step 3 forces the last refresh before the default interval.
    args = ["--mode", "app", "--device", "cuda", "--steps", "3", "--seed", "1"]
    if case == "pace":
        unrelated, replacement = torch.zeros(1), torch.ones(1)
        _publish.publish("unrelated", unrelated)
        with pytest.raises(ValueError, match="pace must be a finite number of seconds >= 0"):
            mnist.main(args + ["--pace", "-1"])
        torch.testing.assert_close(_publish._resolve("unrelated"), unrelated)
        torch.testing.assert_close(_publish._resolve("probe.logits"), replacement)
        names.remove("probe.logits")
    elif case == "link":
        # The managed watch writes its link after the server opens and the actions attach.
        link = Path(os.environ["CALIPER_RUN_LINK_FILE"])
        link.mkdir()
        with pytest.raises(IsADirectoryError) as error:
            mnist.main(args)
        assert error.value.filename2 == str(link)
    elif case == "no-viewer":
        assert mnist.main(args + ["--wait", "0"]) == 3
    else:
        def first_checkpoint(*_):
            hook.remove()
            caliper.pause()

        with register_optimizer_step_pre_hook(first_checkpoint) as hook, pytest.raises(SystemExit) as done:
            mnist.main(args)
        assert done.value.code == 0

    assert caliper._server is None
    assert not caliper._CTL.actions
    assert all(_publish._resolve(name) is None for name in names)
    assert addresses.keys() == set(_PROBE_INPUTS)
    # The CUDA driver still recognizes retired pages until the owner unregisters them.
    for name, ptr in addresses.items():
        assert memory_type(ptr)[0] == driver.CUresult.CUDA_ERROR_INVALID_VALUE, name


@pytest.fixture
def managed_cuda_mnist(tmp_path, request):
    import torch

    if sys.platform != "linux" or not torch.cuda.is_available():
        pytest.skip("requires Linux CUDA")

    from caliper.examples import mnist
    from test_managed_run import Run
    from test_mnist_idx_loader import _has_real_mnist

    assert _has_real_mnist(mnist.DEFAULT_DATA_DIR), "Set CALIPER_MNIST_DATA_DIR to the local MNIST IDX cache"
    # Run sets PYTHONPATH to the producer package. The test runner can supply pytest separately.
    script = f"""
import sys
sys.path.insert(0, {str(Path(__file__).parent)!r})
sys.path.append({str(Path(pytest.__file__).parent.parent)!r})
from test_examples_mnist import _run_cuda_mnist
_run_cuda_mnist({request.param!r})
"""
    child = Run(tmp_path, script, request.param, "native")
    try:
        yield child
    finally:
        child.close()


@pytest.mark.gpu
@pytest.mark.parametrize("managed_cuda_mnist", ["pace", "link", "no-viewer"], indirect=True)
def test_managed_cuda_mnist_releases_probes_on_startup_exit(managed_cuda_mnist):
    child = managed_cuda_mnist
    assert child.proc.wait(timeout=60) == 0, child.output()  # Hang guard.


# One pixel, label, draw step, horizontal shift and ten class scores for the first digit.
_PROBE_INPUTS = ("probe.images", "probe.labels", "probe.logits", "robust.draws")
_READ_PROBE = """
@group(0) @binding(0) var<storage, read> images: array<f32>;
@group(0) @binding(1) var<storage, read> labels: array<i32>;
@group(0) @binding(2) var<storage, read> logits: array<f32>;
@group(0) @binding(3) var<storage, read> draws: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(1)
fn read_probe() {
    out[0] = images[8u * 28u + 14u];
    out[1] = f32(labels[0]);
    out[2] = draws[50];  // Ten draws of five fields, then the step.
    out[3] = draws[0];
    for (var i = 0u; i < 10u; i++) { out[4u + i] = logits[i]; }
}
"""


@pytest.mark.gpu
@pytest.mark.parametrize("managed_cuda_mnist", ["train"], indirect=True)
def test_managed_cuda_mnist_refreshes_importable_probes(managed_cuda_mnist):
    import torch
    from caliper import _wire as w
    from caliper.examples import mnist
    from net_helpers import views_entry
    from test_managed_run import _stream
    from test_net_controls import Viewer, run

    child = managed_cuda_mnist
    raw = mnist.DEFAULT_DATA_DIR / "MNIST" / "raw"
    pixel = mnist._read_idx_images(raw / "t10k-images-idx3-ubyte")[0, 8, 14].item() / 255
    label = mnist._read_idx_labels(raw / "t10k-labels-idx1-ubyte")[0].item()
    caps = [w.CAP_CONTROLS, w.CAP_PROGRAMS, w.CAP_TIMELINES, w.CAP_FINISHED_RUNS]
    decl = {"inputs": [{"var": name.split(".")[1], "source": "live:" + name} for name in _PROBE_INPUTS],
            "output": {"kind": "tensor", "shape": [1, 14]}, "workgroups": [1, 1, 1]}

    async def exercise():
        async with Viewer(_stream(child.link()), caps) as viewer:
            async def subscribe(sub, name):
                await views_entry(viewer, name)
                await viewer.send(w.Subscribe(sub, name, sub))
                reply = await viewer.expect(w.ViewReply, lambda msg: msg.sub == sub)
                assert not reply.error, reply

            async def install(sub, pid):
                sha = hashlib.sha256(_READ_PROBE.encode()).hexdigest()
                await viewer.send(w.Program(sub, w.PROGRAM_SET, pid, decl, _READ_PROBE, sha))
                state = await viewer.expect(w.ProgramState, lambda msg: msg.request_id == sub)
                program = next(p for p in state.programs if p["id"] == pid)
                assert not program.get("error"), program
                await subscribe(sub, "program." + pid)

            async def read(sub, step):
                frame = await viewer.expect(w.Snapshot, lambda msg: msg.sub == sub and msg.stamp.array()[0] == step)
                return torch.from_numpy(frame.data.array().copy())[0]

            # A watch checkpoint precedes the optimizer update. Step 1 reads the untrained model.
            await viewer.state(lambda m: m.run["state"] == "paused" and m.run["step"] == 1)
            await install(1, "live")
            initial = await read(1, 1)
            assert (await viewer.control("step", count=1)).status == "ok"
            await viewer.state(lambda m: m.run["state"] == "paused" and m.run["step"] == 2)
            updated = await read(1, 2)
            await subscribe(2, mnist._CLASS_PROBE_LOGITS_VIEW)
            # Keep the last update on hold until the late subscriber has the original offer.
            assert (await viewer.control("step", count=1)).status == "ok"
            await viewer.state(lambda m: m.run["state"] == "paused" and m.run["step"] == 3)
            torch.testing.assert_close(initial[4:], await read(2, 0))
            assert (await viewer.control("resume")).status == "ok"
            await viewer.state(lambda m: m.run["state"] == "finished" and m.run["step"] == 3)

            # A new program must import the final update even at the same checkpoint number.
            await install(3, "late")
            final = await read(3, 3)
            torch.testing.assert_close(final[4:], await read(2, 3))
            assert not torch.equal(initial[4:], updated[4:])
            assert not torch.equal(updated[4:], final[4:])
            for step, row in ((0, initial), (1, updated), (3, final)):
                # mnist.robustness seeds its draws with seed * 1_000_003 + model step.
                generator = torch.Generator().manual_seed(1_000_003 + step)
                dx = (2 * torch.rand((), generator=generator) - 1) * mnist.ROBUST_SHIFT_MAX
                torch.testing.assert_close(row[:4], torch.tensor([pixel, label, step, dx]))
            assert (await viewer.control("run", name="caliper.stop")).status == "queued"
            assert (await viewer.expect(w.Bye)).reason == w.BYE_SHUTDOWN

    run(exercise())
    assert child.proc.wait(timeout=60) == 0, child.output()  # Hang guard.
