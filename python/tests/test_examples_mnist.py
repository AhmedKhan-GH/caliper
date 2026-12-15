import pytest
import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from weakref import ref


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


@pytest.fixture
def managed_cuda_mnist(monkeypatch, tmp_path):
    import torch

    if sys.platform != "linux" or not torch.cuda.is_available():
        pytest.skip("requires Linux CUDA")

    import caliper
    from caliper import _publish
    from caliper.examples import mnist

    inputs = torch.linspace(-0.4, 1.2, 2 * 28 * 28, device="cuda").reshape(2, 1, 28, 28)
    labels = torch.tensor([3, 7], device="cuda")
    batch = [(inputs, labels)]
    monkeypatch.setattr(mnist, "load_mnist", lambda *_: (batch, batch, None))
    monkeypatch.setattr(mnist, "make_probe", lambda *_: (inputs, labels, torch.zeros(128, 3, device="cuda")))
    monkeypatch.setattr(mnist, "wait_for_app", lambda _: True)
    for name in mnist._managed._VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CALIPER_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(caliper._CTL, "n", 0)
    monkeypatch.setattr(_publish, "_TENSORS", {})
    monkeypatch.setattr(_publish, "_VERSIONS", {})
    monkeypatch.setattr(_publish, "_VERSION", 0)
    return mnist


@pytest.mark.gpu
def test_managed_cuda_mnist_refreshes_importable_probes(monkeypatch, managed_cuda_mnist):
    import torch

    import caliper
    from caliper import _producer, _publish

    mnist = managed_cuda_mnist
    publications = {}
    publish_many = _publish._publish_many

    def capture_publications(tensors, **kwargs):
        publish_many(tensors, **kwargs)
        for name, tensor in tensors.items():
            publications.setdefault(name, []).append((_producer.cuda_generation(tensor), tensor.cpu()))

    monkeypatch.setattr(_publish, "_publish_many", capture_publications)

    offered = {}
    snapshots = []
    logits_view = mnist._CLASS_PROBE_LOGITS_VIEW

    def subscribed(*_):
        return len(publications["probe.logits"]) > 1

    ring = SimpleNamespace(immediate_publish=lambda **_: nullcontext(), selects=subscribed, tap=lambda *_: None)
    monkeypatch.setattr(caliper, "_server", SimpleNamespace(session="mnist", url="test", ring=ring))

    def update(name):
        if not subscribed():
            return False
        if name == logits_view:
            snapshots.append(offered[name].cpu())
        return True

    def watch(*_args, **_kwargs):
        assert set(publications) == {"probe.images", "probe.labels", "probe.logits", "robust.draws"}
        assert all(len(values) == 1 for values in publications.values())
        assert offered[logits_view].data_ptr() != _publish._resolve("probe.logits").data_ptr()
        return SimpleNamespace(_run=None, remove=_publish._clear)

    monkeypatch.setattr(caliper, "watch", watch)
    monkeypatch.setattr(caliper, "offer", lambda name, tensor, **_: offered.update({name: tensor}))
    monkeypatch.setattr(caliper, "update", update)
    for name in ("show", "points", "series", "histogram", "finish", "close"):
        monkeypatch.setattr(caliper, name, lambda *_args, **_kwargs: None)

    try:
        assert mnist.main(["--mode", "app", "--steps", "2", "--probe-every", "1", "--device", "cuda"]) == 0
    finally:
        _publish._clear()
        _producer.collect_cuda()

    for name in ("probe.logits", "robust.draws"):
        assert len({generation for generation, _tensor in publications[name]}) == 1
    initial_logits, first_logits, latest_logits = [tensor for _generation, tensor in publications["probe.logits"]]
    assert not torch.equal(initial_logits, first_logits)
    assert len(snapshots) == 2
    torch.testing.assert_close(snapshots[0], initial_logits)
    torch.testing.assert_close(snapshots[1], latest_logits)
    draws = [tensor for _generation, tensor in publications["robust.draws"]]
    assert len(draws) == 4
    assert torch.isnan(draws[0]).all()
    for step, tensor in enumerate(draws[1:]):
        assert torch.all(tensor[:, -1] == step)


@pytest.mark.gpu
def test_managed_cuda_mnist_releases_probes_when_watch_fails(monkeypatch, managed_cuda_mnist):
    import torch

    import caliper
    from caliper import _programs, _publish

    unrelated = torch.zeros(1)
    replacement = torch.ones(1)
    _publish.publish("unrelated", unrelated)
    holders = []
    allocate = _programs._cuda_empty
    collect = _programs._collect_cuda
    watch = caliper.watch
    collected = []

    def allocate_probe(*args, **kwargs):
        holder = allocate(*args, **kwargs)
        holders.append(ref(holder))
        return holder

    def start_watch(*args, **kwargs):
        assert "probe.logits" in _publish._TENSORS
        _publish.publish("probe.logits", replacement)
        return watch(*args, **kwargs)

    def collect_probes():
        assert len(holders) == 4 and all(holder() is None for holder in holders)
        assert set(_publish._TENSORS) == {"unrelated", "probe.logits"}
        collect()
        collected.append(True)

    monkeypatch.setattr(_programs, "_cuda_empty", allocate_probe)
    monkeypatch.setattr(_programs, "_collect_cuda", collect_probes)
    monkeypatch.setattr(caliper, "offer", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(caliper, "watch", start_watch)

    with pytest.raises(ValueError, match="pace must be a finite number of seconds >= 0"):
        managed_cuda_mnist.main(["--mode", "app", "--device", "cuda", "--pace", "-1"])

    assert collected == [True]
    assert set(_publish._VERSIONS) == {"unrelated", "probe.logits"}
    torch.testing.assert_close(_publish._resolve("unrelated"), unrelated)
    torch.testing.assert_close(_publish._resolve("probe.logits"), replacement)
