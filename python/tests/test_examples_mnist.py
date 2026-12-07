import subprocess
import sys
from types import SimpleNamespace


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
