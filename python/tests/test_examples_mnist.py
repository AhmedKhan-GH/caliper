import subprocess
import sys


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
