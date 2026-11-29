import subprocess
import sys


def test_import_and_views():
    import caliper
    from caliper._versions_gen import EMBED_API
    assert caliper.HAVE_VIEWS is True, "built without the embed v1.2 views"
    assert caliper.EMBED_API_VERSION >= EMBED_API
    assert caliper.VIEW_FLAG_WAIT_GPU and caliper.VIEW_FLAG_RAW


def test_import_is_lazy():
    # Importing the package must not load the native module (GLFW/AppKit/Metal).
    code = "import sys, caliper; print('caliper._native' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_torch_coexists():
    # The point of the torch-free libcaliper: Python's torch and the module share a process.
    import torch
    import caliper
    assert caliper._load_native() is not None
    assert torch.__version__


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


def test_interp_missing_extra_message():
    code = _BLOCK_TRANSFORMER_LENS + """
try:
    import caliper.interp
except ModuleNotFoundError as exc:
    assert "caliper[interp]" in str(exc), str(exc)
    assert exc.name == "transformer_lens", repr(exc.name)
else:
    raise AssertionError("expected ModuleNotFoundError when transformer_lens is absent")
"""
    subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)


def test_import_caliper_without_interp_extra():
    code = _BLOCK_TRANSFORMER_LENS + """
import caliper
assert "caliper.interp" not in sys.modules
assert "caliper.examples" not in sys.modules
assert "caliper.agent" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)


def test_publish_module_alias():
    import importlib.util
    if importlib.util.find_spec("transformer_lens") is None:
        return
    import caliper._publish as core_publish
    import caliper.interp._publish as interp_publish
    assert interp_publish is core_publish
