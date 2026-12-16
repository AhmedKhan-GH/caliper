"""Device selection for desktop tests and their model subprocesses."""
import subprocess
import sys

GPU = {"darwin": "mps", "linux": "cuda"}.get(sys.platform)
RENDERER = {"mps": "metal", "cuda": "vulkan"}.get(GPU)


def check_gpu(python, env, skip, fail, *, missing=None):
    """Check the Python interpreter that will start the managed run."""
    if GPU is None:
        raise skip("No desktop GPU test lane on this platform")
    probe = "torch.cuda" if GPU == "cuda" else "torch.backends.mps"
    result = subprocess.run(
        [python, "-c", f"import torch; raise SystemExit(0 if {probe}.is_available() else 3)"],
        env=env, capture_output=True, text=True,
    )
    if result.returncode == 3:
        raise skip(missing if GPU == "mps" and missing else f"PyTorch {GPU.upper()} is unavailable on this machine")
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise fail(f"PyTorch {GPU.upper()} probe failed (exit {result.returncode}): {detail}")


def check_renderer(name, skip):
    if name.lower() != RENDERER:
        expected = "Metal" if RENDERER == "metal" else "Vulkan"
        raise skip(f"the renderer is {name}, not {expected}")
