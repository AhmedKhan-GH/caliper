"""Shared fixtures. One CaliperCore per process: a module fixture (re)creates
the offscreen core at the size that module needs; views are removed after every
test so tests do not see each other's state."""
import os

os.environ["CALIPER_TEST_UI_CLOCK"] = "1"

import numpy as np
import pytest
import torch

import caliper
from caliper._env_gen import CALIPER_DATA_DIR, CALIPER_TEST_RUN


def mps_available() -> bool:
    import torch
    return torch.backends.mps.is_available()


requires_mps = pytest.mark.skipif(not mps_available(), reason="no MPS device")

# Suites and cases that need hardware or services absent on a GPU-less hosted runner.
# Applying these markers here keeps python/tests selectable as a whole in CI without
# silently dropping newly added suites.
_GPU_SUITES = frozenset({
    # Offscreen Metal canvas and SharedBuffer (MTLCreateSystemDefaultDevice) suites.
    "test_image_rgba.py",
    "test_kinds_offscreen.py",
    "test_ramp_reference.py",
    "test_show_cpu.py",
    "test_show_mps.py",
    "test_window_transport.py",
    # Hidden-app scene suites that require a Metal renderer in the caliper binary.
    "test_scene_app.py",
    "test_scene_events.py",
    "test_scene_pieces_app.py",
})
_GPU_CASES = frozenset({
    ("test_watch.py", "test_watch_registers_produces_and_removes"),
    ("test_watch.py", "test_watch_include_and_every"),
    ("test_watch.py", "test_watch_is_free_when_nothing_is_attached"),
})
_WINDOW_SUITES = frozenset({"test_window_real.py"})
_NOTEBOOK_SUITES: frozenset[str] = frozenset()
_NOTEBOOK_CASES = frozenset({("test_widget.py", "test_widget_draws_in_jupyterlab")})
_TIMING_CASES: frozenset[tuple[str, str]] = frozenset()
_SERIAL_CASES = frozenset({
    # Wall-clock timeit.repeat microbenchmark (< 1000 ns/call): concurrent xdist
    # workers on a 3-vCPU runner preempt the loop and inflate perf_counter().
    ("test_net_controls.py", "test_step_stays_cheap_with_a_viewer"),
})


def pytest_collection_modifyitems(items):
    for item in items:
        filename = item.path.name
        base_name = getattr(item, "originalname", None) or item.name.split("[", 1)[0]
        if filename in _GPU_SUITES or (filename, base_name) in _GPU_CASES:
            item.add_marker(pytest.mark.gpu)
        if filename in _WINDOW_SUITES:
            item.add_marker(pytest.mark.window)
        if filename in _NOTEBOOK_SUITES or (filename, base_name) in _NOTEBOOK_CASES:
            item.add_marker(pytest.mark.notebook)
        if (filename, base_name) in _TIMING_CASES:
            item.add_marker(pytest.mark.timing)
        if (filename, base_name) in _SERIAL_CASES:
            item.add_marker(pytest.mark.serial)


@pytest.fixture(scope="module")
def offscreen256():
    caliper.offscreen(256, 256)
    yield
    caliper.close()


# Every test, and every process a test starts, is a test run: without a data
# folder of its own it is refused your app-data folder (caliper._net.app_data_dir,
# src/app_paths.h), rather than writing into it.
os.environ[CALIPER_TEST_RUN] = "1"


@pytest.fixture(scope="session")
def _app_data(tmp_path_factory):
    return str(tmp_path_factory.mktemp("app-data"))


@pytest.fixture(autouse=True)
def _private_app_data(_app_data, monkeypatch):
    """caliper.serve() writes its stream file into Caliper's app-data folder;
    the tests keep it in a folder of their own, never the user's (a test that
    needs another one sets CALIPER_DATA_DIR itself)."""
    monkeypatch.setenv(CALIPER_DATA_DIR, _app_data)


@pytest.fixture(autouse=True)
def _remove_views(monkeypatch):
    """Record every view a test creates and remove it afterwards."""
    names = set()

    def recording(fn, default):
        def wrapped(t, *a, **kw):
            names.add(kw["name"] if "name" in kw else (a[0] if a and isinstance(a[0], str) else default))
            return fn(t, *a, **kw)
        return wrapped

    monkeypatch.setattr(caliper, "show", recording(caliper.show, "tensor"))
    monkeypatch.setattr(caliper, "series", recording(caliper.series, "series"))
    monkeypatch.setattr(caliper, "histogram", recording(caliper.histogram, "histogram"))

    real_points = caliper.points

    def recording_points(z, labels=None, name="points", *a, **kw):
        names.add(name)
        return real_points(z, labels, name, *a, **kw)
    monkeypatch.setattr(caliper, "points", recording_points)
    yield
    for n in names:
        caliper.remove(n)


def live_views_or_skip():
    """Skip unless the core's typed live views (caliper_core_live_apply for
    points/series/histogram) are implemented in this build."""
    try:
        caliper.histogram(torch.zeros(4), name="__probe__", bins=2)
    except RuntimeError as e:
        if "not implemented" in str(e):
            pytest.skip(f"typed live views not in this libcaliper yet: {e}")
        raise
    finally:
        caliper.remove("__probe__")


def unpack_lut(lut: np.ndarray) -> np.ndarray:
    """uint32[256] (R | G<<8 | B<<16 | A<<24) -> uint8[256, 4]."""
    lut = lut.astype(np.uint32)
    return np.stack([(lut >> s) & 0xFF for s in (0, 8, 16, 24)], -1).astype(np.uint8)


def reference_heatmap(v: np.ndarray, cmap: str, vmin: float, vmax: float) -> np.ndarray:
    """CPU reference, the exact rule of src/host/tensor_bridge.cpp map_f32_to_rgba8:
    t = clamp((v - vmin) / (vmax - vmin), 0, 1) in f32; idx = (int)(t*255 + 0.5);
    NaN -> 0; dst = lut[idx] unpacked little-endian."""
    from author_gpu import GPU

    v = np.asarray(v, dtype=np.float32)
    lo, hi = np.float32(vmin), np.float32(vmax)
    denom = np.float32(hi - lo)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (v - lo) / denom if denom != 0 else np.zeros_like(v)
    t = np.clip(t, np.float32(0), np.float32(1)).astype(np.float32)
    nan = np.isnan(t)
    t = np.where(nan, np.float32(0), t)
    idx = (t * np.float32(255.0) + np.float32(0.5)).astype(np.int32)
    idx = np.where(nan, 0, np.clip(idx, 0, 255))
    if GPU == "cuda":
        from caliper._colors_gen import COLORMAP_LUTS

        lut = np.asarray(COLORMAP_LUTS[cmap], dtype=np.uint32)
    else:
        lut = caliper.colormap_lut(cmap)
    return unpack_lut(lut)[idx]
