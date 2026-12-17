"""Test-only Metal event gate for calls that must not wait for MPS work."""
import ctypes
import subprocess
import tempfile
import threading
from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="session")
def mps_hold():
    """Run a call on the held stream and release it after its return event."""
    torch_dir = Path(torch.__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="caliper-test-mps-hold-") as build:
        library = Path(build) / "mps_hold.dylib"
        command = ["xcrun", "clang++", "-std=c++20", "-dynamiclib", "-fobjc-arc", "-fblocks",
                   str(Path(__file__).with_suffix(".mm")), "-o", str(library),
                   "-I", str(torch_dir / "include"), "-L", str(torch_dir / "lib"),
                   "-ltorch_cpu", "-lc10", "-Wl,-rpath," + str(torch_dir / "lib"),
                   "-framework", "Foundation", "-framework", "Metal",
                   "-framework", "MetalPerformanceShaders", "-framework", "MetalPerformanceShadersGraph"]
        compiled = subprocess.run(command, check=False, capture_output=True, text=True)
        assert compiled.returncode == 0, compiled.stdout + compiled.stderr
        native = ctypes.CDLL(str(library))  # CDLL releases the GIL for native waits.
        create = native.caliper_test_mps_hold_create
        create.argtypes, create.restype = [], ctypes.c_void_p
        release = native.caliper_test_mps_hold_release
        release.argtypes, release.restype = [ctypes.c_void_p], None
        destroy = native.caliper_test_mps_hold_destroy
        destroy.argtypes, destroy.restype = [ctypes.c_void_p], ctypes.c_bool
        error = native.caliper_test_mps_hold_error
        error.argtypes, error.restype = [], ctypes.c_char_p

        def run(call):
            ready, returned = threading.Event(), threading.Event()
            outcome = {}

            def target():
                try:
                    handle = create()
                    assert handle, error().decode()
                    outcome["handle"] = handle
                    marker = torch.mps.Event()
                    outcome["marker"] = marker
                    marker.record()
                    assert not marker.query(), "the MPS marker passed the closed gate"
                    ready.set()
                    outcome["result"] = call()
                    assert not marker.query(), "the call returned after the MPS gate opened"
                except BaseException as exc:  # noqa: BLE001 - the controller raises it after cleanup
                    outcome["error"] = exc
                finally:
                    ready.set()
                    returned.set()

            worker = threading.Thread(target=target, name="caliper.test-mps-call")
            worker.start()
            try:
                ready.wait()
                returned.wait()
            finally:
                # This controller can release the native gate even if the call blocks.
                # A synchronous regression waits with the repository's long-test notice.
                # Interrupting that wait also releases the gate before the join.
                ready.wait()
                handle = outcome.get("handle")
                if handle is not None:
                    release(handle)
                worker.join()
                if handle is not None:
                    assert destroy(handle), error().decode()
            if "error" in outcome:
                raise outcome["error"]
            assert outcome["marker"].query(), "the released MPS marker did not complete"
            return outcome["result"]

        yield run
