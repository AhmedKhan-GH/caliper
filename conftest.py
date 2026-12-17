"""Nonfatal progress reports for all pytest suites."""

import faulthandler
import os
import sys
import threading
import traceback

import pytest

# Rust libtest, library/test/src/time.rs, TEST_WARN_TIMEOUT_S.
# Only the notice depends on the clock. The test still waits for its event.
_NOTICE_SECONDS = 60


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item):
    # Keep the original stderr open while pytest captures the test output.
    with os.fdopen(os.dup(2), "wb", buffering=0) as output:
        def report():
            # The Python notice ran, so the C watchdog stays quiet.
            faulthandler.cancel_dump_traceback_later()
            output.write(f"\nTest {item.nodeid} is still active.\n".encode())
            faulthandler.dump_traceback(file=output, all_threads=True)
            # A cleanup that waits after a failed check runs while that failure is handled.
            for ident, exc in sys._current_exceptions().items():
                if exc is not None:
                    output.write(f"\nThread 0x{ident:016x} handles this exception:\n".encode())
                    output.write("".join(traceback.format_exception(exc)).encode())

        notice = threading.Timer(_NOTICE_SECONDS, report)
        notice.daemon = True
        notice.start()
        # The faulthandler watchdog is a C thread and needs no GIL, so it reports a test that
        # holds the GIL. It fires one second after the Python notice, which cancels it when the GIL is free.
        faulthandler.dump_traceback_later(_NOTICE_SECONDS + 1, file=output)
        try:
            return (yield)
        finally:
            faulthandler.cancel_dump_traceback_later()
            notice.cancel()
            notice.join()
