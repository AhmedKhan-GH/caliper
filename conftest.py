"""Nonfatal progress reports for all pytest suites."""

import faulthandler
import os
import threading

import pytest

# Rust libtest, library/test/src/time.rs, TEST_WARN_TIMEOUT_S.
# Only the notice depends on the clock. The test still waits for its event.
_NOTICE_SECONDS = 60


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item):
    # Keep the original stderr open while pytest captures the test output.
    with os.fdopen(os.dup(2), "wb", buffering=0) as output:
        def report():
            output.write(f"\nTest {item.nodeid} is still active.\n".encode())
            faulthandler.dump_traceback(file=output, all_threads=True)

        notice = threading.Timer(_NOTICE_SECONDS, report)
        notice.daemon = True
        notice.start()
        try:
            return (yield)
        finally:
            notice.cancel()
            notice.join()
