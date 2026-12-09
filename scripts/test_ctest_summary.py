"""Tests for scripts/ctest_summary.py."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ctest_summary  # noqa: E402

JUNIT = """<?xml version="1.0"?>
<testsuite name="(empty)" tests="4">
  <testcase name="good" status="run"><system-out>fine</system-out></testcase>
  <testcase name="bad" status="fail"><failure message="Failed"/><system-out>broke</system-out></testcase>
  <testcase name="gpu_case" status="notrun"><skipped message="SKIP_RETURN_CODE=77"/>
    <system-out>gpu_case skipped: this machine has no Metal device
</system-out></testcase>
  <testcase name="off" status="disabled"><system-out>Disabled</system-out></testcase>
</testsuite>
"""


class CtestSummaryTest(unittest.TestCase):
    def test_skipped_and_disabled_tests_are_not_passed(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.xml").write_text(JUNIT, encoding="utf-8")
            results = ctest_summary.read_results(Path(tmp))
        self.assertEqual(results["good"][0], "passed")
        self.assertEqual(results["bad"][0], "failed")
        self.assertEqual(results["gpu_case"], ("not run", "gpu_case skipped: this machine has no Metal device"))
        self.assertEqual(results["off"], ("not run", "disabled in CTest"))
        text = ctest_summary.render(results)
        self.assertIn("| Passed | 1 |", text)
        self.assertIn("| NOT RUN ON THIS RUNNER | 2 |", text)


if __name__ == "__main__":
    unittest.main()
