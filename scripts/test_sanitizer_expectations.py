"""Tests for scripts/sanitizer_expectations.py."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sanitizer_expectations as se  # noqa: E402

EXPECTATIONS = """# comment
tsan       app_hidden  tests/test_api.cpp:1915   restart returns 409
asan,tsan  big_suite   tests/test_net_ws.cpp:1049  time bound
"""

JUNIT = """<?xml version="1.0"?>
<testsuite tests="5">
  <testcase name="app_hidden" status="fail"><failure message="Failed"/>
    <system-out>../tests/test_api.cpp:1915: FATAL ERROR: REQUIRE( restart.status == 200 ) is NOT correct!
</system-out></testcase>
  <testcase name="big_suite" status="fail"><failure message="Failed"/>
    <system-out>../tests/test_net_ws.cpp:1049: FATAL ERROR: REQUIRE( reset ) is NOT correct!
../tests/test_net_hub.cpp:77: ERROR: CHECK( x ) is NOT correct!
</system-out></testcase>
  <testcase name="other" status="fail"><failure message="Failed"/><system-out>broke</system-out></testcase>
  <testcase name="good" status="run"><system-out>fine</system-out></testcase>
</testsuite>
"""


class SanitizerExpectationsTest(unittest.TestCase):
    def run_judge(self, sanitizer: str, junit: str):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "e.txt").write_text(EXPECTATIONS, encoding="utf-8")
            Path(tmp, "j.xml").write_text(junit, encoding="utf-8")
            entries = se.read_expectations(Path(tmp, "e.txt"), sanitizer)
            return se.judge(se.read_results(Path(tmp, "j.xml"))[1], entries)

    def test_only_listed_failures_at_listed_locations_are_accepted(self):
        accepted, rejected = self.run_judge("tsan", JUNIT)
        self.assertEqual([t for t, _ in accepted], ["app_hidden"])
        self.assertEqual({t for t, _ in rejected}, {"big_suite", "other"})
        self.assertIn("tests/test_net_hub.cpp:77", dict(rejected)["big_suite"])

    def test_an_entry_applies_only_to_its_sanitizers(self):
        _, rejected = self.run_judge("asan", JUNIT)
        self.assertIn("app_hidden", dict(rejected))

    def test_a_crash_of_a_listed_test_fails(self):
        junit = JUNIT.replace('<testcase name="app_hidden" status="fail"><failure message="Failed"/>',
                              '<testcase name="app_hidden" status="fail"><failure message="Subprocess aborted"/>')
        _, rejected = self.run_judge("tsan", junit)
        self.assertIn("Subprocess aborted", dict(rejected)["app_hidden"])


if __name__ == "__main__":
    unittest.main()
