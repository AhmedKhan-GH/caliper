"""Tests for scripts/ctest_summary.py."""
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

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

JUNIT_REASONS = """<?xml version="1.0"?>
<testsuite name="(empty)" tests="5">
  <testcase name="doctest_gpu" status="notrun"><skipped message="SKIP_RETURN_CODE=77"/>
    <system-out>[doctest] doctest version is "2.4.11"
TEST CASE: draw runtime skipped frame counter
[doctest] test cases: 12 | 12 passed | 0 failed | 0 skipped
[caliper-tests] skipped 12 of 12 test cases: 12 no GPU, 0 not applicable -> exit 77 (ctest: Skipped)
</system-out></testcase>
  <testcase name="cmake_probe" status="notrun"><skipped message="SKIP_REGULAR_EXPRESSION"/>
    <system-out>-- Building probe
--   headless run skipped: no GPU (100% skipped)
</system-out></testcase>
  <testcase name="caliper_embed_install" status="notrun"><skipped message="SKIP_RETURN_CODE=77"/>
    <system-out>-- The CXX compiler identification is MSVC 19.52.37025.0
-- Detecting CXX compiler ABI info - skipped
-- Check for working CXX compiler: C:/VC/Tools/MSVC/bin/Hostx64/x64/cl.exe - skipped
-- Detecting CXX compile features - skipped
-- Configuring done (0.4s)
-- embed install proof: OK up to the build; headless run skipped: no GPU
</system-out></testcase>
  <testcase name="skip_prefix" status="notrun"><skipped message="SKIP_RETURN_CODE=77"/>
    <system-out>SKIP: PyTorch MPS is unavailable on this machine
</system-out></testcase>
  <testcase name="ok_case" status="run"><system-out>ok</system-out></testcase>
</testsuite>
"""

JUNIT_ALL_PASSED = """<?xml version="1.0"?>
<testsuite name="(empty)" tests="2">
  <testcase name="a" status="run"><system-out>ok</system-out></testcase>
  <testcase name="b" status="run"><system-out>ok</system-out></testcase>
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

    def test_reason_skips_doctest_summary_strips_cmake_prefix_and_handles_skip_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "reasons.xml").write_text(JUNIT_REASONS, encoding="utf-8")
            results = ctest_summary.read_results(Path(tmp))
        self.assertEqual(
            results["doctest_gpu"],
            ("not run", "[caliper-tests] skipped 12 of 12 test cases: 12 no GPU, 0 not applicable -> exit 77 (ctest: Skipped)"),
        )
        self.assertEqual(results["cmake_probe"], ("not run", "headless run skipped: no GPU (100% skipped)"))
        self.assertEqual(
            results["caliper_embed_install"],
            ("not run", "embed install proof: OK up to the build; headless run skipped: no GPU"),
        )
        self.assertEqual(results["skip_prefix"], ("not run", "SKIP: PyTorch MPS is unavailable on this machine"))
        self.assertEqual(results["ok_case"], ("passed", ""))

    def test_main_writes_stdout_summary_file_and_per_test_notice(self):
        with tempfile.TemporaryDirectory() as tmp:
            junit_dir = Path(tmp) / "junit"
            junit_dir.mkdir()
            (junit_dir / "reasons.xml").write_text(JUNIT_REASONS, encoding="utf-8")
            summary_file = Path(tmp) / "step_summary.md"
            buf = io.StringIO()
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary_file)}):
                with redirect_stdout(buf):
                    rc = ctest_summary.main(["ctest_summary.py", str(junit_dir)])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            summary_text = summary_file.read_text(encoding="utf-8")
            self.assertIn("#### Tests Not Run", out)
            self.assertIn("#### Tests Not Run", summary_text)
            self.assertIn("| doctest_gpu | [caliper-tests] skipped 12 of 12 test cases:", out)
            self.assertIn("| cmake_probe | headless run skipped: no GPU (100% skipped) |", summary_text)
            self.assertIn(
                "| caliper_embed_install | embed install proof: OK up to the build; headless run skipped: no GPU |",
                summary_text,
            )
            expected_notice = (
                "::notice title=Tests not run on this runner::"
                "4 of 5 CTest tests did not run on this runner and are not counted as passed:"
                "%0A- caliper_embed_install: embed install proof: OK up to the build; headless run skipped: no GPU"
                "%0A- cmake_probe: headless run skipped: no GPU (100%25 skipped)"
                "%0A- doctest_gpu: [caliper-tests] skipped 12 of 12 test cases: 12 no GPU, 0 not applicable -> exit 77 (ctest: Skipped)"
                "%0A- skip_prefix: SKIP: PyTorch MPS is unavailable on this machine"
            )
            self.assertIn(expected_notice, out)

    def test_main_emits_zero_not_run_notice_when_all_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            junit_dir = Path(tmp) / "junit"
            junit_dir.mkdir()
            (junit_dir / "ok.xml").write_text(JUNIT_ALL_PASSED, encoding="utf-8")
            buf = io.StringIO()
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GITHUB_STEP_SUMMARY", None)
                with redirect_stdout(buf):
                    rc = ctest_summary.main(["ctest_summary.py", str(junit_dir)])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("| Passed | 2 |", out)
            self.assertIn(
                "::notice title=Tests not run on this runner::"
                "0 of 2 CTest tests did not run on this runner and are not counted as passed.",
                out,
            )


if __name__ == "__main__":
    unittest.main()
