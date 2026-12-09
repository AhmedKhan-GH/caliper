"""Tests for scripts/sanitizer_expectations.py."""
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sanitizer_expectations as se  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTATIONS = """# comment
tsan | app_hidden | tests/test_api.cpp:1915 | api: hidden app restart | 409 == 200 | restart returns 409
asan,tsan | big_suite | tests/test_net_ws.cpp:1049 | net/ws: read budget | REQUIRE( reset ) | time bound
tsan | bp_session | tests/test_blueprint_instrument_session.cpp:45 | a demo update preserves the local piece version and the hash pin of a saved copy | piece.update: piece.ui_check_timeout | timeout on slow runner
"""

JUNIT = """<?xml version="1.0"?>
<testsuite tests="4">
  <testcase name="app_hidden" status="fail"><failure message="Failed"/>
    <system-out>===============================================================================
/work/tests/test_api.cpp:1791:
TEST CASE:  api: hidden app restart

../tests/test_api.cpp:1915: FATAL ERROR: REQUIRE( restart.status == 200 ) is NOT correct!
  values: REQUIRE( 409 == 200 )
</system-out></testcase>
  <testcase name="big_suite" status="fail"><failure message="Failed"/>
    <system-out>===============================================================================
../tests/test_net_ws.cpp:1091:
TEST CASE:  net/ws: read budget

../tests/test_net_ws.cpp:1049: FATAL ERROR: REQUIRE( reset ) is NOT correct!
  values: REQUIRE( false )
../tests/test_net_hub.cpp:77: ERROR: CHECK( x ) is NOT correct!
  values: CHECK( false )
</system-out></testcase>
  <testcase name="other" status="fail"><failure message="Failed"/><system-out>broke</system-out></testcase>
  <testcase name="good" status="run"><system-out>fine</system-out></testcase>
</testsuite>
"""

GPU_PASS_JUNIT = """<?xml version="1.0"?>
<testsuite tests="5">
  <testcase name="caliper_gfx_tests" status="run"><system-out>gfx ok</system-out></testcase>
  <testcase name="caliper_shader_tests" status="run"><system-out>4 libraries, 4 compute pipelines, 0 render pipelines</system-out></testcase>
  <testcase name="caliper_blueprint_runtime_gpu" status="run"><system-out>[embed] renderer: metal
all passed</system-out></testcase>
  <testcase name="caliper_blueprint_runtime_gpu_gallery" status="run"><system-out>[embed] renderer: metal</system-out></testcase>
  <testcase name="caliper_blueprint_runtime_gpu_exemplars" status="run"><system-out>[embed] renderer: metal</system-out></testcase>
</testsuite>
"""

DELIBERATE_CRASH_REPORT = """=================================================================
==28524==ERROR: AddressSanitizer: SEGV on unknown address 0x000000000000 (pc 0x00010467097c bp 0x00016b88c270 sp 0x00016b88bb00 T0)
==28524==The signal is caused by a READ memory access.
==28524==Hint: address points to the zero page.
    #0 0x00010467097c in DOCTEST_ANON_FUNC_37() test_crash_guard.cpp:535
    #1 0x00010459842c in doctest::Context::run() doctest.h:7007
SUMMARY: AddressSanitizer: SEGV test_crash_guard.cpp:535 in DOCTEST_ANON_FUNC_37()
==28524==ABORTING
"""

LUAU_MULTI_UB_REPORT = """/work/cmake-build-asan/_deps/luau-src/VM/src/lgc.cpp:1421:38: runtime error: -1.84467e+19 is outside the range of representable values of type 'long long'
    #0 0x105992200 in luaC_step(lua_State*, bool) lgc.cpp:1477
    #5 0x104cc1000 in caliper_ui::UiVm::tick() ui_vm.cpp:2052
SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior /work/cmake-build-asan/_deps/luau-src/VM/src/lgc.cpp:1421:38
/work/cmake-build-asan/_deps/luau-src/VM/src/lgc.cpp:1423:54: runtime error: signed integer overflow: -9223372036854775808 + -1 cannot be represented in type 'long long'
    #0 0x105992210 in luaC_step(lua_State*, bool) lgc.cpp:1477
    #5 0x104cc1000 in caliper_ui::UiVm::tick() ui_vm.cpp:2052
SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior /work/cmake-build-asan/_deps/luau-src/VM/src/lgc.cpp:1423:54
"""

STB_UB_REPORT = """/work/src/builder/loaders/../../../third_party/stb/stb_image_write.h:1263:14: runtime error: left shift of negative value -128
    #0 0x105001100 in stbiw__jpg_writeBits(stbi__write_context*, int*, int*, unsigned short const*) stb_image_write.h:1263
    #2 0x104002200 in DOCTEST_ANON_FUNC_12() test_image_wav.cpp:102
SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior /work/src/builder/loaders/../../../third_party/stb/stb_image_write.h:1263:14
"""


class SanitizerExpectationsTest(unittest.TestCase):
    def run_judge(self, sanitizer: str, junit: str):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "e.txt").write_text(EXPECTATIONS, encoding="utf-8")
            Path(tmp, "j.xml").write_text(junit, encoding="utf-8")
            entries = se.read_expectations(Path(tmp, "e.txt"), sanitizer)
            _, _, _, failures, _ = se.read_results(Path(tmp, "j.xml"))
            return se.judge(failures, entries)

    def test_only_listed_failures_at_listed_locations_are_accepted(self):
        accepted, rejected = self.run_judge("tsan", JUNIT)
        self.assertEqual([t for t, _ in accepted], ["app_hidden"])
        self.assertEqual({t for t, _ in rejected}, {"big_suite", "other"})
        self.assertIn("tests/test_net_hub.cpp:77", dict(rejected)["big_suite"])

    def test_an_entry_applies_only_to_its_sanitizers(self):
        _, rejected = self.run_judge("asan", JUNIT)
        self.assertIn("app_hidden", dict(rejected))

    def test_a_crash_of_a_listed_test_fails(self):
        junit = JUNIT.replace(
            '<testcase name="app_hidden" status="fail"><failure message="Failed"/>',
            '<testcase name="app_hidden" status="fail"><failure message="Subprocess aborted"/>',
        )
        _, rejected = self.run_judge("tsan", junit)
        self.assertIn("Subprocess aborted", dict(rejected)["app_hidden"])

    def test_shared_helper_assertion_requires_case_diagnostic_and_no_exception(self):
        good_junit = """<?xml version="1.0"?>
<testsuite tests="1">
  <testcase name="bp_session" status="fail"><failure message="Failed"/>
    <system-out>===============================================================================
/work/tests/test_blueprint_instrument_session.cpp:195:
TEST CASE:  a demo update preserves the local piece version and the hash pin of a saved copy

/work/tests/test_blueprint_instrument_session.cpp:45: FATAL ERROR: REQUIRE( r.ok ) is NOT correct!
  values: REQUIRE( false )
  logged: piece.update: piece.ui_check_timeout at args.piece.ui.luau: UI piece static type check exceeded time limit.
</system-out></testcase>
</testsuite>
"""
        accepted, rejected = self.run_judge("tsan", good_junit)
        self.assertEqual([t for t, _ in accepted], ["bp_session"])
        self.assertEqual(rejected, [])

        wrong_diag = good_junit.replace("piece.ui_check_timeout", "piece.invalid_schema")
        accepted, rejected = self.run_judge("tsan", wrong_diag)
        self.assertEqual(accepted, [])
        self.assertIn("bp_session", dict(rejected))

        wrong_case = good_junit.replace(
            "a demo update preserves the local piece version and the hash pin of a saved copy",
            "instrument.save writes what the loader lists, validates and reads back",
        )
        accepted, rejected = self.run_judge("tsan", wrong_case)
        self.assertEqual(accepted, [])
        self.assertIn("bp_session", dict(rejected))

        with_exception = good_junit.replace(
            "</system-out>",
            '/work/tests/test_blueprint_instrument_session.cpp:230: FATAL ERROR: REQUIRE( x ) THREW exception: "unknown exception"\n</system-out>',
        )
        accepted, rejected = self.run_judge("tsan", with_exception)
        self.assertEqual(accepted, [])
        self.assertIn("THREW exception:", dict(rejected)["bp_session"])

    def test_repo_expectations_file_parses_cleanly_without_obsolete_entries(self):
        repo_exp = REPO_ROOT / "tools" / "sanitizer-expectations.txt"
        asan_entries = se.read_expectations(repo_exp, "asan")
        tsan_entries = se.read_expectations(repo_exp, "tsan")
        self.assertTrue(asan_entries)
        self.assertTrue(tsan_entries)
        all_tests = {e.test for e in asan_entries + tsan_entries}
        self.assertNotIn("caliper_app_session_hidden", all_tests)
        self.assertNotIn("caliper_blueprint_instrument_session", all_tests)

    def test_all_skipped_junit_fails(self):
        for skipped_junit in (
            '<?xml version="1.0"?><testsuite tests="2"><testcase name="a" status="notrun"/><testcase name="b" status="notrun"/></testsuite>',
            '<?xml version="1.0"?><testsuite tests="1"><testcase name="a" status="run"><skipped message="no gpu"/></testcase></testsuite>',
        ):
            with tempfile.TemporaryDirectory() as tmp:
                e_path = Path(tmp, "e.txt")
                j_path = Path(tmp, "j.xml")
                e_path.write_text(EXPECTATIONS, encoding="utf-8")
                j_path.write_text(skipped_junit, encoding="utf-8")
                buf = io.StringIO()
                with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}), redirect_stdout(buf):
                    rc = se.main(["asan", str(e_path), str(j_path)])
                self.assertEqual(rc, 1)

    def test_require_gpu_enforces_suites_and_metal_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            e_path = Path(tmp, "e.txt")
            j_path = Path(tmp, "j.xml")
            e_path.write_text(EXPECTATIONS, encoding="utf-8")
            j_path.write_text(GPU_PASS_JUNIT, encoding="utf-8")
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = se.main(["asan", str(e_path), str(j_path), "--require-gpu"])
                self.assertEqual(rc, 0)

                skipped_one = GPU_PASS_JUNIT.replace(
                    '<testcase name="caliper_gfx_tests" status="run">',
                    '<testcase name="caliper_gfx_tests" status="notrun">',
                )
                j_path.write_text(skipped_one, encoding="utf-8")
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(se.main(["asan", str(e_path), str(j_path), "--require-gpu"]), 1)

                no_metal_marker = GPU_PASS_JUNIT.replace("[embed] renderer: metal", "[embed] renderer: none")
                j_path.write_text(no_metal_marker, encoding="utf-8")
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(se.main(["asan", str(e_path), str(j_path), "--require-gpu"]), 1)

                no_metal_device = GPU_PASS_JUNIT.replace("gfx ok", "SKIP: no Metal device")
                j_path.write_text(no_metal_device, encoding="utf-8")
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(se.main(["asan", str(e_path), str(j_path), "--require-gpu"]), 1)

    def test_reports_dir_allows_known_signals_and_ub_and_rejects_unexpected(self):
        green_junit = '<?xml version="1.0"?><testsuite tests="1"><testcase name="good" status="run"><system-out>ok</system-out></testcase></testsuite>'
        with tempfile.TemporaryDirectory() as tmp:
            e_path = Path(tmp, "e.txt")
            j_path = Path(tmp, "j.xml")
            s_path = Path(tmp, "summary.md")
            r_dir = Path(tmp, "reports")
            r_dir.mkdir()
            e_path.write_text(EXPECTATIONS, encoding="utf-8")
            j_path.write_text(green_junit, encoding="utf-8")
            (r_dir / "asan.100").write_text(DELIBERATE_CRASH_REPORT, encoding="utf-8")
            (r_dir / "asan.101").write_text(LUAU_MULTI_UB_REPORT, encoding="utf-8")
            (r_dir / "asan.102").write_text(STB_UB_REPORT, encoding="utf-8")

            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(s_path)}):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = se.main(["asan", str(e_path), str(j_path), "--reports-dir", str(r_dir)])
                self.assertEqual(rc, 0)
                summary_text = s_path.read_text(encoding="utf-8")
                self.assertIn("#### Deliberate Crash-Guard Signals", summary_text)
                self.assertIn("#### Known Third-Party UBSan Findings", summary_text)
                out = buf.getvalue()
                self.assertEqual(out.count("::warning title=Known third-party UBSan finding::"), 3)

                # Unexpected child ASan heap-use-after-free fails even with green JUnit.
                (r_dir / "asan.103").write_text(
                    "==103==ERROR: AddressSanitizer: heap-use-after-free on address 0x1234\n"
                    "    #0 0x100 in foo src/host/app.cpp:42\n",
                    encoding="utf-8",
                )
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(se.main(["asan", str(e_path), str(j_path), "--reports-dir", str(r_dir)]), 1)
                (r_dir / "asan.103").unlink()

                # Unexpected Caliper UBSan report fails even with green JUnit.
                (r_dir / "asan.104").write_text(
                    "/work/src/host/ui_piece/ui_vm.cpp:42:9: runtime error: signed integer overflow: 1 + 2\n"
                    "    #0 0x100 in caliper_ui::UiVm::tick() ui_vm.cpp:42\n",
                    encoding="utf-8",
                )
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(se.main(["asan", str(e_path), str(j_path), "--reports-dir", str(r_dir)]), 1)
                (r_dir / "asan.104").unlink()

                # Any TSan warning fails under tsan even with green JUnit.
                t_dir = Path(tmp, "tsan-reports")
                t_dir.mkdir()
                (t_dir / "tsan.200").write_text(
                    "WARNING: ThreadSanitizer: data race (pid=200)\n"
                    "    #0 0x100 in worker src/host/app.cpp:10\n",
                    encoding="utf-8",
                )
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(se.main(["tsan", str(e_path), str(j_path), "--reports-dir", str(t_dir)]), 1)

    def test_classify_paths(self):
        self.assertFalse(
            se.classify_paths(
                [
                    "docs/development/ci.md",
                    "site/index.html",
                    "design/plan.md",
                    "roadmap/m1.yml",
                    "candidates/c1.yml",
                    "mkdocs.yml",
                    "README.md",
                    ".github/workflows/pages.yml",
                ]
            )
        )
        for native_path in (
            "src/host/app.cpp",
            "scripts/sanitizer_expectations.py",
            "CMakeLists.txt",
            "tools/sanitize.sh",
            ".github/workflows/sanitizers.yml",
        ):
            self.assertTrue(se.classify_paths(["docs/development/ci.md", native_path]))

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = se.main(["--classify-paths", "docs/development/ci.md", "README.md"])
        self.assertEqual(rc, 0)
        self.assertEqual(buf.getvalue().strip(), "native=false")

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = se.main(["--classify-paths", "docs/development/ci.md", "src/main.cpp"])
        self.assertEqual(rc, 0)
        self.assertEqual(buf.getvalue().strip(), "native=true")


if __name__ == "__main__":
    unittest.main()
