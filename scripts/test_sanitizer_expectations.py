"""Tests for scripts/sanitizer_expectations.py."""
import io
import os
import re
import shutil
import subprocess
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
app_hidden | api: hidden app restart | 409 == 200 | restart returns 409
big_suite | net/ws: read budget | REQUIRE( reset ) | time bound
bp_session | a demo update preserves the local piece version and the hash pin of a saved copy | piece.update: piece.ui_type_error | type check failed in fixture
"""

JUNIT = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="(empty)" tests="4" failures="3" disabled="0" skipped="0" hostname="" time="12.5" timestamp="2026-12-09T00:00:00">
  <testcase name="app_hidden" classname="app_hidden" time="3.1" status="fail">
    <failure message="Failed"/>
    <properties>
      <property name="cmake_labels" value="api;cli"/>
    </properties>
    <system-out>[doctest] doctest version is "2.4.11"
[doctest] run with "--help" for options
===============================================================================
/work/tests/test_api.cpp:1791:
TEST CASE:  api: hidden app restart

../tests/test_api.cpp:1915: FATAL ERROR: REQUIRE( restart.status == 200 ) is NOT correct!
  values: REQUIRE( 409 == 200 )

===============================================================================
[doctest] test cases:   1 |   0 passed | 1 failed | 498 skipped
[doctest] assertions: 201 | 200 passed | 1 failed |
[doctest] Status: FAILURE!
</system-out>
  </testcase>
  <testcase name="big_suite" classname="big_suite" time="5.4" status="fail">
    <failure message="Failed"/>
    <properties>
      <property name="cmake_labels" value="net"/>
    </properties>
    <system-out>[doctest] doctest version is "2.4.11"
[doctest] run with "--help" for options
===============================================================================
../tests/test_net_ws.cpp:1091:
TEST CASE:  net/ws: read budget

../tests/test_net_ws.cpp:1049: FATAL ERROR: REQUIRE( reset ) is NOT correct!
  values: REQUIRE( false )
../tests/test_net_hub.cpp:77: ERROR: CHECK( x ) is NOT correct!
  values: CHECK( false )

===============================================================================
[doctest] test cases:  1 |  0 passed | 1 failed | 0 skipped
[doctest] assertions: 12 | 10 passed | 2 failed |
[doctest] Status: FAILURE!
</system-out>
  </testcase>
  <testcase name="other" classname="other" time="1.0" status="fail">
    <failure message="Failed"/>
    <properties/>
    <system-out>broke</system-out>
  </testcase>
  <testcase name="good" classname="good" time="3.0" status="run">
    <properties/>
    <system-out>[doctest] doctest version is "2.4.11"
[doctest] run with "--help" for options
===============================================================================
[doctest] test cases:  4 |  4 passed | 0 failed | 0 skipped
[doctest] assertions: 20 | 20 passed | 0 failed |
[doctest] Status: SUCCESS!
</system-out>
  </testcase>
</testsuite>
"""

GPU_PASS_JUNIT = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="(empty)" tests="5" failures="0" disabled="0" skipped="0" hostname="" time="15.0" timestamp="2026-12-09T00:00:00">
  <testcase name="caliper_gfx_tests" classname="caliper_gfx_tests" time="3.7" status="run">
    <properties>
      <property name="cmake_labels" value="gfx"/>
    </properties>
    <system-out>[doctest] doctest version is "2.4.11"
[doctest] run with "--help" for options
[gfx] renderer: metal
gfx ok
===============================================================================
[doctest] test cases: 10 | 10 passed | 0 failed | 0 skipped
[doctest] assertions: 90 | 90 passed | 0 failed |
[doctest] Status: SUCCESS!
</system-out>
  </testcase>
  <testcase name="caliper_shader_tests" classname="caliper_shader_tests" time="0.1" status="run">
    <properties>
      <property name="cmake_labels" value="gfx"/>
    </properties>
    <system-out>[doctest] doctest version is "2.4.11"
[doctest] run with "--help" for options
4 libraries, 4 compute pipelines, 0 render pipelines
===============================================================================
[doctest] test cases:  2 |  2 passed | 0 failed | 0 skipped
[doctest] assertions: 76 | 76 passed | 0 failed |
[doctest] Status: SUCCESS!
</system-out>
  </testcase>
  <testcase name="caliper_blueprint_runtime_gpu" classname="caliper_blueprint_runtime_gpu" time="4.2" status="run">
    <properties>
      <property name="cmake_labels" value="blueprint_runtime"/>
    </properties>
    <system-out>[doctest] doctest version is "2.4.11"
[doctest] run with "--help" for options
[embed] renderer: metal
[blueprint] renderer: metal
all passed
===============================================================================
[doctest] test cases: 12 | 12 passed | 0 failed | 0 skipped
[doctest] assertions: 80 | 80 passed | 0 failed |
[doctest] Status: SUCCESS!
</system-out>
  </testcase>
  <testcase name="caliper_blueprint_runtime_gpu_gallery" classname="caliper_blueprint_runtime_gpu_gallery" time="3.5" status="run">
    <properties>
      <property name="cmake_labels" value="blueprint_runtime"/>
    </properties>
    <system-out>[doctest] doctest version is "2.4.11"
[doctest] run with "--help" for options
[blueprint] renderer: metal
===============================================================================
[doctest] test cases:  8 |  8 passed | 0 failed | 0 skipped
[doctest] assertions: 40 | 40 passed | 0 failed |
[doctest] Status: SUCCESS!
</system-out>
  </testcase>
  <testcase name="caliper_blueprint_runtime_gpu_exemplars" classname="caliper_blueprint_runtime_gpu_exemplars" time="3.5" status="run">
    <properties>
      <property name="cmake_labels" value="blueprint_runtime"/>
    </properties>
    <system-out>[doctest] doctest version is "2.4.11"
[doctest] run with "--help" for options
[blueprint] renderer: metal
===============================================================================
[doctest] test cases:  6 |  6 passed | 0 failed | 0 skipped
[doctest] assertions: 30 | 30 passed | 0 failed |
[doctest] Status: SUCCESS!
</system-out>
  </testcase>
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

DELIBERATE_CRASH_REPORT_FULL_ARM64 = """=================================================================
==28766==ERROR: AddressSanitizer: SEGV on unknown address 0x000000000000 (pc 0x0001046970e0 bp 0x00016b9a2d50 sp 0x00016b9a2d50 T74)
==28766==The signal is caused by a READ memory access.
==28766==Hint: address points to the zero page.
    #0 0x0001046970e0 in DOCTEST_ANON_FUNC_39()::$_3::__invoke(void*, CaliperJobControl const*) test_crash_guard.cpp:561
    #1 0x0001052b9728 in thread_proxy thread.h:207

==28766==Register values:
 x[0] = 0x0000000000000000   x[1] = 0x000060f0000251d0   x[2] = 0x0000000000000003   x[3] = 0x0000000000001002
x[28] = 0x00000c0c0000ad2d     fp = 0x000000016b9a2d50     lr = 0x00000001052b972c     sp = 0x000000016b9a2d50
AddressSanitizer can not provide additional info.
SUMMARY: AddressSanitizer: SEGV test_crash_guard.cpp:561 in DOCTEST_ANON_FUNC_39()::$_3::__invoke(void*, CaliperJobControl const*)
Thread T74 created by T0 here:
    #0 0x00011c4d9b04 in pthread_create+0x5c (libclang_rt.asan_osx_dynamic.dylib:arm64e+0x35b04)
    #3 0x000104671790 in DOCTEST_ANON_FUNC_39() test_crash_guard.cpp:561

==28766==ABORTING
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
            # main passes an empty list under tsan, because the list applies to asan only.
            entries = se.read_expectations(Path(tmp, "e.txt")) if sanitizer == "asan" else []
            _, _, skipped_names, failures, outputs = se.read_results(Path(tmp, "j.xml"))
            return se.judge(sanitizer, failures, entries, outputs=outputs, skipped_names=skipped_names)

    @staticmethod
    def case_xml(source: str, name: str) -> str:
        start = source.index(f'  <testcase name="{name}"')
        return source[start : source.index("</testcase>\n", start) + len("</testcase>\n")]

    @staticmethod
    def suite_xml(*cases: str) -> str:
        return '<?xml version="1.0" encoding="UTF-8"?>\n<testsuite name="(empty)">\n' + "".join(cases) + "</testsuite>\n"

    def run_main(self, args: list[str], junit: str, reports: dict[str, str] | None = None):
        """Run main() on a JUnit text and return (exit code, stdout, job summary)."""
        with tempfile.TemporaryDirectory() as tmp:
            e_path, j_path, s_path = Path(tmp, "e.txt"), Path(tmp, "j.xml"), Path(tmp, "s.md")
            r_dir = Path(tmp, "reports")
            r_dir.mkdir()
            for fn, text in (reports or {}).items():
                (r_dir / fn).write_text(text, encoding="utf-8")
            e_path.write_text(EXPECTATIONS, encoding="utf-8")
            j_path.write_text(junit, encoding="utf-8")
            s_path.write_text("", encoding="utf-8")
            buf = io.StringIO()
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(s_path)}), redirect_stdout(buf):
                rc = se.main([args[0], str(e_path), str(j_path), "--reports-dir", str(r_dir), *args[1:]])
            return rc, buf.getvalue(), s_path.read_text(encoding="utf-8")

    def test_only_listed_failures_are_accepted_under_asan(self):
        accepted, annotated, rejected = self.run_judge("asan", JUNIT)
        self.assertEqual([t for t, _ in accepted], ["app_hidden"])
        self.assertEqual(annotated, [])
        self.assertEqual({t for t, _ in rejected}, {"big_suite", "other"})
        self.assertIn("tests/test_net_hub.cpp:77", dict(rejected)["big_suite"])

    def test_tsan_ignores_the_list_and_annotates_every_plain_failure(self):
        accepted, annotated, rejected = self.run_judge("tsan", JUNIT)
        self.assertEqual(accepted, [])
        self.assertEqual([t for t, _ in annotated], ["app_hidden", "big_suite"])
        self.assertEqual({t for t, _ in rejected}, {"other"})
        file, line, test_case, first = annotated[0][1][0]
        self.assertEqual((file, line, test_case), ("../tests/test_api.cpp", "1915", "api: hidden app restart"))
        self.assertIn("FATAL ERROR: REQUIRE( restart.status == 200 )", first)

    def test_a_crash_of_a_listed_test_fails(self):
        junit = JUNIT.replace(
            '<testcase name="app_hidden" classname="app_hidden" time="3.1" status="fail">\n    <failure message="Failed"/>',
            '<testcase name="app_hidden" classname="app_hidden" time="3.1" status="fail">\n    <failure message="Subprocess aborted"/>',
        )
        for sanitizer in ("asan", "tsan"):
            _, annotated, rejected = self.run_judge(sanitizer, junit)
            self.assertNotIn("app_hidden", dict(annotated))
            self.assertIn("Subprocess aborted", dict(rejected)["app_hidden"])

    def test_shared_helper_assertion_requires_case_diagnostic_and_no_exception(self):
        good_junit = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="(empty)" tests="1" failures="1" disabled="0" skipped="0" hostname="" time="2.0" timestamp="2026-12-09T00:00:00">
  <testcase name="bp_session" classname="bp_session" time="2.0" status="fail">
    <failure message="Failed"/>
    <properties/>
    <system-out>[doctest] doctest version is "2.4.11"
[doctest] run with "--help" for options
===============================================================================
/work/tests/test_blueprint_instrument_session.cpp:195:
TEST CASE:  a demo update preserves the local piece version and the hash pin of a saved copy

/work/tests/test_blueprint_instrument_session.cpp:45: FATAL ERROR: REQUIRE( r.ok ) is NOT correct!
  values: REQUIRE( false )
  logged: piece.update: piece.ui_type_error at args.piece.ui.luau: UI piece static type check failed.

===============================================================================
[doctest] test cases:  4 |  3 passed | 1 failed | 0 skipped
[doctest] assertions: 40 | 39 passed | 1 failed |
[doctest] Status: FAILURE!
</system-out>
  </testcase>
</testsuite>
"""
        accepted, _, rejected = self.run_judge("asan", good_junit)
        self.assertEqual([t for t, _ in accepted], ["bp_session"])
        self.assertEqual(rejected, [])

        wrong_diag = good_junit.replace("piece.ui_type_error", "piece.invalid_schema")
        accepted, _, rejected = self.run_judge("asan", wrong_diag)
        self.assertEqual(accepted, [])
        self.assertIn("bp_session", dict(rejected))

        wrong_case = good_junit.replace(
            "a demo update preserves the local piece version and the hash pin of a saved copy",
            "instrument.save writes what the loader lists, validates and reads back",
        )
        accepted, _, rejected = self.run_judge("asan", wrong_case)
        self.assertEqual(accepted, [])
        self.assertIn("bp_session", dict(rejected))

        with_exception = good_junit.replace(
            "\n===============================================================================\n[doctest] test cases:",
            '\n/work/tests/test_blueprint_instrument_session.cpp:230: FATAL ERROR: REQUIRE( x ) THREW exception: "unknown exception"\n===============================================================================\n[doctest] test cases:',
        )
        accepted, _, rejected = self.run_judge("asan", with_exception)
        self.assertEqual(accepted, [])
        self.assertIn("THREW exception:", dict(rejected)["bp_session"])

    def test_unprefixed_doctest_errors_count_mismatches_and_inline_passing_diagnostics_fail(self):
        default_footer = (
            "===============================================================================\n"
            "[doctest] test cases:   1 |   0 passed | 1 failed | 498 skipped\n"
            "[doctest] assertions: 201 | 200 passed | 1 failed |\n"
            "[doctest] Status: FAILURE!"
        )
        listed_base = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="(empty)" tests="1" failures="1" disabled="0" skipped="0" hostname="" time="4.0" timestamp="2026-12-09T00:00:00">
  <testcase name="app_hidden" classname="app_hidden" time="4.0" status="fail">
    <failure message="Failed"/>
    <properties>
      <property name="cmake_labels" value="api;cli"/>
    </properties>
    <system-out>[doctest] doctest version is "2.4.11"
[doctest] run with "--help" for options
===============================================================================
/work/tests/test_api.cpp:1791:
TEST CASE:  api: hidden app restart

../tests/test_api.cpp:1915: FATAL ERROR: REQUIRE( restart.status == 200 ) is NOT correct!
  values: REQUIRE( 409 == 200 )
EXTRA_LINE
FOOTER
</system-out>
  </testcase>
</testsuite>
"""
        crashed = listed_base.replace("EXTRA_LINE", "FATAL ERROR: test case CRASHED: SIGSEGV").replace(
            "FOOTER", default_footer
        )
        accepted, _, rejected = self.run_judge("asan", crashed)
        self.assertEqual(accepted, [])
        self.assertIn("app_hidden", dict(rejected))

        did_not_fail = listed_base.replace(
            "EXTRA_LINE",
            "ERROR: test case expected to fail did not fail as expected",
        ).replace("FOOTER", default_footer)
        accepted, _, rejected = self.run_judge("asan", did_not_fail)
        self.assertEqual(accepted, [])
        self.assertIn("un-prefixed doctest error", dict(rejected)["app_hidden"])

        extra_failed_case = listed_base.replace("EXTRA_LINE\n", "").replace(
            "FOOTER",
            "===============================================================================\n"
            "[doctest] test cases:  2 |  0 passed |  2 failed | 0 skipped\n"
            "[doctest] assertions: 10 |  9 passed |  1 failed |\n"
            "[doctest] Status: FAILURE!",
        )
        accepted, _, rejected = self.run_judge("asan", extra_failed_case)
        self.assertEqual(accepted, [])
        self.assertIn("failed test cases", dict(rejected)["app_hidden"])

        extra_failed_assertion = listed_base.replace("EXTRA_LINE\n", "").replace(
            "FOOTER",
            "===============================================================================\n"
            "[doctest] test cases:  1 |  0 passed |  1 failed | 0 skipped\n"
            "[doctest] assertions: 10 |  8 passed |  2 failed |\n"
            "[doctest] Status: FAILURE!",
        )
        accepted, _, rejected = self.run_judge("asan", extra_failed_assertion)
        self.assertEqual(accepted, [])
        self.assertIn("failed assertions", dict(rejected)["app_hidden"])

        passing_inline_ub = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="(empty)" tests="1" failures="0" disabled="0" skipped="0" hostname="" time="1.0" timestamp="2026-12-09T00:00:00">
  <testcase name="good" classname="good" time="1.0" status="run">
    <properties/>
    <system-out>ok
/work/src/foo.cpp:12:5: runtime error: signed integer overflow: 1 + 2
</system-out>
  </testcase>
</testsuite>
"""
        with tempfile.TemporaryDirectory() as tmp:
            e_path = Path(tmp, "e.txt")
            j_path = Path(tmp, "j.xml")
            e_path.write_text(EXPECTATIONS, encoding="utf-8")
            j_path.write_text(passing_inline_ub, encoding="utf-8")
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}), redirect_stdout(io.StringIO()):
                self.assertEqual(se.main(["asan", str(e_path), str(j_path)]), 1)

    def test_missing_or_partial_doctest_footer_is_rejected(self):
        base_template = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="(empty)" tests="1" failures="1" disabled="0" skipped="0" hostname="" time="4.0" timestamp="2026-12-09T00:00:00">
  <testcase name="app_hidden" classname="app_hidden" time="4.0" status="fail">
    <failure message="Failed"/>
    <properties>
      <property name="cmake_labels" value="api;cli"/>
    </properties>
    <system-out>[doctest] doctest version is "2.4.11"
[doctest] run with "--help" for options
===============================================================================
/work/tests/test_api.cpp:1791:
TEST CASE:  api: hidden app restart

../tests/test_api.cpp:1915: FATAL ERROR: REQUIRE( restart.status == 200 ) is NOT correct!
  values: REQUIRE( 409 == 200 )
FOOTER</system-out>
  </testcase>
</testsuite>
"""
        incomplete_footers = (
            "",
            "\n===============================================================================\n"
            "[doctest] test cases:   1 |   0 passed | 1 failed | 498 skipped\n"
            "[doctest] assertions: 201 | 200 passed | 1 failed |\n",
            "\n===============================================================================\n"
            "[doctest] test cases:   1 |   0 passed | 1 failed | 498 skipped\n"
            "[doctest] Status: FAILURE!\n",
            "\n===============================================================================\n"
            "[doctest] assertions: 201 | 200 passed | 1 failed |\n"
            "[doctest] Status: FAILURE!\n",
        )
        for footer in incomplete_footers:
            accepted, _, rejected = self.run_judge("asan", base_template.replace("FOOTER", footer))
            self.assertEqual(accepted, [])
            self.assertIn("missing [doctest] summary footer", dict(rejected)["app_hidden"])

    def test_ctest_truncation_markers_fail_for_failed_passed_and_gpu_suites(self):
        modern_failed_marker = (
            "[This part of the test output was removed since it exceeds the threshold of 307200 bytes.]"
        )
        legacy_failed_marker = (
            "The rest of the test output was removed since it exceeds the threshold of 307200 bytes."
        )
        modern_passed_marker = (
            "[This part of the test output was removed since it exceeds the threshold of 1024 bytes.]"
        )

        # Tail truncation on a listed failure (footer cut off) and head/middle truncation (footer intact).
        for marker in (modern_failed_marker, legacy_failed_marker):
            tail_truncated = JUNIT.replace(
                "===============================================================================\n"
                "[doctest] test cases:   1 |   0 passed | 1 failed | 498 skipped\n"
                "[doctest] assertions: 201 | 200 passed | 1 failed |\n"
                "[doctest] Status: FAILURE!",
                marker,
            )
            accepted, _, rejected = self.run_judge("asan", tail_truncated)
            self.assertEqual(accepted, [])
            self.assertIn(se.CTEST_TRUNCATION_MARKER, dict(rejected)["app_hidden"])

            middle_truncated = JUNIT.replace(
                "  values: REQUIRE( 409 == 200 )\n",
                f"  values: REQUIRE( 409 == 200 )\n{marker}\n",
            )
            accepted, _, rejected = self.run_judge("asan", middle_truncated)
            self.assertEqual(accepted, [])
            self.assertIn(se.CTEST_TRUNCATION_MARKER, dict(rejected)["app_hidden"])

        # Passing test with 1 KiB CTest truncation must fail both judge() and main().
        passing_truncated = f"""<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="(empty)" tests="1" failures="0" disabled="0" skipped="0" hostname="" time="2.0" timestamp="2026-12-09T00:00:00">
  <testcase name="caliper_tests" classname="caliper_tests" time="2.0" status="run">
    <properties/>
    <system-out>[doctest] doctest version is "2.4.11"
[jobs] job #1 "thrower-int" fail...
{modern_passed_marker}
</system-out>
  </testcase>
</testsuite>
"""
        accepted, _, rejected = self.run_judge("asan", passing_truncated)
        self.assertEqual(accepted, [])
        self.assertEqual(dict(rejected)["caliper_tests"], "passed with truncated CTest output")
        with tempfile.TemporaryDirectory() as tmp:
            e_path = Path(tmp, "e.txt")
            j_path = Path(tmp, "j.xml")
            e_path.write_text(EXPECTATIONS, encoding="utf-8")
            j_path.write_text(passing_truncated, encoding="utf-8")
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}), redirect_stdout(io.StringIO()):
                self.assertEqual(se.main(["asan", str(e_path), str(j_path)]), 1)

        # Required GPU shard with 1 KiB truncation fails even when its Metal marker appears early.
        gpu_truncated = GPU_PASS_JUNIT.replace(
            "gfx ok\n",
            f"gfx ok\n{modern_passed_marker}\n",
        )
        with tempfile.TemporaryDirectory() as tmp:
            e_path = Path(tmp, "e.txt")
            j_path = Path(tmp, "j.xml")
            e_path.write_text(EXPECTATIONS, encoding="utf-8")
            j_path.write_text(gpu_truncated, encoding="utf-8")
            _, ran, skipped, failures, outputs = se.read_results(j_path)
            gpu_errors = se.check_gpu_coverage(ran, skipped, outputs, "all")
            self.assertTrue(
                any("caliper_gfx_tests had truncated CTest output" in err for err in gpu_errors),
                gpu_errors,
            )
            _, _, rejected = se.judge("asan", failures, [], outputs=outputs)
            self.assertEqual(dict(rejected)["caliper_gfx_tests"], "passed with truncated CTest output")
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}), redirect_stdout(io.StringIO()):
                self.assertEqual(se.main(["asan", str(e_path), str(j_path), "--require-gpu", "all"]), 1)

    def test_multi_assertion_single_case_listed_failure_requires_exact_counts(self):
        multi_expectations = """# two assertions in one test case
multi_suite | multi: dual check | CHECK( 0 == 1 ) | first known check
multi_suite | multi: dual check | second detail line | second known check
"""
        multi_junit_template = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="(empty)" tests="1" failures="1" disabled="0" skipped="0" hostname="" time="1.5" timestamp="2026-12-09T00:00:00">
  <testcase name="multi_suite" classname="multi_suite" time="1.5" status="fail">
    <failure message="Failed"/>
    <properties/>
    <system-out>[doctest] doctest version is "2.4.11"
[doctest] run with "--help" for options
===============================================================================
/work/tests/test_multi.cpp:35:
TEST CASE:  multi: dual check

../tests/test_multi.cpp:42: ERROR: CHECK( a == 1 ) is NOT correct!
  values: CHECK( 0 == 1 )
  logged: first detail line
          continuation of first detail

../tests/test_multi.cpp:48: ERROR: CHECK( b == 2 ) is NOT correct!
  values: CHECK( 0 == 2 )
  logged: header for second
          second detail line

===============================================================================
[doctest] test cases:  1 |  0 passed | {cases_failed} failed | 0 skipped
[doctest] assertions:  4 |  2 passed | {asserts_failed} failed |
[doctest] Status: FAILURE!
</system-out>
  </testcase>
</testsuite>
"""
        with tempfile.TemporaryDirectory() as tmp:
            e_path = Path(tmp, "e.txt")
            j_path = Path(tmp, "j.xml")
            e_path.write_text(multi_expectations, encoding="utf-8")
            entries = se.read_expectations(e_path)

            # Exact match: 1 failed test case and 2 failed assertions.
            j_path.write_text(
                multi_junit_template.format(cases_failed=1, asserts_failed=2),
                encoding="utf-8",
            )
            _, _, _, failures, outputs = se.read_results(j_path)
            accepted, _, rejected = se.judge("asan", failures, entries, outputs=outputs)
            self.assertEqual(rejected, [])
            self.assertEqual([t for t, _ in accepted], ["multi_suite"])
            self.assertEqual(len(accepted[0][1]), 2)

            # Wrong failed assertion count (0, 1, or 3 instead of 2) -> rejected.
            for bad_asserts in (0, 1, 3):
                j_path.write_text(
                    multi_junit_template.format(cases_failed=1, asserts_failed=bad_asserts),
                    encoding="utf-8",
                )
                _, _, _, failures, outputs = se.read_results(j_path)
                accepted, _, rejected = se.judge("asan", failures, entries, outputs=outputs)
                self.assertEqual(accepted, [])
                self.assertIn("failed assertions", dict(rejected)["multi_suite"])

            # Wrong failed test case count (0 or 2 instead of 1) -> rejected.
            for bad_cases in (0, 2):
                j_path.write_text(
                    multi_junit_template.format(cases_failed=bad_cases, asserts_failed=2),
                    encoding="utf-8",
                )
                _, _, _, failures, outputs = se.read_results(j_path)
                accepted, _, rejected = se.judge("asan", failures, entries, outputs=outputs)
                self.assertEqual(accepted, [])
                self.assertIn("failed test cases", dict(rejected)["multi_suite"])

    def test_repo_expectations_file_parses_cleanly_without_obsolete_entries(self):
        repo_exp = REPO_ROOT / "tools" / "sanitizer-expectations.txt"
        entries = se.read_expectations(repo_exp)
        self.assertTrue(entries)
        all_tests = {e.test for e in entries}
        self.assertNotIn("caliper_app_session_hidden", all_tests)
        self.assertNotIn("caliper_blueprint_instrument_session", all_tests)
        self.assertNotIn("caliper_cli_app_hidden", all_tests)
        # The file:line field is gone: no field of any entry is a source location.
        location = re.compile(r"\S+\.(?:cpp|h|hpp|mm|cc):\d+")
        for entry in entries:
            for field in (entry.test, entry.test_case, entry.diagnostic):
                self.assertIsNone(location.fullmatch(field), f"{field} looks like a file:line field")

    def test_missing_required_evidence_fails(self):
        green_junit = '<?xml version="1.0"?><testsuite tests="1"><testcase name="good" status="run"><system-out>ok</system-out></testcase></testsuite>'
        with tempfile.TemporaryDirectory() as tmp:
            e_path = Path(tmp, "e.txt")
            j_path = Path(tmp, "j.xml")
            e_path.write_text(EXPECTATIONS, encoding="utf-8")
            j_path.write_text(green_junit, encoding="utf-8")
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}):
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(
                        se.main(["asan", str(e_path), str(j_path), "--reports-dir", str(Path(tmp, "missing-dir"))]),
                        1,
                    )
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(
                        se.main(["asan", str(Path(tmp, "missing.txt")), str(j_path)]),
                        1,
                    )
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(
                        se.main(["asan", str(e_path), str(Path(tmp, "missing.xml"))]),
                        1,
                    )

    def test_all_skipped_junit_fails(self):
        cases = (
            (
                '<?xml version="1.0"?><testsuite tests="2">'
                '<testcase name="a" status="notrun"><skipped message="SKIP_RETURN_CODE=77"/><system-out>skip 77</system-out></testcase>'
                '<testcase name="b" status="notrun"><skipped message="SKIP_RETURN_CODE=77"/><system-out>skip 77</system-out></testcase>'
                "</testsuite>",
                {"a", "b"},
                set(),
            ),
            (
                '<?xml version="1.0"?><testsuite tests="1">'
                '<testcase name="builder_mcp_app" status="notrun"><skipped message="SKIP_REGULAR_EXPRESSION_MATCHED"/><system-out>skip regex</system-out></testcase>'
                "</testsuite>",
                {"builder_mcp_app"},
                set(),
            ),
            (
                '<?xml version="1.0"?><testsuite tests="2">'
                '<testcase name="a" status="disabled"><properties/><system-out>Disabled</system-out></testcase>'
                '<testcase name="b" status="disabled"><properties/><system-out>Disabled</system-out></testcase>'
                "</testsuite>",
                {"a", "b"},
                set(),
            ),
            (
                '<?xml version="1.0"?><testsuite tests="1">'
                '<testcase name="a" status="run"><skipped message="no gpu"/></testcase>'
                "</testsuite>",
                {"a"},
                set(),
            ),
            (
                '<?xml version="1.0"?><testsuite tests="2">'
                '<testcase name="a" status="notrun"/><testcase name="b" status="notrun"/>'
                "</testsuite>",
                set(),
                {"a", "b"},
            ),
        )
        for skipped_junit, expected_skipped, expected_failed in cases:
            with tempfile.TemporaryDirectory() as tmp:
                e_path = Path(tmp, "e.txt")
                j_path = Path(tmp, "j.xml")
                e_path.write_text(EXPECTATIONS, encoding="utf-8")
                j_path.write_text(skipped_junit, encoding="utf-8")
                _, ran, skipped, failures, _ = se.read_results(j_path)
                self.assertEqual(ran, set())
                self.assertEqual(skipped, expected_skipped)
                self.assertEqual(set(failures.keys()), expected_failed)
                buf = io.StringIO()
                with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}), redirect_stdout(buf):
                    rc = se.main(["asan", str(e_path), str(j_path)])
                self.assertEqual(rc, 1)

    def test_ctest_exit_code_and_notrun_launch_failures(self):
        green_with_genuine_skips = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="(empty)" tests="4" failures="0" disabled="1" skipped="2" hostname="" time="1.5" timestamp="2026-12-09T00:00:00">
  <testcase name="good" classname="good" time="1.2" status="run">
    <properties/>
    <system-out>ok</system-out>
  </testcase>
  <testcase name="builder_mcp_app" classname="builder_mcp_app" time="0.2" status="notrun">
    <skipped message="SKIP_REGULAR_EXPRESSION_MATCHED"/>
    <properties/>
    <system-out>SKIP: skipped by regex</system-out>
  </testcase>
  <testcase name="gpu_optional" classname="gpu_optional" time="0.1" status="notrun">
    <skipped message="SKIP_RETURN_CODE=77"/>
    <properties/>
    <system-out>SKIP: exit 77</system-out>
  </testcase>
  <testcase name="disabled_suite" classname="disabled_suite" time="0.0" status="disabled">
    <properties/>
    <system-out>Disabled</system-out>
  </testcase>
</testsuite>
"""
        accepted_app_hidden = """  <testcase name="app_hidden" classname="app_hidden" time="3.1" status="fail">
    <failure message="Failed"/>
    <properties/>
    <system-out>[doctest] doctest version is "2.4.11"
[doctest] run with "--help" for options
===============================================================================
/work/tests/test_api.cpp:1791:
TEST CASE:  api: hidden app restart

../tests/test_api.cpp:1915: FATAL ERROR: REQUIRE( restart.status == 200 ) is NOT correct!
  values: REQUIRE( 409 == 200 )

===============================================================================
[doctest] test cases:   1 |   0 passed | 1 failed | 498 skipped
[doctest] assertions: 201 | 200 passed | 1 failed |
[doctest] Status: FAILURE!
</system-out>
  </testcase>"""
        accepted_bp_session = """  <testcase name="bp_session" classname="bp_session" time="2.0" status="fail">
    <failure message="Failed"/>
    <properties/>
    <system-out>[doctest] doctest version is "2.4.11"
[doctest] run with "--help" for options
===============================================================================
/work/tests/test_blueprint_instrument_session.cpp:195:
TEST CASE:  a demo update preserves the local piece version and the hash pin of a saved copy

/work/tests/test_blueprint_instrument_session.cpp:45: FATAL ERROR: REQUIRE( r.ok ) is NOT correct!
  values: REQUIRE( false )
  logged: piece.update: piece.ui_type_error

===============================================================================
[doctest] test cases:  4 |  3 passed | 1 failed | 0 skipped
[doctest] assertions: 40 | 39 passed | 1 failed |
[doctest] Status: FAILURE!
</system-out>
  </testcase>"""
        passing_case = '  <testcase name="good" classname="good" time="1.0" status="run"><properties/><system-out>ok</system-out></testcase>'

        with tempfile.TemporaryDirectory() as tmp:
            e_path = Path(tmp, "e.txt")
            j_path = Path(tmp, "j.xml")
            s_path = Path(tmp, "summary.md")
            e_path.write_text(EXPECTATIONS, encoding="utf-8")

            # Green JUnit with genuine skips passes when --ctest-exit-code is 0, and fails when non-zero.
            j_path.write_text(green_with_genuine_skips, encoding="utf-8")
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(s_path)}):
                s_path.write_text("", encoding="utf-8")
                buf = io.StringIO()
                with redirect_stdout(buf):
                    self.assertEqual(se.main(["asan", str(e_path), str(j_path), "--ctest-exit-code", "0"]), 0)
                self.assertNotIn("#### CTest Exit Status Errors", s_path.read_text(encoding="utf-8"))

                for bad_rc in ("8", "1"):
                    s_path.write_text("", encoding="utf-8")
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        rc = se.main(["asan", str(e_path), str(j_path), "--ctest-exit-code", bad_rc])
                    self.assertEqual(rc, 1)
                    summary_text = s_path.read_text(encoding="utf-8")
                    self.assertIn("#### CTest Exit Status Errors", summary_text)
                    self.assertNotIn("No test failed.", summary_text)
                    self.assertIn(f"ctest exited with status {bad_rc} without any accepted or annotated plain failure", summary_text)
                    self.assertIn("::error title=CTest exit status::", buf.getvalue())

                # Listed accepted failure (app_hidden under asan) passes with --ctest-exit-code 8.
                accepted_only_junit = (
                    '<?xml version="1.0" encoding="UTF-8"?>\n'
                    f"<testsuite tests=\"2\" failures=\"1\">\n{passing_case}\n{accepted_app_hidden}\n</testsuite>\n"
                )
                j_path.write_text(accepted_only_junit, encoding="utf-8")
                s_path.write_text("", encoding="utf-8")
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(se.main(["asan", str(e_path), str(j_path), "--ctest-exit-code", "8"]), 0)

                # Real-CTest-shaped launch and fixture failures always fail, alone or alongside accepted failures,
                # and even when the failed-to-launch test name is listed in EXPECTATIONS.
                notrun_fragments = (
                    ("missing_exe", '<testcase name="{name}" status="notrun"><skipped message="Unable to find executable"/><system-out>Unable to find executable: /missing</system-out></testcase>'),
                    ("fixture_failed", '<testcase name="{name}" status="notrun"><skipped message="Fixture dependency failed"/><system-out>Failed test dependencies: setup_fix</system-out></testcase>'),
                    ("required_files", '<testcase name="{name}" status="notrun"><skipped message="Required Files Missing"/><system-out>Required files missing</system-out></testcase>'),
                    ("missing_cfg", '<testcase name="{name}" status="notrun"><skipped message="Missing Configuration"/></testcase>'),
                    ("failed_to_start", '<testcase name="{name}" status="notrun"><skipped message="Failed to start"/></testcase>'),
                    ("invalid_res", '<testcase name="{name}" status="notrun"><skipped message="Invalid resource spec file"/></testcase>'),
                    ("not_run_msg", '<testcase name="{name}" status="notrun"><skipped message="Not Run"/></testcase>'),
                    ("bare_notrun", '<testcase name="{name}" status="notrun"/>'),
                    ("run_launch_err", '<testcase name="{name}" status="run"><skipped message="Unable to find executable"/></testcase>'),
                )
                for label, frag in notrun_fragments:
                    # (a) Passing test + broken notrun test with empty accepted.
                    j_path.write_text(
                        f'<?xml version="1.0"?><testsuite tests="2" failures="0">\n{passing_case}\n  {frag.format(name="broken_suite")}\n</testsuite>\n',
                        encoding="utf-8",
                    )
                    for exit_code in ("8", "0"):
                        with redirect_stdout(io.StringIO()):
                            self.assertEqual(
                                se.main(["asan", str(e_path), str(j_path), "--ctest-exit-code", exit_code]),
                                1,
                                f"{label} with empty accepted (rc={exit_code}) must fail",
                            )

                    # (b) Co-located with accepted listed failure (app_hidden under asan).
                    j_path.write_text(
                        f'<?xml version="1.0"?><testsuite tests="3" failures="1">\n{passing_case}\n{accepted_app_hidden}\n  {frag.format(name="broken_suite")}\n</testsuite>\n',
                        encoding="utf-8",
                    )
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(
                            se.main(["asan", str(e_path), str(j_path), "--ctest-exit-code", "8"]),
                            1,
                            f"{label} alongside accepted failure must fail",
                        )

                    # (c) Listed test name itself (app_hidden under asan) failing to launch, both alone and with bp_session.
                    j_path.write_text(
                        f'<?xml version="1.0"?><testsuite tests="2" failures="0">\n{passing_case}\n  {frag.format(name="app_hidden")}\n</testsuite>\n',
                        encoding="utf-8",
                    )
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(
                            se.main(["asan", str(e_path), str(j_path), "--ctest-exit-code", "8"]),
                            1,
                            f"listed test app_hidden failing via {label} must fail",
                        )

                    j_path.write_text(
                        f'<?xml version="1.0"?><testsuite tests="3" failures="1">\n{passing_case}\n{accepted_bp_session}\n  {frag.format(name="app_hidden")}\n</testsuite>\n',
                        encoding="utf-8",
                    )
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(
                            se.main(["asan", str(e_path), str(j_path), "--ctest-exit-code", "8"]),
                            1,
                            f"listed test app_hidden failing via {label} with accepted bp_session must fail",
                        )

    def test_inline_sanitizer_and_truncation_in_skipped_and_disabled_testcases_fail(self):
        skip_shapes = (
            (
                "skip_regex",
                '<testcase name="skip_case" status="notrun"><skipped message="SKIP_REGULAR_EXPRESSION_MATCHED"/><system-out>{out}</system-out></testcase>',
            ),
            (
                "skip_code_77",
                '<testcase name="skip_case" status="notrun"><skipped message="SKIP_RETURN_CODE=77"/><system-out>{out}</system-out></testcase>',
            ),
            (
                "disabled",
                '<testcase name="skip_case" status="disabled"><properties/><system-out>{out}</system-out></testcase>',
            ),
        )
        payloads = (
            (
                "/work/src/foo.cpp:9:3: runtime error: signed integer overflow: 1 + 2",
                "skipped with inline sanitizer diagnostic 'runtime error:'",
            ),
            (
                "==123==ERROR: AddressSanitizer: heap-use-after-free on address 0x1234",
                "skipped with inline sanitizer diagnostic 'ERROR: AddressSanitizer:'",
            ),
            (
                "WARNING: ThreadSanitizer: data race (pid=123)",
                "skipped with inline sanitizer diagnostic 'WARNING: ThreadSanitizer:'",
            ),
            (
                "[This part of the test output was removed since it exceeds the threshold of 1024 bytes.]",
                "skipped with truncated CTest output",
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            e_path = Path(tmp, "e.txt")
            j_path = Path(tmp, "j.xml")
            e_path.write_text(EXPECTATIONS, encoding="utf-8")
            for shape_name, case_xml in skip_shapes:
                for payload, expected_reason in payloads:
                    junit = (
                        '<?xml version="1.0" encoding="UTF-8"?>\n'
                        '<testsuite tests="2" failures="0">\n'
                        '  <testcase name="good" status="run"><system-out>ok</system-out></testcase>\n'
                        f"  {case_xml.format(out=payload)}\n"
                        "</testsuite>\n"
                    )
                    j_path.write_text(junit, encoding="utf-8")
                    _, _, skipped_names, failures, outputs = se.read_results(j_path)
                    self.assertIn("skip_case", skipped_names, shape_name)
                    self.assertEqual(failures, {}, shape_name)
                    _, _, rejected = se.judge("asan", failures, [], outputs=outputs, skipped_names=skipped_names)
                    self.assertEqual(dict(rejected).get("skip_case"), expected_reason, shape_name)
                    with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}), redirect_stdout(io.StringIO()):
                        rc = se.main(["asan", str(e_path), str(j_path), "--ctest-exit-code", "0"])
                    self.assertEqual(rc, 1, f"{shape_name} with {expected_reason} must fail")

    def test_real_ctest_binary_skips_vs_missing_executable_and_failed_fixture(self):
        ctest_bin = shutil.which("ctest")
        if ctest_bin is None:
            self.skipTest("ctest not on PATH")

        py_exe = Path(sys.executable).as_posix()

        def run_ctest_case(tmp_dir: Path, name: str, cmake_body: str) -> tuple[int, Path]:
            case_dir = tmp_dir / name
            case_dir.mkdir()
            (case_dir / "CTestTestfile.cmake").write_text(cmake_body, encoding="utf-8")
            junit_path = case_dir / "junit.xml"
            proc = subprocess.run(
                [
                    ctest_bin,
                    "--test-dir",
                    str(case_dir),
                    "--test-output-size-passed",
                    "0",
                    "--test-output-size-failed",
                    "0",
                    "--output-junit",
                    str(junit_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertTrue(junit_path.is_file(), f"ctest did not write JUnit for {name}: {proc.stdout}\n{proc.stderr}")
            return proc.returncode, junit_path

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            e_path = tmp_path / "e.txt"
            e_path.write_text(EXPECTATIONS, encoding="utf-8")

            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}):
                # 1. Passing test + SKIP_RETURN_CODE 77 + SKIP_REGULAR_EXPRESSION + DISABLED TRUE.
                rc_ctest, j1 = run_ctest_case(
                    tmp_path,
                    "genuine_skips",
                    f'add_test(passing "{py_exe}" "-c" "print(\'ok\')")\n'
                    f'add_test(skip_code "{py_exe}" "-c" "import sys; print(\'skip 77\'); sys.exit(77)")\n'
                    "set_tests_properties(skip_code PROPERTIES SKIP_RETURN_CODE 77)\n"
                    f'add_test(skip_regex "{py_exe}" "-c" "print(\'SKIP_REGEX_TOKEN\')")\n'
                    'set_tests_properties(skip_regex PROPERTIES SKIP_REGULAR_EXPRESSION "SKIP_REGEX_TOKEN")\n'
                    f'add_test(disabled_case "{py_exe}" "-c" "print(\'disabled\')")\n'
                    "set_tests_properties(disabled_case PROPERTIES DISABLED TRUE)\n",
                )
                self.assertEqual(rc_ctest, 0)
                _, ran1, skipped1, failures1, _ = se.read_results(j1)
                self.assertEqual(ran1, {"passing"})
                self.assertEqual(skipped1, {"skip_code", "skip_regex", "disabled_case"})
                self.assertEqual(failures1, {})
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(se.main(["asan", str(e_path), str(j1), "--ctest-exit-code", str(rc_ctest)]), 0)

                # 2. Passing test + nonexistent executable.
                missing_bin = (tmp_path / "no_such_binary_anywhere").as_posix()
                rc_ctest, j2 = run_ctest_case(
                    tmp_path,
                    "missing_executable",
                    f'add_test(passing "{py_exe}" "-c" "print(\'ok\')")\n'
                    f'add_test(missing_exe "{missing_bin}")\n',
                )
                self.assertNotEqual(rc_ctest, 0)
                _, ran2, skipped2, failures2, _ = se.read_results(j2)
                self.assertEqual(ran2, {"passing"})
                self.assertNotIn("missing_exe", skipped2)
                self.assertIn("missing_exe", failures2)
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(se.main(["asan", str(e_path), str(j2), "--ctest-exit-code", str(rc_ctest)]), 1)

                # 3. Passing test + failed FIXTURES_SETUP + dependent FIXTURES_REQUIRED test.
                rc_ctest, j3 = run_ctest_case(
                    tmp_path,
                    "failed_fixture",
                    f'add_test(passing "{py_exe}" "-c" "print(\'ok\')")\n'
                    f'add_test(setup_bad "{py_exe}" "-c" "import sys; print(\'setup fail\'); sys.exit(1)")\n'
                    "set_tests_properties(setup_bad PROPERTIES FIXTURES_SETUP broken_fix)\n"
                    f'add_test(dep_case "{py_exe}" "-c" "print(\'should not run\')")\n'
                    "set_tests_properties(dep_case PROPERTIES FIXTURES_REQUIRED broken_fix)\n",
                )
                self.assertNotEqual(rc_ctest, 0)
                _, _, skipped3, failures3, _ = se.read_results(j3)
                self.assertNotIn("dep_case", skipped3)
                self.assertIn("dep_case", failures3)
                self.assertIn("setup_bad", failures3)
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(se.main(["asan", str(e_path), str(j3), "--ctest-exit-code", str(rc_ctest)]), 1)

                # 4. Passing test + SKIP_RETURN_CODE 77 test emitting UBSan runtime error before exit 77.
                rc_ctest, j4 = run_ctest_case(
                    tmp_path,
                    "ubsan_before_skip",
                    f'add_test(passing "{py_exe}" "-c" "print(\'ok\')")\n'
                    f'add_test(ub_skip "{py_exe}" "-c" "import sys; print(\'/work/src/foo.cpp:9:3: runtime error: signed integer overflow\'); sys.exit(77)")\n'
                    "set_tests_properties(ub_skip PROPERTIES SKIP_RETURN_CODE 77)\n",
                )
                self.assertEqual(rc_ctest, 0)
                _, ran4, skipped4, failures4, outputs4 = se.read_results(j4)
                self.assertEqual(ran4, {"passing"})
                self.assertEqual(skipped4, {"ub_skip"})
                self.assertEqual(failures4, {})
                self.assertIn("runtime error:", outputs4["ub_skip"])
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(se.main(["asan", str(e_path), str(j4), "--ctest-exit-code", str(rc_ctest)]), 1)

    def test_require_gpu_enforces_per_shard_metal_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            e_path = Path(tmp, "e.txt")
            j_path = Path(tmp, "j.xml")
            e_path.write_text(EXPECTATIONS, encoding="utf-8")
            j_path.write_text(GPU_PASS_JUNIT, encoding="utf-8")
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = se.main(["asan", str(e_path), str(j_path), "--require-gpu", "all"])
                self.assertEqual(rc, 0)

                for skip_status in ("notrun", "disabled"):
                    skipped_one = GPU_PASS_JUNIT.replace(
                        '<testcase name="caliper_gfx_tests" classname="caliper_gfx_tests" time="3.7" status="run">',
                        f'<testcase name="caliper_gfx_tests" classname="caliper_gfx_tests" time="3.7" status="{skip_status}">',
                    )
                    j_path.write_text(skipped_one, encoding="utf-8")
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(se.main(["asan", str(e_path), str(j_path), "--require-gpu", "all"]), 1)

                no_metal_device = GPU_PASS_JUNIT.replace("gfx ok", "SKIP: no Metal device")
                j_path.write_text(no_metal_device, encoding="utf-8")
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(se.main(["asan", str(e_path), str(j_path), "--require-gpu", "all"]), 1)

                # Removing Metal evidence from ANY ONE required shard fails even when the other 4
                # shards keep theirs and an extra non-required test logs "[renderer] metal".
                extra_metal_junit = GPU_PASS_JUNIT.replace(
                    "</testsuite>",
                    '  <testcase name="extra_metal_suite" classname="extra_metal_suite" time="0.5" status="run"><properties/><system-out>[renderer] metal</system-out></testcase>\n</testsuite>',
                )
                per_shard_strip = (
                    ("caliper_gfx_tests", "[gfx] renderer: metal"),
                    ("caliper_shader_tests", "compute pipelines"),
                    ("caliper_blueprint_runtime_gpu", "[embed] renderer: metal\n[blueprint] renderer: metal"),
                    ("caliper_blueprint_runtime_gpu_gallery", "[blueprint] renderer: metal"),
                    ("caliper_blueprint_runtime_gpu_exemplars", "[blueprint] renderer: metal"),
                )
                for suite_name, marker_text in per_shard_strip:
                    # Strip only within that specific testcase element.
                    prefix = f'<testcase name="{suite_name}"'
                    start = extra_metal_junit.index(prefix)
                    end = extra_metal_junit.index("</testcase>", start)
                    mutated = (
                        extra_metal_junit[:start]
                        + extra_metal_junit[start:end].replace(marker_text, "no renderer marker")
                        + extra_metal_junit[end:]
                    )
                    j_path.write_text(mutated, encoding="utf-8")
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(
                            se.main(["asan", str(e_path), str(j_path), "--require-gpu", "all"]),
                            1,
                            f"missing Metal marker in {suite_name} should fail --require-gpu",
                        )

    def test_reports_dir_allows_only_crash_guard_and_fails_every_ubsan_with_stack_and_frame(self):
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
            (r_dir / "asan.101").write_text(DELIBERATE_CRASH_REPORT_FULL_ARM64, encoding="utf-8")

            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(s_path)}):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = se.main(["asan", str(e_path), str(j_path), "--reports-dir", str(r_dir)])
                self.assertEqual(rc, 0)
                summary_text = s_path.read_text(encoding="utf-8")
                self.assertIn("#### Deliberate Crash-Guard Signals", summary_text)
                self.assertNotIn("#### Unexpected Sanitizer Reports", summary_text)

                # Luau UBSan report MUST fail (rc == 1), record both blocks, attribute both to
                # src/host/ui_piece/ui_vm.cpp:2052, and retain the full stack trace.
                s_path.write_text("", encoding="utf-8")
                (r_dir / "asan.102").write_text(LUAU_MULTI_UB_REPORT, encoding="utf-8")
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = se.main(["asan", str(e_path), str(j_path), "--reports-dir", str(r_dir)])
                self.assertEqual(rc, 1)
                summary_text = s_path.read_text(encoding="utf-8")
                self.assertIn("#### Unexpected Sanitizer Reports", summary_text)
                self.assertEqual(summary_text.count("| asan.102 | src/host/ui_piece/ui_vm.cpp:2052 |"), 2)
                self.assertIn("lgc.cpp:1421:38: runtime error:", summary_text)
                self.assertIn("lgc.cpp:1423:54: runtime error:", summary_text)
                self.assertIn("#0 0x105992200 in luaC_step(lua_State*, bool) lgc.cpp:1477", summary_text)
                self.assertIn("#5 0x104cc1000 in caliper_ui::UiVm::tick() ui_vm.cpp:2052", summary_text)
                self.assertIn(
                    "::error title=Unexpected sanitizer report::asan.102 (@ src/host/ui_piece/ui_vm.cpp:2052):",
                    buf.getvalue(),
                )
                (r_dir / "asan.102").unlink()

                # stb_image_write UBSan report MUST fail (rc == 1), attribute to
                # src/builder/loaders/tests/test_image_wav.cpp:102, and retain the full stack trace.
                s_path.write_text("", encoding="utf-8")
                (r_dir / "asan.103").write_text(STB_UB_REPORT, encoding="utf-8")
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = se.main(["asan", str(e_path), str(j_path), "--reports-dir", str(r_dir)])
                self.assertEqual(rc, 1)
                summary_text = s_path.read_text(encoding="utf-8")
                self.assertIn(
                    "| asan.103 | src/builder/loaders/tests/test_image_wav.cpp:102 |",
                    summary_text,
                )
                self.assertIn("stbiw__jpg_writeBits", summary_text)
                self.assertIn("#2 0x104002200 in DOCTEST_ANON_FUNC_12() test_image_wav.cpp:102", summary_text)
                (r_dir / "asan.103").unlink()

                # Unexpected child ASan heap-use-after-free fails even with green JUnit.
                (r_dir / "asan.104").write_text(
                    "==104==ERROR: AddressSanitizer: heap-use-after-free on address 0x1234\n"
                    "    #0 0x100 in foo src/host/app.cpp:42\n",
                    encoding="utf-8",
                )
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(se.main(["asan", str(e_path), str(j_path), "--reports-dir", str(r_dir)]), 1)
                (r_dir / "asan.104").unlink()

                # Unexpected Caliper UBSan report fails even with green JUnit.
                (r_dir / "asan.105").write_text(
                    "/work/src/host/ui_piece/ui_vm.cpp:42:9: runtime error: signed integer overflow: 1 + 2\n"
                    "    #0 0x100 in caliper_ui::UiVm::tick() ui_vm.cpp:42\n",
                    encoding="utf-8",
                )
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(se.main(["asan", str(e_path), str(j_path), "--reports-dir", str(r_dir)]), 1)
                (r_dir / "asan.105").unlink()

                # Any TSan warning fails under tsan even with green JUnit, with zero orphan rows.
                s_path.write_text("", encoding="utf-8")
                t_dir = Path(tmp, "tsan-reports")
                t_dir.mkdir()
                (t_dir / "tsan.200").write_text(
                    "==================\n"
                    "WARNING: ThreadSanitizer: data race (pid=200)\n"
                    "  Read of size 8 at 0x00010ac14770 by thread T16:\n"
                    "    #0 0x100 in worker tests/test_live_net.cpp:2091\n"
                    "SUMMARY: ThreadSanitizer: data race tests/test_live_net.cpp:2091 in worker\n"
                    "==================\n"
                    "ThreadSanitizer: reported 1 warnings\n",
                    encoding="utf-8",
                )
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(se.main(["tsan", str(e_path), str(j_path), "--reports-dir", str(t_dir)]), 1)
                summary_text = s_path.read_text(encoding="utf-8")
                self.assertEqual(summary_text.count("| tsan.200 |"), 1)
                self.assertNotIn("==================", summary_text)

    def test_llvm_tsan_18_char_dividers_and_footer_parse_cleanly(self):
        tsan_one = (
            "==================\n"
            "WARNING: ThreadSanitizer: data race (pid=61188)\n"
            "  Read of size 8 at 0x00010ac14770 by thread T16:\n"
            "    #0 -[MetalContext bufferCacheLock] imgui_impl_metal.mm:94 (caliper_live_tests:arm64+0x1004b4f38)\n"
            "    #1 0x00010a222000 in live_worker tests/test_live_net.cpp:2091 (caliper_live_tests:arm64+0x100122000)\n"
            "  Previous write of size 8 at 0x00010ac14770 by main thread:\n"
            "    #0 -[MetalContext setup] imgui_impl_metal.mm:120 (caliper_live_tests:arm64+0x1004b4ff0)\n"
            "SUMMARY: ThreadSanitizer: data race imgui_impl_metal.mm:94 in -[MetalContext bufferCacheLock]\n"
            "==================\n"
            "ThreadSanitizer: reported 1 warnings\n"
        )
        blocks = se._parse_report_blocks(tsan_one)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0][0], "other")
        self.assertEqual(blocks[0][1], "WARNING: ThreadSanitizer: data race (pid=61188)")
        self.assertNotIn("==================", blocks[0][2])
        self.assertNotIn("ThreadSanitizer: reported", blocks[0][2])

        with tempfile.TemporaryDirectory() as tmp:
            r_dir = Path(tmp, "tsan-reports")
            r_dir.mkdir()
            (r_dir / "tsan.61188").write_text(tsan_one, encoding="utf-8")
            deliberate, unexpected = se.review_reports("tsan", r_dir, repo=REPO_ROOT)
            self.assertEqual(deliberate, [])
            self.assertEqual(len(unexpected), 1)
            fn, head, frame, block_text = unexpected[0]
            self.assertEqual(fn, "tsan.61188")
            self.assertEqual(head, "WARNING: ThreadSanitizer: data race (pid=61188)")
            self.assertEqual(frame, "tests/test_live_net.cpp:2091")
            self.assertNotIn("==================", block_text)

            # Two-warning TSan report parses into two unexpected reports and no orphan footer block.
            tsan_two = (
                "==================\n"
                "WARNING: ThreadSanitizer: data race (pid=61189)\n"
                "  Read of size 4 at 0x00010ac14770 by thread T2:\n"
                "    #0 0x00010a222000 in live_worker tests/test_live_net.cpp:2091\n"
                "SUMMARY: ThreadSanitizer: data race tests/test_live_net.cpp:2091 in live_worker\n"
                "==================\n"
                "==================\n"
                "WARNING: ThreadSanitizer: lock-order-inversion (potential deadlock) (pid=61189)\n"
                "  Cycle in lock order graph: M1 => M2 => M1\n"
                "    #0 0x00010a222100 in live_worker tests/test_live_net.cpp:2095\n"
                "SUMMARY: ThreadSanitizer: lock-order-inversion tests/test_live_net.cpp:2095 in live_worker\n"
                "==================\n"
                "ThreadSanitizer: reported 2 warnings\n"
            )
            (r_dir / "tsan.61188").unlink()
            (r_dir / "tsan.61189").write_text(tsan_two, encoding="utf-8")
            deliberate, unexpected = se.review_reports("tsan", r_dir, repo=REPO_ROOT)
            self.assertEqual(deliberate, [])
            self.assertEqual(len(unexpected), 2)
            self.assertEqual(unexpected[0][2], "tests/test_live_net.cpp:2091")
            self.assertEqual(unexpected[1][2], "tests/test_live_net.cpp:2095")
            for _, _, _, blk in unexpected:
                self.assertNotIn("==================", blk)
                self.assertNotIn("ThreadSanitizer: reported", blk)

            # Co-located orphan line before or after an 18-char TSan report is preserved as an orphan.
            orphan_line = "unclassified diagnostic before or after tsan"
            for label, payload in (
                ("before", f"{orphan_line}\n{tsan_one}"),
                ("after", f"{tsan_one}{orphan_line}\n"),
            ):
                blocks = se._parse_report_blocks(payload)
                self.assertEqual(len(blocks), 2, label)
                self.assertEqual([k for k, _, _ in blocks].count("orphan"), 1, label)
                (r_dir / "tsan.61189").write_text(payload, encoding="utf-8")
                _, unexpected = se.review_reports("tsan", r_dir, repo=REPO_ROOT)
                self.assertEqual(len(unexpected), 2, label)
                self.assertTrue(any(orphan_line in blk for _, _, _, blk in unexpected), label)

            # Mismatched count footer or standalone footer fails closed as an orphan report.
            mismatch_payload = tsan_one.replace("reported 1 warnings", "reported 2 warnings")
            blocks = se._parse_report_blocks(mismatch_payload)
            self.assertEqual(len(blocks), 2)
            self.assertEqual(blocks[1][0], "orphan")
            self.assertEqual(blocks[1][1], "ThreadSanitizer: reported 2 warnings")
            (r_dir / "tsan.61189").write_text(mismatch_payload, encoding="utf-8")
            _, unexpected = se.review_reports("tsan", r_dir, repo=REPO_ROOT)
            self.assertEqual(len(unexpected), 2)

            for standalone_footer in (
                "ThreadSanitizer: reported 1 warnings\n",
                "ThreadSanitizer: reported 0 warnings\n",
            ):
                blocks = se._parse_report_blocks(standalone_footer)
                self.assertEqual(len(blocks), 1)
                self.assertEqual(blocks[0][0], "orphan")
                (r_dir / "tsan.61189").write_text(standalone_footer, encoding="utf-8")
                _, unexpected = se.review_reports("tsan", r_dir, repo=REPO_ROOT)
                self.assertEqual(len(unexpected), 1)

    def test_ubsan_blank_line_before_summary_keeps_summary_in_same_block(self):
        report_with_blank_before_summary = (
            "/work/cmake-build-asan/_deps/luau-src/VM/src/lgc.cpp:1421:38: runtime error: "
            "1.2766e+19 is outside the range of representable values of type 'long long'\n"
            "    #0 0x00010bf73ad8 in luaC_step(lua_State*, bool) lgc.cpp:1477\n"
            "    #5 0x00010b1b31c0 in caliper_ui::(anonymous namespace)::call_draw_protected(lua_State*) ui_vm.cpp:2052\n"
            "    #35 0x000180546b94  (<unknown module>)\n"
            "\n"
            "SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior /work/cmake-build-asan/_deps/luau-src/VM/src/lgc.cpp:1421:38 \n"
            "/work/cmake-build-asan/_deps/luau-src/VM/src/lgc.cpp:1423:54: runtime error: "
            "signed integer overflow: 9223372036854775807 + 56816 cannot be represented in type 'int64_t' (aka 'long long')\n"
            "    #0 0x00010bf73bfc in luaC_step(lua_State*, bool) lgc.cpp:1477\n"
            "    #5 0x00010b1b31c0 in caliper_ui::(anonymous namespace)::call_draw_protected(lua_State*) ui_vm.cpp:2052\n"
            "    #35 0x000180546b94  (<unknown module>)\n"
            "\n"
            "SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior /work/cmake-build-asan/_deps/luau-src/VM/src/lgc.cpp:1423:54 \n"
        )
        blocks = se._parse_report_blocks(report_with_blank_before_summary)
        self.assertEqual(len(blocks), 2)
        for kind, _head, block_text in blocks:
            self.assertEqual(kind, "ubsan")
            self.assertIn("SUMMARY: UndefinedBehaviorSanitizer:", block_text)

        with tempfile.TemporaryDirectory() as tmp:
            r_dir = Path(tmp, "reports")
            r_dir.mkdir()
            (r_dir / "asan.500").write_text(report_with_blank_before_summary, encoding="utf-8")
            deliberate, unexpected_reports = se.review_reports("asan", r_dir, repo=REPO_ROOT)
        self.assertEqual(deliberate, [])
        self.assertEqual(len(unexpected_reports), 2)
        for fn, _head, frame, block_text in unexpected_reports:
            self.assertEqual(fn, "asan.500")
            self.assertEqual(frame, "src/host/ui_piece/ui_vm.cpp:2052")
            self.assertIn("SUMMARY: UndefinedBehaviorSanitizer:", block_text)

    def test_colocated_unexpected_reports_before_and_after_known_blocks_fail(self):
        green_junit = '<?xml version="1.0"?><testsuite tests="1"><testcase name="good" status="run"><system-out>ok</system-out></testcase></testsuite>'
        unexpected_variants = (
            "<unknown>: runtime error: null pointer passed as argument 1",
            "ERROR: UndefinedBehaviorSanitizer: SEGV on unknown address 0x000000000000",
            "==101==AddressSanitizer CHECK failed: asan_allocator.cpp:123 \"((ptr)) != (0)\"",
            "FATAL: ThreadSanitizer: unexpected memory mapping 0x100000000-0x200000000",
            "trailing unclassified sanitizer diagnostic line",
        )
        base_blocks = (
            ("crash_guard", DELIBERATE_CRASH_REPORT),
            ("luau_ub", LUAU_MULTI_UB_REPORT),
            ("stb_ub", STB_UB_REPORT),
        )
        with tempfile.TemporaryDirectory() as tmp:
            e_path = Path(tmp, "e.txt")
            j_path = Path(tmp, "j.xml")
            r_dir = Path(tmp, "reports")
            r_dir.mkdir()
            e_path.write_text(EXPECTATIONS, encoding="utf-8")
            j_path.write_text(green_junit, encoding="utf-8")
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}):
                for base_name, base_text in base_blocks:
                    for idx, variant in enumerate(unexpected_variants):
                        for pos, combined in (
                            ("before", f"{variant}\n{base_text}"),
                            ("after", f"{base_text}\n{variant}\n"),
                        ):
                            report_file = r_dir / "asan.999"
                            report_file.write_text(combined, encoding="utf-8")
                            with redirect_stdout(io.StringIO()):
                                rc = se.main(["asan", str(e_path), str(j_path), "--reports-dir", str(r_dir)])
                            self.assertEqual(
                                rc,
                                1,
                                f"variant {idx} {pos} {base_name} must fail with rc=1",
                            )
                            # Verify the unexpected variant itself was captured, not swallowed.
                            _, unexpected = se.review_reports("asan", r_dir)
                            self.assertTrue(
                                any(variant in blk for _, _, _, blk in unexpected),
                                f"variant {idx} {pos} {base_name} was swallowed",
                            )
                            report_file.unlink()

    def test_asan_matches_by_test_case_and_diagnostic_when_the_line_moves(self):
        moved = JUNIT.replace("test_api.cpp:1915", "test_api.cpp:2200")
        accepted, _, rejected = self.run_judge("asan", moved)
        self.assertEqual([t for t, _ in accepted], ["app_hidden"])
        self.assertNotIn("app_hidden", dict(rejected))

    def test_asan_rejects_the_same_test_case_with_another_diagnostic(self):
        changed = JUNIT.replace("409 == 200", "500 == 200")
        accepted, _, rejected = self.run_judge("asan", changed)
        self.assertEqual(accepted, [])
        self.assertIn("diagnostic mismatch", dict(rejected)["app_hidden"])

    def test_tsan_annotates_a_plain_failure_of_an_unlisted_test_and_passes(self):
        unlisted = self.suite_xml(self.case_xml(JUNIT, "app_hidden").replace("app_hidden", "unlisted_suite"))
        _, annotated, rejected = self.run_judge("tsan", unlisted)
        self.assertEqual([t for t, _ in annotated], ["unlisted_suite"])
        self.assertEqual(rejected, [])
        rc, out, summary = self.run_main(["tsan", "--ctest-exit-code", "8"], unlisted)
        self.assertEqual(rc, 0)
        self.assertEqual(out.count("::warning title=tsan assertion failure without a sanitizer finding::"), 1)
        self.assertNotIn("::error", out)
        self.assertIn("#### Assertion Failures Without a Sanitizer Finding", summary)
        self.assertNotIn("No test failed.", summary)

    def test_tsan_rejects_a_test_that_did_not_start_beside_an_annotated_failure(self):
        notrun = (
            '  <testcase name="missing_exe" classname="missing_exe" time="0" status="notrun">\n'
            '    <skipped message="Failed to start"/>\n    <system-out></system-out>\n  </testcase>\n'
        )
        xml = self.suite_xml(self.case_xml(JUNIT, "app_hidden"), notrun)
        _, annotated, rejected = self.run_judge("tsan", xml)
        self.assertEqual([t for t, _ in annotated], ["app_hidden"])
        self.assertEqual([t for t, _ in rejected], ["missing_exe"])
        rc, _, _ = self.run_main(["tsan", "--ctest-exit-code", "8"], xml)
        self.assertEqual(rc, 1)

    def test_tsan_rejects_an_inline_report_in_a_failing_test(self):
        inline = self.case_xml(JUNIT, "app_hidden").replace(
            "[doctest] test cases:", "WARNING: ThreadSanitizer: data race (pid=1)\n[doctest] test cases:"
        )
        _, annotated, rejected = self.run_judge("tsan", self.suite_xml(inline))
        self.assertEqual(annotated, [])
        self.assertIn("ThreadSanitizer", dict(rejected)["app_hidden"])
        rc, _, _ = self.run_main(["tsan", "--ctest-exit-code", "8"], self.suite_xml(inline))
        self.assertEqual(rc, 1)

    def test_an_annotated_failure_excuses_only_the_tests_failed_exit_status(self):
        plain = self.suite_xml(self.case_xml(JUNIT, "app_hidden"))
        self.assertEqual(self.run_main(["tsan", "--ctest-exit-code", "8"], plain)[0], 0)
        rc, out, _ = self.run_main(["tsan", "--ctest-exit-code", "1"], plain)
        self.assertEqual(rc, 1)
        self.assertIn("::error title=CTest exit status::", out)

    def test_tsan_rejects_timeouts_crashes_and_exceptions(self):
        case = self.case_xml(JUNIT, "app_hidden")
        threw = case.replace(
            "  values: REQUIRE( 409 == 200 )\n",
            '  values: REQUIRE( 409 == 200 )\n../tests/test_api.cpp:1920: FATAL ERROR: REQUIRE( x ) THREW exception: "boom"\n',
        )
        variants = {
            "Timeout": case.replace('message="Failed"', 'message="Timeout"'),
            "SEGFAULT": case.replace('message="Failed"', 'message="SEGFAULT"'),
            "THREW exception:": threw,
        }
        for expected, xml in variants.items():
            _, annotated, rejected = self.run_judge("tsan", self.suite_xml(xml))
            self.assertEqual(annotated, [], expected)
            self.assertIn(expected, dict(rejected)["app_hidden"])
            rc, _, _ = self.run_main(["tsan", "--ctest-exit-code", "8"], self.suite_xml(xml))
            self.assertEqual(rc, 1, expected)

    def test_tsan_plain_failure_with_a_report_file_fails_the_job(self):
        junit = self.suite_xml(self.case_xml(JUNIT, "app_hidden"))
        race = (
            "==================\n"
            "WARNING: ThreadSanitizer: data race (pid=200)\n"
            "    #0 0x100 in worker tests/test_live_net.cpp:2091\n"
            "SUMMARY: ThreadSanitizer: data race tests/test_live_net.cpp:2091 in worker\n"
            "==================\n"
        )
        rc, out, _ = self.run_main(["tsan", "--ctest-exit-code", "8"], junit, reports={"tsan.200": race})
        self.assertEqual(rc, 1)
        self.assertIn("::error title=Unexpected sanitizer report::tsan.200", out)
        self.assertIn("app_hidden: plain failure in a suite with a sanitizer report", out)
        self.assertNotIn("without a sanitizer finding", out)

    def test_a_line_with_another_field_count_or_an_empty_field_is_rejected(self):
        bad_lines = (
            "tsan | app_hidden | tests/test_api.cpp:1915 | api: hidden app restart | 409 == 200 | restart returns 409",
            "app_hidden | api: hidden app restart | 409 == 200",
            "app_hidden | api: hidden app restart | | no diagnostic",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "e.txt")
            for line in bad_lines:
                path.write_text(f"# comment\n{line}\n", encoding="utf-8")
                with self.assertRaises(SystemExit, msg=line):
                    se.read_expectations(path)

    def test_require_gpu_checks_only_the_suites_of_its_shard(self):
        blueprint = ("caliper_blueprint_runtime_gpu", "caliper_blueprint_runtime_gpu_gallery", "caliper_blueprint_runtime_gpu_exemplars")
        other = ("caliper_gfx_tests", "caliper_shader_tests")
        self.assertEqual(se.GPU_SHARD_SUITES["blueprint"], blueprint)
        self.assertEqual(se.GPU_SHARD_SUITES["other"], other)
        self.assertEqual(se.GPU_SHARD_SUITES["all"], other + blueprint)
        only_blueprint = self.suite_xml(*(self.case_xml(GPU_PASS_JUNIT, n) for n in blueprint))
        only_other = self.suite_xml(*(self.case_xml(GPU_PASS_JUNIT, n) for n in other))
        self.assertEqual(self.run_main(["asan", "--require-gpu", "blueprint"], only_blueprint)[0], 0)
        self.assertEqual(self.run_main(["asan", "--require-gpu", "other"], only_other)[0], 0)
        # A shard needs every one of its suites, and the all shard needs both halves.
        self.assertEqual(self.run_main(["asan", "--require-gpu", "all"], only_blueprint)[0], 1)
        self.assertEqual(self.run_main(["asan", "--require-gpu", "all"], only_other)[0], 1)
        self.assertEqual(self.run_main(["asan", "--require-gpu", "all"], GPU_PASS_JUNIT)[0], 0)
        self.assertEqual(self.run_main(["asan", "--require-gpu", "blueprint"], only_other)[0], 1)
        self.assertEqual(self.run_main(["asan", "--require-gpu", "other"], only_blueprint)[0], 1)
        no_evidence = only_blueprint.replace("[blueprint] renderer: metal", "none")
        no_evidence = no_evidence.replace("[embed] renderer: metal", "none")
        rc, out, _ = self.run_main(["asan", "--require-gpu", "blueprint"], no_evidence)
        self.assertEqual(rc, 1)
        self.assertIn("lacked native Metal execution evidence", out)
        one_missing = only_other.replace("compute pipelines", "none")
        self.assertEqual(self.run_main(["asan", "--require-gpu", "other"], one_missing)[0], 1)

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

    def test_check_pr_paths_counts_both_sides_of_renames(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)

            def git(*args: str) -> str:
                proc = subprocess.run(
                    ["git", *args],
                    cwd=repo,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                return proc.stdout.strip()

            git("init")
            git("config", "user.name", "Test")
            git("config", "user.email", "noreply@example.com")
            git("config", "commit.gpgsign", "false")

            (repo / "src").mkdir()
            (repo / "docs").mkdir()
            (repo / "site").mkdir()
            (repo / "src" / "helper.cpp").write_text("int helper() { return 42; }\n", encoding="utf-8")
            (repo / "docs" / "guide.md").write_text("# Guide\n\nDocumentation text.\n", encoding="utf-8")
            (repo / "site" / "page.html").write_text("<!doctype html><p>site</p>\n", encoding="utf-8")
            git("add", "src/helper.cpp", "docs/guide.md", "site/page.html")
            git("commit", "-m", "Base commit")
            base_sha = git("rev-parse", "HEAD")

            # Branch A: move a non-docs file into docs/ with identical content.
            git("checkout", "-b", "branch-a", base_sha)
            git("mv", "src/helper.cpp", "docs/helper.md")
            git("commit", "-m", "Move src/helper.cpp to docs/helper.md")
            branch_a = git("rev-parse", "HEAD")

            # Confirm default git diff --name-only hides the deleted source path under rename detection.
            default_diff = git("diff", "--name-only", f"{base_sha}...{branch_a}").splitlines()
            self.assertEqual(default_diff, ["docs/helper.md"])

            # Branch B: move a docs file into src/.
            git("checkout", "-b", "branch-b", base_sha)
            git("mv", "docs/guide.md", "src/guide.cpp")
            git("commit", "-m", "Move docs/guide.md to src/guide.cpp")
            branch_b = git("rev-parse", "HEAD")

            # Branch C: move a docs file into site/.
            git("checkout", "-b", "branch-c", base_sha)
            git("mv", "docs/guide.md", "site/guide.md")
            git("commit", "-m", "Move docs/guide.md to site/guide.md")
            branch_c = git("rev-parse", "HEAD")

            orig_cwd = os.getcwd()
            os.chdir(repo)
            try:
                self.assertTrue(se.check_pr_paths(base_sha, branch_a))
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = se.main(["--check-pr-paths", base_sha, branch_a])
                self.assertEqual(rc, 0)
                self.assertEqual(buf.getvalue().strip(), "native=true")

                self.assertTrue(se.check_pr_paths(base_sha, branch_b))
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = se.main(["--check-pr-paths", base_sha, branch_b])
                self.assertEqual(rc, 0)
                self.assertEqual(buf.getvalue().strip(), "native=true")

                self.assertFalse(se.check_pr_paths(base_sha, branch_c))
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = se.main(["--check-pr-paths", base_sha, branch_c])
                self.assertEqual(rc, 0)
                self.assertEqual(buf.getvalue().strip(), "native=false")
            finally:
                os.chdir(orig_cwd)


if __name__ == "__main__":
    unittest.main()
