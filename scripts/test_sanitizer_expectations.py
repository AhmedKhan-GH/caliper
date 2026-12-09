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
  <testcase name="caliper_gfx_tests" status="run"><system-out>[gfx] renderer: metal
gfx ok</system-out></testcase>
  <testcase name="caliper_shader_tests" status="run"><system-out>4 libraries, 4 compute pipelines, 0 render pipelines</system-out></testcase>
  <testcase name="caliper_blueprint_runtime_gpu" status="run"><system-out>[embed] renderer: metal
[blueprint] renderer: metal
all passed</system-out></testcase>
  <testcase name="caliper_blueprint_runtime_gpu_gallery" status="run"><system-out>[blueprint] renderer: metal</system-out></testcase>
  <testcase name="caliper_blueprint_runtime_gpu_exemplars" status="run"><system-out>[blueprint] renderer: metal</system-out></testcase>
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
            entries = se.read_expectations(Path(tmp, "e.txt"), sanitizer)
            _, _, _, failures, outputs = se.read_results(Path(tmp, "j.xml"))
            return se.judge(failures, entries, outputs=outputs)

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

    def test_unprefixed_doctest_errors_count_mismatches_and_inline_passing_diagnostics_fail(self):
        listed_base = """<?xml version="1.0"?>
<testsuite tests="1">
  <testcase name="app_hidden" status="fail"><failure message="Failed"/>
    <system-out>===============================================================================
/work/tests/test_api.cpp:1791:
TEST CASE:  api: hidden app restart

../tests/test_api.cpp:1915: FATAL ERROR: REQUIRE( restart.status == 200 ) is NOT correct!
  values: REQUIRE( 409 == 200 )
EXTRA_LINE
</system-out></testcase>
</testsuite>
"""
        crashed = listed_base.replace("EXTRA_LINE", "FATAL ERROR: test case CRASHED: SIGSEGV")
        accepted, rejected = self.run_judge("tsan", crashed)
        self.assertEqual(accepted, [])
        self.assertIn("app_hidden", dict(rejected))

        did_not_fail = listed_base.replace(
            "EXTRA_LINE",
            "ERROR: test case expected to fail did not fail as expected",
        )
        accepted, rejected = self.run_judge("tsan", did_not_fail)
        self.assertEqual(accepted, [])
        self.assertIn("un-prefixed doctest error", dict(rejected)["app_hidden"])

        extra_failed_case = listed_base.replace(
            "EXTRA_LINE",
            "[doctest] test cases:  2 |  0 passed |  2 failed | 0 skipped\n"
            "[doctest] assertions: 10 |  9 passed |  1 failed |",
        )
        accepted, rejected = self.run_judge("tsan", extra_failed_case)
        self.assertEqual(accepted, [])
        self.assertIn("failed test cases", dict(rejected)["app_hidden"])

        extra_failed_assertion = listed_base.replace(
            "EXTRA_LINE",
            "[doctest] test cases:  1 |  0 passed |  1 failed | 0 skipped\n"
            "[doctest] assertions: 10 |  8 passed |  2 failed |",
        )
        accepted, rejected = self.run_judge("tsan", extra_failed_assertion)
        self.assertEqual(accepted, [])
        self.assertIn("failed assertions", dict(rejected)["app_hidden"])

        passing_inline_ub = """<?xml version="1.0"?>
<testsuite tests="1">
  <testcase name="good" status="run"><system-out>ok
/work/src/foo.cpp:12:5: runtime error: signed integer overflow: 1 + 2
</system-out></testcase>
</testsuite>
"""
        with tempfile.TemporaryDirectory() as tmp:
            e_path = Path(tmp, "e.txt")
            j_path = Path(tmp, "j.xml")
            e_path.write_text(EXPECTATIONS, encoding="utf-8")
            j_path.write_text(passing_inline_ub, encoding="utf-8")
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}), redirect_stdout(io.StringIO()):
                self.assertEqual(se.main(["asan", str(e_path), str(j_path)]), 1)

    def test_repo_expectations_file_parses_cleanly_without_obsolete_entries(self):
        repo_exp = REPO_ROOT / "tools" / "sanitizer-expectations.txt"
        asan_entries = se.read_expectations(repo_exp, "asan")
        tsan_entries = se.read_expectations(repo_exp, "tsan")
        all_entries = asan_entries + tsan_entries
        all_tests = {e.test for e in all_entries}
        self.assertNotIn("caliper_app_session_hidden", all_tests)
        self.assertNotIn("caliper_blueprint_instrument_session", all_tests)
        self.assertNotIn("caliper_cli_app_hidden", all_tests)
        for entry in all_entries:
            rel_file, _, line_str = entry.location.rpartition(":")
            target = REPO_ROOT / rel_file
            self.assertTrue(target.is_file(), f"expectations file references missing source {rel_file}")
            line_num = int(line_str)
            total_lines = len(target.read_text(encoding="utf-8").splitlines())
            self.assertGreaterEqual(line_num, 1)
            self.assertLessEqual(line_num, total_lines, f"{entry.location} exceeds {total_lines} lines")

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

    def test_require_gpu_enforces_per_shard_metal_evidence(self):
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

                no_metal_device = GPU_PASS_JUNIT.replace("gfx ok", "SKIP: no Metal device")
                j_path.write_text(no_metal_device, encoding="utf-8")
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(se.main(["asan", str(e_path), str(j_path), "--require-gpu"]), 1)

                # Removing Metal evidence from ANY ONE required shard fails even when the other 4
                # shards keep theirs and an extra non-required test logs "[renderer] metal".
                extra_metal_junit = GPU_PASS_JUNIT.replace(
                    "</testsuite>",
                    '  <testcase name="extra_metal_suite" status="run"><system-out>[renderer] metal</system-out></testcase>\n</testsuite>',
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
                    prefix = f'<testcase name="{suite_name}" status="run"><system-out>'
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
                            se.main(["asan", str(e_path), str(j_path), "--require-gpu"]),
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
