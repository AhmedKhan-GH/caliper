"""Tests for tools/sanitize-summary.py."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("sanitize_summary", REPO_ROOT / "tools" / "sanitize-summary.py")
assert SPEC is not None and SPEC.loader is not None
ss = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ss)

LUAU_TWO_REPORTS = """/work/caliper/caliper/cmake-build-asan/_deps/luau-src/VM/src/lgc.cpp:1421:38: runtime error: -1.84467e+19 is outside the range of representable values of type 'long long'
    #0 0x105992200 in luaC_step(lua_State*, bool) lgc.cpp:1477
    #1 0x105991100 in lua_gc(lua_State*, int, int) lapi.cpp:1022
    #5 0x104cc1000 in caliper_ui::UiVm::tick() ui_vm.cpp:2052
SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior /work/caliper/caliper/cmake-build-asan/_deps/luau-src/VM/src/lgc.cpp:1421:38
/work/caliper/caliper/cmake-build-asan/_deps/luau-src/VM/src/lgc.cpp:1423:54: runtime error: signed integer overflow: -9223372036854775808 + -1 cannot be represented in type 'long long'
    #0 0x105992210 in luaC_step(lua_State*, bool) lgc.cpp:1477
    #5 0x104cc1000 in caliper_ui::UiVm::tick() ui_vm.cpp:2052
SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior /work/caliper/caliper/cmake-build-asan/_deps/luau-src/VM/src/lgc.cpp:1423:54
"""

STB_REPORT = """/work/caliper/caliper/src/builder/loaders/../../../third_party/stb/stb_image_write.h:1263:14: runtime error: left shift of negative value -128
    #0 0x105001100 in stbiw__jpg_writeBits(stbi__write_context*, int*, int*, unsigned short const*) stb_image_write.h:1263
    #1 0x105001200 in stbi_write_jpg stb_image_write.h:1580
    #2 0x104002200 in DOCTEST_ANON_FUNC_12() test_image_wav.cpp:102
SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior /work/caliper/caliper/src/builder/loaders/../../../third_party/stb/stb_image_write.h:1263:14
"""

PURE_THIRD_PARTY_REPORT = """WARNING: ThreadSanitizer: data race (pid=9001)
  Write of size 8 at 0x00010a000010 by thread T4:
    #0 0x105992200 in luaC_step(lua_State*, bool) /work/cmake-build-tsan/_deps/luau-src/VM/src/lgc.cpp:1477
    #1 0x105991100 in external_helper external_lib.cpp:88
"""


class SanitizeSummaryTest(unittest.TestCase):
    def test_luau_two_report_file_attributes_both_to_ui_vm(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "asan.100").write_text(LUAU_TWO_REPORTS, encoding="utf-8")
            rows = ss.summarize_dir(Path(tmp), repo=REPO_ROOT)
        self.assertEqual(len(rows), 2)
        self.assertEqual(sum(count for count, _, _ in rows), 2)
        for count, _, loc in rows:
            self.assertEqual(count, 1)
            self.assertEqual(loc, "src/host/ui_piece/ui_vm.cpp:2052")
            self.assertNotIn("lgc.cpp", loc)

    def test_stb_dotdot_header_attributes_to_caliper_test_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "asan.200").write_text(STB_REPORT, encoding="utf-8")
            rows = ss.summarize_dir(Path(tmp), repo=REPO_ROOT)
        self.assertEqual(len(rows), 1)
        count, _, loc = rows[0]
        self.assertEqual(count, 1)
        self.assertEqual(loc, "src/builder/loaders/tests/test_image_wav.cpp:102")
        self.assertNotIn("stb_image_write.h", loc)

    def test_pure_third_party_stack_falls_back_to_third_party(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "tsan.300").write_text(PURE_THIRD_PARTY_REPORT, encoding="utf-8")
            rows = ss.summarize_dir(Path(tmp), repo=REPO_ROOT)
        self.assertEqual(len(rows), 1)
        count, _, loc = rows[0]
        self.assertEqual(count, 1)
        self.assertEqual(loc, "third-party lgc.cpp:1477")

    def test_long_checkout_prefix_ubsan_header_preserves_diagnostic(self):
        long_prefix = "/" + "/".join(["checkout-dir"] * 8)  # > 100 chars
        report = (
            f"{long_prefix}/cmake-build-asan/_deps/luau-src/VM/src/lgc.cpp:1421:38: runtime error: "
            "-1.84467e+19 is outside the range of representable values of type 'long long'\n"
            "    #0 0x105992200 in luaC_step(lua_State*, bool) lgc.cpp:1477\n"
            "    #5 0x104cc1000 in caliper_ui::UiVm::tick() ui_vm.cpp:2052\n"
            f"SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior {long_prefix}/cmake-build-asan/_deps/luau-src/VM/src/lgc.cpp:1421:38\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "asan.400").write_text(report, encoding="utf-8")
            rows = ss.summarize_dir(Path(tmp), repo=REPO_ROOT)
        self.assertEqual(len(rows), 1)
        count, kind, loc = rows[0]
        self.assertEqual(count, 1)
        self.assertTrue(kind.startswith("lgc.cpp:1421:38: runtime error:"), kind)
        self.assertIn("-1.84467e+19 is outside the range of representable values of type 'long long'", kind)
        self.assertEqual(loc, "src/host/ui_piece/ui_vm.cpp:2052")

    def test_colocated_unknown_ubsan_fatal_tsan_and_check_failed_reports(self):
        combined = (
            "/work/caliper/caliper/cmake-build-asan/_deps/luau-src/VM/src/lgc.cpp:1421:38: runtime error: "
            "1.2766e+19 is outside the range of representable values of type 'long long'\n"
            "    #0 0x105992200 in luaC_step(lua_State*, bool) lgc.cpp:1477\n"
            "    #5 0x104cc1000 in caliper_ui::UiVm::tick() ui_vm.cpp:2052\n"
            "\n"
            "SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior /work/caliper/caliper/cmake-build-asan/_deps/luau-src/VM/src/lgc.cpp:1421:38\n"
            "<unknown>: runtime error: null pointer passed as argument 1\n"
            "    #0 0x104000100 in caliper_ui::UiVm::frame() ui_vm.cpp:4650\n"
            "FATAL: ThreadSanitizer: unexpected memory mapping 0x100000000-0x200000000\n"
            "==101==AddressSanitizer CHECK failed: asan_allocator.cpp:123 \"((ptr)) != (0)\"\n"
            "    #0 0x104000200 in DOCTEST_ANON_FUNC_12() test_image_wav.cpp:102\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "asan.500").write_text(combined, encoding="utf-8")
            rows = ss.summarize_dir(Path(tmp), repo=REPO_ROOT)
        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(count for count, _, _ in rows), 4)
        by_loc = {loc: kind for _, kind, loc in rows}
        self.assertIn("src/host/ui_piece/ui_vm.cpp:2052", by_loc)
        self.assertTrue(by_loc["src/host/ui_piece/ui_vm.cpp:2052"].startswith("lgc.cpp:1421:38: runtime error:"))
        self.assertEqual(
            by_loc["src/host/ui_piece/ui_vm.cpp:4650"],
            "<unknown>: runtime error: null pointer passed as argument 1",
        )
        self.assertEqual(
            by_loc["third-party ?"],
            "FATAL: ThreadSanitizer: unexpected memory mapping -",
        )
        self.assertEqual(
            by_loc["src/builder/loaders/tests/test_image_wav.cpp:102"],
            'AddressSanitizer CHECK failed: asan_allocator.cpp:123 "((ptr)) != (0)"',
        )


if __name__ == "__main__":
    unittest.main()
