#!/usr/bin/env python3
"""Check sanitizer suite results, report directories, GPU coverage, and PR scope.

Usage:
  sanitizer_expectations.py --check-pr-paths <base_sha> <head_sha>
  sanitizer_expectations.py --classify-paths <path...>
  sanitizer_expectations.py <asan|tsan> <expectations_file> <junit_file> [--reports-dir <dir>] [--require-gpu <all|blueprint|other>] [--ctest-exit-code <int>]

The expectations file (tools/sanitizer-expectations.txt) lists known ASan failures with four
pipe-delimited fields per line: ctest_test | test_case | diagnostic | reason. A plain failure is a
test that ctest reports as "Failed", with untruncated output, a complete [doctest] summary footer,
and no crash, abort, timeout, exception, or sanitizer diagnostic.

Under asan, a plain failure of a listed test is accepted only when every failed doctest assertion
matches a listed entry for that test on the exact TEST CASE name and the diagnostic text. The
file:line of an assertion is not a key, because it moves when lines above it change.

Under tsan, the job fails on a sanitizer report, a crash, an abort, a timeout, or an exception. A
plain failure becomes a warning annotation and does not fail the job, because the macos and asan
jobs run the same assertions, and an unlisted failure fails them. The expectations file does not
apply. A child process that ends on a signal with no report file shows as a plain failure of its
parent test.

Failed-to-start notrun testcases are always rejected, and every passed, skipped, or disabled
testcase is rejected when CTest truncates its output or when it contains inline sanitizer
diagnostics. With --ctest-exit-code, a non-zero exit status from ctest fails unless it is 8 (tests
failed) and at least one plain failure was accepted (asan) or annotated (tsan).

With --reports-dir, every non-empty, non-divider line of every sanitizer report file is accounted
for. Only deliberate crash-guard zero-page SEGV signals in test_crash_guard.cpp under ASan are
non-failing. Any UBSan, TSan, unexpected ASan, CHECK-failed, FATAL, or orphan diagnostic fails the
check even when ctest exited zero, retaining its full stack trace and first Caliper frame in the
summary.

With --require-gpu, each core native GPU suite of the named shard must execute without skips and
show its own positive native Metal execution evidence: `all` names the five suites, `blueprint` the
three Blueprint Runtime suites, and `other` the remaining two (tools/sanitize.sh test-gpu,
test-gpu-blueprint, test-gpu-other).
"""
import argparse
import importlib.util
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# doctest prints each failed assertion as "<file>:<line>: ERROR: ..." or "<file>:<line>: FATAL ERROR: ...".
FAILED_ASSERTION = re.compile(r"^(?P<file>\S+?):(?P<line>\d+): (?:FATAL )?ERROR:")
UNPREFIXED_DOCTEST_ERROR = re.compile(r"^(?:\[doctest\]\s+)?(?:FATAL )?ERROR:")
TEST_CASE_HEADER = re.compile(r"^TEST CASE:\s+(?P<name>.+?)\s*$")
SECTION_DIVIDER = re.compile(r"^={20,}\s*$")
REPORT_DIVIDER = re.compile(r"^={18,}\s*$")
TSAN_REPORTED_FOOTER = re.compile(r"^ThreadSanitizer: reported (?P<count>\d+) warnings?\s*$")
DOCTEST_ASSERTIONS = re.compile(
    r"^\[doctest\] assertions:\s*\d+\s*\|\s*\d+\s*passed\s*\|\s*(?P<failed>\d+)\s*failed\b",
    re.MULTILINE,
)
DOCTEST_CASES = re.compile(
    r"^\[doctest\] test cases:\s*\d+\s*\|\s*\d+\s*passed\s*\|\s*(?P<failed>\d+)\s*failed\b",
    re.MULTILINE,
)
DOCTEST_STATUS_FAILURE = re.compile(r"^\[doctest\] Status:\s*FAILURE!\s*$", re.MULTILINE)
CTEST_TRUNCATION_MARKER = "test output was removed since it exceeds the threshold"
# The exit status of ctest when tests failed and no other step had an error: the TEST_ERRORS bit, 0x08,
# of CTest. All 37 CI suite runs with a failed test between 6 and 12 December 2026 ended with 8.
CTEST_TESTS_FAILED = 8

FORBIDDEN_OUTPUT_MARKERS = (
    CTEST_TRUNCATION_MARKER,
    "THREW exception:",
    "TEST CASE EXCEPTION!",
    "test case CRASHED:",
    "AddressSanitizer",
    "ThreadSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "Sanitizer CHECK failed",
    "runtime error:",
)

INLINE_SANITIZER_MARKERS = (
    "ERROR: AddressSanitizer:",
    "WARNING: ThreadSanitizer:",
    "FATAL: ThreadSanitizer:",
    "ERROR: UndefinedBehaviorSanitizer:",
    "AddressSanitizer CHECK failed:",
    "ThreadSanitizer CHECK failed:",
    "UndefinedBehaviorSanitizer CHECK failed:",
    "Sanitizer CHECK failed:",
    "runtime error:",
)

CTEST_NOTRUN_ERROR_PREFIXES = (
    "Unable to find executable",
    "Required Files Missing",
    "Missing Configuration",
    "Fixture dependency failed",
    "Failed to start",
    "Invalid resource spec file",
    "Not Run",
)

REQUIRED_GPU_SUITE_MARKERS: dict[str, tuple[str, ...]] = {
    "caliper_gfx_tests": ("[gfx] renderer: metal", "[renderer] metal"),
    "caliper_shader_tests": ("compute pipelines",),
    "caliper_blueprint_runtime_gpu": (
        "[blueprint] renderer: metal",
        "[embed] renderer: metal",
        "[renderer] metal",
    ),
    "caliper_blueprint_runtime_gpu_gallery": (
        "[blueprint] renderer: metal",
        "[embed] renderer: metal",
        "[renderer] metal",
    ),
    "caliper_blueprint_runtime_gpu_exemplars": (
        "[blueprint] renderer: metal",
        "[embed] renderer: metal",
        "[renderer] metal",
    ),
}
REQUIRED_GPU_SUITES = tuple(REQUIRED_GPU_SUITE_MARKERS.keys())
# The shards of tools/sanitize.sh: test-gpu-blueprint runs the tests with the CTest label blueprint_runtime,
# test-gpu-other runs the other GPU tests, and test-gpu runs both.
BLUEPRINT_GPU_SUITES = tuple(s for s in REQUIRED_GPU_SUITES if s.startswith("caliper_blueprint_runtime_"))
GPU_SHARD_SUITES: dict[str, tuple[str, ...]] = {
    "all": REQUIRED_GPU_SUITES,
    "blueprint": BLUEPRINT_GPU_SUITES,
    "other": tuple(s for s in REQUIRED_GPU_SUITES if s not in BLUEPRINT_GPU_SUITES),
}

GPU_SKIP_MARKERS = (
    "no Metal device",
    "no embeddable GPU",
    "no offscreen canvas",
    "[caliper-tests] skipped",
)

DOCS_ONLY_PREFIXES = (
    "site/",
    "docs/",
    "design/",
    "roadmap/",
    "candidates/",
)

DOCS_ONLY_EXACT = {
    "mkdocs.yml",
    ".github/workflows/pages.yml",
}

REPORT_HEADER = re.compile(
    r"^(?:"
    r"WARNING: ThreadSanitizer\b"
    r"|(?:==\d+==)?(?:WARNING|ERROR|FATAL): (?:AddressSanitizer|ThreadSanitizer|UndefinedBehaviorSanitizer|LeakSanitizer|Sanitizer)\b"
    r"|(?:==\d+==)?(?:AddressSanitizer|ThreadSanitizer|UndefinedBehaviorSanitizer|LeakSanitizer|Sanitizer) CHECK failed:"
    r"|.+?\bruntime error:\s+"
    r")"
)
ASAN_ERROR_HEADER = re.compile(r"^(?:==\d+==)?ERROR: AddressSanitizer\b")
ASAN_ABORTING_LINE = re.compile(r"^(?:==\d+==)?ABORTING\s*$")
UBSAN_RUNTIME_HEADER = re.compile(r"^.+?\bruntime error:\s+")
UBSAN_SUMMARY_LINE = re.compile(r"^SUMMARY: UndefinedBehaviorSanitizer:")
FRAME_LINE = re.compile(r"^\s*#\d+\b")

CRASH_GUARD_ZERO_PAGE = re.compile(r"ERROR: AddressSanitizer: SEGV on unknown address 0x000000000000\b")
FIRST_FRAME0 = re.compile(r"^\s*#0\b.*$", re.MULTILINE)
CRASH_GUARD_FRAME0 = re.compile(r"test_crash_guard\.cpp:\d+\b")
CRASH_GUARD_ALLOWED_BODY = (
    re.compile(r"^==\d+==The signal is caused by a READ memory access\.$"),
    re.compile(r"^==\d+==Hint: address points to the zero page\.$"),
    re.compile(r"^\s*#\d+\b"),
    re.compile(r"^==\d+==Register values:$"),
    re.compile(
        r"^\s*(?:x\[\d+\]|fp|lr|sp|pc|cpsr|r\w+|e\w+)\s*=\s*0x[0-9a-fA-F]+"
        r"(?:\s+(?:x\[\d+\]|fp|lr|sp|pc|cpsr|r\w+|e\w+)\s*=\s*0x[0-9a-fA-F]+)*\s*$"
    ),
    re.compile(r"^AddressSanitizer can not provide additional info\.$"),
    re.compile(r"^SUMMARY: AddressSanitizer: SEGV\b"),
    re.compile(r"^Thread T\d+(?: \([^)]*\))? created by T\d+(?: \([^)]*\))? here:$"),
    re.compile(r"^==\d+==ABORTING$"),
)

_SUMMARY_MODULE = None
_REPO_INDEX_CACHE: dict[Path, tuple[set[str], dict[str, str]]] = {}


def _load_sanitize_summary():
    global _SUMMARY_MODULE
    if _SUMMARY_MODULE is None:
        summary_path = Path(__file__).resolve().parent.parent / "tools" / "sanitize-summary.py"
        spec = importlib.util.spec_from_file_location("caliper_sanitize_summary", summary_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SUMMARY_MODULE = mod
    return _SUMMARY_MODULE


def _get_repo_index(repo: Path | None = None) -> tuple[set[str], dict[str, str]]:
    repo_path = (repo if repo is not None else Path(__file__).resolve().parent.parent).resolve()
    cached = _REPO_INDEX_CACHE.get(repo_path)
    if cached is None:
        mod = _load_sanitize_summary()
        cached = mod.build_repo_index(repo_path)
        _REPO_INDEX_CACHE[repo_path] = cached
    return cached


def _attribute_report_block(block: str, repo: Path | None = None) -> str:
    mod = _load_sanitize_summary()
    repo_files, basename_map = _get_repo_index(repo)
    return mod.attribute_block(block, repo_files, basename_map)


class Entry:
    def __init__(self, test: str, test_case: str, diagnostic: str, reason: str):
        self.test = test
        self.test_case = test_case
        self.diagnostic = diagnostic
        self.reason = reason

    def matches(self, test_case: str, block_text: str) -> bool:
        return bool(test_case) and test_case == self.test_case and self.diagnostic in block_text


def is_docs_or_site_path(raw_path: str) -> bool:
    norm = raw_path.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm:
        return False
    if norm in DOCS_ONLY_EXACT:
        return True
    if norm.startswith(DOCS_ONLY_PREFIXES):
        return True
    if not norm.endswith("/") and norm.endswith(".md"):
        return True
    return False


def classify_paths(paths: list[str]) -> bool:
    """Return True when native sanitizer jobs must run, False for docs/site-only changes."""
    cleaned = [p.strip() for p in paths if p.strip()]
    if not cleaned:
        return True
    return not all(is_docs_or_site_path(p) for p in cleaned)


def check_pr_paths(base_sha: str, head_sha: str) -> bool:
    """Return True when native sanitizer jobs must run for base_sha...head_sha."""
    proc = subprocess.run(
        ["git", "diff", "--no-renames", "-z", "--name-only", f"{base_sha}...{head_sha}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print(
            f"::warning title=PR path check::git diff failed ({proc.returncode}); running native sanitizer jobs.",
            file=sys.stderr,
        )
        return True
    return classify_paths(proc.stdout.split("\0"))


def read_expectations(path: Path) -> list[Entry]:
    entries = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        parts = [p.strip() for p in raw.split("|")]
        if len(parts) != 4 or any(not p for p in parts):
            raise SystemExit(
                f"{path}:{lineno}: a line needs 4 non-empty pipe-delimited fields "
                f"(ctest_test | test_case | diagnostic | reason): {raw}"
            )
        entries.append(Entry(*parts))
    return entries


def _is_genuine_skip(status: str, skipped_elem: ET.Element | None) -> bool:
    if status == "disabled":
        return True
    if skipped_elem is None:
        return False
    msg = (skipped_elem.get("message") or "").strip()
    if status == "notrun":
        return msg.startswith("SKIP_RETURN_CODE=") or msg == "SKIP_REGULAR_EXPRESSION_MATCHED"
    return not any(msg.startswith(prefix) for prefix in CTEST_NOTRUN_ERROR_PREFIXES)


def read_results(
    junit: Path,
) -> tuple[set[str], set[str], set[str], dict[str, tuple[str, str]], dict[str, str]]:
    """Return (all_names, ran_names, skipped_names, failures, outputs)."""
    all_names: set[str] = set()
    ran_names: set[str] = set()
    skipped_names: set[str] = set()
    failures: dict[str, tuple[str, str]] = {}
    outputs: dict[str, str] = {}
    for case in ET.parse(junit).getroot().iter("testcase"):
        name = case.get("name", "")
        all_names.add(name)
        status = case.get("status", "")
        out = case.findtext("system-out") or ""
        outputs[name] = out
        failure = case.find("failure")
        error = case.find("error")
        skipped_elem = case.find("skipped")
        if status == "fail" or failure is not None or error is not None:
            ran_names.add(name)
            if failure is not None:
                message = failure.get("message", "")
            elif error is not None:
                message = error.get("message", "") or "error"
            else:
                message = "fail"
            failures[name] = (message, out)
        elif _is_genuine_skip(status, skipped_elem):
            skipped_names.add(name)
        elif status == "notrun" or skipped_elem is not None:
            reason = (skipped_elem.get("message") or "").strip() if skipped_elem is not None else ""
            failures[name] = (f"notrun: {reason}" if reason else "notrun", out)
        else:
            ran_names.add(name)
    return all_names, ran_names, skipped_names, failures, outputs


def parse_failed_assertions(output: str) -> list[tuple[str, str, str, str]]:
    """Parse failed doctest assertions into (file, line, test_case, block_text)."""
    assertions: list[tuple[str, str, str, str]] = []
    current_case = ""
    active: tuple[str, str, str, list[str]] | None = None

    def flush() -> None:
        nonlocal active
        if active is not None:
            f, ln, tc, lines = active
            assertions.append((f, ln, tc, "\n".join(lines)))
            active = None

    for line in output.splitlines():
        if SECTION_DIVIDER.match(line):
            flush()
            current_case = ""
            continue
        case_match = TEST_CASE_HEADER.match(line)
        if case_match:
            flush()
            current_case = case_match.group("name")
            continue
        assert_match = FAILED_ASSERTION.match(line)
        if assert_match:
            flush()
            active = (assert_match.group("file"), assert_match.group("line"), current_case, [line])
            continue
        if active is not None:
            if line.startswith((" ", "\t")):
                active[3].append(line)
            else:
                flush()
    flush()
    return assertions


def plain_failure(message: str, output: str) -> tuple[list[tuple[str, str, str, str]], str]:
    """Return (failed assertions, "") for a plain doctest failure, or ([], why it is not one)."""
    if message != "Failed":
        return [], f"ended with '{message}', not a plain failure"
    forbidden = next((m for m in FORBIDDEN_OUTPUT_MARKERS if m in output), None)
    if forbidden is not None:
        return [], f"output contains '{forbidden}'"
    unprefixed = next(
        (line.strip() for line in output.splitlines() if UNPREFIXED_DOCTEST_ERROR.match(line)),
        None,
    )
    if unprefixed is not None:
        return [], f"un-prefixed doctest error: {unprefixed}"
    found = parse_failed_assertions(output)
    if not found:
        return [], "failed without a failed assertion in its output"
    m_assert = DOCTEST_ASSERTIONS.search(output)
    m_cases = DOCTEST_CASES.search(output)
    if m_assert is None or m_cases is None or DOCTEST_STATUS_FAILURE.search(output) is None:
        return [], "incomplete doctest output: missing [doctest] summary footer"
    reported_asserts = int(m_assert.group("failed"))
    if reported_asserts != len(found):
        return [], f"doctest reported {reported_asserts} failed assertions, parsed {len(found)}"
    reported_cases = int(m_cases.group("failed"))
    distinct_cases = len({tc for _, _, tc, _ in found if tc})
    if reported_cases < 1 or reported_cases != distinct_cases:
        return (
            [],
            f"doctest reported {reported_cases} failed test cases, parsed {distinct_cases} failed test cases",
        )
    missing_case = next((f"{f}:{ln}" for f, ln, tc, _ in found if not tc), None)
    if missing_case is not None:
        return [], f"failed assertion without a TEST CASE header: {missing_case}"
    return found, ""


def judge(
    sanitizer: str,
    failures: dict[str, tuple[str, str]],
    entries: list[Entry],
    outputs: dict[str, str] | None = None,
    skipped_names: set[str] | None = None,
):
    """Return (accepted, annotated, rejected).

    accepted is [(test, entries that matched)]: listed plain failures under asan.
    annotated is [(test, [(file, line, test_case, first line of the assertion)])]: plain failures under
    tsan, which do not fail the job.
    rejected is [(test, why)].
    """
    accepted, annotated, rejected = [], [], []
    for test, (message, output) in sorted(failures.items()):
        found, why = plain_failure(message, output)
        if sanitizer == "tsan":
            if why:
                rejected.append((test, why))
            else:
                annotated.append((test, [(f, ln, tc, block.splitlines()[0]) for f, ln, tc, block in found]))
            continue
        listed = [e for e in entries if e.test == test]
        if not listed:
            rejected.append((test, f"not in the list ({message})"))
            continue
        if why:
            rejected.append((test, why))
            continue
        unmatched = []
        matched_entries: list[Entry] = []
        seen_ids: set[int] = set()
        for f, ln, tc, block_text in found:
            hits = [e for e in listed if e.matches(tc, block_text)]
            if not hits:
                if any(e.test_case == tc for e in listed):
                    unmatched.append(f"{f}:{ln} (diagnostic mismatch in '{tc}')")
                else:
                    unmatched.append(f"{f}:{ln} in '{tc}'")
            else:
                for e in hits:
                    if id(e) not in seen_ids:
                        seen_ids.add(id(e))
                        matched_entries.append(e)
        if unmatched:
            rejected.append((test, "failed outside listed assertions: " + ", ".join(unmatched)))
            continue
        accepted.append((test, matched_entries))

    if outputs is not None:
        for test, out in sorted(outputs.items()):
            if test in failures:
                continue
            outcome = "skipped" if skipped_names and test in skipped_names else "passed"
            if CTEST_TRUNCATION_MARKER in out:
                rejected.append((test, f"{outcome} with truncated CTest output"))
                continue
            marker = next((m for m in INLINE_SANITIZER_MARKERS if m in out), None)
            if marker is not None:
                rejected.append((test, f"{outcome} with inline sanitizer diagnostic '{marker}'"))

    return accepted, annotated, rejected


def check_gpu_coverage(
    ran_names: set[str],
    skipped_names: set[str],
    outputs: dict[str, str],
    shard: str = "all",
) -> list[str]:
    """Verify each core native GPU suite of the shard ran with its own Metal execution evidence."""
    errors: list[str] = []
    for suite in GPU_SHARD_SUITES[shard]:
        markers = REQUIRED_GPU_SUITE_MARKERS[suite]
        if suite in skipped_names:
            errors.append(f"required GPU suite {suite} was skipped")
            continue
        if suite not in ran_names:
            errors.append(f"required GPU suite {suite} did not run")
            continue
        out = outputs.get(suite, "")
        if CTEST_TRUNCATION_MARKER in out:
            errors.append(f"required GPU suite {suite} had truncated CTest output")
        if any(skip in out for skip in GPU_SKIP_MARKERS):
            errors.append(f"required GPU suite {suite} reported missing Metal device")
        if not any(m in out for m in markers):
            errors.append(
                f"required GPU suite {suite} lacked native Metal execution evidence ({' or '.join(markers)})"
            )
    return errors


def _first_frame0(block: str) -> str:
    m = FIRST_FRAME0.search(block)
    return m.group(0).strip() if m else ""


def _is_deliberate_crash_guard_signal(block: str, head: str) -> tuple[bool, str]:
    if not CRASH_GUARD_ZERO_PAGE.search(head):
        return False, ""
    frame0 = _first_frame0(block)
    if not CRASH_GUARD_FRAME0.search(frame0):
        return False, ""
    lines = block.splitlines()
    for raw_line in lines[1:]:
        stripped = raw_line.strip()
        if not stripped:
            continue
        if not any(pat.match(raw_line) or pat.match(stripped) for pat in CRASH_GUARD_ALLOWED_BODY):
            return False, ""
    return True, f"test_crash_guard.cpp deliberate zero-page SEGV ({frame0})"


def _parse_report_blocks(text: str) -> list[tuple[str, str, str]]:
    """Split a sanitizer report file into (kind, head, block_text) without dropping any diagnostic line."""
    blocks: list[tuple[str, str, str]] = []
    active_kind: str | None = None
    active_lines: list[str] = []

    def flush() -> None:
        nonlocal active_kind, active_lines
        if active_kind is not None and active_lines:
            # Strip leading/trailing blank lines while preserving internal report structure.
            while active_lines and not active_lines[0].strip():
                active_lines.pop(0)
            while active_lines and not active_lines[-1].strip():
                active_lines.pop()
            if active_lines:
                head = active_lines[0].strip()
                blocks.append((active_kind, head, "\n".join(active_lines)))
        active_kind = None
        active_lines = []

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            if active_kind == "orphan":
                flush()
            elif active_kind is not None:
                active_lines.append(raw_line)
            continue

        if REPORT_DIVIDER.match(stripped):
            flush()
            continue

        if active_kind is None:
            m_footer = TSAN_REPORTED_FOOTER.match(stripped)
            if m_footer is not None:
                tsan_blocks = sum(1 for k, h, _ in blocks if k != "orphan" and "ThreadSanitizer" in h)
                if tsan_blocks > 0 and int(m_footer.group("count")) == tsan_blocks:
                    continue

        if REPORT_HEADER.match(stripped):
            flush()
            if ASAN_ERROR_HEADER.match(stripped):
                active_kind = "asan"
            elif UBSAN_RUNTIME_HEADER.match(stripped) and not re.match(
                r"^(?:==\d+==)?(?:WARNING|ERROR|FATAL):\s+", stripped
            ):
                active_kind = "ubsan"
            else:
                active_kind = "other"
            active_lines = [raw_line]
            continue

        if active_kind == "asan":
            active_lines.append(raw_line)
            if ASAN_ABORTING_LINE.match(stripped):
                flush()
            continue

        if active_kind == "ubsan":
            if UBSAN_SUMMARY_LINE.match(stripped):
                active_lines.append(raw_line)
                flush()
            elif FRAME_LINE.match(raw_line):
                active_lines.append(raw_line)
            else:
                flush()
                active_kind = "orphan"
                active_lines = [raw_line]
            continue

        if active_kind == "other":
            active_lines.append(raw_line)
            continue

        if active_kind == "orphan":
            active_lines.append(raw_line)
            continue

        active_kind = "orphan"
        active_lines = [raw_line]

    flush()
    return blocks


def review_reports(
    sanitizer: str,
    reports_dir: Path,
    repo: Path | None = None,
) -> tuple[list[tuple[str, str]], list[tuple[str, str, str, str]]]:
    """Review sanitizer report files under reports_dir.

    Returns (deliberate_signals, unexpected_reports), where:
      - deliberate_signals is [(filename, summary_text)]
      - unexpected_reports is [(filename, header, first_caliper_frame, full_block_text)]
    """
    deliberate: list[tuple[str, str]] = []
    unexpected: list[tuple[str, str, str, str]] = []
    if not reports_dir.is_dir():
        return deliberate, unexpected

    for entry in sorted(reports_dir.iterdir()):
        if not entry.is_file():
            continue
        text = entry.read_text(encoding="utf-8", errors="replace")
        for kind, head, block_text in _parse_report_blocks(text):
            if sanitizer == "asan" and kind == "asan":
                ok_crash, crash_desc = _is_deliberate_crash_guard_signal(block_text, head)
                if ok_crash:
                    deliberate.append((entry.name, crash_desc))
                    continue
            caliper_frame = _attribute_report_block(block_text, repo=repo)
            unexpected.append((entry.name, head, caliper_frame, block_text))
    return deliberate, unexpected


def cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render(
    sanitizer: str,
    suite: str,
    accepted,
    rejected,
    entries: list[Entry],
    ran_names: set[str],
    gpu_errors: list[str] | None = None,
    deliberate_signals: list[tuple[str, str]] | None = None,
    unexpected_reports: list[tuple[str, str, str, str]] | None = None,
    ctest_errors: list[str] | None = None,
    annotated=None,
) -> str:
    gpu_errors = gpu_errors or []
    deliberate_signals = deliberate_signals or []
    unexpected_reports = unexpected_reports or []
    ctest_errors = ctest_errors or []
    annotated = annotated or []

    lines = [f"### Test Failures, {sanitizer.upper()} {suite}", ""]
    if rejected:
        lines += ["#### Failures That Fail the Job", "", "| Test | Why It Fails the Job |", "|---|---|"]
        lines += [f"| {cell(t)} | {cell(why)} |" for t, why in rejected] + [""]
    if ctest_errors:
        lines += ["#### CTest Exit Status Errors", "", "| Error |", "|---|"]
        lines += [f"| {cell(err)} |" for err in ctest_errors] + [""]
    if gpu_errors:
        lines += ["#### GPU Coverage Errors", "", "| Error |", "|---|"]
        lines += [f"| {cell(err)} |" for err in gpu_errors] + [""]
    if unexpected_reports:
        lines += [
            "#### Unexpected Sanitizer Reports",
            "",
            "| Report File | First Caliper Frame | Header |",
            "|---|---|---|",
        ]
        lines += [
            f"| {cell(fn)} | {cell(frame)} | {cell(head)} |"
            for fn, head, frame, _ in unexpected_reports
        ] + [""]
        lines += ["```text"]
        for idx, (fn, _head, frame, full_block) in enumerate(unexpected_reports):
            if idx > 0:
                lines.append("")
            lines.append(f"== {fn} (First Caliper Frame: {frame}) ==")
            lines.append(full_block)
        lines += ["```", ""]
    if annotated:
        lines += [
            "#### Assertion Failures Without a Sanitizer Finding",
            "",
            "These tests failed an assertion with no crash, timeout, or exception, and the suite has no "
            "sanitizer report. They do not fail the tsan job. The macos and asan jobs run the same "
            "assertions, and an unlisted failure fails them.",
            "",
            "| Test | Location | Test Case | Assertion |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {cell(t)} | {cell(f)}:{ln} | {cell(tc)} | {cell(first)} |"
            for t, found in annotated
            for f, ln, tc, first in found
        ] + [""]
    if accepted:
        lines += [
            "#### Listed Failures in This Run",
            "",
            "These tests failed as tools/sanitizer-expectations.txt lists them. They do not fail the job.",
            "",
            "| Test | Test Case | Diagnostic | Reason |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {cell(t)} | {cell(e.test_case)} | {cell(e.diagnostic)} | {cell(e.reason)} |"
            for t, es in accepted
            for e in es
        ] + [""]
    if deliberate_signals:
        lines += ["#### Deliberate Crash-Guard Signals", "", "| Report File | Signal |", "|---|---|"]
        lines += [f"| {cell(fn)} | {cell(desc)} |" for fn, desc in deliberate_signals] + [""]
    hit_ids = {id(e) for _, es in accepted for e in es}
    quiet = [e for e in entries if e.test in ran_names and id(e) not in hit_ids]
    if quiet:
        lines += ["#### Listed Failures That Did Not Occur", "", "| Test | Test Case |", "|---|---|"]
        lines += [f"| {cell(e.test)} | {cell(e.test_case)} |" for e in quiet] + [""]
    if not (rejected or accepted or annotated or gpu_errors or unexpected_reports or ctest_errors):
        lines += ["No test failed.", ""]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check sanitizer JUnit results, report files, GPU coverage, and PR scope."
    )
    parser.add_argument(
        "--check-pr-paths",
        nargs=2,
        metavar=("BASE_SHA", "HEAD_SHA"),
        help="Inspect git diff BASE_SHA...HEAD_SHA and print native=true or native=false.",
    )
    parser.add_argument(
        "--classify-paths",
        nargs="+",
        metavar="PATH",
        help="Classify changed paths and print native=true or native=false.",
    )
    parser.add_argument("--reports-dir", type=Path, help="Directory of sanitizer report files to review.")
    parser.add_argument(
        "--require-gpu",
        choices=sorted(GPU_SHARD_SUITES),
        default=None,
        help="Require each core native GPU suite of the named shard to execute with native Metal evidence.",
    )
    parser.add_argument(
        "--ctest-exit-code",
        type=int,
        default=None,
        help="Exit status returned by ctest. A non-zero exit fails unless a plain failure is accepted or annotated.",
    )
    parser.add_argument("positional", nargs="*", help="<asan|tsan> <expectations_file> <junit_file>")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.check_pr_paths:
        native = check_pr_paths(args.check_pr_paths[0], args.check_pr_paths[1])
        print(f"native={'true' if native else 'false'}")
        return 0

    if args.classify_paths is not None:
        native = classify_paths(args.classify_paths)
        print(f"native={'true' if native else 'false'}")
        return 0

    if len(args.positional) != 3 or args.positional[0] not in ("asan", "tsan"):
        parser.print_usage(sys.stderr)
        return 2

    sanitizer = args.positional[0]
    expectations = Path(args.positional[1])
    junit = Path(args.positional[2])

    if not expectations.is_file():
        print(f"::error title=Sanitizer expectations::{expectations} is missing.")
        return 1

    if not junit.is_file():
        print(
            f"::error title=Sanitizer results::{junit} is missing: ctest wrote no results, so no test is known to pass."
        )
        return 1

    if args.reports_dir is not None and not args.reports_dir.is_dir():
        print(
            f"::error title=Sanitizer reports::{args.reports_dir} is missing or not a directory: "
            "sanitizer reports cannot be verified."
        )
        return 1

    # The list applies to asan only. It is still read under tsan, thus a malformed line fails both jobs.
    entries = read_expectations(expectations)
    if sanitizer == "tsan":
        entries = []
    all_names, ran_names, skipped_names, failures, outputs = read_results(junit)
    if not all_names:
        print(f"::error title=Sanitizer results::{junit} lists no test: the label filter selected nothing.")
        return 1
    if not ran_names:
        print(
            f"::error title=Sanitizer results::{junit} has zero executed tests: every listed test was skipped or not run."
        )
        return 1

    accepted, annotated, rejected = judge(
        sanitizer, failures, entries, outputs=outputs, skipped_names=skipped_names
    )
    gpu_errors = (
        check_gpu_coverage(ran_names, skipped_names, outputs, args.require_gpu) if args.require_gpu else []
    )
    deliberate_signals: list[tuple[str, str]] = []
    unexpected_reports: list[tuple[str, str, str, str]] = []
    if args.reports_dir is not None:
        deliberate_signals, unexpected_reports = review_reports(sanitizer, args.reports_dir)
    # A report file names a process, not a test. Thus with a report in the suite, no plain failure is
    # known to be free of a sanitizer finding.
    if unexpected_reports and annotated:
        rejected += [(test, "plain failure in a suite with a sanitizer report") for test, _ in annotated]
        rejected.sort()
        annotated = []
    ctest_errors: list[str] = []
    if args.ctest_exit_code not in (None, 0):
        if not accepted and not annotated:
            ctest_errors.append(
                f"ctest exited with status {args.ctest_exit_code} without any accepted or annotated plain failure"
            )
        elif args.ctest_exit_code != CTEST_TESTS_FAILED:
            ctest_errors.append(
                f"ctest exited with status {args.ctest_exit_code}, not {CTEST_TESTS_FAILED} (tests failed)"
            )

    suite = junit.stem.removeprefix("sanitize-junit-")
    text = render(
        sanitizer,
        suite,
        accepted,
        rejected,
        entries,
        ran_names,
        gpu_errors=gpu_errors,
        deliberate_signals=deliberate_signals,
        unexpected_reports=unexpected_reports,
        ctest_errors=ctest_errors,
        annotated=annotated,
    )
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as out:
            out.write(text + "\n")
    else:
        print(text)

    for test, es in accepted:
        for e in es:
            print(f"::warning title=Known {sanitizer} failure::{test}, {e.test_case}: {e.reason}")
    for test, found in annotated:
        for f, ln, tc, first in found:
            print(
                f"::warning title={sanitizer} assertion failure without a sanitizer finding::"
                f"{test}, {tc}: {first} (not blocking)"
            )
    for test, why in rejected:
        print(f"::error title={sanitizer} failure::{test}: {why}")
    for err in ctest_errors:
        print(f"::error title=CTest exit status::{err}")
    for err in gpu_errors:
        print(f"::error title=GPU coverage::{err}")
    for fn, head, frame, _ in unexpected_reports:
        print(f"::error title=Unexpected sanitizer report::{fn} (@ {frame}): {head}")

    return 1 if (rejected or gpu_errors or unexpected_reports or ctest_errors) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
