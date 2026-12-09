#!/usr/bin/env python3
"""Check sanitizer suite results, report directories, GPU coverage, and PR scope.

Usage:
  sanitizer_expectations.py --check-pr-paths <base_sha> <head_sha>
  sanitizer_expectations.py --classify-paths <path...>
  sanitizer_expectations.py <asan|tsan> <expectations_file> <junit_file> [--reports-dir <dir>] [--require-gpu]

The expectations file (tools/sanitizer-expectations.txt) uses six pipe-delimited fields per line:
sanitizers | ctest_test | file:line | test_case | diagnostic | reason. A failure of a listed test
is accepted only when ctest reports a plain failure ("Failed", with no crash, abort, timeout,
exception, or sanitizer diagnostic in its output) and every failed doctest assertion matches a
listed entry for that test and sanitizer on file:line, exact TEST CASE name, and diagnostic text.

With --reports-dir, every sanitizer report file is split into individual report blocks. Deliberate
crash-guard zero-page signals in test_crash_guard.cpp and the two known upstream third-party UBSan
findings (Luau lgc.cpp and stb_image_write.h) are recorded in the summary under ASan. Any other
report block fails the check even when ctest exited zero.

With --require-gpu, the five core native GPU suites must execute without skips and show positive
native Metal execution evidence.
"""
import argparse
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# doctest prints each failed assertion as "<file>:<line>: ERROR: ..." or "<file>:<line>: FATAL ERROR: ...".
FAILED_ASSERTION = re.compile(r"^(?P<file>\S+?):(?P<line>\d+): (?:FATAL )?ERROR:")
TEST_CASE_HEADER = re.compile(r"^TEST CASE:\s+(?P<name>.+?)\s*$")
SECTION_DIVIDER = re.compile(r"^={20,}\s*$")

FORBIDDEN_OUTPUT_MARKERS = (
    "THREW exception:",
    "TEST CASE EXCEPTION!",
    "ERROR: AddressSanitizer:",
    "WARNING: ThreadSanitizer:",
    "runtime error:",
)

REQUIRED_GPU_SUITES = (
    "caliper_gfx_tests",
    "caliper_shader_tests",
    "caliper_blueprint_runtime_gpu",
    "caliper_blueprint_runtime_gpu_gallery",
    "caliper_blueprint_runtime_gpu_exemplars",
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

REPORT_SPLIT = re.compile(
    r"(?=WARNING: ThreadSanitizer|(?:==\d+==)?ERROR: AddressSanitizer|^[^\n]+:\d+:\d+: runtime error:)",
    re.MULTILINE,
)

UBSAN_HEADER = re.compile(r"^(?P<path>[^\n]+):(?P<line>\d+):(?P<col>\d+): runtime error: (?P<msg>.*)$")
CRASH_GUARD_ZERO_PAGE = re.compile(r"ERROR: AddressSanitizer: SEGV on unknown address 0x000000000000\b")
FIRST_FRAME0 = re.compile(r"^\s*#0\b.*$", re.MULTILINE)
CRASH_GUARD_FRAME0 = re.compile(r"test_crash_guard\.cpp:\d+\b")
LUAU_STEP_FRAME0 = re.compile(r"\bluaC_step\b")
STB_WRITE_BITS_FRAME0 = re.compile(r"\bstbiw__jpg_writeBits\b")


class Entry:
    def __init__(
        self,
        sanitizers: set[str],
        test: str,
        location: str,
        test_case: str,
        diagnostic: str,
        reason: str,
    ):
        self.sanitizers = sanitizers
        self.test = test
        self.location = location
        self.test_case = test_case
        self.diagnostic = diagnostic
        self.reason = reason

    def matches_location(self, file: str, line: str) -> bool:
        path, _, number = self.location.rpartition(":")
        return number == line and (file == path or file.endswith("/" + path))

    def matches(self, file: str, line: str, test_case: str, block_text: str) -> bool:
        return (
            self.matches_location(file, line)
            and bool(test_case)
            and test_case == self.test_case
            and self.diagnostic in block_text
        )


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
        ["git", "diff", "--name-only", f"{base_sha}...{head_sha}"],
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
    return classify_paths(proc.stdout.splitlines())


def read_expectations(path: Path, sanitizer: str) -> list[Entry]:
    entries = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        parts = [p.strip() for p in raw.split("|")]
        if len(parts) != 6 or any(not p for p in parts):
            raise SystemExit(
                f"{path}:{lineno}: a line needs 6 non-empty pipe-delimited fields "
                f"(sanitizers | ctest_test | file:line | test_case | diagnostic | reason): {raw}"
            )
        san_raw, test, location, test_case, diagnostic, reason = parts
        loc_file, sep, loc_line = location.rpartition(":")
        if not sep or not loc_file or not loc_line.isdigit():
            raise SystemExit(f"{path}:{lineno}: invalid file:line location: {location}")
        sanitizers = {s.strip() for s in san_raw.split(",") if s.strip()}
        if not sanitizers or not sanitizers <= {"asan", "tsan"}:
            raise SystemExit(f"{path}:{lineno}: unknown sanitizer in: {raw}")
        if sanitizer in sanitizers:
            entries.append(Entry(sanitizers, test, location, test_case, diagnostic, reason))
    return entries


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
        skipped = status == "notrun" or case.find("skipped") is not None
        out = case.findtext("system-out") or ""
        if skipped:
            skipped_names.add(name)
        else:
            ran_names.add(name)
            outputs[name] = out
        failure = case.find("failure")
        if status == "fail" or failure is not None or case.find("error") is not None:
            message = failure.get("message", "") if failure is not None else "error"
            failures[name] = (message, out)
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


def judge(failures: dict[str, tuple[str, str]], entries: list[Entry]):
    """Return (accepted [(test, entries that matched)], rejected [(test, why)])."""
    accepted, rejected = [], []
    for test, (message, output) in sorted(failures.items()):
        listed = [e for e in entries if e.test == test]
        if not listed:
            rejected.append((test, f"not in the list ({message})"))
            continue
        if message != "Failed":
            rejected.append((test, f"ended with '{message}', not a plain failure"))
            continue
        forbidden = next((m for m in FORBIDDEN_OUTPUT_MARKERS if m in output), None)
        if forbidden is not None:
            rejected.append((test, f"output contains '{forbidden}'"))
            continue
        found = parse_failed_assertions(output)
        if not found:
            rejected.append((test, "failed without a failed assertion in its output"))
            continue
        unmatched = []
        matched_entries: list[Entry] = []
        seen_ids: set[int] = set()
        for f, ln, tc, block_text in found:
            hits = [e for e in listed if e.matches(f, ln, tc, block_text)]
            if not hits:
                if not tc:
                    unmatched.append(f"{f}:{ln} (missing TEST CASE header)")
                elif any(e.matches_location(f, ln) for e in listed):
                    unmatched.append(f"{f}:{ln} (case or diagnostic mismatch in '{tc}')")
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
    return accepted, rejected


def check_gpu_coverage(
    ran_names: set[str],
    skipped_names: set[str],
    outputs: dict[str, str],
) -> list[str]:
    """Verify the five core native GPU suites ran with positive Metal execution evidence."""
    errors: list[str] = []
    for suite in REQUIRED_GPU_SUITES:
        if suite in skipped_names:
            errors.append(f"required GPU suite {suite} was skipped")
        elif suite not in ran_names:
            errors.append(f"required GPU suite {suite} did not run")
    for suite in REQUIRED_GPU_SUITES:
        out = outputs.get(suite, "")
        if "no Metal device" in out or "no embeddable GPU" in out:
            errors.append(f"required GPU suite {suite} reported missing Metal device")
    if not any(
        ("[embed] renderer: metal" in out or "[renderer] metal" in out) for out in outputs.values()
    ):
        errors.append("no executed GPU suite logged native Metal renderer initialization")
    if "caliper_shader_tests" in ran_names and "compute pipelines" not in outputs.get(
        "caliper_shader_tests", ""
    ):
        errors.append("caliper_shader_tests output lacked Metal 'compute pipelines' verification")
    return errors


def _normalize_path(raw: str) -> str:
    return os.path.normpath(raw.strip()).replace("\\", "/")


def _first_frame0(block: str) -> str:
    m = FIRST_FRAME0.search(block)
    return m.group(0).strip() if m else ""


def _is_known_third_party_ub(block: str, head: str) -> tuple[bool, str]:
    if "AddressSanitizer" in block or "ThreadSanitizer" in block:
        return False, ""
    m = UBSAN_HEADER.match(head)
    if not m:
        return False, ""
    norm = _normalize_path(m.group("path"))
    msg = m.group("msg")
    frame0 = _first_frame0(block)
    if norm.endswith("_deps/luau-src/VM/src/lgc.cpp"):
        if (
            "is outside the range of representable values of type 'long long'" in msg
            or "signed integer overflow:" in msg
        ) and LUAU_STEP_FRAME0.search(frame0):
            return True, f"Luau 0.748 lgc.cpp:{m.group('line')} in luaC_step ({msg})"
    if norm.endswith("third_party/stb/stb_image_write.h"):
        if "left shift of negative value" in msg and STB_WRITE_BITS_FRAME0.search(frame0):
            return True, f"stb_image_write.h:{m.group('line')} in stbiw__jpg_writeBits ({msg})"
    return False, ""


def _is_deliberate_crash_guard_signal(block: str, head: str) -> tuple[bool, str]:
    if "WARNING: ThreadSanitizer" in block or "runtime error:" in block:
        return False, ""
    frame0 = _first_frame0(block)
    if CRASH_GUARD_ZERO_PAGE.search(head) and CRASH_GUARD_FRAME0.search(frame0):
        return True, f"test_crash_guard.cpp deliberate zero-page SEGV ({frame0})"
    return False, ""


def review_reports(
    sanitizer: str,
    reports_dir: Path,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Review sanitizer report files under reports_dir.

    Returns (deliberate_signals, known_third_party_ub, unexpected_reports), each as
    [(filename, summary_text)].
    """
    deliberate: list[tuple[str, str]] = []
    known_ub: list[tuple[str, str]] = []
    unexpected: list[tuple[str, str]] = []
    if not reports_dir.is_dir():
        return deliberate, known_ub, unexpected

    for entry in sorted(reports_dir.iterdir()):
        if not entry.is_file():
            continue
        text = entry.read_text(encoding="utf-8", errors="replace")
        chunks = REPORT_SPLIT.split(text)
        classified_any = False
        for raw_chunk in chunks:
            block = raw_chunk.strip()
            if not block:
                continue
            head = block.splitlines()[0].strip()
            is_report = (
                head.startswith("WARNING: ThreadSanitizer")
                or bool(re.match(r"^(?:==\d+==)?ERROR: AddressSanitizer", head))
                or bool(UBSAN_HEADER.match(head))
            )
            if not is_report:
                continue
            classified_any = True
            if sanitizer == "asan":
                ok_crash, crash_desc = _is_deliberate_crash_guard_signal(block, head)
                if ok_crash:
                    deliberate.append((entry.name, crash_desc))
                    continue
                ok_ub, ub_desc = _is_known_third_party_ub(block, head)
                if ok_ub:
                    known_ub.append((entry.name, ub_desc))
                    continue
            unexpected.append((entry.name, head))

        if not classified_any:
            meaningful = [
                line.strip()
                for line in text.splitlines()
                if line.strip() and not SECTION_DIVIDER.match(line.strip())
            ]
            if meaningful:
                unexpected.append((entry.name, meaningful[0]))
    return deliberate, known_ub, unexpected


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
    known_third_party_ub: list[tuple[str, str]] | None = None,
    unexpected_reports: list[tuple[str, str]] | None = None,
) -> str:
    gpu_errors = gpu_errors or []
    deliberate_signals = deliberate_signals or []
    known_third_party_ub = known_third_party_ub or []
    unexpected_reports = unexpected_reports or []

    lines = [f"### Known Failures, {sanitizer.upper()} {suite}", ""]
    if rejected:
        lines += ["#### Failures Outside the List", "", "| Test | Why It Fails the Job |", "|---|---|"]
        lines += [f"| {cell(t)} | {cell(why)} |" for t, why in rejected] + [""]
    if gpu_errors:
        lines += ["#### GPU Coverage Errors", "", "| Error |", "|---|"]
        lines += [f"| {cell(err)} |" for err in gpu_errors] + [""]
    if unexpected_reports:
        lines += ["#### Unexpected Sanitizer Reports", "", "| Report File | Header |", "|---|---|"]
        lines += [f"| {cell(fn)} | {cell(head)} |" for fn, head in unexpected_reports] + [""]
    if accepted:
        lines += [
            "#### Listed Failures in This Run",
            "",
            "These tests failed as tools/sanitizer-expectations.txt lists them. They do not fail the job.",
            "",
            "| Test | Location | Test Case | Reason |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {cell(t)} | {cell(e.location)} | {cell(e.test_case)} | {cell(e.reason)} |"
            for t, es in accepted
            for e in es
        ] + [""]
    if deliberate_signals:
        lines += ["#### Deliberate Crash-Guard Signals", "", "| Report File | Signal |", "|---|---|"]
        lines += [f"| {cell(fn)} | {cell(desc)} |" for fn, desc in deliberate_signals] + [""]
    if known_third_party_ub:
        lines += [
            "#### Known Third-Party UBSan Findings",
            "",
            "| Report File | Upstream Finding |",
            "|---|---|",
        ]
        lines += [f"| {cell(fn)} | {cell(desc)} |" for fn, desc in known_third_party_ub] + [""]
    hit_ids = {id(e) for _, es in accepted for e in es}
    quiet = [e for e in entries if e.test in ran_names and id(e) not in hit_ids]
    if quiet:
        lines += ["#### Listed Failures That Did Not Occur", "", "| Test | Location |", "|---|---|"]
        lines += [f"| {cell(e.test)} | {cell(e.location)} |" for e in quiet] + [""]
    if not rejected and not accepted and not gpu_errors and not unexpected_reports:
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
        action="store_true",
        help="Require all five core native GPU suites to execute with native Metal evidence.",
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

    if not junit.is_file():
        print(
            f"::error title=Sanitizer results::{junit} is missing: ctest wrote no results, so no test is known to pass."
        )
        return 1

    entries = read_expectations(expectations, sanitizer)
    all_names, ran_names, skipped_names, failures, outputs = read_results(junit)
    if not all_names:
        print(f"::error title=Sanitizer results::{junit} lists no test: the label filter selected nothing.")
        return 1
    if not ran_names:
        print(
            f"::error title=Sanitizer results::{junit} has zero executed tests: every listed test was skipped or not run."
        )
        return 1

    accepted, rejected = judge(failures, entries)
    gpu_errors = check_gpu_coverage(ran_names, skipped_names, outputs) if args.require_gpu else []
    deliberate_signals: list[tuple[str, str]] = []
    known_third_party_ub: list[tuple[str, str]] = []
    unexpected_reports: list[tuple[str, str]] = []
    if args.reports_dir is not None:
        deliberate_signals, known_third_party_ub, unexpected_reports = review_reports(
            sanitizer, args.reports_dir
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
        known_third_party_ub=known_third_party_ub,
        unexpected_reports=unexpected_reports,
    )
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as out:
            out.write(text + "\n")
    else:
        print(text)

    for test, es in accepted:
        for e in es:
            print(f"::warning title=Known {sanitizer} failure::{test} at {e.location}: {e.reason}")
    for fn, desc in known_third_party_ub:
        print(f"::warning title=Known third-party UBSan finding::{fn}: {desc}")
    for test, why in rejected:
        print(f"::error title={sanitizer} failure::{test}: {why}")
    for err in gpu_errors:
        print(f"::error title=GPU coverage::{err}")
    for fn, head in unexpected_reports:
        print(f"::error title=Unexpected sanitizer report::{fn}: {head}")

    return 1 if (rejected or gpu_errors or unexpected_reports) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
