#!/usr/bin/env python3
"""Summarize the JUnit files of ctest runs for the GitHub job summary.

Usage: ctest_summary.py <folder with ctest --output-junit files>

A test that ctest reports as skipped or disabled did not run. It is never counted as passed.
The script writes a table of passed, failed and not run tests, lists each test that did not run
with its reason, and prints one ::notice:: workflow command with the count and each skipped test.
It always prints the table to standard output and appends it to GITHUB_STEP_SUMMARY when set. It
always exits 0, because the pass or fail of the job belongs to the ctest steps.
"""
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

NOT_RUN_LABEL = "NOT RUN ON THIS RUNNER"


def read_results(folder: Path) -> dict[str, tuple[str, str]]:
    """Return {test name: (state, reason)}; a later file replaces an earlier one for the same test."""
    results: dict[str, tuple[str, str]] = {}
    for path in sorted(folder.glob("*.xml"), key=lambda p: (p.stat().st_mtime, p.name)):
        for case in ET.parse(path).getroot().iter("testcase"):
            name = case.get("name", "")
            status = case.get("status", "")
            skipped = case.find("skipped")
            if status == "fail" or case.find("failure") is not None or case.find("error") is not None:
                results[name] = ("failed", "")
            elif skipped is not None or status in ("notrun", "disabled"):
                results[name] = ("not run", _reason(case, skipped, status))
            else:
                results[name] = ("passed", "")
    return results


CMAKE_PROBE_SKIP_RE = re.compile(r"^(Check for working|Detecting)\b.*-\s*skipped$", re.IGNORECASE)


def _reason(case: ET.Element, skipped: ET.Element | None, status: str) -> str:
    """The line of the test's own output that says why it skipped, else the CTest rule that skipped it."""
    if status == "disabled":
        return "disabled in CTest"
    output = case.findtext("system-out") or ""
    for line in reversed(output.splitlines()):
        stripped = line.strip()
        if not stripped or stripped.startswith("[doctest]"):
            continue
        cleaned = re.sub(r"^--\s+", "", stripped)
        if CMAKE_PROBE_SKIP_RE.match(cleaned):
            continue
        if re.search(r"\bskipped\b", cleaned, re.IGNORECASE) or cleaned.upper().startswith("SKIP:"):
            return cleaned
    rule = skipped.get("message", "") if skipped is not None else ""
    return rule or "skipped"


def _escape_workflow_data(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def cell(text: str) -> str:
    return text.replace("|", "\\|")


def render(results: dict[str, tuple[str, str]]) -> str:
    counts = {"passed": 0, "failed": 0, "not run": 0}
    for state, _ in results.values():
        counts[state] += 1
    lines = [
        "### CTest Results",
        "",
        "| Result | Tests |",
        "|---|---|",
        f"| Passed | {counts['passed']} |",
        f"| Failed | {counts['failed']} |",
        f"| {NOT_RUN_LABEL} | {counts['not run']} |",
        "",
    ]
    failed = sorted(n for n, (s, _) in results.items() if s == "failed")
    if failed:
        lines += ["#### Failed Tests", "", "| Test |", "|---|", *[f"| {cell(n)} |" for n in failed], ""]
    not_run = sorted((n, r) for n, (s, r) in results.items() if s == "not run")
    if not_run:
        lines += [
            "#### Tests Not Run",
            "",
            "These tests did not run on this runner and are not counted as passed. The GPU tests run in the local gate on a Mac with Metal before each merge.",
            "",
            "| Test | Reason |",
            "|---|---|",
            *[f"| {cell(n)} | {cell(r)} |" for n, r in not_run],
            "",
        ]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    folder = Path(argv[1])
    results = read_results(folder) if folder.is_dir() else {}
    if not results:
        print("::notice title=CTest results::No CTest result file was written, so the job summary has no test table.")
        return 0
    text = render(results)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as out:
            out.write(text + "\n")
    not_run_items = sorted((n, r) for n, (s, r) in results.items() if s == "not run")
    if not_run_items:
        notice_lines = [
            f"{len(not_run_items)} of {len(results)} CTest tests did not run on this runner and are not counted as passed:",
            *(f"- {name}: {reason}" for name, reason in not_run_items),
        ]
        notice_data = _escape_workflow_data("\n".join(notice_lines))
    else:
        notice_data = _escape_workflow_data(
            f"0 of {len(results)} CTest tests did not run on this runner and are not counted as passed."
        )
    print(f"::notice title=Tests {NOT_RUN_LABEL.lower()}::{notice_data}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
