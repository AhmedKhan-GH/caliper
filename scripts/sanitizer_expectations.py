#!/usr/bin/env python3
"""Check the ctest results of a sanitizer run against the failures that are known on main.

Usage: sanitizer_expectations.py <asan|tsan> <expectations file> <ctest JUnit file>

The expectations file (tools/sanitizer-expectations.txt) names each known failure on one line:
the sanitizers, the ctest test, the file:line of the failed assertion and the reason. A failure of
a listed test is accepted only when ctest reports a plain failure ("Failed", thus no crash, abort
or timeout) and every failed doctest assertion in the test's output is at a location listed for
that test and sanitizer. Any other failed test fails the check. The script writes the accepted
failures with their reasons, and the entries whose test ran without that failure, to the file
named by GITHUB_STEP_SUMMARY, or to standard output when that variable is unset. It exits 1 when
a failure is not accepted, or when the JUnit file is missing or lists no test, else 0.
"""
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# doctest prints each failed assertion as "<file>:<line>: ERROR: ..." or "<file>:<line>: FATAL ERROR: ...".
FAILED_ASSERTION = re.compile(r"^(?P<file>\S+?):(?P<line>\d+): (?:FATAL )?ERROR:", re.MULTILINE)


class Entry:
    def __init__(self, sanitizers: set[str], test: str, location: str, reason: str):
        self.sanitizers, self.test, self.location, self.reason = sanitizers, test, location, reason

    def matches(self, file: str, line: str) -> bool:
        path, _, number = self.location.rpartition(":")
        return number == line and (file == path or file.endswith("/" + path))


def read_expectations(path: Path, sanitizer: str) -> list[Entry]:
    entries = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        parts = raw.split(None, 3)
        if len(parts) != 4 or ":" not in parts[2]:
            raise SystemExit(f"{path}: a line needs sanitizers, test, file:line and reason: {raw}")
        sanitizers = set(parts[0].split(","))
        if not sanitizers <= {"asan", "tsan"}:
            raise SystemExit(f"{path}: unknown sanitizer in: {raw}")
        if sanitizer in sanitizers:
            entries.append(Entry(sanitizers, parts[1], parts[2], parts[3]))
    return entries


def read_results(junit: Path) -> tuple[set[str], dict[str, tuple[str, str]]]:
    """Return the names of all tests, and {test name: (ctest failure message, test output)} for each failed test."""
    names, failures = set(), {}
    for case in ET.parse(junit).getroot().iter("testcase"):
        names.add(case.get("name", ""))
        failure = case.find("failure")
        if case.get("status") == "fail" or failure is not None or case.find("error") is not None:
            message = failure.get("message", "") if failure is not None else "error"
            failures[case.get("name", "")] = (message, case.findtext("system-out") or "")
    return names, failures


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
        found = [(m.group("file"), m.group("line")) for m in FAILED_ASSERTION.finditer(output)]
        if not found:
            rejected.append((test, "failed without a failed assertion in its output"))
            continue
        unlisted = [f"{f}:{n}" for f, n in found if not any(e.matches(f, n) for e in listed)]
        if unlisted:
            rejected.append((test, "failed at a location that is not listed: " + ", ".join(unlisted)))
            continue
        accepted.append((test, [e for e in listed if any(e.matches(f, n) for f, n in found)]))
    return accepted, rejected


def cell(text: str) -> str:
    return text.replace("|", "\\|")


def render(sanitizer: str, suite: str, accepted, rejected, entries: list[Entry], names: set[str]) -> str:
    lines = [f"### Known Failures, {sanitizer.upper()} {suite}", ""]
    if rejected:
        lines += ["#### Failures Outside the List", "", "| Test | Why It Fails the Job |", "|---|---|"]
        lines += [f"| {cell(t)} | {cell(why)} |" for t, why in rejected] + [""]
    if accepted:
        lines += ["#### Listed Failures in This Run", "",
                  "These tests failed as tools/sanitizer-expectations.txt lists them. They do not fail the job.", "",
                  "| Test | Location | Reason |", "|---|---|---|"]
        lines += [f"| {cell(t)} | {cell(e.location)} | {cell(e.reason)} |" for t, es in accepted for e in es] + [""]
    hit = {(t, e.location) for t, es in accepted for e in es}
    quiet = [e for e in entries if e.test in names and (e.test, e.location) not in hit]
    if quiet:
        lines += ["#### Listed Failures That Did Not Occur", "",
                  "| Test | Location |", "|---|---|"]
        lines += [f"| {cell(e.test)} | {cell(e.location)} |" for e in quiet] + [""]
    if not rejected and not accepted:
        lines += ["No test failed.", ""]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if len(argv) != 4 or argv[1] not in ("asan", "tsan"):
        print(__doc__, file=sys.stderr)
        return 2
    sanitizer, expectations, junit = argv[1], Path(argv[2]), Path(argv[3])
    if not junit.is_file():
        print(f"::error title=Sanitizer results::{junit} is missing: ctest wrote no results, so no test is known to pass.")
        return 1
    entries = read_expectations(expectations, sanitizer)
    names, failures = read_results(junit)
    if not names:
        print(f"::error title=Sanitizer results::{junit} lists no test: the label filter selected nothing.")
        return 1
    accepted, rejected = judge(failures, entries)
    suite = junit.stem.removeprefix("sanitize-junit-")
    text = render(sanitizer, suite, accepted, rejected, entries, names)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as out:
            out.write(text + "\n")
    else:
        print(text)
    for test, es in accepted:
        for e in es:
            print(f"::warning title=Known {sanitizer} failure::{test} at {e.location}: {e.reason}")
    for test, why in rejected:
        print(f"::error title={sanitizer} failure::{test}: {why}")
    return 1 if rejected else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
