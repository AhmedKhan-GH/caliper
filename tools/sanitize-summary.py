#!/usr/bin/env python3
"""Summarize sanitizer reports: one line per distinct report, with its kind and the first frame in
Caliper code (src/, tests/, cpp/, examples/, python/), or the third-party frame when none is ours.
Paths are normalized before matching against repository files, excluding cmake-build-*, _deps/, and
third_party/. A symbolizer such as atos prints a frame's file without its folder. Such a frame
resolves to Caliper code when that basename exists under those repository roots.

usage: sanitize-summary.py <worktree>/cmake-build-asan|tsan/sanitizer-reports
"""
import collections
import os
import re
import sys
from pathlib import Path

REPO_ROOTS = ("src", "tests", "cpp", "examples", "python")
REPORT_HEADER_BODY = (
    r"(?:"
    r"(?:==\d+==)?(?:WARNING|ERROR|FATAL): (?:AddressSanitizer|ThreadSanitizer|UndefinedBehaviorSanitizer|LeakSanitizer|Sanitizer)\b"
    r"|(?:==\d+==)?(?:AddressSanitizer|ThreadSanitizer|UndefinedBehaviorSanitizer|LeakSanitizer|Sanitizer) CHECK failed:"
    r"|.+?\bruntime error:\s+"
    r")"
)
REPORT_HEADER = re.compile(rf"^{REPORT_HEADER_BODY}")
REPORT_SPLIT = re.compile(rf"(?=^{REPORT_HEADER_BODY})", re.MULTILINE)
FRAME_LINE = re.compile(r"^\s*#\d+\b(.*)$")
PATH_LOC = re.compile(r"(?P<path>/[^\s:]+|\.\.[^\s:]+|(?:src|tests|cpp|examples|python)/[^\s:]+):(?P<line>\d+)")
BASE_LOC = re.compile(r"\b(?P<base>[\w.+-]+\.(?:c|cc|cpp|cxx|m|mm|h|hpp)):(?P<line>\d+)\b")
UBSAN_HEADER = re.compile(r"^(?P<path>[^\n]+):(?P<line>\d+):(?P<col>\d+): runtime error:")


def build_repo_index(repo: Path) -> tuple[set[str], dict[str, str]]:
    """Return (repo_files, basename_map) for Caliper's source roots under repo."""
    repo_files: set[str] = set()
    by_base: dict[str, list[str]] = collections.defaultdict(list)
    for root_name in REPO_ROOTS:
        root_dir = repo / root_name
        if not root_dir.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root_dir):
            dirnames[:] = [
                d
                for d in dirnames
                if d not in ("third_party", "_deps") and not d.startswith("cmake-build-")
            ]
            for filename in filenames:
                rel = Path(dirpath, filename).relative_to(repo).as_posix()
                repo_files.add(rel)
                by_base[filename].append(rel)
    basename_map = {base: paths[0] if len(paths) == 1 else base for base, paths in by_base.items()}
    return repo_files, basename_map


def resolve_repo_path(raw_path: str, repo_files: set[str]) -> str | None:
    """Normalize raw_path and return its matching repo-relative path if inside Caliper roots."""
    norm = os.path.normpath(raw_path.strip()).replace("\\", "/")
    padded = f"/{norm.lstrip('/')}/"
    if "/cmake-build-" in padded or "/_deps/" in padded or "/third_party/" in padded:
        return None
    parts = [p for p in norm.split("/") if p and p != "."]
    for i, part in enumerate(parts):
        if part in REPO_ROOTS:
            candidate = "/".join(parts[i:])
            if candidate in repo_files:
                return candidate
    return None


def attribute_block(block: str, repo_files: set[str], basename_map: dict[str, str]) -> str:
    """Return the first Caliper frame location in block, or 'third-party <file:line>'."""
    first_fallback: str | None = None
    lines = block.splitlines()
    for line in lines:
        fm = FRAME_LINE.match(line)
        if not fm:
            continue
        rest = fm.group(1)
        path_match = PATH_LOC.search(rest)
        if path_match:
            raw_p, ln = path_match.group("path"), path_match.group("line")
            resolved = resolve_repo_path(raw_p, repo_files)
            if resolved is not None:
                return f"{resolved}:{ln}"
            if first_fallback is None:
                first_fallback = f"{os.path.basename(os.path.normpath(raw_p))}:{ln}"
            continue
        base_match = BASE_LOC.search(rest)
        if base_match:
            base, ln = base_match.group("base"), base_match.group("line")
            if base in basename_map:
                return f"{basename_map[base]}:{ln}"
            if first_fallback is None:
                first_fallback = f"{base}:{ln}"

    head = lines[0].strip() if lines else ""
    hm = UBSAN_HEADER.match(head)
    if hm:
        raw_p, ln = hm.group("path"), hm.group("line")
        resolved = resolve_repo_path(raw_p, repo_files)
        if resolved is not None:
            return f"{resolved}:{ln}"
        if first_fallback is None:
            first_fallback = f"{os.path.basename(os.path.normpath(raw_p))}:{ln}"

    return "third-party " + (first_fallback or "?")


def summarize_dir(root: Path, repo: Path | None = None) -> list[tuple[int, str, str]]:
    """Summarize all sanitizer reports under root as [(count, kind, location)]."""
    repo_path = repo if repo is not None else Path(__file__).resolve().parent.parent
    repo_files, basename_map = build_repo_index(repo_path)
    kinds: collections.Counter[tuple[str, str]] = collections.Counter()
    for entry in sorted(root.iterdir()):
        if not entry.is_file():
            continue
        text = entry.read_text(encoding="utf-8", errors="replace")
        for chunk in REPORT_SPLIT.split(text):
            block = chunk.strip()
            if not block:
                continue
            head = block.splitlines()[0].strip()
            if not REPORT_HEADER.match(head):
                continue
            hm = UBSAN_HEADER.match(head)
            if hm:
                base = os.path.basename(os.path.normpath(hm.group("path")))
                normalized_head = (
                    f"{base}:{hm.group('line')}:{hm.group('col')}: runtime error:"
                    f"{head.split('runtime error:', 1)[1]}"
                )
            else:
                normalized_head = head
            kind = re.sub(
                r"^==\d+==|\(pid=\d+\)|0x[0-9a-fA-F]+|on address \S+",
                "",
                normalized_head,
            ).strip()[:140]
            loc = attribute_block(block, repo_files, basename_map)
            kinds[(kind, loc)] += 1
    return [(count, kind, loc) for (kind, loc), count in kinds.most_common()]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    for count, kind, loc in summarize_dir(Path(args[0])):
        print(f"{count:4d}  {kind}  @ {loc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
