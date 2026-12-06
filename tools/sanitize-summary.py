#!/usr/bin/env python3
"""Summarize sanitizer reports: one line per distinct report, with its kind and the first frame in
Caliper code (src/, tests/, python/, examples/, cpp/), or the first frame when none is ours. A
symbolizer such as atos prints a frame's file without its folder. Such a frame counts as Caliper code
when a file of that name is in one of those folders of the repository.

usage: sanitize-summary.py <worktree>/cmake-build-asan|tsan/sanitizer-reports
"""
import collections, os, re, sys

root = sys.argv[1]
ours = re.compile(r"/(src|tests|cpp|examples|python)/[^ :]+:\d+")
frame = re.compile(r"^\s+#\d+ .*? (/[^ ]+:\d+)")
base_frame = re.compile(r"^\s+#\d+ .*? ([\w.+-]+\.(?:c|cc|cpp|cxx|m|mm|h|hpp)):(\d+)\b")
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
our_names = {f for d in ("src", "tests", "cpp", "examples", "python")
             for _, _, files in os.walk(os.path.join(repo, d)) for f in files}
kinds = collections.Counter()
where = {}
for name in sorted(os.listdir(root)):
    text = open(os.path.join(root, name), errors="replace").read()
    for block in re.split(r"(?=WARNING: ThreadSanitizer|ERROR: AddressSanitizer|runtime error:)", text):
        head = block.strip().splitlines()[0] if block.strip() else ""
        if not head.startswith(("WARNING: ThreadSanitizer", "ERROR: AddressSanitizer")) and "runtime error:" not in head:
            continue
        kind = re.sub(r"\(pid=\d+\)|0x[0-9a-f]+|on address \S+", "", head).strip()[:90]
        first_ours = next((m.group(0) for m in ours.finditer(block)), None)
        base = [m for m in (base_frame.match(l) for l in block.splitlines()) if m]
        if first_ours is None:
            first_ours = next((f"{m.group(1)}:{m.group(2)}" for m in base if m.group(1) in our_names), None)
        if first_ours is None:
            fr = next((m.group(1) for m in (frame.match(l) for l in block.splitlines()) if m), None)
            fr = fr or next((f"{m.group(1)}:{m.group(2)}" for m in base), "?")
            loc = "third-party " + os.path.basename(fr)
        else:
            loc = first_ours.split("/caliper/")[-1] if "/caliper/" in first_ours else first_ours
            loc = re.sub(r"^.*?/((src|tests|cpp|examples|python)/)", r"\1", loc)
        key = (kind, loc)
        kinds[key] += 1
for (kind, loc), n in kinds.most_common():
    print(f"{n:4d}  {kind}  @ {loc}")
