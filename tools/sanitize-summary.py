#!/usr/bin/env python3
"""Summarize sanitizer reports: one line per distinct report, with its kind and the first frame in
Caliper code (src/, tests/, python/, examples/, cpp/), or the first frame when none is ours.

usage: sanitize-summary.py <worktree>/cmake-build-asan|tsan/sanitizer-reports
"""
import collections, os, re, sys

root = sys.argv[1]
ours = re.compile(r"/(src|tests|cpp|examples|python)/[^ :]+:\d+")
frame = re.compile(r"^\s+#\d+ .*? (/[^ ]+:\d+)")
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
        if first_ours is None:
            fr = next((m.group(1) for m in (frame.match(l) for l in block.splitlines()) if m), "?")
            loc = "third-party " + os.path.basename(fr)
        else:
            loc = first_ours.split("/caliper/")[-1] if "/caliper/" in first_ours else first_ours
            loc = re.sub(r"^.*?/((src|tests|cpp|examples|python)/)", r"\1", loc)
        key = (kind, loc)
        kinds[key] += 1
for (kind, loc), n in kinds.most_common():
    print(f"{n:4d}  {kind}  @ {loc}")
