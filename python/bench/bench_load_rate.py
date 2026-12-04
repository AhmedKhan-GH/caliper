"""Aggregate the MNIST programs and verify a shared training interval."""

from __future__ import annotations

import json
import re
import time
import tomllib

from grand_tour_instrument import Fail


def aggregate_programs(blueprints):
    selected = {}
    blocks = []
    origins = {}
    for tab, path in blueprints.items():
        text = path.read_text(encoding="utf-8")
        headers = re.finditer(r"(?ms)^\[\[program\]\][ \t]*\n.*?(?=^\[|\Z)", text)
        parsed = [(match[0], tomllib.loads(match[0])["program"][0]) for match in headers]
        if [decl for _, decl in parsed] != tomllib.loads(text)["program"]:
            raise Fail(f"Could not recover the program declarations for {tab}")
        for block, decl in parsed:
            if "wgsl" not in decl:
                continue
            original = decl["id"]
            key = original
            if key in selected:
                if decl == selected[key]:
                    origins[key].append(tab)
                    continue
                key = f"{tab}_{original}"
                block, count = re.subn(r'(?m)^id = "[^"]+"$', f'id = "{key}"', block, count=1)
                if not count:
                    raise Fail(f"Could not rename {original} in {tab}")
            selected[key] = {**decl, "id": key}
            origins[key] = [tab]
            blocks.append(block.strip())
    text = 'caliper_blueprint = 4\n\n[instrument]\ntitle = "MNIST All Programs"\n\n'
    text += "\n\n".join(blocks) + "\n"
    if len(selected) != 15 or tomllib.loads(text)["program"] != list(selected.values()):
        raise Fail("The aggregate blueprint must contain the 15 distinct MNIST WGSL programs")
    return text, selected, origins


def rate_interval(app, session, run, programs, read_inventory, seconds, samples_path):
    first = last = None
    samples = []
    deadline = time.monotonic() + seconds
    try:
        while app.poll() is None and time.monotonic() < deadline:
            start = time.monotonic_ns()
            entry = session.runs().get(run, {})
            end = time.monotonic_ns()
            if entry.get("state") in ("exited", "failed"):
                break
            if entry.get("state") == "running" and entry.get("attached") and entry.get("step"):
                status = session.call("program_status").get("programs", [])
                held = read_inventory()
                counts = {p["id"]: p.get("runs") or 0 for p in status
                          if p.get("host") == "script" and p.get("state") == "running" and not p.get("error")}
                active = set(held or ()) == programs.keys() == counts.keys() and all(counts.values())
                point = {"start_ns": start, "end_ns": end, "step": entry["step"], "counts": counts,
                         "inventory": held, "active": active}
                samples.append(point)
                if active:
                    first = first or point
                    last = point
                elif first:
                    raise Fail("The run lost a program during the all-program rate interval")
            # The producer publishes run state about once per second.
            time.sleep(1)
        else:
            raise Fail("The all-program run did not exit within its guard")
    finally:
        samples_path.write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
    if (first is None or last is None or last["step"] <= first["step"]
            or any(last["counts"][key] <= first["counts"][key] for key in programs)):
        raise Fail("No rate interval contains an advancing step and pass count for all 15 programs")
    elapsed = (last["end_ns"] + last["start_ns"] - first["end_ns"] - first["start_ns"]) / 2e9
    return {"steps_per_s": (last["step"] - first["step"]) / elapsed,
            "interval_s": elapsed, "first": first, "last": last}
