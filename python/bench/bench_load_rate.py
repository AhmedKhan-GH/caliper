"""Aggregate the MNIST programs and verify a shared training interval."""

from __future__ import annotations

import re
import tomllib

from class_separation_instrument import Fail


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
    if len(selected) != 12 or tomllib.loads(text)["program"] != list(selected.values()):
        raise Fail("The aggregate blueprint must contain the 12 distinct MNIST WGSL programs")
    return text, selected, origins


def rate_interval(events, programs):
    first = last = None
    for event in events:
        if event.stage != "run.step":
            continue
        counts = {name: int(count) for name, count in (
            pair.split("=") for pair in event.item.split(",") if pair)}
        if counts.keys() != programs.keys() or not all(counts.values()):
            if first:
                raise Fail("The producer lost an active project program before the final checkpoint")
            continue
        point = {"step": event.step, "time_ns": event.start_ns, "counts": counts}
        first = first or point
        last = point
    if (first is None or last["step"] <= first["step"]
            or any(last["counts"][name] <= first["counts"][name] for name in programs)):
        raise Fail("No producer interval contains an advancing step and pass count for every program")
    elapsed = (last["time_ns"] - first["time_ns"]) / 1e9
    return {"steps_per_s": (last["step"] - first["step"]) / elapsed,
            "interval_s": elapsed, "first": first, "last": last}
