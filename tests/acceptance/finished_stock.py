#!/usr/bin/env python3
"""Serve and inspect every stock MNIST instrument after the default run finishes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from agent_instrument import Fail, Mcp, ROOT, Session, Skip, build_parser
from class_separation_instrument import Fail as ClassHistoryFail, check_probe_history
from mnist_exemplars import check_morph_frames, decode_values

SPATIAL_DIGITS = 512
SPATIAL_SHIFTS = 13


def evaluate(s: Session, values: list[float], shape: list[int] | None = None) -> dict:
    reply = s.call("run_eval", {"shape": shape or [1, 1, 28, 28], "values": values})
    def done():
        nonlocal reply
        if reply.get("pending"):
            reply = s.call("run_eval", {"request_id": reply["request_id"]})
        return reply.get("result")
    return s.until("direct run.eval", done, 45)


def check_direct_evaluation(s: Session, name: str, values: list[float], probabilities: np.ndarray,
                            prediction: int) -> None:
    direct = evaluate(s, values)
    if direct["step"] != 400 or direct["prediction"] != prediction:
        raise Fail(f"{name} and direct evaluation differ: {prediction} vs {direct}")

    observed = None

    def published_probabilities():
        nonlocal observed
        try:
            sample = s.call("catalog_sample", {"id": "live:eval.probs", "start": [0, 0], "count": [1, 10]})
            values = np.asarray(sample["slice"]["values"], dtype=np.float32)
            observed = values.reshape(-1).tolist()
            if values.size == 10 and np.allclose(values.reshape(1, 10)[0], probabilities,
                                                rtol=0, atol=1e-6):
                return True
        except (Fail, KeyError, TypeError) as sample_error:
            observed = f"{type(sample_error).__name__}: {sample_error}"
        return None

    try:
        s.until(f"{name} direct eval.probs source", published_probabilities, 45)
    except Fail as error:
        raise Fail(f"{error}; expected={probabilities.tolist()}; observed={observed}; "
                   f"direct={direct}") from error


@dataclass
class StrokeEvidenceResult:
    evaluation_id: str
    step: int
    values: dict[str, tuple[tuple[int, ...], np.ndarray]]


def stroke_evidence_result(s: Session, expected_step: int | None = None) -> StrokeEvidenceResult | None:
    required = {
        "draw_pad": ("eval_result", "eval_input", "eval_probs"),
        "conv_layers": ("eval_result", "eval_conv1", "eval_conv2", "eval_probs"),
        "pool_inspector": ("eval_result", "eval_conv1", "eval_conv2", "eval_pool1", "eval_probs"),
        "dense_layers": ("eval_result", "eval_conv1", "eval_conv2", "eval_pool1",
                         "eval_fc1_pre", "eval_fc1", "eval_fc2", "eval_probs"),
        "evidence": ("eval_result", "eval_reply"),
    }
    shapes = {
        "eval_result": (1, 795),
        "eval_input": (28, 28),
        "eval_probs": (1, 10),
        "eval_conv1": (32, 26, 26),
        "eval_conv2": (64, 24, 24),
        "eval_pool1": (64, 12, 12),
        "eval_fc1_pre": (1, 128),
        "eval_fc1": (1, 128),
        "eval_fc2": (1, 10),
        "eval_reply": (1 + 23 * 23, 12),
    }
    panels = {}
    identity = None
    for panel, names in required.items():
        data = s.call("panel_data", {"panel": panel}).get("data") or {}
        tensors = data.get("tensors", {})
        sources = {source["slot"]: source for source in data.get("bound_sources", ())}
        if any(name not in sources or name not in tensors for name in names):
            return None
        if identity is None:
            classification = sources["eval_result"]
            identity = (classification.get("evaluation_id"), classification.get("step"))
            if not identity[0] or identity[1] is None:
                return None
            if expected_step is not None and identity[1] != expected_step:
                return None
        for name in names:
            source = sources[name]
            if (source.get("evaluation_id"), source.get("step")) != identity:
                return None
            if source.get("parent_evaluation"):
                raise Fail(f"Stroke Evidence {panel}/{name} has a legacy parent in a combined result")
        panels[panel] = data

    values = {}
    for panel, data in panels.items():
        for name in required[panel]:
            shape, flat = tensor_value(data, name)
            if shape != shapes[name] or flat.size != np.prod(shape) or not np.isfinite(flat).all():
                raise Fail(f"Stroke Evidence {panel}/{name} has invalid values for shape {shape}")
            if name in values:
                np.testing.assert_array_equal(flat, values[name][1], err_msg=f"Stroke Evidence {panel}/{name}")
            else:
                values[name] = (shape, flat)

    evaluation_id, step = identity
    classification = values["eval_result"][1]
    probabilities = classification[785:]
    np.testing.assert_array_equal(classification[0], step)
    np.testing.assert_allclose(values["eval_input"][1], classification[1:785], rtol=0, atol=1e-7)
    np.testing.assert_allclose(values["eval_probs"][1], probabilities, rtol=0, atol=1e-7)
    if not np.allclose(probabilities.sum(), 1.0, atol=1e-5):
        raise Fail("Stroke Evidence classification probabilities do not sum to one")

    shape, flat = values["eval_reply"]
    rows = flat.reshape(shape)
    np.testing.assert_array_equal(rows[:, 0], 1)
    np.testing.assert_array_equal(rows[:, 1], step)
    map_probabilities = np.exp(rows[:, 2:])
    if not np.allclose(map_probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise Fail("Stroke Evidence occlusion probabilities do not sum to one")
    np.testing.assert_allclose(map_probabilities[0], probabilities, rtol=0, atol=1e-6)
    return StrokeEvidenceResult(evaluation_id, step, values)


def wait_stroke_evidence_result(s: Session, expected_step: int | None = None) -> StrokeEvidenceResult:
    while (result := stroke_evidence_result(s, expected_step)) is None:
        s.pace()
    return result


def tensor_value(data: dict, name: str) -> tuple[tuple[int, ...], np.ndarray]:
    tensor = data["tensors"][name]
    if tensor.get("truncated"):
        raise Fail(f"{name} is truncated")
    return tuple(tensor["shape"]), decode_values(tensor["values"]).copy()


def check_morph_input(data: dict, row: np.ndarray) -> None:
    _, bank_values = tensor_value(data, "bank")
    atlas = bank_values.reshape(10, 28, 8, 28)
    state = data["states"]
    left, right = (atlas[slot // 8, :, slot % 8, :] for slot in (state["digit_a"], state["digit_b"]))
    expected = ((1 - state["morph_alpha"]) * left + state["morph_alpha"] * right - .1307) / .3081
    np.testing.assert_allclose(row[1:785].reshape(28, 28), expected, rtol=0, atol=1e-6)


def check_morph_newest(s: Session, held_step: int, captures: Path) -> None:
    def cursor_position():
        cursor = s.call("cursor_get")["cursor"]
        return cursor.get("live"), cursor.get("step")

    def classification_id(data):
        sources = {item["slot"]: item for item in data.get("bound_sources", [])}
        identity = sources.get("eval_result", {}).get("evaluation_id")
        return identity if identity == sources.get("eval_probs", {}).get("evaluation_id") else None

    def matching_replies():
        held = s.call("panel_data", {"panel": "morph_stage"}).get("data") or {}
        live = s.call("panel_data", {"panel": "morph_stage", "cursor_step": None}).get("data") or {}
        identity = classification_id(held)
        if identity and identity == classification_id(live):
            return held, live, identity
        return None

    before = cursor_position()
    if before != (False, held_step):
        raise Fail(f"Decision Boundary cursor moved before the newest reply check: {before}")
    held, live, evaluation_id = s.until("same newest Decision Boundary reply at live and held cursors", matching_replies, 45)
    after = cursor_position()
    if after != before:
        raise Fail(f"Decision Boundary live lookup changed the held cursor from {before} to {after}")

    shape, held_flat = tensor_value(held, "eval_result")
    live_shape, live_flat = tensor_value(live, "eval_result")
    if len(shape) != 2 or shape[0] < 1 or shape[1] != 795 or live_shape != shape:
        raise Fail(f"Decision Boundary newest evaluation shapes differ or are incomplete: held {shape}, live {live_shape}")
    np.testing.assert_array_equal(held_flat, live_flat)
    rows = live_flat.reshape(shape)
    np.testing.assert_array_equal(rows[:, 0], 400)
    check_morph_input(live, rows[0])
    probabilities = rows[:, 785:]
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise Fail("The newest Decision Boundary probabilities are invalid.")
    for data in (held, live):
        probs_shape, probs = tensor_value(data, "eval_probs")
        if probs_shape != (shape[0], 10):
            raise Fail(f"The newest Decision Boundary probability tensor has shape {probs_shape}.")
        np.testing.assert_allclose(probs.reshape(probs_shape), probabilities, rtol=0, atol=1e-7)
    (captures / "finished-decision-boundary-newest.json").write_text(json.dumps({
        "cursor_before": before, "cursor_after": after, "evaluation_id": evaluation_id, "step": 400,
        "shape": shape, "content_sha256": sha256(live_flat.tobytes()).hexdigest(),
    }, indent=2))


def class_projection_values(s: Session, cursor_step: int | None = None) -> dict:
    args = {"panel": "class_projection"}
    if cursor_step is not None:
        args["cursor_step"] = cursor_step
    projection = s.call("panel_data", args)["data"]
    steps = {source["slot"]: source["step"] for source in projection["bound_sources"]}
    if steps.get("logits") is None or steps.get("trajectory") is None:
        raise Fail(f"Class Separation did not report its retained probe steps: {steps}")
    return {"logits": tensor_value(projection, "logits"), "logits_step": steps["logits"],
            "trajectory_step": steps["trajectory"]}


def values_snapshot(s: Session, name: str) -> dict:
    if name == "class_separation":
        projection = class_projection_values(s)
        inspector = s.call("panel_data", {"panel": "digit_inspector"})["data"]
        accuracy = inspector["tensors"]["accuracy"]
        x = decode_values(accuracy["steps"]).copy()
        y = decode_values(accuracy["values"]).copy()
        loss = inspector["tensors"]["loss"]
        lx = decode_values(loss["steps"]).copy()
        ly = decode_values(loss["values"]).copy()
        trajectory = inspector["tensors"]["trajectory"]
        tx = decode_values(trajectory["steps"]).copy()
        return {
            "accuracy_x": ((x.size,), x),
            "accuracy_y": ((y.size,), y),
            "loss_x": ((lx.size,), lx),
            "loss_y": ((ly.size,), ly),
            "trajectory_x": ((tx.size,), tx),
            **projection,
        }
    if name == "decision_boundary":
        data = s.call("panel_data", {"panel": "morph_stage"})["data"]
        return {key: tensor_value(data, key) for key in ("eval_result", "eval_probs")}
    if name == "spatial_robustness":
        # Only the draws keep history. The probe labels and images are fixed, and the keyed reply
        # views expose the newest publications even when the chart cursor is held.
        data = s.call("panel_data", {"panel": "landscape"})["data"]
        return {key: tensor_value(data, key) for key in ("labels", "images_0", "draws")}
    data = s.call("panel_data", {"panel": "probe_stage"})["data"]
    return {"eval_result": tensor_value(data, "eval_result")}


def check_recorded_values(s: Session, name: str, expected: dict | StrokeEvidenceResult) -> None:
    if isinstance(expected, StrokeEvidenceResult):
        recorded = stroke_evidence_result(s)
        if recorded is None or (recorded.evaluation_id, recorded.step) != (expected.evaluation_id, expected.step):
            raise Fail(f"Stroke Evidence did not restore evaluation {expected.evaluation_id} at step {expected.step}")
        actual, expected = recorded.values, expected.values
    else:
        actual = values_snapshot(s, name)
    if actual.keys() != expected.keys():
        raise Fail(f"{name} historical values have different fields")
    for key in expected:
        shape, values = actual[key]
        old_shape, old_values = expected[key]
        if shape != old_shape:
            raise Fail(f"{name}/{key} historical shape {shape} differs from {old_shape}")
        try:
            np.testing.assert_array_equal(values, old_values)
        except AssertionError as error:
            raise Fail(f"{name}/{key} historical values differ: {error}") from error


def wait_spatial_measurements(s: Session, step: int) -> dict:
    expected = {
        "sr_land_done": SPATIAL_SHIFTS, "sr_land_total": SPATIAL_SHIFTS,
        "sr_step_lo": step, "sr_step_hi": step,
        "sr_scan_digits": SPATIAL_DIGITS, "sr_scan_total": SPATIAL_DIGITS,
        "sr_scan_step_lo": step, "sr_scan_step_hi": step, "sr_grid_step": step,
    }
    ids = [*expected, "probe_digit", "sr_digit", "sr_wrong", "sr_grid_value"]
    states = {}

    def completed():
        nonlocal states
        states = {item["id"]: item["value"] for item in s.call("state_get", {"ids": ids})["states"]}
        if any(states.get(key) != value for key, value in expected.items()):
            return None
        if states["sr_digit"] != states["probe_digit"] or states["sr_wrong"] < 0:
            return None
        return states if 0.0 <= states["sr_grid_value"] <= 1.0 else None

    try:
        return s.until(f"Spatial Robustness measurements at step {step}", completed, 180)
    except Fail as error:
        raise Fail(f"{error}; observed={json.dumps(states)}") from error


def spatial_reply(data: dict, slot: str, expected_rows: int, step: int) -> np.ndarray:
    shape, flat = tensor_value(data, slot)
    if shape != (expected_rows, 12):
        raise Fail(f"Spatial Robustness {slot} shape is {shape}, expected {(expected_rows, 12)}")
    rows = flat.reshape(shape)
    if not np.isfinite(rows).all() or np.any(rows[:, 0] != rows[0, 0]) or np.any(rows[:, 1] != step):
        raise Fail(f"Spatial Robustness {slot} has inconsistent scores, tags or model steps")
    probabilities = np.exp(rows[:, 2:])
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise Fail(f"Spatial Robustness {slot} has invalid probabilities")
    return rows


def spatial_replies(s: Session, landscape: dict, step: int) -> dict[str, np.ndarray]:
    scores = s.call("panel_data", {"panel": "probe_scores"})["data"]
    # The landscape splits the 13 shifts into seven and six. Each reply starts with the unchanged digit.
    # The shift scan splits the bank into two equal groups. The grid pass sends one digit per request.
    return {
        "landscape": spatial_reply(landscape, "eval_reply", 1 + SPATIAL_SHIFTS * 6 * 31, step),
        "scan": spatial_reply(scores, "eval_reply", (SPATIAL_DIGITS // 2) * 9, step),
        "grid": spatial_reply(scores, "grid_reply", 1 + 5 * 5 * 31, step),
    }


def spatial_curves(s: Session) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    data = s.call("panel_data", {"panel": "robustness_chart"})["data"]["series"]
    return {name: (decode_values(data[name]["x"]), decode_values(data[name]["y"]))
            for name in ("natural", "random", "worst")}


def check_class_logits(s: Session, held_step: int, paused: dict, held: dict) -> None:
    paused_stamp = paused["logits_step"]
    # The trajectory window ends at the greatest retained probe step at or before the cursor.
    latest_stamp = held["trajectory_step"]
    if not 0 <= paused_stamp <= latest_stamp <= held_step or held["logits_step"] != latest_stamp:
        raise Fail(f"Class Separation at cursor {held_step} showed probe {held['logits_step']}, "
                   f"expected the latest retained probe {latest_stamp} after paused probe {paused_stamp}")
    shape = paused["logits"][0]
    if held["logits"][0] != shape:
        raise Fail("Class Separation historical logits changed shape")

    # The pause checkpoint precedes the optimizer update, which may add a probe at the same cursor after resume.
    for stamp, expected in ((paused_stamp, paused), (latest_stamp, held)):
        recorded = class_projection_values(s, cursor_step=stamp)
        recorded_shape, logits = recorded["logits"]
        if recorded["logits_step"] != stamp or recorded_shape != shape:
            raise Fail(f"Class Separation did not retain the full probe at step {stamp}")
        np.testing.assert_array_equal(logits.view(np.uint32), expected["logits"][1].view(np.uint32))


def check_occlusion_map(s: Session) -> None:
    s.call("cursor_set", {"live": True})
    s.until("occlusion live scan before direct validation", lambda: s.call("state_get", {"ids": ["completed"]})
            ["states"][0]["value"] == 529, 180)
    data = s.call("panel_data", {"panel": "probe_stage"})["data"]
    pages = [tensor_value(data, key)[1] for key in sorted(data["tensors"]) if key.startswith("images_")]
    bank = np.concatenate(pages).reshape(512, 28, 28)
    digit = int(data["states"]["probe_digit"])
    base = bank[digit]

    def verify_cover(cover_w: int, cover_h: int, expected_index: int) -> None:
        map_w, map_h = 29 - cover_w, 29 - cover_h
        total = map_w * map_h
        def cover_ready():
            got = {item["id"]: item["value"] for item in s.call("state_get", {
                "ids": ["cover_width", "cover_height", "cover_index", "completed"],
            })["states"]}
            return (got["cover_width"] == cover_w and got["cover_height"] == cover_h
                    and got["cover_index"] == expected_index and got["completed"] == total)
        s.until(f"occlusion {cover_w}x{cover_h} scan ({total} positions)", cover_ready, 180)

        expected = np.empty((total, 10), dtype=np.float32)
        for first in range(0, total, 32):
            count = min(32, total - first)
            images = []
            for case in range(first, first + count):
                x, y = case % map_w, case // map_w
                image = base.copy()
                image[y:y + cover_h, x:x + cover_w] = .1307
                images.append(((image - .1307) / .3081).astype(np.float32).ravel())
            batch = np.stack(images)
            evaluate(s, batch.ravel().tolist(), [count, 1, 28, 28])

            def matching():
                columns = []
                # Compare with the direct evaluator's reply separately from the
                # result of the instrument's own scan.
                for start in range(0, 795, 64):
                    width = min(64, 795 - start)
                    sample = s.call("catalog_sample", {"id": "live:eval.classification", "start": [0, start],
                                                       "count": [count, width]}, allow_error=True)
                    if sample.get("shape") != [count, 795]:
                        return None
                    columns.append(np.asarray(sample["slice"]["values"], dtype=np.float32).reshape(count, width))
                rows = np.concatenate(columns, axis=1)
                if np.any(rows[:, 0] != 400) or not np.array_equal(rows[:, 1:785], batch):
                    return None
                return rows.tolist()

            reply = s.until(f"direct occlusion {cover_w}x{cover_h} batch {first}", matching, 45)
            rows = np.asarray(reply, dtype=np.float32)
            expected[first:first + count] = rows[:, 785:]

        ids = ["score_case", "score_step"] + [f"score_{i}" for i in range(10)]
        for case in range(total):
            s.call("state_set", {"id": "probe_x", "value": case % map_w})
            s.call("state_set", {"id": "probe_y", "value": case // map_w})
            observed = {}
            def selected():
                nonlocal observed
                states = {item["id"]: item["value"] for item in s.call("state_get", {"ids": ids})["states"]}
                observed = states
                return states if states["score_case"] == case + 1 and states["score_step"] == 400 else None
            try:
                states = s.until(f"occlusion {cover_w}x{cover_h} map value {case}", selected, 45)
            except Fail as error:
                raise Fail(f"{error}; observed={json.dumps(observed)}") from error
            shown = np.array([states[f"score_{i}"] for i in range(10)])
            np.testing.assert_allclose(shown, expected[case], rtol=0, atol=1e-6)

    cover_w = int(data["states"]["cover_width"])
    cover_h = int(data["states"]["cover_height"])
    cover_index = int(data["states"]["cover_index"])
    if (cover_w, cover_h, cover_index) != (6, 6, 3):
        raise Fail(f"unexpected default occlusion cover: {(cover_w, cover_h, cover_index)}")
    verify_cover(cover_w, cover_h, cover_index)

    # Resize to a non-square rectangle and verify the full 20 x 24 map against direct evaluation.
    s.call("state_set", {"id": "cover_width", "value": 9})
    s.call("state_set", {"id": "cover_height", "value": 5})
    verify_cover(9, 5, 0)

    # Restore the default 6 x 6 preset so subsequent state matches default.
    s.call("state_set", {"id": "cover_index", "value": 3})
    def restored():
        got = {item["id"]: item["value"] for item in s.call("state_get", {
            "ids": ["cover_width", "cover_height", "cover_index", "completed"],
        })["states"]}
        return got["cover_width"] == 6 and got["cover_height"] == 6 and got["cover_index"] == 3 and got["completed"] == 529
    s.until("occlusion restored default 6x6 scan", restored, 180)


def complete_frame(s: Session, name: str, panel: str, gesture: dict) -> dict:
    blueprint = s.call("blueprint_get")["json"]
    for item in blueprint["panel"]:
        reply = s.call("panel_data", {"panel": item["id"]})
        data = reply.get("data") or {}
        gate = reply.get("source_gate") or {}
        if reply.get("error") or gate.get("unavailable") or data.get("loading"):
            raise Fail(f"{name}/{item['id']} is incomplete: {json.dumps(gate)}; {reply.get('error')}")
        piece = data.get("ui_piece")
        if piece and (piece.get("state") != "ready" or piece.get("error")):
            raise Fail(f"{name}/{item['id']} has a UI error: {json.dumps(piece)}")
    if name == "decision_boundary":
        check_morph_frames(s, [])
        return {"ok": True, "panels": []}
    check = s.call("blueprint_check", {"width": 1440, "height": 900, "gestures": [gesture]})
    empty_sources = check.get("empty_sources")
    # A fresh combined stroke leaves only the legacy replay binding empty.
    unexpected_empty_sources = (empty_sources != ["evidence: live:eval.reply.evidence"]
                                if name == "stroke_evidence" else bool(empty_sources))
    if not check.get("ok") or unexpected_empty_sources:
        history = s.call("cursor_get", {})
        raise Fail(f"{name} replay failed: {json.dumps(check)[:1000]}; history={json.dumps(history)[:2000]}")
    if name == "class_separation":
        # A drag that misses the handle moves nothing, and blueprint_check still reports ok: assert the move.
        moved = (check.get("replay") or [{}])[0].get("changed_panels", [])
        if panel not in moved:
            raise Fail(f"{name} drag did not move the class handle: changed panels {moved}")
    for item in check.get("panels", []):
        if item.get("loading") or item.get("partial_frame") or item.get("missing_sources"):
            raise Fail(f"{name} replay has an incomplete panel: {json.dumps(item)}")
    return check


def drive(s: Session, run: dict, run_dir: Path, captures: Path, history_step: int | None,
          early_values: dict) -> dict:
    rid = run["id"]
    if run["state"] != "finished" or run.get("step") != 400:
        raise Fail(f"stock run did not finish at 400: {run}; {(run_dir / 'output.log').read_text()[-1200:]}")
    if not (run_dir / "kept" / "checkpoint-400.pt").is_file():
        raise Fail("finished run did not retain its final weights at step 400")
    output = (run_dir / "output.log").read_text()
    match = re.search(r"stream \S+ \(pid (\d+)\)", output)
    if not match:
        raise Fail("stock output has no producer PID")
    pid = int(match.group(1))
    try:
        os.kill(pid, 0)
    except ProcessLookupError as error:
        raise Fail(f"finished producer {pid} exited") from error

    specs = [
        ("class_separation", "class_projection", {"op": "drag", "panel": "class_projection",
            "fx": .7943925234, "fy": .4669867947, "fx2": .8273925234, "fy2": .4959867947, "frames": 4}),
        ("stroke_evidence", "conv_layers", {"op": "drag", "panel": "conv_layers", "fx": .12, "fy": .25, "fx2": .40, "fy2": .25, "frames": 4, "expect_linked_change": True}),
        ("decision_boundary", "morph_stage", {"op": "drag", "panel": "morph_stage", "fx": .35, "fy": .49, "fx2": .65, "fy2": .49, "frames": 4, "expect_linked_change": True}),
        ("digit_occlusion", "probe_stage", {"op": "drag", "panel": "probe_stage", "fx": .24, "fy": .42, "fx2": .33, "fy2": .48, "frames": 4, "expect_linked_change": True}),
        ("spatial_robustness", "landscape", {"op": "drag", "panel": "landscape", "fx": .18, "fy": .48, "fx2": .22, "fy2": .48, "frames": 4, "expect_linked_change": True}),
    ]
    results = {}
    accuracy_flush_trace = []
    for name, panel, gesture in specs:
        s.log_step(f"finished stock {name}")
        s.call("instrument_open", {"id": name})
        if name == "stroke_evidence":
            s.call("state_set", {"id": "stamp_digit", "value": 7})
        if name == "digit_occlusion":
            s.call("state_set", {"id": "probe_digit", "value": 7})
            s.call("state_set", {"id": "cover_index", "value": 3})
        if name == "decision_boundary":
            s.call("state_set", {"id": "morph_alpha", "value": .35})
        required = {
            "class_separation": ["labels", "logits", "trajectory"],
            "stroke_evidence": ["eval_conv1", "eval_conv2", "eval_probs"],
            "decision_boundary": ["bank", "meta", "eval_probs"],
        }.get(name, ["labels"] + [f"images_{i}" for i in range(8)])
        def ready():
            data = s.call("panel_data", {"panel": panel}).get("data") or {}
            return data if all(k in data.get("tensors", {}) for k in required) else None
        s.until(f"{name} complete model data", ready, 90)
        stroke_result = None
        if name == "stroke_evidence":
            stroke_result = wait_stroke_evidence_result(s, 400)
        if name == "decision_boundary":
            def final_decision_boundary_ready():
                data = s.call("panel_data", {"panel": panel}).get("data") or {}
                tensor = data.get("tensors", {}).get("eval_result")
                return (data.get("states", {}).get("flip_alpha", -1) >= -.25
                        and tensor is not None and tensor.get("shape") == [1, 795])
            s.until("Decision Boundary sweep and live scores", final_decision_boundary_ready, 90)
        spatial = None
        if name == "spatial_robustness":
            s.call("cursor_set", {"live": True})
            spatial = wait_spatial_measurements(s, 400)
        if name == "digit_occlusion":
            s.until(f"{name} complete scan", lambda: s.call("state_get", {"ids": ["completed"]})
                    ["states"][0]["value"] == 23 * 23, 180)
        if name == "class_separation":
            def final_accuracy_ready():
                cursor = s.call("cursor_get", {})
                try:
                    sample = s.call("catalog_sample", {"id": "live:accuracy", "start": [0], "count": [1]})
                    shape = sample.get("shape")
                except Fail:
                    shape = None
                accuracy = [source for source in cursor.get("sources", []) if source["id"] == "accuracy"]
                loss = [source for source in cursor.get("sources", []) if source["id"] == "loss"]
                accuracy_flush_trace.append({"time": time.monotonic(), "run": s.runs()[rid],
                                             "accuracy": accuracy, "loss": loss, "live_shape": shape})
                return (any(source.get("last") == 399 for source in accuracy)
                        and any(source.get("last") == 399 for source in loss))
            try:
                s.until("Class Separation final accuracy and loss flush", final_accuracy_ready, 45)
            except Fail as error:
                live = s.call("catalog_sample", {"id": "live:accuracy", "start": [0], "count": [1]})
                kept = s.call("catalog_sample", {"id": f"run:{rid}/accuracy", "start": [0], "count": [1]})
                cursor = s.call("cursor_get", {})
                raise Fail(f"{error}; live={json.dumps(live)[:1200]}; run={json.dumps(kept)[:1200]}; "
                           f"cursor={json.dumps(cursor)[:1800]}") from error
            finally:
                (captures / "finished-class-separation-flush.json").write_text(json.dumps({
                    "trace": accuracy_flush_trace,
                    "producer_output": (run_dir / "output.log").read_text(),
                }, indent=2))
            s.call("cursor_set", {"step": 400})
            s.until("Class Separation held final accuracy and loss",
                    lambda: (lambda values: values if (values["accuracy_x"][1].size > 0
                                                       and int(values["accuracy_x"][1][-1]) == 399
                                                       and values["loss_x"][1].size > 0
                                                       and int(values["loss_x"][1][-1]) == 399) else None)
                    (values_snapshot(s, "class_separation")), 45)
        final_values = stroke_result.values if stroke_result is not None else values_snapshot(s, name)
        direct_input = direct_prediction = None
        if name == "class_separation":
            # The stock run uses --steps 400 and --probe-every 2 in examples/mnist/demo.toml.
            batch_steps = np.arange(400)
            steps = final_values["accuracy_x"][1]
            accuracy = final_values["accuracy_y"][1]
            if not np.array_equal(steps, batch_steps) or not np.isfinite(accuracy).all():
                raise Fail(f"Class Separation final accuracy is incomplete: {steps[:5]}..{steps[-5:]}, {accuracy[-5:]}")
            loss_steps = final_values["loss_x"][1]
            loss_vals = final_values["loss_y"][1]
            if not np.array_equal(loss_steps, batch_steps) or not np.isfinite(loss_vals).all():
                raise Fail(f"Class Separation final loss is incomplete: {loss_steps[:5]}..{loss_steps[-5:]}, {loss_vals[-5:]}")
            traj_steps = final_values["trajectory_x"][1]
            if not np.array_equal(traj_steps, [0, 1, *range(2, 401, 2)]):
                raise Fail(f"Class Separation final digit trace is incomplete: {traj_steps[:5]}..{traj_steps[-5:]}")
        elif spatial is not None:
            landscape = s.call("panel_data", {"panel": "landscape"})["data"]
            final_replies = spatial_replies(s, landscape, 400)
            page, index = divmod(spatial["sr_digit"], 64)
            _, values = tensor_value(landscape, f"images_{page}")
            pixels = values.reshape(64, 784)[index].astype(np.float64)
            direct_input = ((pixels - .1307) / .3081).astype(np.float32).tolist()
            natural_probabilities = np.exp(final_replies["landscape"][0, 2:])
            direct_prediction = int(natural_probabilities.argmax())
            curves_at_finish = spatial_curves(s)
            for measure, (steps, accuracy) in curves_at_finish.items():
                if not steps.size or int(steps[0]) != 0 or not np.isfinite(accuracy).all():
                    raise Fail(f"Spatial Robustness has no complete {measure} history from step 0: {steps}, {accuracy}")
        else:
            shape, flat = final_values["eval_result"]
            if len(shape) != 2 or shape[1] != 795:
                raise Fail(f"{name} final classification shape is {shape}")
            rows = flat.reshape(shape)
            if np.any(rows[:, 0] != 400):
                raise Fail(f"{name} final classification has a non-400 step")
            probabilities = rows[:, 785:]
            if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
                raise Fail(f"{name} final probabilities are invalid")
            natural_probabilities = probabilities[0]
            direct_input = rows[0, 1:785].tolist()
            direct_prediction = int(natural_probabilities.argmax())
            if name == "decision_boundary":
                probs = final_values["eval_probs"][1].reshape(-1, 10)
                np.testing.assert_allclose(probs[0], probabilities[0], rtol=0, atol=1e-7)
                data = s.call("panel_data", {"panel": panel})["data"]
                check_morph_input(data, rows[0])
        s.call("cursor_set", {"live": True})
        final_check = complete_frame(s, name, panel, gesture)
        final_capture = s.capture(f"finished-{name}")
        history_capture = None
        replay = {"ok": True}
        if history_step is not None:
            held = s.call("cursor_set", {"step": history_step})["cursor"]
            if held.get("live") is not False or held.get("step", 400) >= 400:
                raise Fail(f"{name} did not scrub: {held}")
            held_step = held["step"]
            s.until(f"{name} cursor at {held_step}",
                    lambda: s.call("cursor_get", {})["cursor"].get("step") == held_step, 45)
            s.until(f"{name} historical frame", lambda: all(
                not ((s.call("panel_data", {"panel": p["id"]}).get("data") or {}).get("loading"))
                for p in s.call("blueprint_get")["json"]["panel"]), 45)
            history_capture = s.capture(f"finished-{name}-history")
            replay = complete_frame(s, name, panel, gesture)
            if name in ("stroke_evidence", "spatial_robustness"):
                check_recorded_values(s, name, early_values[name])
            elif name == "decision_boundary":
                # The live selection can complete after the first finished snapshot.
                # Compare the held and live reads of the same newest reply.
                check_morph_newest(s, held_step, captures)
            elif name == "digit_occlusion":
                # eval_result states no history, thus the held cursor shows the newest reply: the final model's.
                # Each row holds the model step, the 784 input pixels and the 10 class scores.
                shape, flat = values_snapshot(s, name)["eval_result"]
                if shape != (17, 795):
                    raise Fail(f"{name} at the held cursor shows an eval_result of shape {shape}")
                rows = flat.reshape(shape)
                if np.any(rows[:, 0] != 400):
                    raise Fail(f"{name} at the held cursor does not show the newest evaluation")
                live_shape, live_values = final_values["eval_result"]
                if live_shape != shape:
                    raise Fail(f"{name} held evaluation shape {shape} differs from live {live_shape}")
                np.testing.assert_array_equal(rows, live_values.reshape(shape))
            if spatial is not None:
                landscape = s.call("panel_data", {"panel": "landscape"})["data"]
                for key, rows in spatial_replies(s, landscape, 400).items():
                    np.testing.assert_array_equal(rows, final_replies[key], err_msg=f"held Spatial {key} reply")
                for measure, (steps, accuracy) in spatial_curves(s).items():
                    finished_steps, finished_accuracy = curves_at_finish[measure]
                    visible = finished_steps <= held_step
                    np.testing.assert_array_equal(steps, finished_steps[visible])
                    np.testing.assert_array_equal(accuracy, finished_accuracy[visible])
            if name == "class_separation":
                actual = values_snapshot(s, name)
                final_steps = final_values["accuracy_x"][1]
                final_accuracy = final_values["accuracy_y"][1]
                kept = final_steps <= held_step
                np.testing.assert_array_equal(actual["accuracy_x"][1], final_steps[kept])
                np.testing.assert_array_equal(actual["accuracy_y"][1], final_accuracy[kept])
                final_loss_steps = final_values["loss_x"][1]
                final_loss = final_values["loss_y"][1]
                kept_loss = final_loss_steps <= held_step
                np.testing.assert_array_equal(actual["loss_x"][1], final_loss_steps[kept_loss])
                np.testing.assert_array_equal(actual["loss_y"][1], final_loss[kept_loss])
                final_traj_steps = final_values["trajectory_x"][1]
                kept_traj = final_traj_steps <= held_step
                np.testing.assert_array_equal(actual["trajectory_x"][1], final_traj_steps[kept_traj])
                check_class_logits(s, held_step, early_values[name], actual)
        if name == "digit_occlusion":
            check_occlusion_map(s)
        elif direct_input is not None:
            check_direct_evaluation(s, name, direct_input, natural_probabilities, direct_prediction)
        s.call("cursor_set", {"live": True})
        results[name] = {"final": final_capture, "history": history_capture,
                         "check": final_check.get("ok") and replay.get("ok"), "step": 400}
        if spatial is not None:
            results[name]["measurements"] = spatial
    fork_reply = s.call("run_fork", {"run": rid, "id": "finished-stock-fork"}, allow_error=True)
    if not fork_reply.get("isError"):
        raise Fail(f"run_fork unexpectedly succeeded: {fork_reply}")
    fork_err = json.loads(fork_reply["content"][0]["text"]).get("error", {})
    if fork_err.get("code") != "run.fork_unavailable":
        raise Fail(f"run_fork returned {fork_err.get('code')!r}, expected 'run.fork_unavailable'")
    expected_msg = "Forking a run arrives with the Training Debugger. This version cannot fork a run."
    if fork_err.get("message") != expected_msg:
        raise Fail(f"run_fork message was {fork_err.get('message')!r}, expected {expected_msg!r}")
    if list(s.runs()) != [rid]:
        raise Fail(f"run_fork started an unexpected run: {list(s.runs())}")
    s.call("run_stop", {"run": rid})
    s.until("parent stopped", lambda: s.runs()[rid]["state"] == "exited", 45)
    return results


def early_finish_drive(s: Session, run: dict, run_dir: Path, captures: Path) -> dict:
    rid = run["id"]
    records = [{"time": time.time(), "run": run}]
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        current = s.runs()[rid]
        records.append({"time": time.time(), "run": current})
        if current["state"] in ("finished", "exited", "failed"):
            break
        s.pace(.1)
    if current["state"] != "finished" or current.get("step") != 400:
        raise Fail(f"early packaged run did not stay finished: {current}")
    output = (run_dir / "output.log").read_text()
    if "done  steps=400" not in output:
        raise Fail(f"early packaged run has no final output: {output}")
    match = re.search(r"stream \S+ \(pid (\d+)\)", output)
    if not match:
        raise Fail("early packaged run has no producer PID")
    pid = int(match.group(1))
    end = time.monotonic() + 10
    while time.monotonic() < end:
        current = s.runs()[rid]
        records.append({"time": time.time(), "run": current})
        if current["state"] != "finished" or current.get("step") != 400:
            raise Fail(f"early finished run changed state: {current}")
        try:
            os.kill(pid, 0)
        except ProcessLookupError as error:
            raise Fail(f"early finished producer {pid} exited") from error
        s.pace(.5)
    capture = s.capture("early-finished")
    instruments = drive(s, current, run_dir, captures, None, {})
    (captures / "early-run-record.json").write_text(json.dumps(records, indent=2))
    return {"check": True, "capture": capture, "records": len(records), "step": 400,
            "instruments": instruments}


def packaged_app(args, work: Path) -> tuple[Path, Path]:
    app = Path(args.app).resolve()
    resources = app.parent.parent / "Resources"
    if list((resources / "python").glob("caliper-*.whl")):
        return app, Path(args.mcp).resolve()

    bundle = app.parent / "Caliper.app"
    if not bundle.is_dir():
        raise Fail(f"packaged acceptance needs Caliper.app beside {app}")
    uv = shutil.which("uv")
    if uv is None:
        raise Fail("packaged acceptance needs uv to build the bundled wheel")
    package = work / "package"
    wheels = package / "wheels"
    wheels.mkdir(parents=True)
    command = [uv, "build", "--wheel", "--python", "3.12", "--out-dir", str(wheels)]
    for name in ("tomlplusplus", "nlohmann_json", "sternbild_tokens", "luau"):
        source = app.parent / "_deps" / f"{name}-src"
        if source.is_dir():
            command += ["--config-setting", f"cmake.define.FETCHCONTENT_SOURCE_DIR_{name.upper()}={source}"]
    command.append(str(ROOT))
    with (package / "wheel.log").open("w") as log:
        subprocess.run(command, cwd=ROOT, env=dict(os.environ, MACOSX_DEPLOYMENT_TARGET="14.0"),
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    wheel = next(wheels.glob("caliper-*.whl"))
    sys.path.insert(0, str(ROOT / "scripts"))
    import package_macos
    staged = package_macos.stage_bundle(bundle, wheel, package / "stage")
    return staged / "Contents/MacOS/caliper", staged / "Contents/MacOS/caliper-mcp"


def main(args) -> dict:
    work = Path(args.work).resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    captures = Path(args.capture_dir).resolve()
    captures.mkdir(parents=True, exist_ok=True)
    approvals = work / "approvals.txt"
    approvals.touch()
    ui = "; ".join([
        "setup until offered 30", "setup skip cli", "setup install python", "setup until done 300",
        "setup install feature examples", "setup until done 600", "setup dismiss",
        f"patience {args.limit_s:g}", "click section:demos", "click demo:mnist", "click demo-launch:mnist",
        "page blueprint", "tab class_separation", f"wait-file {work / 'started'}", "cards 0",
        f"wait-file {work / 'finished'}", f"wait-file {work / 'end'}", "quit",
    ])
    env = dict(os.environ, CALIPER_AGENT_OFFLINE="1", CALIPER_HIDDEN="1", CALIPER_TEST_NO_WINDOW="1",
               CALIPER_TEST_RUN="1", CALIPER_DATA_DIR=str(work / "data"), CALIPER_USER_INSTRUMENTS_DIR=str(work / "user"),
               CALIPER_WINDOW_SIZE="1440x900",
               CALIPER_MNIST_DATA_DIR=str(Path(args.data_dir).expanduser()),
               CALIPER_TEST_APPROVALS=str(approvals), CALIPER_TEST_BLUEPRINT_UI=ui)
    env.pop("CALIPER_RUN_PYTHON", None)
    env.pop("PYTHONPATH", None)
    frame_log = work / "frames.tsv"
    if not args.early_finish:
        env["CALIPER_FRAME_LOG"] = str(frame_log)
    app_log = work / "app.log"
    app_fh = app_log.open("w")
    transcript = (work / "transcript.jsonl").open("w")
    app_path, mcp_path = packaged_app(args, work)
    app = mcp = None
    try:
        # The API startup message on stdout contains credentials.
        app = subprocess.Popen([str(app_path), "--hidden", "--api", "--api-port", "0"], env=env,
                               stdout=subprocess.DEVNULL, stderr=app_fh)
        api = work / "data/api.json"
        end = time.monotonic() + 90
        while not api.exists():
            if app.poll() is not None or time.monotonic() > end:
                raise Fail(f"stock app did not start: {app_log.read_text()[-1200:]}")
            time.sleep(.05)
        # The app starts the demo's run itself at the launch, which also switches the workspace. Connect after that, or
        # the first poll meets the switch and fails with command.shutdown: wait for the run's folder, as the old
        # script waited for the approval of the card.
        end = time.monotonic() + 90
        runs_dir = work / "data/demos/mnist/workspace/runs"
        while not (runs_dir.is_dir() and any(runs_dir.iterdir())) and time.monotonic() < end:
            time.sleep(.05)
        mcp = Mcp([str(mcp_path), "--api-file", str(api)], env)
        mcp.request("server/discover", {})
        s = Session(mcp, approvals, captures, transcript)
        run = s.until("stock run started", lambda: next((r for r in s.runs().values() if r.get("attached")), None), 90)
        rid = run["id"]
        (work / "started").touch()   # the UI script then checks that the direct start raised no approval card
        run_dir = work / "data/demos/mnist/workspace/runs" / rid
        if args.early_finish:
            results = {"early_finished": early_finish_drive(s, run, run_dir, captures)}
            (work / "finished").touch()
            (captures / "results.json").write_text(json.dumps(results, indent=2))
            return results
        s.until("first stock checkpoint", lambda: s.run_step(rid) >= 1, 45)
        s.call("instrument_open", {"id": "stroke_evidence"})
        s.call("state_set", {"id": "stamp_digit", "value": 7})
        s.call("instrument_open", {"id": "class_separation"})
        left_step = s.run_step(rid)
        s.until("training after Class Separation closed", lambda: s.run_step(rid) >= left_step + 12, 45)
        if s.runs()[rid]["state"] != "running":
            raise Fail("stock run finished before the instrument-switch pause")
        s.call("run_pause", {"op": "pause", "run": rid})
        s.until("early stock pause", lambda: s.runs()[rid]["state"] == "paused", 45)
        history_step = s.run_step(rid)
        early_values = {}
        for instrument in ("class_separation", "stroke_evidence", "decision_boundary", "digit_occlusion", "spatial_robustness"):
            s.call("instrument_open", {"id": instrument})
            if instrument == "stroke_evidence":
                s.call("state_set", {"id": "stamp_digit", "value": 7})
                early_values[instrument] = wait_stroke_evidence_result(s)
            if instrument == "decision_boundary":
                s.call("state_set", {"id": "morph_alpha", "value": .35})
                def early_decision_boundary_ready():
                    data = s.call("panel_data", {"panel": "morph_stage"}).get("data") or {}
                    tensor = data.get("tensors", {}).get("eval_result")
                    return (data.get("states", {}).get("flip_alpha", -1) >= -.25
                            and tensor is not None and tensor.get("shape") == [1, 795])
                s.until("early Decision Boundary sweep and live scores", early_decision_boundary_ready, 90)
            if instrument == "digit_occlusion":
                s.until(f"early {instrument} scan", lambda: s.call("state_get", {"ids": ["completed"]})
                        ["states"][0]["value"] == 23 * 23, 180)
            if instrument == "spatial_robustness":
                wait_spatial_measurements(s, history_step)
                # Take the same kept draw snapshot that the finished replay will read.
                s.call("cursor_set", {"step": history_step})
            if instrument != "stroke_evidence":
                early_values[instrument] = values_snapshot(s, instrument)
            early_history = s.call("cursor_get", {})
            (captures / f"early-{instrument}-history.json").write_text(json.dumps(early_history, indent=2))
            if instrument == "spatial_robustness":
                s.call("cursor_set", {"live": True})
        s.call("instrument_open", {"id": "class_separation"})
        def reopened_history():
            values = values_snapshot(s, "class_separation")
            steps = values["accuracy_x"][1]
            return values if steps.size and int(steps[-1]) == history_step - 1 else None
        try:
            early_values["class_separation"] = s.until("reopened Class Separation reaches the pause", reopened_history, 45)
        except Fail as error:
            values = values_snapshot(s, "class_separation")
            steps = values["accuracy_x"][1]
            cursor = s.call("cursor_get", {})
            raise Fail(f"{error}; wanted={history_step}; steps={steps[-10:]}; "
                       f"cursor={json.dumps(cursor)[:1800]}") from error
        if early_values["class_separation"]["accuracy_x"][1][-1] <= left_step:
            raise Fail("reopened Class Separation retained only the pre-switch step")
        s.call("run_pause", {"op": "resume", "run": rid})
        run = s.until("stock finished state", lambda: (lambda r: r if r["state"] in ("finished", "exited", "failed") else None)
                      (s.runs()[rid]), 180)
        if run["state"] == "finished" and run["step"] == 400:
            s.log_step("scrub finished Class Separation forward and back")
            def final_class_history():
                sources = {source["id"]: source["last"] for source in s.call("cursor_get")["sources"]}
                return sources.get("accuracy") == 399 and sources.get("loss") == 399 and sources.get("probe_logits") == 400

            s.until("Class Separation final history", final_class_history, 45)
            kept = check_probe_history(s, Path(args.data_dir).expanduser(), frame_log, finished_step=400)
            (captures / "finished-class-history.json").write_text(json.dumps({
                "first": kept[0], "last": kept[-1], "steps": len(kept), "visits": 2 * len(kept) - 1,
            }, indent=2))
            s.call("cursor_set", {"live": True})
        results = drive(s, run, run_dir, captures, history_step, early_values)
        (work / "finished").touch()
        (captures / "results.json").write_text(json.dumps(results, indent=2))
        return results
    finally:
        if mcp is not None:
            mcp.p.terminate()
            mcp.p.wait(10)
        (work / "end").touch()
        if app is not None:
            try:
                app.wait(20)
            except subprocess.TimeoutExpired:
                app.terminate()
                app.wait(10)
        app_fh.close()
        transcript.close()


def run_acceptance(arguments) -> int:
    suite = "caliper_finished_stock_early_acceptance" if arguments.early_finish else "caliper_finished_stock_acceptance"
    try:
        if not (Path(arguments.data_dir).expanduser() / "MNIST/raw").exists():
            raise Skip("cached MNIST dataset not found")
        if sys.platform == "darwin":
            gpu = subprocess.run(
                [
                    arguments.python,
                    "-c",
                    "try:\n"
                    "    import torch\n"
                    "except ModuleNotFoundError as exc:\n"
                    "    if exc.name == 'torch':\n"
                    "        raise SystemExit(77)\n"
                    "    raise\n"
                    "raise SystemExit(0 if torch.backends.mps.is_available() else 3)\n",
                ],
                check=False, capture_output=True, text=True,
            )
            if gpu.returncode == 77:
                raise Skip("Python runtime module missing: torch")
            if gpu.returncode == 3:
                raise Skip("PyTorch MPS is unavailable on this machine")
            if gpu.returncode != 0:
                detail = (gpu.stderr.strip() or gpu.stdout.strip())[-300:]
                raise Fail(f"PyTorch MPS probe failed (exit {gpu.returncode}): {detail}")
        report = main(arguments)
    except Skip as exc:
        if os.environ.get("CALIPER_REQUIRE_GPU") == "1":
            print(f"{suite} FAILED: {exc}", file=sys.stderr, flush=True)
            return 1
        print(f"{suite} skipped: {exc}", flush=True)
        return 77 if arguments.ctest else 2
    except (Fail, ClassHistoryFail) as exc:
        print(f"{suite} FAILED: {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps(report, indent=2), flush=True)
    print(f"{suite} passed", flush=True)
    return 0


if __name__ == "__main__":
    parser = build_parser()
    parser.add_argument("--early-finish", action="store_true")
    arguments = parser.parse_args()
    raise SystemExit(run_acceptance(arguments))
