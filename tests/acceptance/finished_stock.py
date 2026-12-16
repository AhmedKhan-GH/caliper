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
from hashlib import sha256

import numpy as np

from agent_instrument import (
    AppLog, Fail, Mcp, ROOT, Session, Skip, build_parser, installed_linux_python, packaged_resources, wait_for_run_event,
)
from desktop_gpu import GPU, check_gpu, check_renderer
from class_separation_instrument import Fail as ClassHistoryFail, check_probe_history
from mnist_exemplars import check_morph_frames, decode_values

SPATIAL_DIGITS = 512
SPATIAL_SHIFTS = 13


class StockSession(Session):
    def __init__(self, mcp, approvals, captures, transcript, app: AppLog):
        super().__init__(mcp, approvals, captures, transcript)
        self.app = app
        self.run_id: str

    def wait_for(self, what, read):
        # These readbacks can change without an events.wait record.
        try:
            while True:
                self.app.check("stock app stopped")
                self.run()
                result = read()
                if result:
                    return result
        except Fail as error:
            raise Fail(f"{what}: {error}") from error

    def run(self, *, terminal=()):
        current = self.runs().get(self.run_id)
        if current is None:
            raise Fail(f"stock run {self.run_id} disappeared")
        if current["state"] in ("failed", "exited") and current["state"] not in terminal:
            raise Fail(f"stock run ended: {current}")
        return current

    def wait_run(self, *states):
        def reached():
            self.app.check("stock app stopped")
            current = self.run(terminal=states)
            if current["state"] == "finished" and "paused" in states:
                raise Fail(f"stock run finished before {', '.join(states)}: {current}")
            return current if current["state"] in states else None

        return wait_for_run_event(self.call, reached)


def sample_when_published(s: Session, args: dict) -> dict:
    sample = s.call("catalog_sample", args, allow_error=True)
    if not sample.get("isError"):
        return sample
    error = json.loads(sample["content"][0]["text"]).get("error", {})
    if error.get("code") in ("catalog.not_found", "catalog.no_data"):
        return {}
    raise Fail(f"catalog_sample failed: {error}")


def evaluate(s: StockSession, values: list[float], shape: list[int] | None = None) -> dict:
    reply = s.call("run_eval", {"shape": shape or [1, 1, 28, 28], "values": values})

    def done():
        nonlocal reply
        if reply.get("pending"):
            reply = s.call("run_eval", {"request_id": reply["request_id"]})
        if not reply.get("pending") and reply.get("result") is None:
            raise Fail(f"direct run.eval completed without a result: {reply}")
        return reply.get("result")

    return s.wait_for("direct run.eval", done)


def check_direct_evaluation(s: StockSession, name: str, values: list[float], probabilities: np.ndarray,
                            prediction: int) -> None:
    direct = evaluate(s, values)
    if direct["step"] != 400 or direct["prediction"] != prediction:
        raise Fail(f"{name} and direct evaluation differ: {prediction} vs {direct}")

    observed = None

    def published_probabilities():
        nonlocal observed
        sample = sample_when_published(s, {"id": "live:eval.probs", "start": [0, 0], "count": [1, 10]})
        if not sample:
            return None
        values = np.asarray(sample["slice"]["values"], dtype=np.float32)
        observed = values.reshape(-1).tolist()
        return values.size == 10 and np.allclose(values.reshape(1, 10)[0], probabilities, rtol=0, atol=1e-6)

    try:
        s.wait_for(f"{name} direct eval.probs source", published_probabilities)
    except Fail as error:
        raise Fail(f"{error}; expected={probabilities.tolist()}; observed={observed}; "
                   f"direct={direct}") from error


def stroke_evidence_complete(s: Session) -> bool:
    required = {
        "draw_pad": ["eval_input", "eval_result", "eval_probs"],
        "conv_layers": ["eval_conv1", "eval_conv2", "eval_probs"],
        "pool_inspector": ["eval_conv1", "eval_conv2", "eval_pool1", "eval_probs"],
        "dense_layers": ["eval_conv1", "eval_conv2", "eval_fc1_pre", "eval_fc1", "eval_fc2", "eval_probs"],
    }
    evaluation_id = None
    for panel, names in required.items():
        data = s.call("panel_data", {"panel": panel}).get("data") or {}
        tensors = data.get("tensors", {})
        if any(name not in tensors for name in names):
            return False
        sources = {source["slot"]: source for source in data.get("bound_sources", ())}
        if any(name not in sources for name in names):
            return False
        if evaluation_id is None:
            evaluation_id = sources["eval_result"].get("evaluation_id")
        if not evaluation_id or any(sources[name].get("evaluation_id") != evaluation_id for name in names):
            return False
    evidence = s.call("panel_data", {"panel": "evidence"}).get("data") or {}
    scores = next((source for source in evidence.get("bound_sources", ()) if source["slot"] == "eval_reply"), {})
    if scores.get("parent_evaluation") != evaluation_id or not scores.get("evaluation_id"):
        return False
    shape, flat = tensor_value(evidence, "eval_reply")
    if shape != (1 + 23 * 23, 12):
        return False
    rows = flat.reshape(shape)
    if not np.isfinite(rows).all() or not np.all(rows[:, :2] == rows[0, :2]):
        return False
    if not np.allclose(np.exp(rows[:, 2:]).sum(axis=1), 1.0, atol=1e-5):
        return False
    return True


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


def check_morph_newest(s: StockSession, held_step: int, captures: Path) -> None:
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
    held, live, evaluation_id = s.wait_for("same newest Decision Boundary reply at live and held cursors", matching_replies)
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
    if name == "stroke_evidence":
        pad = s.call("panel_data", {"panel": "draw_pad"})["data"]
        dense = s.call("panel_data", {"panel": "dense_layers"})["data"]
        evidence = s.call("panel_data", {"panel": "evidence"})["data"]
        return {
            "eval_result": tensor_value(pad, "eval_result"),
            "eval_input": tensor_value(pad, "eval_input"),
            "eval_probs": tensor_value(pad, "eval_probs"),
            "eval_fc1_pre": tensor_value(dense, "eval_fc1_pre"),
            "eval_fc1": tensor_value(dense, "eval_fc1"),
            "eval_fc2": tensor_value(dense, "eval_fc2"),
            "eval_reply": tensor_value(evidence, "eval_reply"),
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


def check_recorded_values(s: Session, name: str, expected: dict) -> None:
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


def wait_spatial_measurements(s: StockSession, step: int) -> dict:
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
        return s.wait_for(f"Spatial Robustness measurements at step {step}", completed)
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


def check_occlusion_map(s: StockSession) -> None:
    s.call("cursor_set", {"live": True})
    s.wait_for("occlusion live scan before direct validation", lambda: s.call("state_get", {"ids": ["completed"]})
            ["states"][0]["value"] == 529)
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
        s.wait_for(f"occlusion {cover_w}x{cover_h} scan ({total} positions)", cover_ready)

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
                    sample = sample_when_published(s, {"id": "live:eval.classification", "start": [0, start],
                                                       "count": [count, width]})
                    if sample.get("shape") != [count, 795]:
                        return None
                    columns.append(np.asarray(sample["slice"]["values"], dtype=np.float32).reshape(count, width))
                rows = np.concatenate(columns, axis=1)
                if np.any(rows[:, 0] != 400) or not np.array_equal(rows[:, 1:785], batch):
                    return None
                return rows.tolist()

            reply = s.wait_for(f"direct occlusion {cover_w}x{cover_h} batch {first}", matching)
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
                states = s.wait_for(f"occlusion {cover_w}x{cover_h} map value {case}", selected)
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
    s.wait_for("occlusion restored default 6x6 scan", restored)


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
    if not check.get("ok") or check.get("empty_sources"):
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


def drive(s: StockSession, run: dict, run_dir: Path, captures: Path, history_step: int | None,
          early_values: dict) -> dict:
    rid = run["id"]
    if run["state"] != "finished" or run.get("step") != 400:
        raise Fail(f"stock run did not finish at 400: {run}; {(run_dir / 'output.log').read_text()[-1200:]}")
    if not (run_dir / "kept" / "checkpoint-400.pt").is_file():
        raise Fail("finished run did not retain its final weights at step 400")
    output = (run_dir / "output.log").read_text()
    if f"device {GPU}," not in output:
        raise Fail(f"stock run did not use {GPU}: {output}")
    match = re.search(r"stream \S+ \(pid (\d+)\)", output)
    if not match:
        raise Fail("stock output has no producer PID")
    pid = int(match.group(1))

    def check_finished():
        current = s.runs()[rid]
        if current["state"] != "finished" or current.get("step") != 400:
            raise Fail(f"finished stock run changed state: {current}")
        try:
            os.kill(pid, 0)
        except ProcessLookupError as error:
            raise Fail(f"finished producer {pid} exited") from error

    check_finished()

    specs = [
        ("class_separation", "class_projection", {"op": "drag", "panel": "class_projection", "fx": .7943925234, "fy": .4669867947, "fx2": .8273925234, "fy2": .4959867947}),   # the handle of class 2 at 1440x900
        ("stroke_evidence", "conv_layers", {"op": "drag", "panel": "conv_layers", "fx": .12, "fy": .25, "fx2": .40, "fy2": .25, "expect_linked_change": True}),
        ("decision_boundary", "morph_stage", {"op": "drag", "panel": "morph_stage", "fx": .35, "fy": .49, "fx2": .65, "fy2": .49, "expect_linked_change": True}),
        ("digit_occlusion", "probe_stage", {"op": "drag", "panel": "probe_stage", "fx": .24, "fy": .42, "fx2": .33, "fy2": .48, "expect_linked_change": True}),
        ("spatial_robustness", "landscape", {"op": "drag", "panel": "landscape", "fx": .18, "fy": .48, "fx2": .22, "fy2": .48, "expect_linked_change": True}),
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
            reply = s.call("panel_data", {"panel": panel})
            data = reply.get("data") or {}
            piece = data.get("ui_piece") or {}
            if piece.get("error"):
                raise Fail(f"{name}/{panel} has a UI error: {piece['error']}")
            return data if all(k in data.get("tensors", {}) for k in required) else None
        s.wait_for(f"{name} complete model data", ready)
        if name == "stroke_evidence":
            s.wait_for("complete Stroke Evidence evaluations", lambda: stroke_evidence_complete(s))
        if name == "decision_boundary":
            def final_decision_boundary_ready():
                data = s.call("panel_data", {"panel": panel}).get("data") or {}
                tensor = data.get("tensors", {}).get("eval_result")
                return (data.get("states", {}).get("flip_alpha", -1) >= -.25
                        and tensor is not None and tensor.get("shape") == [1, 795])
            s.wait_for("Decision Boundary sweep and live scores", final_decision_boundary_ready)
        spatial = None
        if name == "spatial_robustness":
            s.call("cursor_set", {"live": True})
            spatial = wait_spatial_measurements(s, 400)
        if name == "digit_occlusion":
            s.wait_for(f"{name} complete scan", lambda: s.call("state_get", {"ids": ["completed"]})
                    ["states"][0]["value"] == 23 * 23)
        if name == "class_separation":
            def final_accuracy_ready():
                cursor = s.call("cursor_get", {})
                sample = sample_when_published(s, {"id": "live:accuracy", "start": [0], "count": [1]})
                shape = sample.get("shape")
                accuracy = [source for source in cursor.get("sources", []) if source["id"] == "accuracy"]
                loss = [source for source in cursor.get("sources", []) if source["id"] == "loss"]
                accuracy_flush_trace.append({"time": time.monotonic(), "run": s.runs()[rid],
                                             "accuracy": accuracy, "loss": loss, "live_shape": shape})
                return (any(source.get("last") == 399 for source in accuracy)
                        and any(source.get("last") == 399 for source in loss))
            try:
                s.wait_for("Class Separation final accuracy and loss flush", final_accuracy_ready)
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
            s.wait_for("Class Separation held final accuracy and loss",
                    lambda: (lambda values: values if (values["accuracy_x"][1].size > 0
                                                       and int(values["accuracy_x"][1][-1]) == 399
                                                       and values["loss_x"][1].size > 0
                                                       and int(values["loss_x"][1][-1]) == 399) else None)
                    (values_snapshot(s, "class_separation")))
        final_values = values_snapshot(s, name)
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
            if name in ("stroke_evidence", "decision_boundary"):
                probs = final_values["eval_probs"][1].reshape(-1, 10)
                np.testing.assert_allclose(probs[0], probabilities[0], rtol=0, atol=1e-7)
            if name == "stroke_evidence":
                image = final_values["eval_input"][1]
                np.testing.assert_allclose(image, rows[0, 1:785].reshape(image.shape), rtol=0, atol=1e-7)
                score_shape, scores = final_values["eval_reply"]
                np.testing.assert_array_equal(scores.reshape(score_shape)[:, 1], 400)
            if name == "decision_boundary":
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
            s.wait_for(f"{name} cursor at {held_step}",
                    lambda: s.call("cursor_get", {})["cursor"].get("step") == held_step)
            s.wait_for(f"{name} historical frame", lambda: all(
                not ((s.call("panel_data", {"panel": p["id"]}).get("data") or {}).get("loading"))
                for p in s.call("blueprint_get")["json"]["panel"]))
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
        check_finished()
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
    s.wait_run("exited")
    return results


def early_finish_drive(s: StockSession, run: dict, run_dir: Path, captures: Path) -> dict:
    records = [{"time": time.time(), "run": run}]
    current = s.wait_run("finished", "exited", "failed")
    records.append({"time": time.time(), "run": current})
    if current["state"] != "finished" or current.get("step") != 400:
        raise Fail(f"early packaged run did not stay finished: {current}")
    output = (run_dir / "output.log").read_text()
    if "done  steps=400" not in output:
        raise Fail(f"early packaged run has no final output: {output}")
    match = re.search(r"stream \S+ \(pid (\d+)\)", output)
    if not match:
        raise Fail("early packaged run has no producer PID")
    pid = int(match.group(1))
    try:
        os.kill(pid, 0)
    except ProcessLookupError as error:
        raise Fail(f"early finished producer {pid} exited") from error
    capture = s.capture("early-finished")
    instruments = drive(s, current, run_dir, captures, None, {})
    (captures / "early-run-record.json").write_text(json.dumps(records, indent=2))
    return {"check": True, "capture": capture, "records": len(records), "step": 400,
            "instruments": instruments}


def packaged_app(args, work: Path) -> tuple[Path, Path]:
    app = Path(args.app).resolve()
    if any(packaged_resources(app).glob("caliper-*.whl")):
        return app, Path(args.mcp).resolve()

    if GPU == "cuda":
        raise Fail(f"packaged acceptance needs an installed Linux package at {app.parent.parent}")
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
    demo_ready = work / "demo-ready"
    setup = []
    if GPU == "mps":
        setup = ["setup until offered", "setup skip cli", "setup install python", "setup until done",
                 "setup install feature examples", "setup until done"]
    ui = "; ".join([*setup, "setup dismiss",
        "click section:demos", "click demo:mnist", "click demo-launch:mnist",
        "page blueprint", "tab class_separation", f"touch {demo_ready}", f"wait-file {work / 'started'}", "cards 0",
        f"wait-file {work / 'finished'}", f"wait-file {work / 'end'}", "quit",
    ])
    env = dict(os.environ, CALIPER_AGENT_OFFLINE="1", CALIPER_HIDDEN="1", CALIPER_TEST_NO_WINDOW="1",
               CALIPER_TEST_RUN="1", CALIPER_DATA_DIR=str(work / "data"), CALIPER_USER_INSTRUMENTS_DIR=str(work / "user"),
               CALIPER_WINDOW_SIZE="1440x900",
               CALIPER_MNIST_DATA_DIR=str(Path(args.data_dir).expanduser()),
               CALIPER_TEST_APPROVALS=str(approvals), CALIPER_TEST_BLUEPRINT_UI=ui)
    if GPU == "cuda":
        env.pop("CALIPER_TEST_NO_WINDOW", None)
    env.pop("CALIPER_RUN_PYTHON", None)
    env.pop("PYTHONPATH", None)
    frame_log = work / "frames.tsv"
    if not args.early_finish:
        env["CALIPER_FRAME_LOG"] = str(frame_log)
    app_path, mcp_path = packaged_app(args, work)
    transcript = (work / "transcript.jsonl").open("w")
    app = mcp = log = None
    try:
        app = subprocess.Popen([str(app_path), "--hidden", "--api", "--api-port", "0"], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        log = AppLog(app, work / "app.log")
        api = work / "data/api.json"

        def check_app():
            log.check("stock app stopped")

        def check_start():
            if app.poll() is not None or log.closed or log.ui_error or log.api_error:
                raise Fail(f"stock app did not start: {log.tail()}")

        renderer = log.wait_for(re.compile(r"\[renderer\] (\S+)").search, check_start)
        check_renderer(renderer.group(1), Skip)
        log.wait_for(lambda line: "[api] Caliper API on " in line, check_start)
        if not api.is_file():
            raise Fail(f"stock app did not start: {log.tail()}")
        # The selected tab confirms that the UI finished the workspace switch.
        log.wait_for(lambda line: line.strip() == f"[ui] touch {demo_ready.name}", check_app)
        mcp = Mcp([str(mcp_path), "--api-file", str(api)], env)
        mcp.request("server/discover", {})
        s = StockSession(mcp, approvals, captures, transcript, log)

        def attached():
            check_app()
            for run in s.runs().values():
                if run["state"] in ("failed", "exited"):
                    raise Fail(f"stock run did not attach: {run}")
                if run.get("attached"):
                    return run
            return None

        run = wait_for_run_event(s.call, attached)
        rid = run["id"]
        s.run_id = rid
        (work / "started").touch()   # the UI script then checks that the direct start raised no approval card
        run_dir = work / "data/demos/mnist/workspace/runs" / rid
        if args.early_finish:
            results = {"early_finished": early_finish_drive(s, run, run_dir, captures)}
            (work / "finished").touch()
            (captures / "results.json").write_text(json.dumps(results, indent=2))
            return results

        def first_checkpoint():
            if s.run()["state"] == "finished":
                raise Fail("stock run finished before the instrument-switch pause")
            return s.run_step(rid) >= 1

        s.wait_for("first stock checkpoint", first_checkpoint)
        s.call("run_pause", {"op": "pause", "run": rid})
        s.wait_run("paused")
        s.call("instrument_open", {"id": "stroke_evidence"})
        s.call("state_set", {"id": "stamp_digit", "value": 7})
        left_step = s.run_step(rid)
        s.call("run_pause", {"op": "step", "run": rid})

        def switched_checkpoint():
            current = s.run()
            if current["state"] == "finished":
                raise Fail("stock run finished before the instrument-switch pause")
            return current["state"] == "paused" and s.run_step(rid) > left_step

        wait_for_run_event(s.call, switched_checkpoint)
        s.call("instrument_open", {"id": "class_separation"})
        history_step = s.run_step(rid)
        early_values = {}
        for instrument in ("class_separation", "stroke_evidence", "decision_boundary", "digit_occlusion", "spatial_robustness"):
            s.call("instrument_open", {"id": instrument})
            if instrument == "stroke_evidence":
                s.call("state_set", {"id": "stamp_digit", "value": 7})
                s.wait_for("early Stroke Evidence evaluation", lambda: stroke_evidence_complete(s))
            if instrument == "decision_boundary":
                s.call("state_set", {"id": "morph_alpha", "value": .35})
                def early_decision_boundary_ready():
                    data = s.call("panel_data", {"panel": "morph_stage"}).get("data") or {}
                    tensor = data.get("tensors", {}).get("eval_result")
                    return (data.get("states", {}).get("flip_alpha", -1) >= -.25
                            and tensor is not None and tensor.get("shape") == [1, 795])
                s.wait_for("early Decision Boundary sweep and live scores", early_decision_boundary_ready)
            if instrument == "digit_occlusion":
                s.wait_for(f"early {instrument} scan", lambda: s.call("state_get", {"ids": ["completed"]})
                        ["states"][0]["value"] == 23 * 23)
            if instrument == "spatial_robustness":
                wait_spatial_measurements(s, history_step)
                # Take the same kept draw snapshot that the finished replay will read.
                s.call("cursor_set", {"step": history_step})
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
            early_values["class_separation"] = s.wait_for("reopened Class Separation reaches the pause", reopened_history)
        except Fail as error:
            values = values_snapshot(s, "class_separation")
            steps = values["accuracy_x"][1]
            cursor = s.call("cursor_get", {})
            raise Fail(f"{error}; wanted={history_step}; steps={steps[-10:]}; "
                       f"cursor={json.dumps(cursor)[:1800]}") from error
        # Accuracy uses the batch index. The paused checkpoint uses the next batch index.
        if early_values["class_separation"]["accuracy_x"][1][-1] <= left_step - 1:
            raise Fail("reopened Class Separation retained only the pre-switch step")
        s.call("run_pause", {"op": "resume", "run": rid})
        run = s.wait_run("finished", "exited", "failed")
        if run["state"] == "finished" and run["step"] == 400:
            s.log_step("scrub finished Class Separation forward and back")
            def final_class_history():
                sources = {source["id"]: source["last"] for source in s.call("cursor_get")["sources"]}
                return sources.get("accuracy") == 399 and sources.get("loss") == 399 and sources.get("probe_logits") == 400

            s.wait_for("Class Separation final history", final_class_history)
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
        try:
            if mcp is not None:
                mcp.p.terminate()
                mcp.p.wait()
        finally:
            try:
                if app is not None:
                    quit_seen = False
                    try:
                        if log is not None and (work / "finished").is_file():
                            (work / "end").touch()
                            log.wait_for_ui_quit("stock app did not quit cleanly")
                            quit_seen = True
                    finally:
                        if not quit_seen:
                            app.terminate()
                        app.wait()
                        if log is not None:
                            log.reader.join()
                    if quit_seen and (log.ui_error or app.returncode != 0):
                        raise Fail(f"stock app did not quit cleanly: {log.tail()}")
            finally:
                transcript.close()


def run_acceptance(arguments) -> int:
    suite = "caliper_finished_stock_early_acceptance" if arguments.early_finish else "caliper_finished_stock_acceptance"
    try:
        if not (Path(arguments.data_dir).expanduser() / "MNIST/raw").exists():
            raise Skip("cached MNIST dataset not found")
        if GPU is None:
            raise Skip("No desktop GPU test lane on this platform")
        python = installed_linux_python(Path(arguments.app).resolve()) if GPU == "cuda" else arguments.python
        torch = subprocess.run(
            [python, "-c", "from importlib.util import find_spec; raise SystemExit(0 if find_spec('torch') else 77)"],
            capture_output=True, text=True,
        )
        if torch.returncode == 77:
            raise Skip("Python runtime module missing: torch")
        check_gpu(python, None, Skip, Fail)
        report = main(arguments)
    except Skip as exc:
        if os.environ.get("CALIPER_REQUIRE_GPU") == "1":
            print(f"{suite} FAILED: {exc}", file=sys.stderr, flush=True)
            return 1
        print(f"{suite} skipped: {exc}", flush=True)
        return 77 if arguments.ctest else 2
    except (Fail, ClassHistoryFail, OSError) as exc:
        print(f"{suite} FAILED: {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps(report, indent=2), flush=True)
    print(f"{suite} passed", flush=True)
    return 0


if __name__ == "__main__":
    parser = build_parser(legacy_limit=True)
    parser.add_argument("--early-finish", action="store_true")
    arguments = parser.parse_args()
    raise SystemExit(run_acceptance(arguments))
