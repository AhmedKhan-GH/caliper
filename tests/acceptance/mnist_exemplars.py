#!/usr/bin/env python3
"""Check the five MNIST exemplars through the app and its real live catalog."""
from __future__ import annotations

import base64
import json
import os
import shutil
import signal
import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from agent_instrument import CARDS, ROOT, Fail, Session, build_parser, pids_of, run_all


def decode_values(values: dict) -> np.ndarray:
    dtype = {"f32": "<f4", "f64": "<f8"}[values["dtype"]]
    return np.frombuffer(base64.b64decode(values["base64"]), dtype=dtype)


def prepare_workspace(ws: Path) -> None:
    demo = ROOT / "examples" / "mnist"
    shutil.copytree(demo / "pieces", ws / "pieces", dirs_exist_ok=True)
    shutil.copytree(demo / "instruments", ws / "instruments", dirs_exist_ok=True)
    shutil.copy2(demo / "mnist.py", ws / "mnist.py")


def morph_replay(work: Path, timeout: int) -> None:
    # Logical panel coordinates from the recorded 1280 x 800 acceptance layout.
    rail = "drag panel:morph_stage .40 230 to panel:morph_stage .78 230 steps 4"
    plot = "click panel:morph_stage .29 .65"
    steps = [f"patience {timeout}"]
    for name, gesture in (("rail", rail), ("plot", plot)):
        steps.extend((f"wait-file {work / (name + '-go')}", gesture, "leave", f"touch {work / (name + '-done')}"))
    os.environ["CALIPER_TEST_BLUEPRINT_UI"] = "; ".join(steps)


def check_morph_scores(s: Session, ws: Path, paused_step: int) -> None:
    def panel():
        return s.call("panel_data", {"panel": "morph_stage"})["data"]

    work = ws.parent
    app_pid = json.loads((work / "data/api.json").read_text())["pid"]
    # Only suspend the managed child of this hidden app.
    pid, = (p for p in pids_of(ws / "mnist.py")
            if subprocess.check_output(["ps", "-o", "ppid=", "-p", str(p)], text=True).strip() == str(app_pid))
    data = panel()
    state = data["states"]
    assert state["morph_mode"] == "linear"
    # The MNIST atlas holds eight 28 x 28 images in each class row.
    atlas = decode_values(data["tensors"]["bank"]["values"]).reshape(10, 28, 8, 28)
    left, right = (atlas[slot // 8, :, slot % 8, :] for slot in (state["digit_a"], state["digit_b"]))

    def matching_scores(alpha, target_right=right):
        result = panel()["tensors"].get("eval_result")
        if not result or result["truncated"] or result["shape"] != [1, 795]:
            return None
        row = decode_values(result["values"])
        # The classification row echoes the normalized float32 image before its ten scores.
        expected = ((1 - alpha) * left + alpha * target_right - .1307) / .3081
        if np.allclose(row[1:785], expected.ravel(), rtol=0, atol=1e-6):
            return row[0], row[785:]

    columns = np.rint(426.5 + np.arange(10) * 86.9).astype(int)

    def capture_pixels(name):
        file = s.capture(name)
        with Image.open(file) as shot:
            return np.asarray(shot.convert("RGB").resize((1280, 800), Image.Resampling.NEAREST))

    def chart_pixels(pixels):
        # These 32 rows hold the chart in the paused 1280 by 800 capture.
        return pixels[685:717, columns]

    def capture(name, alpha, target_right=right):
        pixels = capture_pixels(name)
        # Sample the 28 texel centers measured in the paused app capture.
        centers = (np.arange(28) + .5) * 86 / 28
        digit = pixels[(190 + centers).astype(int)[:, None], (538 + centers).astype(int), 0]
        # Two 8-bit levels cover greyscale quantization and raster rounding.
        np.testing.assert_allclose(digit, ((1 - alpha) * left + alpha * target_right) * 255, atol=2, rtol=0)
        return chart_pixels(pixels)

    def check_bars(bars, expected):
        background = bars[1, expected.argmin()]
        fill = np.any(bars != background, axis=2)
        # The first and last rows have partial pixel coverage.
        fill[[0, -1]] = False
        np.testing.assert_allclose(fill.sum(axis=0), expected * len(bars), atol=2, rtol=0)
        return fill

    alpha = state["morph_alpha"]
    _, scores = s.until("Decision Boundary initial scores", lambda: matching_scores(alpha), 30)
    previous_bars = capture("decision-boundary-initial", alpha)
    check_bars(previous_bars, scores)

    for name in ("rail", "plot"):
        previous_alpha = alpha
        os.kill(pid, signal.SIGSTOP)
        try:
            s.until("MNIST child stopped", lambda: subprocess.check_output(
                ["ps", "-o", "state=", "-p", str(pid)], text=True).strip().startswith("T"), 10)
            (work / (name + "-go")).touch()
            s.until(f"Decision Boundary {name} gesture", (work / (name + "-done")).is_file, 30)
            alpha = panel()["states"]["morph_alpha"]
            assert alpha != previous_alpha and matching_scores(alpha) is None
            bars = capture(f"decision-boundary-{name}-pending", alpha)
            np.testing.assert_array_equal(bars, previous_bars)
        finally:
            os.kill(pid, signal.SIGCONT)
        reply_step, scores = s.until(f"Decision Boundary {name} scores", lambda: matching_scores(alpha), 30)
        assert reply_step == paused_step
        previous_bars = capture(f"decision-boundary-{name}-settled", alpha)
        fill = check_bars(previous_bars, scores)

    next_slot_b = (state["digit_b"] + 1) % 80
    new_right = atlas[next_slot_b // 8, :, next_slot_b % 8, :]
    os.kill(pid, signal.SIGSTOP)
    try:
        s.until("MNIST child stopped", lambda: subprocess.check_output(
            ["ps", "-o", "state=", "-p", str(pid)], text=True).strip().startswith("T"), 10)
        s.call("state_set", {"id": "digit_b", "value": next_slot_b})
        s.until("Decision Boundary pair state update", lambda: panel()["states"].get("digit_b") == next_slot_b, 30)
        s.pace(2)
        assert matching_scores(alpha, new_right) is None
        assert panel()["states"].get("flip_alpha", -1.0) >= -0.25
        bars = capture("decision-boundary-pair-pending", alpha, new_right)
        # Recompute without blanking: the blended input updates to the new target digit while the
        # previous complete probability bars and flip result remain on screen until the new sweep finishes.
        np.testing.assert_array_equal(bars, previous_bars)
    finally:
        os.kill(pid, signal.SIGCONT)
    reply_step, pair_scores = s.until("Decision Boundary new pair scores", lambda: matching_scores(alpha, new_right), 30)
    assert reply_step == paused_step
    settled_pair_bars = capture("decision-boundary-pair-settled", alpha, new_right)
    check_bars(settled_pair_bars, pair_scores)
    # Restore digit_b so subsequent checks see the configured default pair.
    s.call("state_set", {"id": "digit_b", "value": state["digit_b"]})
    s.until("Decision Boundary restored pair scores", lambda: matching_scores(alpha, right), 30)


def check_probe_recompute(s: Session, ws: Path, name: str, panel: str, scan_complete) -> None:
    """Verify Spatial Robustness and Digit Occlusion keep their previous complete map and scores
    on screen with a thin recompute bar while probe_digit recomputes on the real MNIST model,
    then replace the map once the new scan completes."""
    work = ws.parent
    app_pid = json.loads((work / "data/api.json").read_text())["pid"]
    pid, = (p for p in pids_of(ws / "mnist.py")
            if subprocess.check_output(["ps", "-o", "ppid=", "-p", str(p)], text=True).strip() == str(app_pid))

    def capture_rgb(tag: str) -> np.ndarray:
        file = s.capture(tag)
        with Image.open(file) as shot:
            return np.asarray(shot.convert("RGB").resize((1280, 800), Image.Resampling.NEAREST))

    def crop(img: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
        h, w, _ = img.shape
        return img[int(h * box[1]):int(h * box[3]), int(w * box[0]):int(w * box[2])]

    if name == "spatial_robustness":
        left_box = (0.03, 0.32, 0.20, 0.56)
        map_box = (0.31, 0.34, 0.59, 0.55)
        bar_box = (0.24, 0.20, 0.62, 0.34)
    else:
        left_box = (0.03, 0.37, 0.25, 0.70)
        map_box = (0.35, 0.39, 0.58, 0.70)
        bar_box = (0.31, 0.24, 0.64, 0.39)

    s.pace(2)
    before = capture_rgb(f"{name}-recompute-before")
    before_map = crop(before, map_box)
    assert np.unique(before_map.reshape(-1, 3), axis=0).shape[0] > 1, f"{name} initial map capture is blank"

    os.kill(pid, signal.SIGSTOP)
    try:
        s.until("MNIST child stopped", lambda: subprocess.check_output(
            ["ps", "-o", "state=", "-p", str(pid)], text=True).strip().startswith("T"), 10)
        s.call("state_set", {"id": "probe_digit", "value": 511})
        if name == "spatial_robustness":
            s.until("Spatial Robustness pending digit change", lambda: (
                (d := s.call("panel_data", {"panel": panel})["data"]["states"]).get("probe_digit") == 511
                and d.get("sr_land_done") == 0
            ), 30)
            s.pace(3)
            states = s.call("panel_data", {"panel": panel})["data"]["states"]
            assert states.get("sr_digit") == 0 and states.get("sr_wrong", -1) >= 0
            assert all(states.get(f"sr_score_{c}", -1.0) >= 0.0 for c in range(10))
        else:
            s.until("Digit Occlusion pending digit change", lambda: (
                (d := s.call("panel_data", {"panel": panel})["data"]["states"]).get("probe_digit") == 511
                and d.get("completed") == 0
            ), 30)
            s.pace(3)
            states = s.call("panel_data", {"panel": panel})["data"]["states"]
            assert states.get("retained") is True and states.get("score_step", -1) >= 0
            assert all(states.get(f"score_{c}", -1.0) >= 0.0 for c in range(10))

        pending = capture_rgb(f"{name}-recompute-pending")
        assert not np.array_equal(crop(pending, left_box), crop(before, left_box)), (
            f"{name} input digit preview did not update to digit 511"
        )
        np.testing.assert_array_equal(
            crop(pending, map_box), before_map,
            err_msg=f"{name} map blanked or changed partially before recompute completed",
        )
        assert not np.array_equal(crop(pending, bar_box), crop(before, bar_box)), (
            f"{name} did not show a recompute progress indicator above the retained map"
        )
    finally:
        os.kill(pid, signal.SIGCONT)

    s.until("last probe digit", lambda: scan_complete(511), 120)
    s.pace(2)
    settled = capture_rgb(f"{name}-recompute-settled")
    assert not np.array_equal(crop(settled, map_box), before_map), (
        f"{name} did not replace digit 0 map with digit 511 map after recompute completed"
    )


def check_morph_frames(s: Session, replay: list[dict]) -> dict:
    # Coordinates of the rail and plot in the 960 x 600 offscreen gallery.
    rail, plot = {"x": 830, "y": 230}, {"x": 540, "y": 410}
    steps = [{"op": "move", **rail}, {"op": "down", **rail}, {"op": "wait"}, {"op": "up"},
             {"op": "move", **plot}, {"op": "down", **plot}, {"op": "up"}, {"op": "wait"}]
    response = s.mcp.call("blueprint_check", {"width": 960, "height": 600, "gestures": replay + steps})
    if response.get("isError"):
        raise Fail(f"Decision Boundary frame replay failed: {response['content'][0].get('text')}")
    frames = [block for block in response["content"] if block["type"] == "image"][-len(steps):]

    def view(index):
        with Image.open(BytesIO(base64.b64decode(frames[index]["data"]))) as shot:
            pixels = np.asarray(shot.convert("RGB"))
        # Read the blend interior and the bright vertical cursor in the probability plot.
        region = pixels[400:426, 470:930]
        cursor = ((region.min(axis=2) > 180) & (np.ptp(region, axis=2) < 25)).sum(axis=0)
        assert cursor.max() >= len(region) / 2, "Decision Boundary plot cursor missing"
        return pixels[114:178, 411:476], np.argmax(cursor)

    for before, gesture, after in ((0, 1, 2), (5, 6, 7)):
        old_image, old_cursor = view(before)
        image, cursor = view(gesture)
        new_image, new_cursor = view(after)
        assert old_cursor != new_cursor and not np.array_equal(old_image, new_image)
        # On the input frame the blend and cursor must both show the same selection.
        assert ((cursor == old_cursor and np.array_equal(image, old_image))
                or (cursor == new_cursor and np.array_equal(image, new_image)))
    return response["structuredContent"]


def drive(s: Session, data_dir: Path, ws: Path, pids: set[int]) -> dict:
    CARDS.add("instrument_open")
    s.call("instrument_open", {"id": "class_separation"})
    run = s.call("run_start", {
        "script": "mnist.py",
        "args": ["--mode", "app", "--lr", "0.1", "--probe-every", "2",
                 "--steps", "1000", "--seed", "1", "--pace", "0.05", "--data-dir", str(data_dir)],
    })["run"]["id"]
    s.until("attached MNIST run", lambda: s.runs().get(run, {}).get("attached"), 120)
    pids.update(pids_of(ws / "mnist.py"))
    s.until("first MNIST step", lambda: s.run_step(run) >= 1)
    s.call("run_pause", {"op": "pause", "run": run})
    s.until("initial pause", lambda: s.runs()[run]["state"] == "paused")
    results = {}
    specs = [
        ("class_separation", "class_projection", .7943925234, .4669867947, .8273925234, .4959867947),
        ("stroke_evidence", "conv_layers", .12, .32, .40, .48),
        ("decision_boundary", "morph_stage", .35, .49, .65, .49),
        ("digit_occlusion", "probe_stage", .24, .42, .33, .48),
        ("spatial_robustness", "landscape", .18, .48, .22, .48),
    ]
    try:
        for name, panel, x, y, x2, y2 in specs:
            s.log_step(name)
            if name != "class_separation":
                s.call("instrument_open", {"id": name})
            if name == "stroke_evidence":
                s.call("state_set", {"id": "stamp_digit", "value": 7})
            before = s.run_step(run)
            s.call("run_pause", {"op": "resume", "run": run})
            s.until("probe publications", lambda: s.run_step(run) >= before + 24)
            required = {
                "class_separation": ["labels", "logits", "trajectory"],
                "stroke_evidence": ["eval_conv1", "eval_conv2", "eval_probs"],
                "decision_boundary": ["bank", "meta", "eval_probs"],
            }.get(name, ["labels"] + [f"images_{i}" for i in range(8)])
            def sources_ready():
                data = s.call("panel_data", {"panel": panel}).get("data") or {}
                ready = all(k in data.get("tensors", {}) for k in required)
                if name == "class_separation":
                    detail = s.call("panel_data", {"panel": "digit_inspector"}).get("data") or {}
                    ready = ready and all(k in detail.get("tensors", {}) for k in ["image_top", "image_bot"])
                return ready
            s.until("compiled and streamed sources", sources_ready, 60)
            if name == "class_separation":
                ready_step = s.run_step(run)
                s.until("history after bridge startup", lambda: s.run_step(run) >= ready_step + 24)
            s.call("run_pause", {"op": "pause", "run": run})
            s.until("paused model", lambda: s.runs()[run]["state"] == "paused")
            if name == "class_separation":
                def accuracy_curve():
                    data = s.call("panel_data", {"panel": "digit_inspector"})["data"]
                    series = data["series"]["accuracy"]
                    return decode_values(series["x"]), decode_values(series["y"])

                steps, accuracy = accuracy_curve()
                held = s.call("cursor_set", {"step": s.run_step(run) - 12})["cursor"]["step"]
                held_steps, held_accuracy = accuracy_curve()
                # A line needs at least two samples. It ends at the last sample through the cursor.
                assert held_steps.size >= 2
                np.testing.assert_array_equal(held_steps, steps[steps <= held])
                np.testing.assert_array_equal(held_accuracy, accuracy[steps <= held])
            if name in ("digit_occlusion", "spatial_robustness"):
                def data_ready():
                    data = s.call("panel_data", {"panel": panel}).get("data") or {}
                    tensors = data.get("tensors", {})
                    return data if "labels" in tensors and any(k.startswith("images") for k in tensors) else None
                data = s.until("real probe catalog data", data_ready, 60)
                tensors = data["tensors"]
                labels = (data_dir / "MNIST/raw/t10k-labels-idx1-ubyte").read_bytes()[8:520]
                np.testing.assert_array_equal(decode_values(tensors["labels"]["values"]), list(labels))
                pages = [v for k, v in sorted(tensors.items()) if k.startswith("images")]
                pixels = np.concatenate([decode_values(p["values"]) for p in pages])
                assert pixels.size == 512 * 784
                assert all(not v["truncated"] for v in pages)
                raw = (data_dir / "MNIST/raw/t10k-images-idx3-ubyte").read_bytes()[16:16 + 512 * 784]
                np.testing.assert_allclose(pixels,
                                           np.frombuffer(raw, dtype=np.uint8) / 255, rtol=0, atol=1e-6)
                # Direct evaluations run alongside the instrument's scan on the paused model.
                for _ in range(5):
                    s.call("run_eval", {"shape": [1, 1, 28, 28], "values": [0.0] * 784})
                expected = 23 * 23
                def scan_complete(digit=None):
                    if name == "spatial_robustness":
                        ids = ["sr_wrong", "sr_digit", "probe_digit", "sr_scan_digits", "sr_scan_total"]
                        got = {x["id"]: x["value"] for x in s.call("state_get", {"ids": ids})["states"]}
                        requested = got["probe_digit"] if digit is None else digit
                        return (got["sr_wrong"] >= 0 and got["sr_digit"] == got["probe_digit"] == requested
                                and got["sr_scan_digits"] == got["sr_scan_total"] == 512)
                    return s.call("state_get", {"ids": ["completed"]})["states"][0]["value"] == expected
                s.until("complete probe scan", scan_complete, 120)
                # Exercise the last digit through the same serialized source pages and prove non-blanking recompute.
                check_probe_recompute(s, ws, name, panel, scan_complete)
            if name == "decision_boundary":
                def decision_boundary_ready():
                    data = s.call("panel_data", {"panel": panel}).get("data") or {}
                    tensor = data.get("tensors", {}).get("eval_result")
                    return (data.get("states", {}).get("flip_alpha", -1) >= -.25
                            and tensor is not None and tensor["shape"] == [1, 795])
                try:
                    s.until("Decision Boundary sweep and live scores", decision_boundary_ready, 90)
                except Fail as error:
                    data = s.call("panel_data", {"panel": panel}).get("data") or {}
                    shapes = {key: tensor.get("shape") for key, tensor in data.get("tensors", {}).items()}
                    capture = s.capture("decision-boundary-readiness-failure")
                    raise Fail(f"{error}. States {data.get('states')}, sources {shapes}, "
                               f"UI piece {data.get('ui_piece')}, capture {capture}") from error
                check_morph_scores(s, ws, s.run_step(run))
            gestures = [{"op": "drag", "panel": panel, "fx": x, "fy": y,
                         "fx2": x2, "fy2": y2, "frames": 4, "expect_linked_change": True}]
            if name == "class_separation":
                gestures[0].pop("expect_linked_change")
                gestures.append({"op": "key", "key": "End", "expect_linked_change": True})
            elif name == "decision_boundary":
                gestures[0].update(x=1440 * (.28 + .72 * .35), y=230,
                                   x2=1440 * (.28 + .72 * .65), y2=230)
            elif name == "stroke_evidence":
                gestures.append({"op": "drag", "panel": "draw_pad", "fx": .40, "fy": .30,
                                 "fx2": .65, "fy2": .40, "frames": 4})
            checks = []
            for width, height in [(960, 600), (1440, 900)]:
                replay = [dict(gesture) for gesture in gestures]
                if name == "class_separation" and width == 960:
                    replay[0].update(fx=.7216981132, fy=.5347091932, fx2=.7896981132, fy2=.5117091932)
                elif name == "stroke_evidence" and width == 1440:
                    replay[0].update(fy=.25, fy2=.25)
                elif name == "decision_boundary":
                    replay[0].update(x=width * (.28 + .72 * .35), x2=width * (.28 + .72 * .65))
                elif name == "spatial_robustness" and width == 960:
                    replay[0].update(fy=.46, fy2=.46)
                elif panel == "probe_stage" and width == 960:
                    replay[0].update(fy=.48, fy2=.54)
                if name == "decision_boundary" and width == 960:
                    check = check_morph_frames(s, replay)
                else:
                    check = s.call("blueprint_check", {"width": width, "height": height, "gestures": replay})
                checks.append(check["ok"])
                if name == "class_separation":
                    # A drag that misses the handle moves nothing, and blueprint_check still reports ok: assert the move.
                    moved = (check.get("replay") or [{}])[0].get("changed_panels", [])
                    if panel not in moved:
                        raise Fail(f"{name} drag did not move the class handle at {width}x{height}: changed panels {moved}")
                suffix = "" if width == 1440 else "-960x600"
                (s.capture_dir / f"fix-pr9-{name}{suffix}-check.json").write_text(json.dumps(check, indent=2))
            if name == "class_separation":
                s.call("cursor_set", {"live": True})
                s.pace(1)
            elif name in ("digit_occlusion", "spatial_robustness"):
                s.until("probe scores after replay", lambda: scan_complete(511), 120)
            capture = s.capture(f"fix-pr9-{name}")
            blueprint = s.call("blueprint_get")["json"]
            panels = {p["id"]: s.call("panel_data", {"panel": p["id"]}) for p in blueprint["panel"]}
            fixture = {"blueprints": {name: blueprint}, "data": {name: panels}, "requests": []}
            (s.capture_dir / f"fix-pr9-{name}-web.json").write_text(json.dumps(fixture))
            results[name] = {"step": s.run_step(run), "check": all(checks), "error": None,
                             "capture": capture}
    finally:
        s.call("run_stop", {"run": run})
        s.until("MNIST exit", lambda: s.runs()[run]["state"] == "exited", 90)
    return results


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.work = args.work or str(Path(args.capture_dir) / "work")
    Path(args.capture_dir).mkdir(parents=True, exist_ok=True)
    morph_replay(Path(args.work).resolve(), args.limit_s)
    result = run_all(args, driver=drive, prepare_workspace=prepare_workspace)
    (Path(args.capture_dir) / "fix-pr9-results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    failed = [name for name, report in result.items() if not report["check"] or report["error"]]
    if failed:
        raise Fail(f"Exemplar checks failed for {', '.join(failed)}; see the saved reports and data")
