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


def morph_replay(work: Path, timeout: int, captures: Path) -> None:
    os.environ["CALIPER_TEST_BLUEPRINT_UI_SHOTS"] = str(captures)
    os.environ["CALIPER_FRAME_LOG"] = str(captures / "native-frame.log")
    for mode in ("native", "build", "live-native", "live-build", "browser"):
        (captures / mode).mkdir(parents=True, exist_ok=True)
    # Logical panel coordinates from the recorded 1280 x 800 acceptance layout.
    rail = "drag panel:morph_stage .40 230 to panel:morph_stage .78 230 steps 4"
    plot = "click panel:morph_stage .29 .65"
    steps = [f"patience {timeout}"]
    draw_strokes = ((.35, .30, .45, .34), (.42, .37, .52, .41), (.49, .27, .59, .31))
    for index, (x, y, x2, y2) in enumerate(draw_strokes):
        steps.extend((f"wait-file {work / f'draw-recompute-{index}-go'}",
                      f"drag panel:draw_pad {x} {y} to panel:draw_pad {x2} {y2} steps 2",
                      "leave", f"touch {work / f'draw-recompute-{index}-done'}",
                      f"shot native/{index + 1:04d}-pending"))
    steps.append(f"wait-file {work / 'draw-recompute-resume'}")
    for index in range(12):
        steps.append(f"shot native/{index + 4:04d}-settled")
    x, y, x2, y2 = draw_strokes[0]
    steps.extend((f"touch {work / 'draw-recompute-captures-done'}", "key cmd+b",
                  f"wait-file {work / 'draw-build-go'}",
                  f"drag panel:draw_pad {x} {y} to panel:draw_pad {x2} {y2} steps 2", "leave",
                  "shot build/0000-pending", f"wait-file {work / 'draw-build-resume'}"))
    for index in range(12):
        steps.append(f"shot build/{index + 1:04d}-settled")
    steps.extend((f"touch {work / 'draw-build-done'}", "key cmd+b"))
    for mode in ("live-native", "live-build"):
        lx, ly, lx2, ly2 = (x, y, x2, y2) if mode == "live-native" else (.70, .30, .82, .38)
        steps.extend((f"shot {mode}/0000-ready", f"wait-file {work / f'{mode}-go'}",
                      f"drag panel:draw_pad {lx} {ly} to panel:draw_pad {lx2} {ly2} steps 2", "leave",
                      f"shot {mode}/0001-pending"))
        for index in range(14):
            steps.append(f"shot {mode}/{index + 2:04d}-settled")
        steps.extend((f"touch {work / f'{mode}-done'}", "key cmd+b"))
    gestures = (("rail", rail), ("plot", plot),
                ("play", "click ui:morph_stage:Play"), ("pause", "click ui:morph_stage:Pause"))
    for name, gesture in gestures:
        steps.extend((f"wait-file {work / (name + '-go')}", gesture, "leave", f"touch {work / (name + '-done')}"))
    os.environ["CALIPER_TEST_BLUEPRINT_UI"] = "; ".join(steps)


def review_draw_frames(files: list[Path]) -> dict:
    boxes = {
        "draw_pad": (20, 630, 500, 730),
        "conv_layers": (276, 130, 1258, 410),
        # The bottom caption reports the pool's own-cadence filter statistics, not the shared evaluation.
        "pool_inspector": (276, 630, 596, 690),
        "dense_layers": (626, 630, 1258, 720),
    }
    previous = None
    previous_ink = None
    previous_banner = None
    baseline_ink = None
    bar_ground = None
    bar_plate = None
    changes = []
    for file in files:
        with Image.open(file) as shot:
            pixels = np.asarray(shot.convert("RGB").resize((1280, 800), Image.Resampling.NEAREST)).astype(int)
        current = {name: pixels[y0:y1, x0:x1] for name, (x0, y0, x1, y1) in boxes.items()}
        banner = pixels[90:150, 20:250]
        pad_pending = pixels[140, 30, 0] > 200 and pixels[140, 30, 1] > 150 and pixels[140, 30, 2] < 120
        ink = {name: ((np.ptp(panel, axis=2) > 20) & (panel.max(axis=2) > 70)) for name, panel in current.items()}
        if bar_plate is None:
            colors, counts = np.unique(current["draw_pad"].reshape(-1, 3), axis=0, return_counts=True)
            bar_ground = colors[counts.argmax()]
            darker = np.where(colors.sum(axis=1) < bar_ground.sum())[0]
            bar_plate = colors[darker[np.argmax(counts[darker])]]
        pad = current["draw_pad"]
        ink["draw_pad"] = np.any(pad != bar_plate, axis=2) & np.any(pad != bar_ground, axis=2)
        if baseline_ink is None:
            baseline_ink = {name: int(mask.sum()) for name, mask in ink.items()}
            assert all(count > 0 for count in baseline_ink.values()), f"Draw graph is empty in {file}"
        for name, mask in ink.items():
            # The graphs keep their geometry. One tenth of baseline chroma admits darker valid activations.
            assert int(mask.sum()) * 10 >= baseline_ink[name], f"Draw graph blanked or covered in {file}: {name}"
        if previous is not None:
            # A result changes the graph field. Isolated pending labels below 1% of a panel are not a swap.
            # The pad's background mask ignores dimming but retains the bar geometry.
            changed = []
            for name, panel in current.items():
                now = ink[name] if name == "draw_pad" else panel
                before = previous_ink[name] if name == "draw_pad" else previous[name]
                different = np.count_nonzero(now != before)
                if name == "draw_pad" and previous_banner is not None and not np.array_equal(banner, previous_banner):
                    different += 1
                if different and (name == "draw_pad" or different * 100 > panel.shape[0] * panel.shape[1]):
                    changed.append(name)
            pending_pad = changed == ["draw_pad"] and pad_pending
            assert not changed or len(changed) == len(boxes) or pending_pad, \
                f"Draw panels swapped separately in {file}: {changed}"
            changes.append(changed)
        previous = current
        previous_ink = ink
        previous_banner = banner
    return {"frames": len(files), "changes": changes, "atomic_swaps": sum(len(c) == len(boxes) for c in changes)}


def review_draw_state_frames(frames: list[dict]) -> dict:
    panels = {"draw_pad": "draw", "conv_layers": "conv", "pool_inspector": "pool", "dense_layers": "dense"}
    cold = 0
    result_frames = 0
    swaps = 0
    previous = None
    for sources in frames:
        present = {name: f"{prefix}_result_request" in sources.get(name, {}) for name, prefix in panels.items()}
        if not any(present.values()):
            cold += 1
            assert all(sources.get(name, {}).get("loading", True) for name in panels), sources
            continue
        assert all(present.values()), f"Draw first result did not reach all panels in one frame: {sources}"
        result_frames += 1
        requests = set()
        steps = set()
        for name, prefix in panels.items():
            panel = sources[name]
            assert not panel.get("partial", False), f"Partial Draw frame: {sources}"
            assert not panel.get("empty", False), f"Empty Draw frame: {sources}"
            requests.add(panel[f"{prefix}_result_request"])
            steps.add(panel[f"{prefix}_result_step"])
        assert len(requests) == 1 and len(steps) == 1, f"Draw result mismatch: {sources}"
        pad = sources["draw_pad"]
        if pad["draw_latest_request"] > 0:
            assert pad["draw_latest_request"] >= pad["draw_result_request"], f"Stale Draw prediction: {sources}"
            if pad["draw_latest_request"] > pad["draw_result_request"]:
                assert pad["draw_updating"], f"Draw does not mark its newer request: {sources}"
        signature = (next(iter(requests)), next(iter(steps)))
        if previous is not None and signature != previous:
            swaps += 1
        previous = signature
    assert cold > 0, "Draw had no loading-surface frame before its first bundle"
    assert result_frames > 0, "Draw never published a complete result"
    assert swaps > 0, "Draw never changed its shared result"
    return {"frames": len(frames), "cold_frames": cold, "result_frames": result_frames, "atomic_swaps": swaps}


def native_draw_state_frames(path: Path) -> list[dict]:
    frames = []
    for line in path.read_text().splitlines()[1:]:
        sources = json.loads(line.rsplit("\t", 1)[-1])
        if sources:
            frames.append(sources)
    return frames


def build_draw_state_frames(replay: list[dict]) -> list[dict]:
    return [sources for step in replay for sources in step["frame_states"]]


def check_draw_recompute(s: Session, ws: Path) -> None:
    folder = s.capture_dir / "draw-recompute" / "native"
    folder.mkdir(parents=True, exist_ok=True)
    work = ws.parent
    app_pid = json.loads((work / "data/api.json").read_text())["pid"]
    pid, = (p for p in pids_of(ws / "mnist.py")
            if subprocess.check_output(["ps", "-o", "ppid=", "-p", str(p)], text=True).strip() == str(app_pid))

    def result_generation():
        data = s.call("panel_data", {"panel": "draw_pad"}).get("data") or {}
        result = data.get("tensors", {}).get("eval_result") or {}
        values = result.get("values")
        packed = values if isinstance(values, list) else decode_values(values) if values else []
        return int(result.get("generation", 0)) if len(packed) >= 3 and packed[0] == 1 else None

    initial_generation = s.until("Draw initial classification", result_generation, 30)
    files = [Path(s.capture("draw-recompute/native/0000-ready"))]
    os.kill(pid, signal.SIGSTOP)
    try:
        s.until("Draw child stopped", lambda: subprocess.check_output(
            ["ps", "-o", "state=", "-p", str(pid)], text=True).strip().startswith("T"), 10)
        for index in range(3):
            (work / f"draw-recompute-{index}-go").touch()
            s.until(f"Draw recompute stroke {index}", (work / f"draw-recompute-{index}-done").is_file, 30)
            pending = folder / f"{index + 1:04d}-pending.png"
            s.until(f"Draw pending frame {index}", pending.is_file, 30)
            files.append(pending)
        (work / "draw-recompute-resume").touch()
    finally:
        os.kill(pid, signal.SIGCONT)
    s.until("Draw reply after rapid strokes", lambda: (g := result_generation()) is not None and g > initial_generation, 30)
    s.until("Draw consecutive captures", (work / "draw-recompute-captures-done").is_file, 30)
    files.extend(sorted(folder.glob("*-settled.png")))
    report = review_draw_frames(files)
    assert report["atomic_swaps"] > 0, "Draw graphs never presented the completed recompute"
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    state_report = review_draw_state_frames(native_draw_state_frames(s.capture_dir / "draw-recompute" / "native-frame.log"))
    (folder / "state-report.json").write_text(json.dumps(state_report, indent=2))


def check_draw_build(s: Session, ws: Path) -> None:
    folder = s.capture_dir / "draw-recompute" / "build"
    folder.mkdir(parents=True, exist_ok=True)
    work = ws.parent
    app_pid = json.loads((work / "data/api.json").read_text())["pid"]
    pid, = (p for p in pids_of(ws / "mnist.py")
            if subprocess.check_output(["ps", "-o", "ppid=", "-p", str(p)], text=True).strip() == str(app_pid))
    os.kill(pid, signal.SIGSTOP)
    try:
        s.until("Draw build child stopped", lambda: subprocess.check_output(
            ["ps", "-o", "state=", "-p", str(pid)], text=True).strip().startswith("T"), 10)
        (work / "draw-build-go").touch()
        pending = folder / "0000-pending.png"
        s.until("Draw build pending frame", pending.is_file, 30)
        (work / "draw-build-resume").touch()
    finally:
        os.kill(pid, signal.SIGCONT)
    s.until("Draw build consecutive captures", (work / "draw-build-done").is_file, 30)
    files = sorted(folder.glob("*.png"))
    report = review_draw_frames(files)
    assert report["atomic_swaps"] > 0, "Draw build mode never presented the completed recompute"
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    state_report = review_draw_state_frames(native_draw_state_frames(s.capture_dir / "draw-recompute" / "native-frame.log"))
    (folder / "state-report.json").write_text(json.dumps(state_report, indent=2))


def check_draw_live(s: Session, ws: Path, run: str) -> None:
    work = ws.parent
    for mode in ("live-native", "live-build"):
        folder = s.capture_dir / "draw-recompute" / mode
        folder.mkdir(parents=True, exist_ok=True)
        ready_file = folder / "0000-ready.png"
        s.until(f"Draw {mode} initial capture", ready_file.is_file, 30)
        data = s.call("panel_data", {"panel": "draw_pad"}).get("data") or {}
        initial = int((data.get("tensors", {}).get("eval_result") or {}).get("generation", 0))
        browser = None
        if mode == "live-native":
            api = json.loads((work / "data/api.json").read_text())
            ready = work / "draw-browser-ready"
            env = os.environ.copy()
            env["CI"] = "1"
            env["CALIPER_DRAW_LIVE_URL"] = api["blueprint_url"] + "&instrument=draw"
            env["CALIPER_DRAW_LIVE_READY"] = str(ready)
            env["CALIPER_DRAW_RECOMPUTE_CAPTURES"] = str(s.capture_dir / "draw-recompute" / "browser")
            with (folder.parent / "browser.log").open("w") as log:
                browser = subprocess.Popen([
                    "npx", "playwright", "test", "ui_parity.spec.ts", "--project=swiftshader",
                    "--grep", "Draw live training", "--workers=1",
                ], cwd=ROOT / "web", env=env, stdout=log, stderr=subprocess.STDOUT)
            s.until("Draw browser ready", ready.is_file, 60)
        try:
            s.call("run_pause", {"op": "resume", "run": run})
            s.until(f"Draw {mode} live training", lambda: s.runs()[run]["state"] == "running", 30)
            (work / f"{mode}-go").touch()
            def new_reply():
                current = s.call("panel_data", {"panel": "draw_pad"}).get("data") or {}
                generation = int((current.get("tensors", {}).get("eval_result") or {}).get("generation", 0))
                return generation > initial
            s.until(f"Draw {mode} reply during training", new_reply, 30)
            s.until(f"Draw {mode} consecutive captures", (work / f"{mode}-done").is_file, 30)
            files = sorted(folder.glob("*.png"))
            report = review_draw_frames(files)
            assert len(files) == 16, f"Draw {mode} captured {len(files)} frames instead of 16"
            assert report["atomic_swaps"] > 0, f"Draw {mode} never presented a shared live reply"
            (folder / "report.json").write_text(json.dumps(report, indent=2))
            state_report = review_draw_state_frames(native_draw_state_frames(s.capture_dir / "draw-recompute" / "native-frame.log"))
            (folder / "state-report.json").write_text(json.dumps(state_report, indent=2))
            if browser:
                rc = browser.wait(timeout=60)
                if rc != 0:
                    raise Fail(f"Draw browser live proof failed; see {folder.parent / 'browser.log'}")
        finally:
            if browser and browser.poll() is None:
                browser.terminate()
                browser.wait(timeout=10)
            s.call("run_pause", {"op": "pause", "run": run})
            s.until(f"Draw {mode} paused after proof", lambda: s.runs()[run]["state"] == "paused", 30)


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

    def matching_scores(alpha):
        result = panel()["tensors"].get("eval_result")
        if not result or result["truncated"] or result["shape"] != [1, 795]:
            return None
        row = decode_values(result["values"])
        # The classification row echoes the normalized float32 image before its ten scores.
        expected = ((1 - alpha) * left + alpha * right - .1307) / .3081
        if np.allclose(row[1:785], expected.ravel(), rtol=0, atol=1e-6):
            return row[0], row[785:]

    def any_scores():
        result = panel()["tensors"].get("eval_result")
        if not result or result["truncated"] or result["shape"] != [1, 795]:
            return None
        row = decode_values(result["values"])
        delta = (right - left).ravel()
        if not np.dot(delta, delta):
            return None
        blend = row[1:785].reshape(28, 28) * .3081 + .1307
        alpha = np.dot((blend - left).ravel(), delta) / np.dot(delta, delta)
        expected = ((1 - alpha) * left + alpha * right - .1307) / .3081
        if not -.0001 <= alpha <= 1.0001 or not np.allclose(row[1:785], expected.ravel(), rtol=0, atol=1e-6):
            return None
        return float(np.clip(alpha, 0, 1)), row[0], row[785:]

    def capture(name, alpha):
        file = s.capture(name)
        with Image.open(file) as shot:
            pixels = np.asarray(shot.convert("RGB").resize((1280, 800), Image.Resampling.NEAREST))
        # Sample the 28 texel centers and ten bar centers measured in the acceptance layout.
        centers = (np.arange(28) + .5) * 86 / 28
        digit = pixels[(190 + centers).astype(int)[:, None], (538 + centers).astype(int), 0]
        # Two 8-bit levels cover greyscale quantization and raster rounding.
        np.testing.assert_allclose(digit, ((1 - alpha) * left + alpha * right) * 255, atol=2, rtol=0)
        columns = np.rint(426.5 + np.arange(10) * 86.9).astype(int)
        return pixels[686:736, columns]

    def check_bars(bars, scores):
        background = bars[0, scores.argmin()]
        heights = np.any(bars != background, axis=2).sum(axis=0)
        # The area above has 50 logical pixels. Allow two pixels at each bar edge.
        np.testing.assert_allclose(heights, scores * len(bars), atol=2, rtol=0)

    def stop_child():
        os.kill(pid, signal.SIGSTOP)
        s.until("MNIST child stopped", lambda: subprocess.check_output(
            ["ps", "-o", "state=", "-p", str(pid)], text=True).strip().startswith("T"), 10)

    alpha = state["morph_alpha"]
    _, scores = s.until("Morph initial scores", lambda: matching_scores(alpha), 30)
    capture("morph-initial", alpha)
    for name in ("rail", "plot"):
        previous_alpha = alpha
        stop_child()
        try:
            (work / (name + "-go")).touch()
            s.until(f"Morph {name} gesture", (work / (name + "-done")).is_file, 30)
            alpha = panel()["states"]["morph_alpha"]
            assert alpha != previous_alpha and matching_scores(alpha) is None
            bars = capture(f"morph-{name}-pending", alpha)
            assert np.all(bars == bars[0, 0]), f"Stale scores after the {name} gesture"
        finally:
            os.kill(pid, signal.SIGCONT)
        reply_step, scores = s.until(f"Morph {name} scores", lambda: matching_scores(alpha), 30)
        assert reply_step == paused_step
        check_bars(capture(f"morph-{name}-settled", alpha), scores)

    stop_child()
    try:
        (work / "play-go").touch()
        s.until("Morph Play gesture", (work / "play-done").is_file, 30)
        s.pace(.1)
        assert panel()["states"]["morph_alpha"] != alpha
        for index in range(3):
            check_bars(capture(f"morph-play-held-{index}", alpha), scores)
            s.pace(.05)
    finally:
        os.kill(pid, signal.SIGCONT)

    for index in range(3):
        previous_alpha = alpha
        def newer_scores():
            found = any_scores()
            return found if found and abs(found[0] - previous_alpha) > 1e-6 else None
        alpha, _, scores = s.until(f"Morph Play reply {index}", newer_scores, 30)
        stop_child()
        def capture_latest():
            found = any_scores()
            if not found:
                return None
            next_alpha, _, next_scores = found
            bars = capture(f"morph-play-frame-{index}", next_alpha)
            return {"alpha": next_alpha, "scores": next_scores, "bars": bars}
        try:
            s.pace(.1)
            presented = s.until(f"Morph presented reply {index}", capture_latest, 10)
            alpha, scores = presented["alpha"], presented["scores"]
            check_bars(presented["bars"], scores)
        finally:
            os.kill(pid, signal.SIGCONT)

    stop_child()
    try:
        (work / "pause-go").touch()
        s.until("Morph Pause gesture", (work / "pause-done").is_file, 30)
    finally:
        os.kill(pid, signal.SIGCONT)


def check_morph_frames(s: Session, replay: list[dict]) -> dict:
    # Coordinates of the rail and plot in the 960 x 600 offscreen gallery.
    rail, plot = {"x": 830, "y": 230}, {"x": 540, "y": 410}
    steps = [{"op": "move", **rail}, {"op": "down", **rail}, {"op": "wait"}, {"op": "up"},
             {"op": "move", **plot}, {"op": "down", **plot}, {"op": "up"}, {"op": "wait"}]
    response = s.mcp.call("blueprint_check", {"width": 960, "height": 600, "gestures": replay + steps})
    if response.get("isError"):
        raise Fail(f"Morph frame replay failed: {response['content'][0].get('text')}")
    frames = [block for block in response["content"] if block["type"] == "image"][-len(steps):]
    folder = s.capture_dir / "draw-recompute" / "morph-build"
    folder.mkdir(parents=True, exist_ok=True)
    for index, block in enumerate(frames):
        (folder / f"{index:04d}.png").write_bytes(base64.b64decode(block["data"]))

    def view(index):
        with Image.open(BytesIO(base64.b64decode(frames[index]["data"]))) as shot:
            pixels = np.asarray(shot.convert("RGB"))
        # Read the blend interior and the bright vertical cursor in the probability plot.
        region = pixels[400:426, 470:930]
        cursor = ((region.min(axis=2) > 180) & (np.ptp(region, axis=2) < 25)).sum(axis=0)
        assert cursor.max() >= len(region) / 2, "Morph plot cursor missing"
        return pixels[114:178, 411:476], np.argmax(cursor)

    for before, gesture, after in ((0, 1, 2), (5, 6, 7)):
        old_image, old_cursor = view(before)
        image, cursor = view(gesture)
        new_image, new_cursor = view(after)
        assert old_cursor != new_cursor and not np.array_equal(old_image, new_image), (
            f"cursor {old_cursor}->{new_cursor}; image differences {np.count_nonzero(old_image != new_image)}")
        # On the input frame the blend and cursor must both show the same selection.
        assert ((cursor == old_cursor and np.array_equal(image, old_image))
                or (cursor == new_cursor and np.array_equal(image, new_image)))
    return response["structuredContent"]


def drive(s: Session, data_dir: Path, ws: Path, pids: set[int]) -> dict:
    CARDS.add("instrument_open")
    s.call("instrument_open", {"id": "grand_tour"})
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
        ("grand_tour", "class_projection", .50, .437, .66, .56),
        ("draw", "conv_layers", .12, .32, .40, .48),
        ("morph", "morph_stage", .35, .49, .65, .49),
        ("digit_occlusion", "probe_stage", .24, .42, .33, .48),
        ("spatial_invariance", "probe_stage", .24, .42, .28, .46),
    ]
    try:
        for name, panel, x, y, x2, y2 in specs:
            s.log_step(name)
            ready_error = None
            if name != "grand_tour":
                s.call("instrument_open", {"id": name})
            if name == "draw":
                s.call("state_set", {"id": "stamp_digit", "value": 7})
            before = s.run_step(run)
            s.call("run_pause", {"op": "resume", "run": run})
            s.until("probe publications", lambda: s.run_step(run) >= before + 24)
            required = {
                "grand_tour": ["labels", "logits", "trajectory"],
                "draw": ["eval_conv1", "eval_conv2", "eval_probs"],
                "morph": ["bank", "meta", "eval_probs"],
            }.get(name, ["labels"] + [f"images_{i}" for i in range(8)])
            def sources_ready():
                data = s.call("panel_data", {"panel": panel}).get("data") or {}
                ready = all(k in data.get("tensors", {}) for k in required)
                if name == "grand_tour":
                    detail = s.call("panel_data", {"panel": "digit_inspector"}).get("data") or {}
                    ready = ready and all(k in detail.get("tensors", {}) for k in ["image_top", "image_bot"])
                return ready
            s.until("compiled and streamed sources", sources_ready, 60)
            if name == "grand_tour":
                ready_step = s.run_step(run)
                s.until("history after bridge startup", lambda: s.run_step(run) >= ready_step + 24)
            s.call("run_pause", {"op": "pause", "run": run})
            s.until("paused model", lambda: s.runs()[run]["state"] == "paused")
            if name == "grand_tour":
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
            if panel == "probe_stage":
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
                # Other controls share the latest-wins evaluation queue on this paused run.
                for _ in range(5):
                    s.call("run_eval", {"shape": [1, 1, 28, 28], "values": [0.0] * 784})
                expected = 512 * 9 if name == "spatial_invariance" else 23 * 23
                def scan_complete():
                    return s.call("state_get", {"ids": ["completed"]})["states"][0]["value"] == expected
                s.until("complete probe scan", scan_complete, 120)
                # Exercise the last digit through the same serialized source pages.
                s.call("state_set", {"id": "probe_digit", "value": 511})
                s.pace(1)
                s.until("last probe digit", scan_complete, 120)
            if name == "draw":
                check_draw_recompute(s, ws)
                check_draw_build(s, ws)
                check_draw_live(s, ws, run)
            if name == "morph":
                def morph_ready():
                    data = s.call("panel_data", {"panel": panel}).get("data") or {}
                    tensor = data.get("tensors", {}).get("eval_result")
                    return (data.get("states", {}).get("flip_alpha", -1) >= -.25
                            and tensor is not None and tensor["shape"] == [1, 795])
                try:
                    s.until("Morph sweep and live scores", morph_ready, 90)
                except Fail as error:
                    ready_error = str(error)
                if ready_error is None:
                    check_morph_scores(s, ws, s.run_step(run))
            gestures = [{"op": "drag", "panel": panel, "fx": x, "fy": y,
                         "fx2": x2, "fy2": y2, "frames": 4, "expect_linked_change": True}]
            if name == "grand_tour":
                gestures[0].pop("expect_linked_change")
                gestures.append({"op": "key", "key": "End", "expect_linked_change": True})
            elif name == "morph":
                gestures[0].update(x=1440 * (.28 + .72 * .35), y=230,
                                   x2=1440 * (.28 + .72 * .65), y2=230)
            elif name == "draw":
                gestures.append({"op": "drag", "panel": "draw_pad", "fx": .40, "fy": .30,
                                 "fx2": .65, "fy2": .40, "frames": 4})
            checks = []
            for width, height in [(960, 600), (1440, 900)]:
                replay = [dict(gesture) for gesture in gestures]
                if name == "grand_tour":
                    replay[0]["fy"] = .499 if width == 960 else .437
                elif name == "morph":
                    replay[0].update(x=width * (.28 + .72 * .35), x2=width * (.28 + .72 * .65))
                elif panel == "probe_stage" and width == 960:
                    replay[0].update(fy=.48, fy2=.54)
                if name == "morph" and width == 960:
                    check = check_morph_frames(s, replay)
                else:
                    check = s.call("blueprint_check", {"width": width, "height": height, "gestures": replay})
                checks.append(check["ok"])
                suffix = "" if width == 1440 else "-960x600"
                (s.capture_dir / f"fix-pr9-{name}{suffix}-check.json").write_text(json.dumps(check, indent=2))
            if name == "grand_tour":
                s.call("cursor_set", {"live": True})
                s.pace(1)
            elif panel == "probe_stage":
                s.until("probe scores after replay", scan_complete, 120)
            capture = s.capture(f"fix-pr9-{name}")
            blueprint = s.call("blueprint_get")["json"]
            panels = {p["id"]: s.call("panel_data", {"panel": p["id"]}) for p in blueprint["panel"]}
            fixture = {"blueprints": {name: blueprint}, "data": {name: panels}, "requests": []}
            (s.capture_dir / f"fix-pr9-{name}-web.json").write_text(json.dumps(fixture))
            results[name] = {"step": s.run_step(run), "check": all(checks), "error": ready_error,
                             "capture": capture}
    finally:
        s.call("run_stop", {"run": run})
        s.until("MNIST exit", lambda: s.runs()[run]["state"] == "exited", 90)
    return results


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.work = args.work or str(Path(args.capture_dir) / "work")
    Path(args.capture_dir).mkdir(parents=True, exist_ok=True)
    morph_replay(Path(args.work).resolve(), args.limit_s, Path(args.capture_dir).resolve() / "draw-recompute")
    result = run_all(args, driver=drive, prepare_workspace=prepare_workspace)
    (Path(args.capture_dir) / "fix-pr9-results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    failed = [name for name, report in result.items() if not report["check"] or report["error"]]
    if failed:
        raise Fail(f"Exemplar checks failed for {', '.join(failed)}; see the saved reports and data")
