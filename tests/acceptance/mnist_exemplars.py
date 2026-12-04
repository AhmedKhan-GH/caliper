#!/usr/bin/env python3
"""Check the five MNIST exemplars through the app and its real live catalog."""
from __future__ import annotations

import base64
import json
import shutil
from pathlib import Path

import numpy as np

from agent_instrument import CARDS, ROOT, Fail, Session, build_parser, pids_of, run_all


def decode_values(values: dict) -> np.ndarray:
    dtype = {"f32": "<f4", "f64": "<f8"}[values["dtype"]]
    return np.frombuffer(base64.b64decode(values["base64"]), dtype=dtype)


def prepare_workspace(ws: Path) -> None:
    demo = ROOT / "examples" / "mnist"
    shutil.copytree(demo / "pieces", ws / "pieces", dirs_exist_ok=True)
    shutil.copytree(demo / "instruments", ws / "instruments", dirs_exist_ok=True)
    shutil.copy2(demo / "mnist.py", ws / "mnist.py")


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
            if name == "morph":
                def morph_ready():
                    data = s.call("panel_data", {"panel": panel}).get("data") or {}
                    tensor = data.get("tensors", {}).get("eval_probs")
                    return (data.get("states", {}).get("flip_alpha", -1) >= -.25
                            and tensor is not None and decode_values(tensor["values"]).size == 10)
                try:
                    s.until("Morph sweep and live scores", morph_ready, 90)
                except Fail as error:
                    ready_error = str(error)
                s.pace(1)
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
    result = run_all(args, driver=drive, prepare_workspace=prepare_workspace)
    (Path(args.capture_dir) / "fix-pr9-results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    failed = [name for name, report in result.items() if not report["check"] or report["error"]]
    if failed:
        raise Fail(f"Exemplar checks failed for {', '.join(failed)}; see the saved reports and data")
