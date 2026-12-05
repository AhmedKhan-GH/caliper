#!/usr/bin/env python3
"""Serve and inspect every stock MNIST instrument after the default run finishes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import numpy as np

from agent_instrument import Fail, Mcp, ROOT, Session, Skip, build_parser
from mnist_exemplars import check_morph_frames, decode_values


def evaluate(s: Session, values: list[float]) -> dict:
    reply = s.call("run_eval", {"shape": [1, 1, 28, 28], "values": values})
    def done():
        nonlocal reply
        if reply.get("pending"):
            reply = s.call("run_eval", {"request_id": reply["request_id"]})
        return reply.get("result")
    return s.until("direct run.eval", done, 45)


def draw_complete(s: Session) -> bool:
    required = {
        "draw_pad": ["eval_input", "eval_result", "eval_probs"],
        "conv_layers": ["eval_conv1", "eval_conv2", "eval_probs"],
        "pool_inspector": ["eval_conv1", "eval_conv2", "eval_pool1", "eval_probs"],
        "dense_layers": ["eval_conv1", "eval_conv2", "eval_fc1_pre", "eval_fc1", "eval_fc2", "eval_probs"],
    }
    for panel, names in required.items():
        tensors = (s.call("panel_data", {"panel": panel}).get("data") or {}).get("tensors", {})
        if any(name not in tensors for name in names):
            return False
    return True


def complete_frame(s: Session, name: str, panel: str, gesture: dict) -> dict:
    blueprint = s.call("blueprint_get")["json"]
    for item in blueprint["panel"]:
        data = s.call("panel_data", {"panel": item["id"]}).get("data") or {}
        gate = data.get("source_gate") or {}
        if gate.get("unavailable") or data.get("loading"):
            raise Fail(f"{name}/{item['id']} is incomplete: {json.dumps(data)[:600]}")
        piece = data.get("ui_piece")
        if piece and (piece.get("state") != "ready" or piece.get("error")):
            raise Fail(f"{name}/{item['id']} has a UI error: {json.dumps(piece)}")
    if name == "morph":
        check_morph_frames(s, [])
        return {"ok": True, "panels": []}
    check = s.call("blueprint_check", {"width": 1440, "height": 900, "gestures": [gesture]})
    if not check.get("ok") or check.get("empty_sources"):
        history = s.call("cursor_get", {})
        raise Fail(f"{name} replay failed: {json.dumps(check)[:1000]}; history={json.dumps(history)[:2000]}")
    for item in check.get("panels", []):
        if item.get("loading") or item.get("partial_frame") or item.get("missing_sources"):
            raise Fail(f"{name} replay has an incomplete panel: {json.dumps(item)}")
    return check


def drive(s: Session, work: Path, run: dict, run_dir: Path, captures: Path, history_step: int) -> dict:
    rid = run["id"]
    if run["state"] != "finished" or run.get("step") != 400:
        raise Fail(f"stock run did not finish at 400: {run}; {(run_dir / 'output.log').read_text()[-1200:]}")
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
        ("grand_tour", "class_projection", {"op": "drag", "panel": "class_projection", "fx": .50, "fy": .437, "fx2": .66, "fy2": .56, "frames": 4}),
        ("draw", "conv_layers", {"op": "drag", "panel": "conv_layers", "fx": .12, "fy": .32, "fx2": .40, "fy2": .48, "frames": 4, "expect_linked_change": True}),
        ("morph", "morph_stage", {"op": "drag", "panel": "morph_stage", "fx": .35, "fy": .49, "fx2": .65, "fy2": .49, "frames": 4, "expect_linked_change": True}),
        ("digit_occlusion", "probe_stage", {"op": "drag", "panel": "probe_stage", "fx": .24, "fy": .42, "fx2": .33, "fy2": .48, "frames": 4, "expect_linked_change": True}),
        ("spatial_invariance", "probe_stage", {"op": "drag", "panel": "probe_stage", "fx": .24, "fy": .42, "fx2": .28, "fy2": .46, "frames": 4, "expect_linked_change": True}),
    ]
    results = {}
    for name, panel, gesture in specs:
        s.log_step(f"finished stock {name}")
        if name != "grand_tour":
            s.call("instrument_open", {"id": name})
        if name == "draw":
            s.call("state_set", {"id": "stamp_digit", "value": 7})
        if name == "digit_occlusion":
            s.call("state_set", {"id": "probe_digit", "value": 7})
            s.call("state_set", {"id": "cover_index", "value": 3})
        if name == "morph":
            s.call("state_set", {"id": "morph_alpha", "value": .35})
        required = {
            "grand_tour": ["labels", "logits", "trajectory"],
            "draw": ["eval_conv1", "eval_conv2", "eval_probs"],
            "morph": ["bank", "meta", "eval_probs"],
        }.get(name, ["labels"] + [f"images_{i}" for i in range(8)])
        def ready():
            data = s.call("panel_data", {"panel": panel}).get("data") or {}
            return data if all(k in data.get("tensors", {}) for k in required) else None
        s.until(f"{name} complete model data", ready, 90)
        if name == "draw":
            s.until("complete Draw evaluations", lambda: draw_complete(s), 60)
        if name == "morph":
            s.until("Morph evaluation", lambda: (s.call("panel_data", {"panel": panel}).get("data") or {})
                    .get("tensors", {}).get("eval_result"), 60)
        if panel == "probe_stage":
            expected = 23 * 23 if name == "digit_occlusion" else 512 * 9
            s.until(f"{name} complete scan", lambda: s.call("state_get", {"ids": ["completed"]})
                    ["states"][0]["value"] == expected, 180)
        if name == "digit_occlusion":
            data = s.call("panel_data", {"panel": panel})["data"]
            result = data["tensors"]["eval_result"]
            values = decode_values(result["values"]).reshape(result["shape"])
            if result.get("truncated") or values.shape[1] != 795 or int(values[0, 0]) != 400:
                raise Fail(f"occlusion result is not a complete step-400 evaluation: {result}")
            scores = values[0, 785:]
            if not np.isfinite(scores).all() or not np.isclose(scores.sum(), 1.0, atol=1e-5):
                raise Fail(f"invalid occlusion probabilities: {scores}")
            occlusion_input = values[0, 1:785].tolist()
            occlusion_prediction = int(scores.argmax())
        s.call("cursor_set", {"live": True})
        final_check = complete_frame(s, name, panel, gesture)
        final_capture = s.capture(f"finished-{name}")
        held = s.call("cursor_set", {"step": history_step})["cursor"]
        if held.get("live") is not False or held.get("step", 400) >= 400:
            raise Fail(f"{name} did not scrub: {held}")
        held_step = held["step"]
        s.until(f"{name} cursor at {held_step}", lambda: s.call("cursor_get", {})["cursor"].get("step") == held_step, 45)
        s.until(f"{name} historical frame", lambda: all(
            not ((s.call("panel_data", {"panel": p["id"]}).get("data") or {}).get("loading"))
            for p in s.call("blueprint_get")["json"]["panel"]), 45)
        history_capture = s.capture(f"finished-{name}-history")
        replay = complete_frame(s, name, panel, gesture)
        if name == "digit_occlusion":
            direct = evaluate(s, occlusion_input)
            if direct["step"] != 400 or direct["prediction"] != occlusion_prediction:
                raise Fail(f"occlusion and direct evaluation differ: {scores} vs {direct}")
        s.call("cursor_set", {"live": True})
        results[name] = {"final": final_capture, "history": history_capture,
                         "check": final_check.get("ok") and replay.get("ok"), "step": 400}
    child = s.call("run_fork", {"run": rid, "id": "finished-stock-fork"})["run"]["id"]
    s.until("fork advances past final weights", lambda: (s.runs().get(child, {}).get("step") or 0) > 400, 90)
    if not (run_dir / "checkpoint-400.pt").is_file():
        raise Fail("fork did not write the final checkpoint at step 400")
    s.call("run_stop", {"run": child})
    s.until("fork stopped", lambda: s.runs()[child]["state"] == "exited", 45)
    s.call("run_stop", {"run": rid})
    s.until("parent stopped", lambda: s.runs()[rid]["state"] == "exited", 45)
    return results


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
        "setup dismiss", f"patience {args.limit_s:g}", "click demo:mnist", "click demo-launch:mnist",
        "page blueprint", "tab grand_tour", "cards 1", f"append {approvals} approve run.start ui",
        "key cmd+shift+r", f"wait-file {work / 'finished'}", f"wait-file {work / 'end'}", "quit",
    ])
    env = dict(os.environ, CALIPER_AGENT_OFFLINE="1", CALIPER_HIDDEN="1", CALIPER_TEST_NO_WINDOW="1",
               CALIPER_TEST_RUN="1", CALIPER_DATA_DIR=str(work / "data"), CALIPER_USER_INSTRUMENTS_DIR=str(work / "user"),
               CALIPER_RUN_PYTHON=args.python, CALIPER_WINDOW_SIZE="1440x900",
               CALIPER_MNIST_DATA_DIR=str(Path(args.data_dir).expanduser()),
               CALIPER_TEST_APPROVALS=str(approvals), CALIPER_TEST_BLUEPRINT_UI=ui,
               PYTHONPATH=str(ROOT / "python"))
    app_log = work / "app.log"
    app_fh = app_log.open("w")
    transcript = (work / "transcript.jsonl").open("w")
    app = mcp = None
    try:
        app = subprocess.Popen([args.app, "--hidden", "--api", "--api-port", "0"], env=env,
                               stdout=app_fh, stderr=subprocess.STDOUT)
        api = work / "data/api.json"
        end = time.monotonic() + 90
        while not api.exists():
            if app.poll() is not None or time.monotonic() > end:
                raise Fail(f"stock app did not start: {app_log.read_text()[-1200:]}")
            time.sleep(.05)
        end = time.monotonic() + 90
        while not approvals.stat().st_size and time.monotonic() < end:
            time.sleep(.05)
        mcp = Mcp([args.mcp, "--api-file", str(api)], env)
        mcp.request("server/discover", {})
        s = Session(mcp, approvals, captures, transcript)
        run = s.until("stock run approved", lambda: next((r for r in s.runs().values() if r.get("attached")), None), 90)
        rid = run["id"]
        run_dir = work / "data/demos/mnist/workspace/runs" / rid
        if s.runs()[rid]["state"] == "running":
            s.until("first stock checkpoint", lambda: s.run_step(rid) >= 1, 45)
            s.call("run_pause", {"op": "pause", "run": rid})
            s.until("early stock pause", lambda: s.runs()[rid]["state"] == "paused", 45)
        history_step = s.run_step(rid)
        for instrument in ("grand_tour", "draw", "morph", "digit_occlusion", "spatial_invariance"):
            s.call("instrument_open", {"id": instrument})
            if instrument == "draw":
                s.call("state_set", {"id": "stamp_digit", "value": 7})
                s.until("early Draw evaluation", lambda: draw_complete(s), 45)
            if instrument == "morph":
                s.call("state_set", {"id": "morph_alpha", "value": .35})
                s.until("early Morph evaluation", lambda: "eval_result" in (s.call("panel_data", {"panel": "morph_stage"})
                        .get("data") or {}).get("tensors", {}), 45)
            if instrument in ("digit_occlusion", "spatial_invariance"):
                expected = 23 * 23 if instrument == "digit_occlusion" else 512 * 9
                s.until(f"early {instrument} scan", lambda: s.call("state_get", {"ids": ["completed"]})
                        ["states"][0]["value"] == expected, 180)
            early_history = s.call("cursor_get", {})
            (captures / f"early-{instrument}-history.json").write_text(json.dumps(early_history, indent=2))
        s.call("instrument_open", {"id": "grand_tour"})
        s.call("run_pause", {"op": "resume", "run": rid})
        run = s.until("stock finished state", lambda: (lambda r: r if r["state"] in ("finished", "exited", "failed") else None)
                      (s.runs()[rid]), 180)
        results = drive(s, work, run, run_dir, captures, history_step)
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


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    if not (Path(arguments.data_dir).expanduser() / "MNIST/raw").exists():
        raise Skip("cached MNIST dataset not found")
    report = main(arguments)
    print(json.dumps(report, indent=2))
