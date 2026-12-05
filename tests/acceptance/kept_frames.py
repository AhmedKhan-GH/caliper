#!/usr/bin/env python3
"""Keep every probe frame of the paced stock MNIST run in the packaged app, from the first step to the last.

The packaged app starts hidden, with no CALIPER_RUN_PYTHON and no PYTHONPATH, and the stock demo starts as the
installed app starts it, with the arguments of examples/mnist/demo.toml. The script offers the views probe.logits,
probe.labels and probe.images before step 1 and updates them at each probe step, and the library pace
(caliper.watch(pace=)) holds each step.

Before the run starts, the check saves a second instrument in the demo workspace, Kept Frames. Its panel Probe
binds probe.logits with a history of 1024 steps, and probe.labels and probe.images with no history; its panel
Digit binds one digit's image of probe.images, as an inset does. The person stays on Grand Tour, and the
check opens Kept Frames only after the run published more probe frames than a raw ring keeps by default, so the
kept steps before the switch come from the depth that the closed instrument requests.

Checks:
- When the run state that the app reads on its data connection first says finished, the newest kept step of
  probe.logits is the run's last step, with no wait.
- The kept steps of probe.logits are exactly the steps that the script published: step 1, each multiple of
  --probe-every, and the last step, from demo.toml and the run's last step. A frame that a link stall drops
  shows here as a missing step.
- While the run goes on with the cursor live, both panels are complete at each sample.
- With the cursor held at each kept step, both panels are complete and Probe shows the logits of that step.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import tomllib

from agent_instrument import CARDS, Fail, Mcp, Session, Skip, build_parser
from finished_stock import packaged_app

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "examples" / "mnist" / "demo.toml"
# A raw ring keeps this many steps of a view that no instrument asks more of (kDefaultLiveDepth in
# src/builder/include/caliper_builder/session/history.h). The switch to Kept Frames comes at step
# 2 * probe_every * (DEFAULT_RAW_DEPTH + SWITCH_MARGIN), when the run has published more than twice the probe
# frames that a default-depth ring keeps, so such a ring would have lost the first ones.
DEFAULT_RAW_DEPTH = 64
SWITCH_MARGIN = 10
PANEL, INSET = "probe", "digit"
CARDS.update({"instrument_save", "instrument_open"})


def demo_schedule() -> tuple[int, float, int]:
    """The --probe-every, --pace and --steps arguments with which the installed app starts the stock run."""
    args = tomllib.loads(DEMO.read_text())["run"]["args"]
    value = {args[i]: args[i + 1] for i in range(len(args) - 1) if args[i].startswith("--")}
    if "--pace" not in value:
        raise Fail(f"the stock run of {DEMO} has no --pace, and this check needs a paced run: {args}")
    return int(value["--probe-every"]), float(value["--pace"]), int(value["--steps"])


def published_steps(probe_every: int, last: int) -> list[int]:
    """The steps at which mnist.py publishes the probe: step 1, each multiple of --probe-every, the last."""
    return sorted({1, last} | {k for k in range(1, last + 1) if k % probe_every == 0})


def soon(what: str, pred, limit: float):
    """Poll ``pred`` every 50 ms."""
    end = time.monotonic() + limit
    while True:
        value = pred()
        if value is not None and value is not False:
            return value
        if time.monotonic() > end:
            raise Fail(f"{what}: timed out after {limit:.0f} s")
        time.sleep(0.05)


def save_instrument(s: Session) -> None:
    """Kept Frames: probe.logits kept for 1024 steps, the labels and images with no history, one panel."""
    s.call("blueprint_new", {"title": "Kept Frames"})
    s.call("source_add", {"id": "logits", "catalog": "live:probe.logits", "history": 1024})
    s.call("source_add", {"id": "labels", "catalog": "live:probe.labels", "history": 0})
    s.call("source_add", {"id": "images", "catalog": "live:probe.images", "history": 0})
    s.call("source_add", {"id": "logits_c0", "from": "logits",
                          "transform": [{"op": "slice", "axis": 1, "index": 0}]})
    s.call("source_add", {"id": "labels_c0", "from": "labels",
                          "transform": [{"op": "slice", "axis": 1, "index": 0}]})
    s.call("source_add", {"id": "images_mean", "from": "images",
                          "transform": [{"op": "reduce", "fn": "mean", "axis": [1, 2]}]})
    s.call("panel_create", {"id": PANEL, "primitive": "series", "title": "Probe",
                            "bind": {"y": ["logits_c0", "labels_c0", "images_mean"]}})
    # A literal index: the validator checks the panel's rank only through a slice whose index it can read.
    s.call("source_add", {"id": "digit_image", "from": "images",
                          "transform": [{"op": "slice", "axis": 0, "index": 259}]})
    s.call("panel_create", {"id": INSET, "primitive": "heatmap", "title": "Digit",
                            "bind": {"values": "digit_image"}})
    s.call("instrument_save", {"id": "kept_frames"})
    s.call("instrument_open", {"id": "grand_tour"})


def logits_source(s: Session) -> dict:
    return next((x for x in s.call("cursor_get", {}).get("sources", []) if x["id"] == "logits"), {})


def gate_of(s: Session, panel: str) -> dict:
    """A panel's gate, its error, and the step of each bound source."""
    data = s.call("panel_data", {"panel": panel}, allow_error=True)
    gate = data.get("source_gate") or {}
    bound = ((data.get("data") or {}).get("bound_sources")) or []
    complete = (not data.get("isError") and not data.get("error") and gate.get("total", 0) > 0
                and gate.get("ready") == gate.get("total"))
    return {"complete": complete, "ready": gate.get("ready"), "total": gate.get("total"),
            "steps": {b.get("source"): b.get("step") for b in bound},
            "shapes": re.findall(r'"shape": \[[^\]]*\]', json.dumps(data.get("data") or {}))[:4],
            "error": data.get("error") or (data if data.get("isError") else None)}


def panel_at(s: Session, step: int | None) -> dict:
    """Both panels with the cursor at ``step`` (None: live): each complete, and Probe's logits of that step."""
    probe, inset = gate_of(s, PANEL), gate_of(s, INSET)
    logits = probe["steps"].get("logits_c0")
    complete = probe["complete"] and inset["complete"] and (step is None or logits == step)
    return {"complete": complete, "logits_step": logits, "probe": probe, "inset": inset}


def main(args) -> dict:
    probe_every, pace, steps = demo_schedule()
    work = Path(args.work).resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    captures = Path(args.capture_dir).resolve()
    captures.mkdir(parents=True, exist_ok=True)
    approvals = work / "approvals.txt"
    approvals.touch()
    demo_open, ready = work / "demo-open", work / "ready"
    ui = "; ".join([
        "setup until offered 30", "setup skip cli", "setup install python", "setup until done 300",
        "setup install feature examples", "setup until done 600", "setup dismiss",
        f"patience {args.limit_s:g}", "click demo:mnist", "click demo-launch:mnist",
        "page blueprint", "tab grand_tour", f"touch {demo_open}", f"wait-file {ready}", "cards 1",
        f"append {approvals} approve run.start ui",
        "key cmd+shift+r", f"wait-file {work / 'finished'}", f"wait-file {work / 'end'}", "quit",
    ])
    env = dict(os.environ, CALIPER_AGENT_OFFLINE="1", CALIPER_HIDDEN="1", CALIPER_TEST_NO_WINDOW="1",
               CALIPER_TEST_RUN="1", CALIPER_DATA_DIR=str(work / "data"),
               CALIPER_USER_INSTRUMENTS_DIR=str(work / "user"), CALIPER_WINDOW_SIZE="1440x900",
               CALIPER_MNIST_DATA_DIR=str(Path(args.data_dir).expanduser()),
               CALIPER_TEST_APPROVALS=str(approvals), CALIPER_TEST_BLUEPRINT_UI=ui)
    env.pop("CALIPER_RUN_PYTHON", None)
    env.pop("PYTHONPATH", None)
    app_log = work / "app.log"
    app_fh = app_log.open("w")
    transcript = (work / "transcript.jsonl").open("w")
    app_path, mcp_path = packaged_app(args, work)
    app = mcp = None
    report: dict = {"probe_every": probe_every, "pace_s": pace, "steps": steps}
    failures: list[str] = []
    try:
        app = subprocess.Popen([str(app_path), "--hidden", "--api", "--api-port", "0"], env=env,
                               stdout=app_fh, stderr=subprocess.STDOUT)
        api = work / "data/api.json"
        # Hang guards: the app writes its API file at start (eval_reply.py waits 90 s), and the first launch
        # installs Python and the examples feature (the UI script allows 300 s and 600 s) before the demo opens.
        soon("app API", lambda: api.exists() or app.poll() is not None, 90)
        soon("demo workspace open", lambda: demo_open.exists() or app.poll() is not None, 960)
        if app.poll() is not None:
            raise Fail(f"stock app exited: {app_log.read_text()[-1200:]}")
        mcp = Mcp([str(mcp_path), "--api-file", str(api)], env)
        mcp.request("server/discover", {})
        s = Session(mcp, approvals, captures, transcript)
        save_instrument(s)
        ready.touch()
        run = s.until("stock run approved", lambda: next((r for r in s.runs().values() if r.get("attached")), None), 90)
        rid = run["id"]
        switch_step = 2 * probe_every * (DEFAULT_RAW_DEPTH + SWITCH_MARGIN)
        if switch_step >= steps:
            raise Fail(f"the stock run of {steps} steps ends before step {switch_step}, where the check switches")
        # Hang guard: the pace alone holds the run for steps * pace seconds (demo.toml); three times that, and
        # 120 s for the run's start, bound a run that stalls.
        guard = 3 * steps * pace + 120
        soon(f"run step {switch_step}", lambda: int(s.call("run_state", {}).get("step") or 0) >= switch_step, guard)
        s.call("instrument_open", {"id": "kept_frames"})
        report["switched_at_step"] = int(s.call("run_state", {}).get("step") or 0)

        # Live samples while the run goes on, then the first finished state on the app's data connection, at
        # which the newest kept frame is the last step. A sample every 40 looks of 50 ms (2 s) keeps the looks
        # at the run state frequent.
        live = []
        looks = 0

        def state_or_sample():
            nonlocal looks
            r = s.call("run_state", {})
            if r.get("state") in ("finished", "none") or not r.get("attached"):
                return r
            looks += 1
            if looks % 40 == 0:
                live.append({"run_step": r.get("step"), **panel_at(s, None)})
            return None
        finished = soon("finished run state", state_or_sample, guard)
        at_finish = logits_source(s)
        if finished.get("state") != "finished":
            raise Fail(f"the stock run did not reach the finished state: {finished}")
        last = int(finished["step"])
        report["finished_step"] = last
        report["last_kept_at_finish"] = at_finish.get("last")
        if at_finish.get("last") != last:
            failures.append(f"at the first finished state the newest kept step is {at_finish.get('last')}, "
                            f"not the run's last step {last}")

        # Every published step is kept, first to last.
        output = (work / "data/demos/mnist/workspace/runs" / rid / "output.log").read_text()
        done = re.search(r"^done\s+steps=(\d+)", output, re.M)
        if done is None or int(done.group(1)) != last:
            failures.append(f"the run's done line does not report {last} steps: {done and done.group(0)}")
        published = published_steps(probe_every, last)
        source = logits_source(s)
        kept = []
        if source.get("steps"):
            step = s.call("cursor_set", {"step": source["first"]})["cursor"]["step"]
            while not kept or step > kept[-1]:
                kept.append(step)
                state = panel_at(s, step)
                if not state["complete"]:
                    report.setdefault("incomplete", []).append({"step": step, **state})
                step = s.call("cursor_step", {"count": 1})["cursor"]["step"]
        report["live_samples"] = len(live)
        report["live_incomplete"] = [x for x in live if not x["complete"]]
        report["live_torn"] = [x for x in live if len(set(x["probe"]["steps"].values()) |
                                                     set(x["inset"]["steps"].values())) > 1]
        if report["live_incomplete"] or not live:
            failures.append(f"the panels are incomplete at {len(report['live_incomplete'])} of {len(live)} live "
                            f"samples, first {report['live_incomplete'][:1]}")
        report.update({"published": len(published), "kept": len(kept), "kept_first": kept[:1], "kept_last": kept[-1:],
                       "missing": sorted(set(published) - set(kept)), "extra": sorted(set(kept) - set(published))})
        if kept != published:
            failures.append(f"kept {len(kept)} of {len(published)} published steps; missing "
                            f"{report['missing'][:20]}, extra {report['extra'][:20]}")
        if report.get("incomplete"):
            failures.append(f"the panel is incomplete at {len(report['incomplete'])} kept steps, first "
                            f"{report['incomplete'][0]}")
        s.call("cursor_set", {"live": True})
        (work / "finished").touch()
        (captures / "report.json").write_text(json.dumps(report, indent=2))
        print("KEPT-FRAMES", json.dumps({k: v for k, v in report.items() if k != "incomplete"}), flush=True)
        if failures:
            raise Fail("; ".join(failures))
        return report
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
    try:
        if not (Path(arguments.data_dir).expanduser() / "MNIST/raw").exists():
            raise Skip("cached MNIST dataset not found")
        report = main(arguments)
    except Skip as exc:
        print(f"caliper_kept_frames_acceptance skipped: {exc}", flush=True)
        return 1 if os.environ.get("CALIPER_REQUIRE_GPU") == "1" else (77 if arguments.ctest else 2)
    except Fail as exc:
        print(f"caliper_kept_frames_acceptance FAILED: {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    parser = build_parser()
    # The paced run alone takes about steps * pace seconds (200 s for the stock demo.toml).
    parser.set_defaults(limit_s=900)
    raise SystemExit(run_acceptance(parser.parse_args()))
