#!/usr/bin/env python3
"""Ask the stock MNIST run of the packaged app for scores replies while it runs, pauses and finishes.

The packaged app starts hidden, with no CALIPER_RUN_PYTHON and no PYTHONPATH, and the stock demo starts as
the installed app starts it. The test builds no wheel: it takes a staged Caliper.app with its wheel
(`--staged`), or a prebuilt wheel (`--wheel`) that it stages beside the build's Caliper.app, and it fails
without one. Each request asks for `reply: "scores"` with an occlusion batch of 530 rows or
an affine batch of 776 rows. The reply must be the view `eval.reply` of shape `[rows, 12]`, with the tag in
column 0 and the step of the reply metadata in column 1, and two live replies must answer different steps.
No scores request may change the activation `eval.conv1.act` that a full evaluation published.
While the run trains, two requesters with the keys `scan` and `landscape` ask together in each round; each must
receive its own reply, with its own tag, in its own view `eval.reply.<key>`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from agent_instrument import ROOT, Fail, Mcp, Session, Skip, build_parser

MEAN, STD = 0.1307, 0.3081
EMPTY = (0.0 - MEAN) / STD                       # an empty pixel in model input space
OCCLUDE = {"occlude": {"size": 6, "stride": 1, "fill": EMPTY}}                 # 1 + 23 * 23 rows
AFFINE = {"affine": {"dx": [-3, -1.5, 0, 1.5, 3], "dy": [-3, -1.5, 0, 1.5, 3],
                     "angles": [-30 + 2 * i for i in range(31)], "fill": EMPTY}}  # 1 + 5 * 5 * 31 rows
ROWS = {"occlude": 530, "affine": 776}
KEYS = {"scan": "occlude", "landscape": "affine"}   # two requesters of one instrument, by key


def digit(transposed: bool = False) -> list[float]:
    """A stroke of a seven, normalized as the model's training inputs are; transposed for the full evaluation,
    so that its activations differ from those of the scores requests."""
    image = np.zeros((28, 28), dtype=np.float32)
    image[6:9, 6:22] = 1.0
    for row in range(9, 24):
        col = 21 - (row - 9) // 2
        image[row, col - 1:col + 2] = 1.0
    image = image.T.copy() if transposed else image
    return ((image - MEAN) / STD).reshape(-1).tolist()


def staged_app(args, work: Path) -> tuple[Path, Path]:
    """The packaged app and its caliper-mcp: the staged bundle, or the build's bundle staged with the wheel."""
    if args.staged:
        macos = Path(args.staged).resolve() / "Contents" / "MacOS"
        if not list((macos.parent / "Resources" / "python").glob("caliper-*.whl")):
            raise Fail(f"the staged bundle {args.staged} holds no caliper wheel in Contents/Resources/python")
        return macos / "caliper", macos / "caliper-mcp"
    if args.wheel:
        wheel = Path(args.wheel).resolve()
        bundle = Path(args.app).resolve().parent / "Caliper.app"
        if not wheel.is_file() or not bundle.is_dir():
            raise Fail(f"the wheel {wheel} or the bundle {bundle} does not exist")
        sys.path.insert(0, str(ROOT / "scripts"))
        import package_macos
        staged = package_macos.stage_bundle(bundle, wheel, work / "package" / "stage")
        return staged / "Contents/MacOS/caliper", staged / "Contents/MacOS/caliper-mcp"
    raise Fail("the scores reply acceptance needs --staged <staged Caliper.app> or --wheel <prebuilt caliper wheel>")


def soon(what: str, pred, limit: float = 90.0):
    """Poll ``pred`` every 50 ms, so that the live checks finish while the unpaced stock run trains."""
    end = time.monotonic() + limit
    while True:
        value = pred()
        if value is not None and value is not False:
            return value
        if time.monotonic() > end:
            raise Fail(f"{what}: timed out after {limit:.0f} s")
        time.sleep(0.05)


def evaluate(s: Session, args: dict, limit: float = 90) -> dict:
    reply = s.call("run_eval", args)

    def done():
        nonlocal reply
        if reply.get("pending"):
            reply = s.call("run_eval", {"request_id": reply["request_id"]})
        return reply.get("result")
    return soon("run.eval reply", done, limit)


def conv1_values(s: Session):
    """The shape and a box of the values of eval.conv1.act as the app holds them, or None before the first.

    A read keeps the app's copy of the view current for 2 s (LiveCatalog wanted_ns), so a snapshot that
    reaches the app shows in the next read. The full evaluation and the scores requests have different
    inputs, thus an activation that a scores request published would change these values.
    """
    entry = s.call("catalog_describe", {"id": "live:eval.conv1.act"}, allow_error=True)
    shape = None if entry.get("isError") else entry["entry"].get("shape")
    if not shape:
        return None
    count = [min(d, 64) for d in shape]
    count[0] = max(1, min(count[0], 4096 // max(1, int(np.prod(count[1:])))))
    sample = s.call("catalog_sample", {"id": "live:eval.conv1.act", "start": [0] * len(shape), "count": count})
    return shape, sample["slice"]["values"]


def scores_args(kind: str, tag: int, key: str = "") -> dict:
    args = {"shape": [1, 1, 28, 28], "values": digit(), "reply": "scores", "tag": tag,
            "expand": OCCLUDE if kind == "occlude" else AFFINE}
    if key:
        args["key"] = key
    return args


def check_metadata(what: str, kind: str, tag: int, view: str, result: dict) -> int:
    """The step of a scores reply whose metadata names its tag, its view and its rows."""
    rows = ROWS[kind]
    if (result.get("tag") != tag or result.get("sources") != [view]
            or result.get("input_shape") != [rows, 1, 28, 28] or result.get("output_shape") != [rows, 10]):
        raise Fail(f"{what} reply metadata: {result}")
    step = result["step"]
    if not isinstance(step, int) or step < 1:
        raise Fail(f"{what} reply has no model step: {result}")
    return step


def published_box(s: Session, what: str, view: str, rows: int, tag: int, step: int, result: dict, keep=None):
    """The first and last 64 rows of the reply view once the app holds the snapshot of `tag` and `step`, after
    a check that columns 2 to 11 are log-probabilities. `keep` runs before each read."""
    observed = {}

    def published():
        if keep is not None:
            keep()
        entry = s.call("catalog_describe", {"id": f"live:{view}"}, allow_error=True)
        if entry.get("isError") or entry["entry"].get("shape") != [rows, 12]:
            observed["entry"] = entry
            return None
        boxes = []
        for start in (0, rows - 64):
            sample = s.call("catalog_sample", {"id": f"live:{view}", "start": [start, 0], "count": [64, 12]})
            boxes.append(np.asarray(sample["slice"]["values"], dtype=np.float64).reshape(64, 12))
        box = np.concatenate(boxes)
        observed["head"] = box[:2].tolist()
        if not (np.all(box[:, 0] == tag) and np.all(box[:, 1] == step)):
            return None
        return box

    try:
        box = soon(f"{what} {view} snapshot of tag {tag}", published, 90)
    except Fail as error:
        raise Fail(f"{error}; result={result}; observed={json.dumps(observed)[:1200]}") from error
    total = np.log(np.exp(box[:, 2:]).sum(axis=1))
    if not np.allclose(total, 0.0, atol=1e-4):
        raise Fail(f"{what} columns 2 to 11 are not log-probabilities: {total[:4]}")
    return box


def check_reply(s: Session, state: str, kind: str, tag: int, conv1_before) -> dict:
    rows = ROWS[kind]
    result = evaluate(s, scores_args(kind, tag))
    step = check_metadata(f"{state} {kind}", kind, tag, "eval.reply", result)
    # conv1_values keeps the app's copy of eval.conv1.act current.
    published_box(s, f"{state} {kind}", "eval.reply", rows, tag, step, result, keep=lambda: conv1_values(s))
    # Every publication of a request reaches the app before its reply, and the reply came before this
    # snapshot; the reads above kept the copy current, so one read here shows any new activation.
    after = conv1_values(s)
    if after != conv1_before:
        raise Fail(f"{state} {kind} scores request changed eval.conv1.act: "
                   f"{json.dumps(conv1_before)[:200]} -> {json.dumps(after)[:200]}")
    return {"state": state, "kind": kind, "tag": tag, "step": step, "rows": rows,
            "prediction": result["prediction"]}


def check_keys(s: Session, rid: str, rounds: int = 3) -> list[dict]:
    """Two requesters of one instrument, the keys scan and landscape, each send a request in every round while the
    run trains, and only then wait. Each request must get its own reply: its own tag in its own view
    eval.reply.<key>, at a step no earlier than the step before the round, so that no reply is lost to the other key."""
    out = []
    for round_ in range(rounds):
        before = s.run_step(rid)
        sent = {}
        for i, (key, kind) in enumerate(KEYS.items()):
            tag = 100 + 10 * round_ + i
            sent[key] = (kind, tag, s.call("run_eval", scores_args(kind, tag, key)))
        steps = {}
        for key, (kind, tag, reply) in sent.items():
            what = f"keyed round {round_} {key}"

            def done(reply=reply):
                if reply.get("pending"):
                    reply = s.call("run_eval", {"request_id": reply["request_id"]})
                return reply.get("result")

            result = soon(f"{what} reply", done, 90)
            view = f"eval.reply.{key}"
            step = check_metadata(what, kind, tag, view, result)
            if step < before:
                raise Fail(f"{what} reply answers step {step}, before the round began at step {before}")
            published_box(s, what, view, ROWS[kind], tag, step, result)
            steps[key] = step
        out.append({"round": round_, "before": before, "steps": steps})
    return out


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
        "page blueprint", "tab class_separation", f"wait-file {work / 'finished'}", f"wait-file {work / 'end'}", "quit",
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
    app_path, mcp_path = staged_app(args, work)
    # An offline run places uv's own CPython 3.12 in the app's runtime Python folder before the first-launch
    # setup, which then finds it instead of downloading it. The report records which way the setup went.
    runtime_python = ("placed before setup (offline run)" if (work / "data" / "python").is_dir()
                      else "installed by the first-launch setup")
    print(f"runtime Python: {runtime_python}", flush=True)
    app = mcp = None
    replies = []
    try:
        app = subprocess.Popen([str(app_path), "--hidden", "--api", "--api-port", "0"], env=env,
                               stdout=app_fh, stderr=subprocess.STDOUT)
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
        s.until("first stock checkpoint", lambda: s.run_step(rid) >= 1, 45)

        # Live: two replies answer two different steps of the running model.
        conv1 = conv1_values(s)
        replies.append(check_reply(s, "live", "occlude", 1, conv1))
        replies.append(check_reply(s, "live", "affine", 2, conv1))
        if s.runs()[rid]["state"] != "running":
            raise Fail(f"stock run left the running state during the live replies: {s.runs()[rid]}")
        if replies[1]["step"] <= replies[0]["step"]:
            raise Fail(f"two live replies answer the same step: {replies}")
        keyed = check_keys(s, rid)
        if s.runs()[rid]["state"] != "running":
            raise Fail(f"stock run left the running state during the keyed replies: {s.runs()[rid]}")

        # Paused: a full evaluation publishes eval.conv1.act, and scores requests leave it alone.
        s.call("run_pause", {"op": "pause", "run": rid})
        s.until("stock pause", lambda: s.runs()[rid]["state"] == "paused", 45)
        paused_step = s.run_step(rid)
        full = evaluate(s, {"shape": [1, 1, 28, 28], "values": digit(transposed=True)})
        if "eval.conv1.act" not in full.get("sources", []):
            raise Fail(f"full evaluation did not publish eval.conv1.act: {full}")
        conv1 = soon("eval.conv1.act values of the full evaluation", lambda: conv1_values(s), 45)
        for tag, kind in ((3, "occlude"), (4, "affine")):
            replies.append(check_reply(s, "paused", kind, tag, conv1))
            if replies[-1]["step"] != paused_step:
                raise Fail(f"paused reply answers step {replies[-1]['step']}, not {paused_step}")

        # Finished: the run keeps its final weights and serves scores at the last step.
        s.call("run_pause", {"op": "resume", "run": rid})
        finished = s.until("stock finished state", lambda: (lambda r: r if r["state"] in (
            "finished", "exited", "failed") else None)(s.runs()[rid]), 240)
        if finished["state"] != "finished":
            raise Fail(f"stock run did not stay finished: {finished}")
        for tag, kind in ((5, "occlude"), (6, "affine")):
            replies.append(check_reply(s, "finished", kind, tag, conv1))
            if replies[-1]["step"] != finished.get("step"):
                raise Fail(f"finished reply answers step {replies[-1]['step']}, not {finished.get('step')}")
        results = {"run": rid, "runtime_python": runtime_python, "paused_step": paused_step,
                   "finished_step": finished.get("step"), "replies": replies, "keyed": keyed}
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
    try:
        if not (arguments.staged or arguments.wheel):
            raise Fail("the scores reply acceptance needs --staged <staged Caliper.app> or --wheel <prebuilt caliper wheel>")
        if not (Path(arguments.data_dir).expanduser() / "MNIST/raw").exists():
            raise Skip("cached MNIST dataset not found")
        report = main(arguments)
    except Skip as exc:
        print(f"caliper_eval_reply_acceptance skipped: {exc}", flush=True)
        return 1 if os.environ.get("CALIPER_REQUIRE_GPU") == "1" else (77 if arguments.ctest else 2)
    except Fail as exc:
        print(f"caliper_eval_reply_acceptance FAILED: {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps(report, indent=2))
    return 0


def parser():
    out = build_parser()
    out.add_argument("--staged", help="a staged Caliper.app that holds its caliper wheel")
    out.add_argument("--wheel", help="a prebuilt caliper wheel to stage beside the build's Caliper.app")
    return out


if __name__ == "__main__":
    raise SystemExit(run_acceptance(parser().parse_args()))
