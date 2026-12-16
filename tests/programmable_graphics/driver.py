#!/usr/bin/env python3
"""The acceptance test of programmable graphics, through caliper-mcp only.

It starts the hidden app with no script and caliper-mcp as a child over stdio, then drives an agent session
through caliper-mcp alone on a managed run of the canonical MNIST script (python/caliper/examples/mnist.py). The agent
builds an MNIST probe dashboard from the workspace pieces under tests/programmable_graphics/pieces: a 3-D
per-digit accuracy ring (digit_ring@1) in one scene panel and a 10x10 row-normalized confusion matrix
(confusion_grid@1) in another, with no built-in primitive in either frame, a multi-line chart of per-class
probe log-probabilities with a legend, a two-tab loss/accuracy strip, and a toggle bound to an intervention
point. The driver checks foreign-blueprint piece review, piece_check and piece_update, cursor scrubbing between an
early kept step and trained step, selection_set picking with linked state and panel update, intervention
shifting accuracy, run_fork refusal with run.fork_unavailable in the beta, a piece with two draw passes while
training continues, unchanged file hashes, and zero leftover child processes.

The driver waits on events and on published state, never for a fixed time, and runs without a window and without the
network. Exit code 0 passes, 77 skips (no app, no Torch, no desktop GPU, no native sender, no producer module), 1 fails.

usage: driver.py --app <caliper> --mcp <caliper-mcp> --python <python> --work <dir> [--capture-dir <dir>]
"""
import argparse
import base64
import importlib.util
import json
import os
import re
import signal
import struct
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SKIP = 77

# The client, the process helpers and the waits of the GPU programs test.
_spec = importlib.util.spec_from_file_location("gpu_programs_driver", ROOT / "tests" / "gpu_programs" / "driver.py")
gp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gp)
Fail, Skip = gp.Fail, gp.Skip

SCRIPT = "train.py"
PIECES_DIR = HERE / "pieces"
# Four per-digit probe log-probability series for the multi-line legend chart.
SCORE_LINES = [f"digit_{d}" for d in range(4)]
# Accuracy and loss targets on canonical MNIST with seed=1 and Adadelta lr=0.005.
TRAIN_ACC_TARGET = 0.75
TRAIN_LOSS_TARGET = 0.90
# Ablating fc1 zeroes the hidden layer before fc2, dropping probe accuracy to ~0.10 (chance)
# and raising training NLL loss toward ln(10) ~= 2.30.
ABLATED_ACC_MAX = 0.30
LOG = re.compile(r"step (\d+) loss ([0-9.eE+-]+)")
# The commands that wait on a card of the person; the driver approves each as the person would.
CARDS = {"blueprint_new", "blueprint_open", "run_start", "run_pause", "run_set_param", "run_stop", "piece_update",
         "state_create", "state_set", "panel_create", "panel_patch", "program_create", "source_add", "layout_place",
         "layout_set", "control_create", "cursor_set", "selection_set", "intervene_set", "intervene_clear",
         "program_remove", "panel_remove"}

FOREIGN = '''caliper_blueprint = 4

[instrument]
title = "Shared Instrument"

[[piece]]
name = "shared_copy"
version = 1
description = "Copies the first values of a matrix"

[[piece.inputs]]
name = "w"
kind = "tensor"
rank_min = 2
rank_max = 2

[[piece.resources]]
id = "vals"
kind = "buffer"
element = "f32"
count = 64

[piece.derive]
passes = [{ entry = "fill", writes = ["vals"] }]

[piece.files]
derive = """
@compute @workgroup_size(64)
fn fill(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < 64u) {
        vals[id.x] = w[id.x];
    }
}
"""

[[program]]
id = "shared_vals"
piece = { name = "shared_copy", version = 1, from = "inline", hash = "@HASH@" }
bind = { w = "live:fc1.weight" }

[provenance]
foreign = true
from = "a blueprint shared by a colleague"
reviewed = []
'''


def piece_args(folder):
    """The piece of a folder (piece.toml and its WGSL files) as the argument of piece.check and piece.update."""
    p = tomllib.loads((folder / "piece.toml").read_text())
    p["files"] = {k: (folder / f"{k}.wgsl").read_text() for k in ("common", "derive", "draw")
                  if (folder / f"{k}.wgsl").exists()}
    return p


def f64s(obj):
    raw = base64.b64decode(obj["base64"])
    return list(struct.unpack(f"<{len(raw) // 8}d", raw))


def mnist_data_dir() -> Path:
    return Path(
        os.environ.get("CALIPER_MNIST_DATA_DIR", str(Path.home() / ".cache" / "caliper" / "mnist"))
    ).expanduser()


class Run:
    """The state of the test run: the connection, the approvals, the captures and the steps done."""

    def __init__(self, c, approvals, transcript):
        self.c = c
        self.m = c.mcp
        self.approvals = approvals
        self.transcript = transcript
        self.n = 0
        self.result = {}

    def call(self, tool, args=None, **kw):
        """One tool call as an agent sends it; a card is approved first, as the person would."""
        args = args or {}
        if tool in CARDS:
            with open(self.approvals, "a") as f:
                f.write(f"approve {tool.replace('_', '.', 1)} mcp\n")
        r = self.m.call(tool, args)
        self.transcript.write(json.dumps({"tool": tool, "args": args, "error": bool(r.get("isError"))}) + "\n")
        if r.get("isError") and not kw.get("allow_error"):
            self.m.check_compiler(r)
            raise Fail(f"{tool} answered an error: {json.dumps(r)[:700]}")
        return r.get("structuredContent", {}) if not r.get("isError") else r

    def step(self, name):
        self.n += 1
        print(f"step {self.n}: {name}", flush=True)
        self.result.setdefault("steps", []).append(name)

    # ---- reads
    def read(self, resource, count=10, step=None, first=None, prog="digit_bars"):
        a = {"id": prog, "resource": resource, "count": count}
        if step is not None:
            a["step"] = step
        if first is not None:
            a["first"] = first
        return self.call("program_read", a)

    def metrics(self, step=None):
        """Read the 10 DigitMetric rows [digit, total, correct, errors, has_errors, accuracy, mean_conf]."""
        b = self.read("metrics", 10, step)
        els = b.get("elements") or []
        accs = [float(e[5]) for e in els]
        return b, els, accs

    def chart(self):
        """The lines of class_scores in the order of SCORE_LINES, each as a list of (step, value)."""
        lines = [list(zip(f64s(d["x"]), f64s(d["y"])))
                 for d in self.call("panel_data", {"panel": "class_scores"})["data"]["lines"]]
        if len(lines) != len(SCORE_LINES):
            raise Fail(f"the chart class_scores has {len(lines)} lines, not {len(SCORE_LINES)}")
        return lines

    def series_lines(self, panel):
        d = self.call("panel_data", {"panel": panel})["data"]["lines"][0]
        return list(zip(f64s(d["x"]), f64s(d["y"])))

    def logs(self, run):
        out = []
        for line in self.call("run_logs", {"run": run, "lines": 200}).get("lines", []):
            m = LOG.search(line)
            if m:
                out.append((int(m.group(1)), float(m.group(2))))
        return out

    def run_step(self, run):
        return self.call("run_state", {"run": run}).get("step") or 0

    def status(self, pid):
        return self.c.status(pid)

    def step_n(self, run, count):
        prev = self.run_step(run)
        target = prev + count
        self.call("run_pause", {"op": "step", "count": count, "run": run})
        self.c.until(
            f"step {count} past {prev}",
            lambda t=target: self.run_step(run) >= t and (self.c.runs().get(run) or {}).get("state") == "paused",
        )
        return self.run_step(run)

    def sync_paused(self, run, op, after):
        """Read metrics from a step after the intervention reaches the model."""
        self.step_n(run, 1)
        applied = self.c.event("the model applied the intervention change",
                               {"kind": "run", "change": "intervene", "point": "fc1", "op": op}, after=after)
        ready = self.run_step(run)
        while True:
            self.step_n(run, 1)
            self.c.check_program_events("digit_bars")
            metrics, _, accuracy = self.metrics()
            if metrics.get("step") is not None and metrics["step"] > ready and len(accuracy) == 10:
                return applied["seq"], accuracy


def steps(r):
    c = r.c
    cap = c.capture

    # 1. The files that the test must leave unchanged.
    r.step("hash the app, caliper-mcp and the package")
    before = {str(f): gp.sha256(f) for f in [Path(c.app), Path(c.mcp_path)] + gp.package_files()}
    (c.work / "before.json").write_text(json.dumps(before, indent=1))

    # 2. A foreign blueprint's piece waits in review: no card exists yet that reviews it.
    r.step("a piece of a foreign blueprint waits in review")
    shared = c.ws / "shared"
    shared.mkdir()
    foreign_hash = r.call("piece_check", {"piece": tomllib.loads(FOREIGN)["piece"][0], "headers": False})["hash"]
    (shared / "foreign.blueprint.toml").write_text(FOREIGN.replace("@HASH@", foreign_hash))
    r.call("blueprint_open", {"path": "shared/foreign.blueprint.toml"})
    st = c.status("shared_vals")
    if not st or st.get("state") != "review":
        raise Fail(f"the program of a foreign blueprint's piece is not in review: {st}")
    r.result["foreign"] = {k: st.get(k) for k in ("state", "kind", "host")}

    # 3. Start the canonical MNIST training script as a managed run and pause while building.
    r.step("start the MNIST run and pause it")
    r.call("blueprint_new", {"title": "MNIST Probe Dashboard"})
    r.call("run_start", {
        "script": SCRIPT,
        "args": ["--log-every", "5", "--probe-every", "1", "--probe-size", "512",
                 "--probe-series", "--seed", "1", "--lr", "0.005", "--device", gp.GPU],
    })
    c.run = c.until("a run", lambda: next(iter(c.runs()), None))
    c.until("the run is running and attached",
            lambda: (lambda x: x and x["state"] == "running" and x.get("attached"))(c.runs().get(c.run)))
    c.pids.update(gp.pids_of(c.ws / SCRIPT))
    c.until("step 2 of the run (after step 1 probe and accuracy)", lambda: r.run_step(c.run) >= 2)
    r.call("run_pause", {"op": "pause", "run": c.run})
    c.until("the run paused", lambda: (c.runs().get(c.run) or {}).get("state") == "paused")
    r.call("catalog_list", {})

    # 4. The library.
    r.step("the library lists points@1, image_grid@1 and the four lib modules")
    lst = r.call("piece_list", {"from": "library"})
    names = {(p["name"], p["version"]) for p in lst["pieces"]}
    for need in (("points", 1), ("image_grid", 1)):
        if need not in names:
            raise Fail(f"piece_list lacks {need[0]}@{need[1]}: {sorted(names)}")
    want = {"colormap@1", "pick@1", "camera@1", "easing@1"}
    if not want <= set(lst["modules"]):
        raise Fail(f"piece_list lacks lib modules: {lst['modules']}")
    shown = r.call("piece_show", {"name": "points", "from": "library"})
    if not (shown["piece"].get("files") or {}).get("draw"):
        raise Fail("piece_show of points has no draw file")

    # 5. Check and write both MNIST workspace pieces as version 1.
    r.step("check and write both MNIST pieces as version 1")
    pieces = {n: piece_args(PIECES_DIR / n) for n in ("digit_ring", "confusion_grid")}
    for n, p in pieces.items():
        ck = r.call("piece_check", {"piece": p})
        if not ck["ok"]:
            raise Fail(f"piece_check of {n}: {ck['messages']}")
    for n, p in pieces.items():
        up = r.call("piece_update", {"piece": p})
        if up["version"] != 1:
            raise Fail(f"piece_update of {n} wrote version {up['version']}")
        r.result.setdefault("hashes", {})[n] = up["hash"]

    # 6. Build the MNIST dashboard: two scene panels with pieces alone, state, multi-line series,
    #    two-tab loss/accuracy strip, and a toggle bound to an intervention point.
    r.step("build the MNIST instrument from pieces")
    def catalog_ready():
        ids = {e["id"] for e in r.call("catalog_list", {"kind": "live", "limit": 1000}).get("entries", [])}
        need = {"live:loss", "live:accuracy"} | {f"live:probe.{line}" for line in SCORE_LINES}
        return need <= ids or None
    c.until("MNIST live sources in the catalog", catalog_ready)

    r.call("state_create", {"id": "digit", "type": "integer", "default": 0, "min": 0, "max": 9, "title": "Digit"})
    for pid, title in (("digits", "Digit Accuracy Ring"), ("matrix", "Confusion Matrix")):
        r.call("panel_create", {"id": pid, "primitive": "scene", "title": title, "bind": {"scene": "live:model"},
                                "options": {"exclude": ["**"]}})
    r.call("source_add", {"id": "loss", "catalog": "live:loss", "history": 4096})
    r.call("source_add", {"id": "loss_window", "from": "loss", "transform": [{"op": "window", "steps": 4096}]})
    r.call("source_add", {"id": "acc", "catalog": "live:accuracy", "history": 4096})
    r.call("source_add", {"id": "acc_window", "from": "acc", "transform": [{"op": "window", "steps": 4096}]})
    r.call("panel_create", {"id": "loss_curve", "primitive": "series", "title": "Loss",
                            "bind": {"x": "loss_window.step", "y": "loss_window.value"},
                            "options": {"x_label": "Step", "y_label": "Loss"}})
    r.call("panel_create", {"id": "acc_curve", "primitive": "series", "title": "Accuracy",
                            "bind": {"x": "acc_window.step", "y": "acc_window.value"},
                            "options": {"x_label": "Step", "y_label": "Accuracy"}})
    for line in SCORE_LINES:
        r.call("source_add", {"id": f"{line}_raw", "catalog": f"live:probe.{line}", "history": 4096})
        r.call("source_add", {"id": line, "from": f"{line}_raw", "transform": [{"op": "window", "steps": 4096}]})
    r.call("panel_create", {
        "id": "class_scores", "primitive": "series", "title": "Probe Accuracy by Digit",
        "bind": {"x": f"{SCORE_LINES[0]}.step", "y": [f"{line}.value" for line in SCORE_LINES]},
        "options": {"x_label": "Step", "y_label": "Accuracy", "legend": True},
    })
    r.call("control_create", {
        "id": "ablate", "kind": "button", "title": "Pause Run",
        "bind": "run:pause",
    })
    r.call("layout_set", {"layout": {"root": "page", "nodes": [
        {"id": "page", "split": "vertical", "children": ["main", "ablate"], "ratio": None},
        {"id": "main", "split": "horizontal", "children": ["left", "matrix"], "ratio": 0.5},
        {"id": "left", "split": "vertical", "children": ["digits", "charts"], "ratio": 0.45},
        {"id": "charts", "split": "vertical", "children": ["class_scores", "curves"], "ratio": 0.55},
        {"id": "curves", "split": "tabs", "children": ["loss_curve", "acc_curve"], "ratio": None},
    ]}})
    if "[[panel.entity]]" in r.call("blueprint_get", {}).get("text", ""):
        raise Fail("the blueprint holds an entity: a primitive of the scene is in the frame")
    # A paused run can draw a new program at its current checkpoint. Capture the empty layout first.
    cap("empty")

    binds = {"logits": "live:probe.logits", "targets": "live:probe.labels"}
    r.call("program_create", {
        "id": "digit_bars", "title": "Digit Accuracy Ring",
        "piece": {"name": "digit_ring", "version": 1, "from": "workspace"},
        "panel": "digits", "bind": binds, "params": {"scale": 1.0},
    })
    r.call("program_create", {
        "id": "confusion_view", "title": "Confusion Matrix",
        "piece": {"name": "confusion_grid", "version": 1, "from": "workspace"},
        "panel": "matrix", "bind": binds,
        "params": {"digit": {"state": "digit"}, "picked": {"selection": "digits", "field": "digit", "default": 0},
                   "gain": 1.0},
    })
    r.call("panel_patch", {"id": "digits", "patch": {"bind": {"scene": None}, "options": {
        "exclude": None, "axes": False, "up": "+y", "select": {"state": "digit", "field": "digit"}}}})
    r.call("panel_patch", {"id": "matrix", "patch": {"bind": {"scene": None}, "options": {"exclude": None}}})

    # 7. Both halves of both programs compile at the paused checkpoint.
    r.step("both halves of both programs compile")
    for prog in ("digit_bars", "confusion_view"):
        for half in ("derive", "draw"):
            try:
                c.event(f"{prog} {half} compiled",
                        {"kind": "program", "program": prog, "change": "compiled", "half": half})
            except Fail as e:
                seen = [ev for ev in c.events if ev.get("kind") == "program"]
                raise Fail(f"{e}; status {c.status(prog)}; program events {seen[-8:]}") from e

    # 8. Resources are published and the digit ring draws.
    r.step("the digit metrics are published and the ring draws")
    got = c.until("a metrics version", lambda: (lambda b: b if b.get("count") == 10 else None)(r.read("metrics", 10)),
                  program="digit_bars")
    for idx, e in enumerate(got["elements"]):
        if e[0] != idx or e[1] <= 0 or not (0.0 <= e[5] <= 1.0):
            raise Fail(f"unexpected digit metric row {idx}: {e}")
    c.wait_draw("digit_bars")
    cap("digits-early")
    n = c.differs("digits-early", "empty", 2000)
    r.result["ring_pixels"] = n
    if "[[panel.entity]]" in r.call("blueprint_get", {}).get("text", ""):
        raise Fail("the panel has an entity")

    # 9. Training improves probe accuracy and drops loss; cursor_set scrubs between early and trained steps.
    r.step("training improves accuracy and cursor_set scrubs between early and trained steps")
    r.call("run_pause", {"op": "resume", "run": c.run})
    def trained():
        b, els, accs = r.metrics()
        log = r.logs(c.run)
        if len(accs) == 10 and (sum(accs) / 10.0) >= TRAIN_ACC_TARGET and log and log[-1][1] <= TRAIN_LOSS_TARGET:
            return b, els, accs, log
        return None
    newest, _, accs_new, log = c.until(
        f"mean probe accuracy >= {TRAIN_ACC_TARGET} and loss <= {TRAIN_LOSS_TARGET}",
        trained, program="digit_bars",
    )
    first_step = newest["kept"]["first"]
    old, _, accs_old = r.metrics(first_step)
    mean_old = sum(accs_old) / len(accs_old)
    mean_new = sum(accs_new) / len(accs_new)
    if old["step"] != first_step or mean_new - mean_old < 0.25:
        raise Fail(f"accuracy did not improve from first kept step {old['step']} ({mean_old:.3f}) "
                   f"to step {newest['step']} ({mean_new:.3f})")
    r.call("run_pause", {"op": "pause", "run": c.run})
    c.until("the run paused", lambda: (c.runs().get(c.run) or {}).get("state") == "paused")
    r.call("cursor_set", {"step": first_step})
    c.wait_draw("digit_bars", step=first_step)
    cap("scrub-early")
    r.call("cursor_set", {"live": True})
    c.wait_draw("digit_bars", after=first_step)
    cap("scrub-live")
    n = c.differs("scrub-early", "scrub-live", 500)
    lines = r.chart()
    if any(len(line) < 2 for line in lines):
        raise Fail(f"class_scores lines lack history: {[len(l) for l in lines]}")
    r.result["training"] = {
        "first_kept": first_step, "newest": newest["step"],
        "mean_acc_early": round(mean_old, 4), "mean_acc_trained": round(mean_new, 4),
        "loss_first": log[0][1], "loss_last": log[-1][1],
        "scrub_pixels_changed": n, "chart_points": len(lines[0]),
    }

    # 10. Pick on the digit ring updates state and confusion grid.
    r.step("selection_set pick returns digit fields, writes state, and updates the confusion matrix")
    shown = c.wait_draw("digit_bars")
    _, cur_els, cur_accs = r.metrics(shown["resource_step"])
    best = max(range(10), key=lambda i: cur_accs[i])
    c.wait_draw("confusion_view")
    baseline_digit = (best + 1) % 10
    r.call("state_set", {"id": "digit", "value": baseline_digit})

    def matrix_shows(name, digit):
        cap(name)
        grid = matrix_grid(c.images[name])
        if grid is not None and matrix_highlights(grid, digit):
            return grid
        return None

    c.until("the confusion matrix highlights the baseline digit",
            lambda: matrix_shows("pick-before", baseline_digit) is not None, program="confusion_view")
    baseline_matrix = matrix_grid(c.images["pick-before"])
    picked_resp = r.call("selection_set", {"panel": "digits", "program": "digit_bars", "item": best})
    fields = picked_resp["fields"]
    ev = c.event("the pick event", {"kind": "pick", "program": "digit_bars"})
    want = cur_els[best]
    flds = ev.get("fields") or {}
    for key, val in (("digit", best), ("total", int(want[1])), ("correct", int(want[2])), ("errors", int(want[3]))):
        got_ev = flds.get(key)
        got_resp = fields.get("fields", fields).get(key)
        if got_ev != val or got_resp != val:
            raise Fail(f"the pick has {key}={got_ev}/{got_resp}, not {val}; event {ev}")
    state = {s["id"]: s["value"] for s in r.call("state_get", {})["states"]}
    if state.get("digit") != best:
        raise Fail(f"the state digit is {state.get('digit')}, not {best}")

    def matrix_changed():
        after = matrix_shows("pick-after", best)
        return (after is not None and after.shape == baseline_matrix.shape
                and gp.changed_pixels(baseline_matrix, after) >= 1000)

    c.until("the confusion matrix follows the pick", matrix_changed, program="confusion_view")
    r.result["pick"] = {"item": best, "digit": best, "accuracy": round(cur_accs[best], 4)}
    cap("digits-parent")

    # 11. Intervention drops probe accuracy. The accuracy recovers after the clear.
    r.step("ablating fc1 drops accuracy and clearing recovers")
    base_acc = sum(cur_accs) / 10.0
    c.read_events()
    before_ablation = c.cursor
    r.call("intervene_set", {"point": "fc1", "op": "ablate"})
    applied, ablated_accs = r.sync_paused(c.run, "ablate", before_ablation)
    ablated_acc = sum(ablated_accs) / 10.0
    if ablated_acc > ABLATED_ACC_MAX or base_acc - ablated_acc < 0.40:
        raise Fail(f"ablating fc1 left mean accuracy at {ablated_acc:.3f} (baseline {base_acc:.3f})")
    r.call("intervene_clear", {"point": "fc1"})
    _, restored_accs = r.sync_paused(c.run, None, applied)
    restored_acc = sum(restored_accs) / 10.0
    if restored_acc < base_acc - 0.15:
        raise Fail(f"clearing fc1 did not restore accuracy: {restored_acc:.3f} vs baseline {base_acc:.3f}")
    r.call("run_pause", {"op": "resume", "run": c.run})
    r.result["ablation"] = {
        "point": "fc1", "baseline_acc": round(base_acc, 4),
        "ablated_acc": round(ablated_acc, 4), "restored_acc": round(restored_acc, 4),
    }

    # 12. run_fork refuses in the beta without raising a card or starting a child run.
    r.step("run_fork refuses with run.fork_unavailable in the beta without starting a child run")
    parent = c.run
    fork_reply = r.call("run_fork", {"run": parent, "step": first_step,
                                     "interventions": [{"point": "fc1", "op": "ablate"}]}, allow_error=True)
    if not fork_reply.get("isError"):
        raise Fail(f"run_fork unexpectedly succeeded: {fork_reply}")
    fork_err = json.loads(fork_reply["content"][0]["text"]).get("error", {})
    if fork_err.get("code") != "run.fork_unavailable":
        raise Fail(f"run_fork returned {fork_err.get('code')!r}, expected 'run.fork_unavailable'")
    expected_msg = "Forking a run arrives with the Training Debugger. This version cannot fork a run."
    if fork_err.get("message") != expected_msg:
        raise Fail(f"run_fork message was {fork_err.get('message')!r}, expected {expected_msg!r}")
    if list(c.runs()) != [parent]:
        raise Fail(f"run_fork started an unexpected run: {list(c.runs())}")
    r.result["fork"] = {"code": fork_err["code"], "message": fork_err["message"]}

    # 13. A second ring draws two passes while the original ring and training continue.
    r.step("a two-pass ring draws while training continues")
    overlay = dict(pieces["digit_ring"], name="digit_ring_overlay")
    overlay["draw"] = dict(overlay["draw"], passes=overlay["draw"]["passes"] + [
        {"kind": "render", "fragment": "overlay_fs", "blend": "alpha", "depth": "none"}
    ])
    overlay_code = """
@fragment
fn overlay_fs(in: CaliperFullscreen) -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, 0.05 * in.uv.x);
}
"""
    overlay["files"] = dict(overlay["files"], draw=overlay["files"]["draw"] + overlay_code)
    r.call("piece_update", {"piece": overlay})
    r.call("panel_create", {"id": "overlay", "primitive": "scene", "title": "Ring with Overlay",
                            "bind": {"scene": "live:model"},
                            "options": {"exclude": ["**"]}})
    r.call("program_create", {
        "id": "overlay_ring", "title": "Ring with Overlay",
        "piece": {"name": "digit_ring_overlay", "version": 1, "from": "workspace"},
        "panel": "overlay", "bind": binds, "params": {"scale": 1.0},
    })
    r.call("panel_patch", {"id": "overlay", "patch": {"bind": {"scene": None}, "options": {"exclude": None}}})
    c.wait_draw("overlay_ring")

    def both_passes():
        draw = (c.status("overlay_ring") or {}).get("draw") or {}
        if draw.get("error") is not None:
            raise Fail(f"the overlay ring reported a draw error: {draw}")
        return draw if draw.get("draws", 0) >= len(overlay["draw"]["passes"]) else None

    draw = c.until("the overlay ring submits both draw passes", both_passes, program="overlay_ring")
    step_at = r.run_step(parent)
    step_after = c.until("training goes on after the overlay ring draws",
                         lambda: (step := r.run_step(parent)) > step_at and step, program="overlay_ring")
    dr = (c.status("digit_bars") or {}).get("draw") or {}
    if dr.get("state") != "running":
        raise Fail(f"digit_bars does not draw: {dr}")
    r.result["overlay"] = {"resource_step": draw["resource_step"], "draws": draw["draws"], "later_step": step_after}

    # 14. Stop the run, check for leftover processes, and compare file hashes.
    r.step("stop the run and compare the hashes")
    r.call("run_stop", {"run": parent})
    c.wait_run_exit(parent)
    if any(x["state"] in ("running", "starting", "paused", "pausing") for x in c.runs().values()):
        raise Fail(f"a run is still active after stopping {parent}: {c.runs()}")
    after_hashes = {str(f): gp.sha256(f) for f in [Path(c.app), Path(c.mcp_path)] + gp.package_files()}
    if after_hashes != before:
        changed = sorted(f for f in set(before) | set(after_hashes) if before.get(f) != after_hashes.get(f))
        raise Fail(f"a file of the app, caliper-mcp or the package changed: {changed}")


def matrix_grid(image):
    """Find the grid in the right panel by the gold cross in confusion_grid/draw.wgsl."""
    import numpy as np
    right = image[:, image.shape[1] // 2:, :3]
    gold = (np.abs(right.astype(int) - (245, 204, 77)) <= 1).all(axis=2)
    y, x = gold.nonzero()
    if not x.size:
        return None
    return right[y.min():y.max() + 1, x.min():x.max() + 1]


def matrix_highlights(grid, digit):
    # The shader mixes 32 percent teal into the selected row. Magma has red above green
    # at this brightness, and the row has a low-valued cell because its values sum to one.
    row = grid[(2 * digit + 1) * grid.shape[0] // 20]
    red, green, _ = row.T
    return ((green >= round(0.32 * 0.86 * 255)) & (green > red)).any()


def run(a):
    work = Path(a.work).resolve()
    for exe in (a.app, a.mcp):
        if not exe or not Path(exe).exists():
            raise Skip(f"{exe or 'a program'} is not built")
    env = {k: v for k, v in os.environ.items()
           if k not in ("CALIPER_API", "CALIPER_AUTOLAUNCH", "CALIPER_EXIT_AFTER", "CALIPER_INSTRUMENT_PATH")
           and not k.startswith("CALIPER_RUN_")}
    env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")
    pre = subprocess.run([a.python, "-c", "import numpy, torch, torchvision, caliper, caliper._netio, caliper._producer"],
                         env=env, capture_output=True, text=True)
    if pre.returncode != 0:
        why = pre.stderr.strip().splitlines()[-1] if pre.stderr.strip() else "an import failed"
        raise Skip(f"torch, torchvision, numpy, the native network sender or the producer module is missing: {why}")
    gp.check_gpu(a.python, env, Skip, Fail, missing="this machine has no Metal device for torch")
    if work.exists():
        subprocess.run(["rm", "-rf", str(work)], check=True)
    (work / "data").mkdir(parents=True)
    (work / "user").mkdir()
    ws = work / "workspace"
    ws.mkdir()
    (ws / SCRIPT).write_text((ROOT / "python" / "caliper" / "examples" / "mnist.py").read_text())
    env.update({
        "CALIPER_AGENT_OFFLINE": "1", "CALIPER_HIDDEN": "1", "CALIPER_DATA_DIR": str(work / "data"),
        "CALIPER_USER_INSTRUMENTS_DIR": str(work / "user"), "CALIPER_WINDOW_SIZE": "1280x800",
        "CALIPER_WORKSPACE": str(ws), "CALIPER_RUN_PYTHON": a.python,
        "CALIPER_MNIST_DATA_DIR": str(mnist_data_dir()),
    })
    approvals = work / "approvals.txt"
    approvals.write_text("")
    procs, own, c = [], set(), None
    result = {}
    transcript = open(work / "transcript.jsonl", "w")
    try:
        app = subprocess.Popen([a.app, "--hidden", "--api", "--api-port", "0"],
                               env=dict(env, CALIPER_TEST_APPROVALS=str(approvals)),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        procs.append(app)
        gp.app_ready(app, work)
        mcp = gp.Mcp([a.mcp, "--api-file", str(work / "data" / "api.json")], env)
        procs.append(mcp.p)
        mcp.request("server/discover", {})
        c = gp.Check(mcp, ws, work, a.capture_dir or work / "captures", HERE)
        c.process = app
        c.app, c.mcp_path = a.app, a.mcp
        own.update(p.pid for p in procs)
        r = Run(c, approvals, transcript)
        try:
            steps(r)
        finally:
            result = dict(r.result, captures=c.result.get("captures"))
        return result
    finally:
        transcript.close()
        for p in reversed(procs):
            try:
                if p.stdin:
                    p.stdin.close()
            except OSError:
                pass
            gp.stop(p)
        if c is not None:   # the app is gone: no child it started may remain
            left = [pid for pid in sorted(c.pids | own) if gp.alive(pid)]
            for pid in left:
                print(f"a child process is left after the app ended: {pid}", file=sys.stderr)
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            if left and sys.exc_info()[0] is None:
                raise Fail(f"child processes are left: {left}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app")
    ap.add_argument("--mcp")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--work", required=True)
    ap.add_argument("--capture-dir")
    a = ap.parse_args()
    try:
        res = run(a)
    except Skip as e:
        if os.environ.get("CALIPER_REQUIRE_GPU") == "1":
            print(f"caliper_programmable_graphics_acceptance FAILED: {e}")
            return 1
        print(f"caliper_programmable_graphics_acceptance skipped: {e}")
        return SKIP
    except Fail as e:
        print(f"caliper_programmable_graphics_acceptance FAILED: {e}")
        return 1
    print(json.dumps(res, indent=2, default=str))
    print("caliper_programmable_graphics_acceptance passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
