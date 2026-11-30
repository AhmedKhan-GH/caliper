#!/usr/bin/env python3
"""Agent-built MNIST training-control UI piece instrument through caliper-mcp.

Drives the hidden Caliper app exclusively through ``caliper-mcp`` on a managed run of canonical
``python/caliper/examples/mnist.py`` (with no person involved and no edits to ``mnist.py``):

1. Builds a live 3-panel instrument through ``caliper-mcp`` alone:
   - ``mnist_ctrl`` (``primitive = "ui"``, ``mnist_training_control@1``): learning-rate slider,
     quick presets, and ``Apply LR`` plus ``Pause``, ``Step``, and ``Resume`` buttons (all acting
     through ``cmd.run`` with their review cards), a live NLL loss plot from ``sources.series``,
     a per-class accuracy bar plot and 10-digit table computed from ``sources.tensor("logits")``
     and ``sources.tensor("labels")``, and ``picks.select`` digit picks;
   - ``digit_samples`` (``primitive = "scene"``, library piece ``image_grid@1``): live 4x4 MNIST
     probe digits linked directly to ``{ selection = "mnist_ctrl", field = "index", default = 0 }``;
   - ``digit_detail`` (``primitive = "ui"``, ``mnist_digit_detail@1``): vector ``canvas`` badge,
     recall progress bar, and 10-way predicted class distribution for the picked digit via
     ``picks.selection("mnist_ctrl")`` and ``options.select -> state:selected_digit``.
2. Drives real ImGui clicks in the hidden Caliper App (``CALIPER_TEST_BLUEPRINT_UI``) on ``Pause``,
   ``Step``, ``LR 0.25`` + ``Apply LR``, ``Pick Digit 3``, and ``Resume``, verifying that every
   ``cmd.run`` waits on its ``UI piece`` review card, executes upon approval, updates the live
   MNIST run (including ``lr 0.25`` printed by ``mnist.py``), and links cross-panel selection.
3. Opens the saved instrument's viewer link in Caliper Web (headless Chromium with WebGPU /
   SwiftShader when Node + Playwright + WebAssembly views are present, required with
   ``--require-web``), verifies live rendering and page-local ``Pick Digit 7`` cross-panel linking
   with zero HTTP write commands, and saves full 1280x800 PNG screenshots of both surfaces.

Usage:
    python tests/acceptance/ui_piece_instrument.py [<capture_dir>]
        [--app <caliper>] [--mcp <caliper-mcp>] [--python <python>]
        [--data-dir <mnist_cache>] [--work <work_dir>] [--projects swiftshader]
        [--require-web] [--limit-s 300] [--ctest]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from caliper._env_gen import (  # noqa: E402
    CALIPER_AGENT_OFFLINE,
    CALIPER_API,
    CALIPER_AUTOLAUNCH,
    CALIPER_DATA_DIR,
    CALIPER_EXIT_AFTER,
    CALIPER_HIDDEN,
    CALIPER_INSTRUMENT_PATH,
    CALIPER_MNIST_DATA_DIR,
    CALIPER_RUN_PYTHON,
    CALIPER_TEST_APPROVALS,
    CALIPER_TEST_BLUEPRINT_UI,
    CALIPER_TEST_BLUEPRINT_UI_SHOTS,
    CALIPER_USER_INSTRUMENTS_DIR,
    CALIPER_WINDOW_SIZE,
    CALIPER_WORKSPACE,
)

TRAIN_SCRIPT = ROOT / "python" / "caliper" / "examples" / "mnist.py"
DEFAULT_DATA_DIR = Path(
    os.environ.get(CALIPER_MNIST_DATA_DIR, str(Path.home() / ".cache" / "caliper" / "mnist"))
).expanduser()

PLACES = {"caliper": "caliper", "caliper-mcp": "src/builder/mcp/caliper-mcp"}
META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {},
    "io.modelcontextprotocol/clientInfo": {"name": "mnist-ui-piece-instrument", "version": "1"},
}
MCP_CARDS = {
    "blueprint_new", "blueprint_open", "run_start", "run_pause", "run_set_param", "run_fork", "run_stop",
    "piece_update", "state_create", "state_set", "panel_create", "panel_patch",
    "program_create", "source_add", "layout_place", "layout_set", "control_create",
    "control_patch", "cursor_set", "selection_set", "intervene_set", "intervene_clear",
    "program_remove", "panel_remove", "instrument_save",
}

# One-pass WGSL compute program producing a 10x10 live confusion count tensor
# (row = true digit, column = predicted digit) on GPU from probe.logits and probe.labels.
CONFUSION_COUNTS_WGSL = """
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> labels: array<i32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(10)
fn confusion_counts(@builtin(global_invocation_id) id: vec3<u32>) {
    let idx = id.x;
    if (idx >= 100u) { return; }
    let row = idx / 10u;
    let col = idx % 10u;
    let n = arrayLength(&labels);
    var cell = 0u;
    for (var i = 0u; i < n; i = i + 1u) {
        if (labels[i] == i32(row)) {
            let base = i * 10u;
            var best = 0u;
            var best_val = logits[base];
            for (var c = 1u; c < 10u; c = c + 1u) {
                let v = logits[base + c];
                if (v > best_val) {
                    best_val = v;
                    best = c;
                }
            }
            if (best == col) {
                cell = cell + 1u;
            }
        }
    }
    out[idx] = f32(cell);
}
""".strip() + "\n"

TRAINING_CONTROL_UI_LUAU = """--!strict
local function draw(ctx: UiContext): ()
    local raw_lr = state.get("target_lr")
    local lr_val: number = 1.0
    local parsed_lr = if type(raw_lr) == "number" then tonumber(raw_lr) else nil
    if parsed_lr ~= nil then
        lr_val = parsed_lr
    end

    local raw_sel = state.get("selected_digit")
    local selected_digit: number = 0
    local parsed_sel = if type(raw_sel) == "number" then tonumber(raw_sel) else nil
    if parsed_sel ~= nil then
        selected_digit = math.floor(parsed_sel)
    end
    local cur_pick = picks.selection()
    if cur_pick ~= nil then
        local p_idx: number? = cur_pick.index
        if p_idx ~= nil then
            selected_digit = math.floor(p_idx)
        end
    end

    local loss_s = sources.series("loss")
    local latest_loss: number = 0.0
    local loss_count: number = 0
    if loss_s ~= nil and #loss_s.y > 0 then
        loss_count = #loss_s.y
        latest_loss = loss_s.y[loss_count]
    end

    local step_num: number = if ctx.step ~= nil then ctx.step else loss_count

    ui.row(function()
        ui.text_mono(string.format("STEP %d   LOSS %.4f   LINKED DIGIT %d", step_num, latest_loss, selected_digit))
        if ctx.viewer_only then
            ui.text_muted("[Viewer: read-only]")
        end
    end)

    local next_lr, lr_changed = ui.slider("Learning Rate", lr_val, 0.005, 2.0, {
        logarithmic = true,
        format = "%.3f",
    })
    if lr_changed then
        lr_val = next_lr
        state.set("target_lr", lr_val)
    end

    ui.row(function()
        if ui.small_button("LR 0.10") then
            lr_val = 0.10
            state.set("target_lr", 0.10)
        end
        if ui.small_button("LR 0.25") then
            lr_val = 0.25
            state.set("target_lr", 0.25)
        end
        if ui.small_button("LR 1.00") then
            lr_val = 1.00
            state.set("target_lr", 1.00)
        end
        if ui.button("Apply LR", 84, 0) then
            cmd.run("run.set_param", { name = "lr", value = lr_val })
        end
        if ui.button("Pause", 64, 0) then
            cmd.run("run.pause", { op = "pause" })
        end
        if ui.button("Step", 60, 0) then
            cmd.run("run.pause", { op = "step", count = 1 })
        end
        if ui.button("Resume", 72, 0) then
            cmd.run("run.pause", { op = "resume" })
        end
    end)

    if plot.begin("Training NLL Loss", {
        height = 135,
        x_label = "Step",
        y_label = "Loss",
        legend = false,
    }) then
        if loss_s ~= nil and #loss_s.y > 0 then
            if #loss_s.x == #loss_s.y then
                plot.shaded("Loss Band", loss_s.x, loss_s.y, 0.0, {
                    color = theme.accent,
                    fill_alpha = 0.18,
                })
                plot.line("NLL Loss", loss_s.x, loss_s.y, {
                    color = theme.line,
                    line_weight = 1.8,
                })
            else
                plot.line("NLL Loss", loss_s.y, {
                    color = theme.line,
                    line_weight = 1.8,
                })
            end
            plot.hline("Latest", latest_loss, { color = theme.accent, line_weight = 1.0 })
        end
        plot.finish()
    end

    local conf_t = sources.tensor("confusion")
    local counts: { number } = table.create(10, 0)
    local correct: { number } = table.create(10, 0)

    if conf_t ~= nil and #conf_t.values >= 100 then
        for d = 0, 9 do
            local row_sum = 0.0
            local base = d * 10
            for c = 0, 9 do
                row_sum = row_sum + conf_t.values[base + c + 1]
            end
            counts[d + 1] = math.floor(row_sum + 0.5)
            correct[d + 1] = math.floor(conf_t.values[base + d + 1] + 0.5)
        end
    end

    local digit_xs: { number } = table.create(10, 0)
    local acc_pcts: { number } = table.create(10, 0.0)
    for d = 0, 9 do
        digit_xs[d + 1] = d
        local cnt = counts[d + 1]
        acc_pcts[d + 1] = if cnt > 0 then (100.0 * correct[d + 1] / cnt) else 0.0
    end

    if plot.begin("Per-Class Probe Accuracy (%)", {
        height = 115,
        x_label = "Digit Class",
        y_label = "Accuracy %",
        x_min = -0.6,
        x_max = 9.6,
        y_min = 0.0,
        y_max = 105.0,
        legend = false,
    }) then
        plot.bars("Class Accuracy", digit_xs, acc_pcts, {
            bar_size = 0.62,
            color = theme.colormap("viridis", 0.72),
        })
        plot.vline("Selected", selected_digit, { color = theme.accent, line_weight = 1.6 })
        plot.finish()
    end

    if ui.begin_table("per_class_table", 5, { borders = true, row_bg = true }) then
        ui.table_setup_column("Digit", 50)
        ui.table_setup_column("Correct", 62)
        ui.table_setup_column("Total", 56)
        ui.table_setup_column("Acc %", 74)
        ui.table_setup_column("Inspect", 112)
        ui.table_headers_row()

        for d = 0, 9 do
            local cnt = counts[d + 1]
            local ok_cnt = correct[d + 1]
            local acc = acc_pcts[d + 1]
            ui.table_next_row()
            ui.table_next_column()
            if d == selected_digit then
                ui.text_mono(string.format("> %d", d))
            else
                ui.text_mono(string.format("  %d", d))
            end
            ui.table_next_column()
            ui.text_mono(string.format("%d", ok_cnt))
            ui.table_next_column()
            ui.text_mono(string.format("%d", cnt))
            ui.table_next_column()
            ui.text_mono(string.format("%.1f%%", acc))
            ui.table_next_column()
            if ui.small_button(string.format("Pick Digit %d", d)) then
                picks.select({
                    index = d,
                    value = acc,
                    fields = { digit = d, accuracy = acc, count = cnt },
                })
            end
        end
        ui.end_table()
    end
end

return { draw = draw }
"""

DIGIT_DETAIL_UI_LUAU = """--!strict
local function draw(_ctx: UiContext): ()
    local focus_d: number = 0
    local raw_sel = state.get("selected_digit")
    local parsed_sel = if type(raw_sel) == "number" then tonumber(raw_sel) else nil
    if parsed_sel ~= nil then
        focus_d = math.floor(parsed_sel)
    end
    local linked = picks.selection("mnist_ctrl")
    if linked ~= nil then
        local idx: number? = linked.index
        if idx ~= nil then
            focus_d = math.floor(idx)
        end
    end
    if focus_d < 0 or focus_d > 9 then
        focus_d = 0
    end

    local conf_t = sources.tensor("confusion")
    local pred_counts: { number } = table.create(10, 0)
    local total_true = 0

    if conf_t ~= nil and #conf_t.values >= 100 then
        local base = focus_d * 10
        for c = 0, 9 do
            local v = math.floor(conf_t.values[base + c + 1] + 0.5)
            pred_counts[c + 1] = v
            total_true = total_true + v
        end
    end

    local recall_ok = pred_counts[focus_d + 1]
    local recall_frac = if total_true > 0 then (recall_ok / total_true) else 0.0

    local avail_w, _avail_h = ui.avail_size()
    local badge_w = math.max(160.0, avail_w)
    local r = canvas.reserve("digit_badge", badge_w, 40)
    canvas.rect_filled(r.x, r.y, r.w, r.h, theme.plate)
    canvas.rect_filled(r.x, r.y, 4.0, r.h, theme.accent)
    canvas.rect(r.x, r.y, r.w, r.h, theme.rule, 1.0)
    canvas.text(
        r.x + 12.0,
        r.y + 11.0,
        string.format("LINKED DIGIT %d   |   RECALL %.1f%% (%d / %d)", focus_d, 100.0 * recall_frac, recall_ok, total_true),
        theme.text,
        true
    )

    ui.progress_bar(recall_frac, "")

    local xs: { number } = table.create(10, 0)
    local pred_pcts: { number } = table.create(10, 0.0)
    for c = 0, 9 do
        xs[c + 1] = c
        pred_pcts[c + 1] = if total_true > 0 then (100.0 * pred_counts[c + 1] / total_true) else 0.0
    end

    if plot.begin("Predicted Class Share (%)", {
        height = 175,
        x_label = "Predicted Digit",
        y_label = "Share %",
        x_min = -0.6,
        x_max = 9.6,
        y_min = 0.0,
        y_max = 105.0,
        legend = false,
    }) then
        plot.bars("Predicted Share", xs, pred_pcts, {
            bar_size = 0.62,
            color = theme.accent,
        })
        plot.finish()
    end
end

return { draw = draw }
"""


class Fail(Exception):
    pass


class Skip(Exception):
    pass


def find_built(name: str) -> str | None:
    folders = [
        f for f in list(ROOT.glob("cmake-build-*")) + list(ROOT.glob("build*"))
        if all((f / place).is_file() for place in PLACES.values())
    ]
    if not folders:
        return None
    newest = max(folders, key=lambda f: (f / PLACES["caliper"]).stat().st_mtime)
    return str(newest / PLACES[name])


def stop_proc(p: subprocess.Popen | None) -> None:
    if p is None or p.poll() is not None:
        return
    p.send_signal(signal.SIGTERM)
    try:
        p.wait(20)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(st) and not st.startswith("Z")


def pids_of(script_path: Path) -> list[int]:
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if str(script_path) in cmd and int(pid) != os.getpid():
            found.append(int(pid))
    return found


def inspect_png(path: Path) -> tuple[int, int, int]:
    """Verify PNG signature and return (width, height, unique_sampled_byte_values)."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise Fail(f"{path.name} is not a valid PNG")
    pos, idat, hdr = 8, [], None
    while pos < len(data):
        n, tag = struct.unpack(">I4s", data[pos:pos + 8])
        if tag == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", data[pos + 8:pos + 21])
        elif tag == b"IDAT":
            idat.append(data[pos + 8:pos + 8 + n])
        pos += 12 + n
    if hdr is None:
        raise Fail(f"{path.name} lacks IHDR")
    w, h, depth, ctype, _, _, interlace = hdr
    if depth != 8 or ctype not in (2, 6) or interlace:
        raise Fail(f"unsupported PNG header in {path.name}: {hdr}")
    bpp = 3 if ctype == 2 else 4
    stride = w * bpp
    raw = zlib.decompress(b"".join(idat))
    if len(raw) != h * (stride + 1):
        raise Fail(f"unexpected decompressed size in {path.name}: {len(raw)}")
    # A flat single-color image compresses to identical filtered scanlines after row 1;
    # sampling distinct byte values across the decompressed payload verifies non-flat rendering.
    distinct = len(set(raw[:: max(1, len(raw) // 65536)]))
    return w, h, distinct


class McpClient:
    def __init__(self, argv: list[str], env: dict[str, str]):
        self.p = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, env=env,
        )
        self.n = 0

    def request(self, method: str, params: dict) -> dict:
        self.n += 1
        body = dict(params, _meta=META)
        assert self.p.stdin is not None and self.p.stdout is not None
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": body}) + "\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise Fail("caliper-mcp closed its output")
            msg = json.loads(line)
            if msg.get("id") == self.n and "method" not in msg:
                return msg

    def call(self, tool: str, arguments: dict) -> dict:
        r = self.request("tools/call", {"name": tool, "arguments": arguments})
        if "result" not in r:
            raise Fail(f"{tool}: {r}")
        return r["result"]


class AgentSession:
    def __init__(self, mcp: McpClient, approvals: Path, transcript):
        self.mcp = mcp
        self.approvals = approvals
        self.transcript = transcript
        self.cursor = 0
        self.events: list[dict] = []

    def call(self, tool: str, args: dict | None = None, *, allow_error: bool = False) -> dict:
        args = args or {}
        if tool in MCP_CARDS:
            with open(self.approvals, "a", encoding="utf-8") as f:
                f.write(f"approve {tool.replace('_', '.', 1)} mcp\n")
        r = self.mcp.call(tool, args)
        self.transcript.write(json.dumps({"tool": tool, "args": args, "error": bool(r.get("isError"))}) + "\n")
        self.transcript.flush()
        if r.get("isError") and not allow_error:
            if "program.compiler_unavailable" in json.dumps(r):
                raise Skip("build has no WGSL compiler library (CALIPER_WGSL_FROM_SOURCE=ON)")
            raise Fail(f"{tool} failed: {json.dumps(r)[:900]}")
        return r.get("structuredContent", {}) if not r.get("isError") else r

    def approve_ui_piece_cmd(self, command_name: str) -> None:
        with open(self.approvals, "a", encoding="utf-8") as f:
            f.write(f"approve {command_name} agent\n")

    def pace(self, seconds: float = 0.25) -> None:
        b = self.call("events_wait", {"cursor": self.cursor, "timeout_s": seconds})
        self.cursor = b.get("cursor", self.cursor)
        self.events.extend(b.get("events", []))

    def until(self, what: str, pred, limit: float = 90.0):
        end = time.monotonic() + limit
        while True:
            val = pred()
            if val:
                return val
            if time.monotonic() > end:
                raise Fail(f"{what}: timed out after {limit:.0f} s")
            self.pace(0.25)

    def wait_file(self, what: str, path: Path, app: subprocess.Popen, app_log: Path, limit: float = 90.0) -> None:
        end = time.monotonic() + limit
        while not path.exists():
            if app.poll() is not None:
                tail = app_log.read_text(errors="replace")[-1600:] if app_log.exists() else ""
                raise Fail(f"{what}: caliper exited ({app.returncode}) before {path.name}; log:\n{tail}")
            if app_log.exists():
                txt = app_log.read_text(errors="replace")
                if "[ui] stopped:" in txt:
                    tail = txt[-1600:]
                    raise Fail(f"{what}: BlueprintUiDriver stopped with error:\n{tail}")
            if time.monotonic() > end:
                tail = app_log.read_text(errors="replace")[-1600:] if app_log.exists() else ""
                raise Fail(f"{what}: timed out waiting for {path.name}; log:\n{tail}")
            time.sleep(0.05)

    def runs(self) -> dict[str, dict]:
        return {r["id"]: r for r in self.call("run_list", {}).get("runs", [])}

    def run_step(self, run_id: str) -> int:
        return int(self.call("run_state", {"run": run_id}).get("step") or 0)


def check_web_available(require_web: bool) -> bool:
    has_node = bool(shutil.which("node"))
    has_pw = (ROOT / "web" / "node_modules" / "@playwright" / "test").exists()
    views = ROOT / "python" / "caliper" / "_web"
    has_wasm = all((views / f).exists() for f in ("caliper-views-loader.js", "caliper-views.js", "caliper-views.wasm"))
    if has_node and has_pw and has_wasm:
        return True
    if require_web:
        raise Fail(
            f"Caliper Web verification required (--require-web) but missing prerequisites: "
            f"node={has_node}, playwright={has_pw}, wasm_views={has_wasm}"
        )
    return False


def run_web_viewer(url: str, project: str, shot_path: Path) -> dict:
    proc = subprocess.run(
        [
            "node",
            str(HERE / "ui_piece_viewer.mjs"),
            "--web", str(ROOT / "web"),
            "--url", url,
            "--project", project,
            "--pick-digit", "7",
            "--shot", str(shot_path),
        ],
        capture_output=True,
        text=True,
        timeout=240,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    if not lines:
        raise Fail(f"ui_piece_viewer.mjs produced no JSON output (exit {proc.returncode}): {proc.stderr[-1200:]}")
    out = json.loads(lines[-1])
    if out.get("error"):
        raise Fail(f"Caliper Web ({project}) failed: {out['error']}; state={json.dumps(out.get('state'))[:1200]}; console={out.get('console')}")
    return out


def drive(args) -> dict:
    app_exe = args.app or find_built("caliper")
    mcp_exe = args.mcp or find_built("caliper-mcp")
    for label, exe in (("caliper", app_exe), ("caliper-mcp", mcp_exe)):
        if not exe or not Path(exe).is_file():
            raise Skip(f"{label} binary is not built")

    env = {
        k: v for k, v in os.environ.items()
        if k not in (CALIPER_API, CALIPER_AUTOLAUNCH, CALIPER_EXIT_AFTER, CALIPER_INSTRUMENT_PATH)
        and not k.startswith("CALIPER_RUN_")
    }
    env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")

    pre = subprocess.run(
        [args.python, "-c", "import numpy, torch, torchvision, caliper, caliper._netio, caliper._producer"],
        env=env, capture_output=True, text=True,
    )
    if pre.returncode != 0:
        raise Skip(f"Python runtime module missing: {pre.stderr.strip()[:300]}")

    gpu = subprocess.run(
        [args.python, "-c", "import torch; raise SystemExit(0 if torch.backends.mps.is_available() else 3)"],
        env=env, capture_output=True, text=True,
    )
    if gpu.returncode != 0:
        raise Skip("this machine has no Metal device for torch")

    data_dir = Path(args.data_dir).expanduser().resolve()
    if not (data_dir / "MNIST" / "raw").exists():
        raise Skip(f"cached MNIST dataset not found under {data_dir}")

    web_ready = check_web_available(args.require_web)

    work = Path(args.work).resolve()
    if work.exists():
        shutil.rmtree(work)
    (work / "data").mkdir(parents=True)
    (work / "user").mkdir()
    ws = work / "workspace"
    ws.mkdir()
    gates = work / "gates"
    gates.mkdir()
    ui_shots = work / "ui-shots"
    ui_shots.mkdir()
    capture_dir = Path(args.capture_dir).resolve()
    capture_dir.mkdir(parents=True, exist_ok=True)

    # Copy canonical mnist.py unmodified into workspace.
    (ws / "mnist.py").write_bytes(TRAIN_SCRIPT.read_bytes())

    g_ready = gates / "01_ready"
    g_pause_card = gates / "02_pause_card"
    g_pause_done = gates / "03_pause_done"
    g_step_card = gates / "04_step_card"
    g_step_done = gates / "05_step_done"
    g_lr_card = gates / "06_lr_card"
    g_lr_done = gates / "07_lr_done"
    g_pick_done = gates / "08_pick_done"
    g_resume_go = gates / "09_resume_go"
    g_resume_card = gates / "10_resume_card"
    g_all_done = gates / "11_all_done"

    ui_script = "; ".join([
        "patience 120",
        f"wait-file {g_ready}",
        "page blueprint",
        "wait 10",
        "leave",
        "click ui:mnist_ctrl:Pause",
        "cards 1",
        "wait 4",
        "shot app_review_card",
        f"touch {g_pause_card}",
        f"wait-file {g_pause_done}",
        "wait 6",
        "click ui:mnist_ctrl:Step",
        "cards 1",
        f"touch {g_step_card}",
        f"wait-file {g_step_done}",
        "wait 6",
        "click ui:mnist_ctrl:LR_0.25",
        "wait 4",
        "click ui:mnist_ctrl:Apply_LR",
        "cards 1",
        f"touch {g_lr_card}",
        f"wait-file {g_lr_done}",
        "wait 6",
        "click ui:mnist_ctrl:Pick_Digit_3",
        "wait 6",
        "leave",
        f"touch {g_pick_done}",
        f"wait-file {g_resume_go}",
        "wait 8",
        "shot app_instrument",
        "click ui:mnist_ctrl:Resume",
        "cards 1",
        f"touch {g_resume_card}",
        f"wait-file {g_all_done}",
    ])

    approvals = work / "approvals.txt"
    approvals.write_text("", encoding="utf-8")
    app_log = work / "app.log"

    app_env = dict(env)
    app_env.update({
        CALIPER_AGENT_OFFLINE: "1",
        CALIPER_HIDDEN: "1",
        CALIPER_DATA_DIR: str(work / "data"),
        CALIPER_USER_INSTRUMENTS_DIR: str(work / "user"),
        CALIPER_WINDOW_SIZE: "1280x800",
        CALIPER_WORKSPACE: str(ws),
        CALIPER_RUN_PYTHON: args.python,
        CALIPER_MNIST_DATA_DIR: str(data_dir),
        CALIPER_TEST_APPROVALS: str(approvals),
        CALIPER_TEST_BLUEPRINT_UI: ui_script,
        CALIPER_TEST_BLUEPRINT_UI_SHOTS: str(ui_shots),
    })

    procs: list[subprocess.Popen] = []
    pids: set[int] = set()
    transcript = open(work / "transcript.jsonl", "w", encoding="utf-8")
    alog_fh = open(app_log, "w", encoding="utf-8")
    try:
        app = subprocess.Popen(
            [app_exe, "--hidden", "--api", "--api-port", "0"],
            env=app_env, stdout=alog_fh, stderr=subprocess.STDOUT, text=True,
        )
        procs.append(app)

        api_file = work / "data" / "api.json"
        deadline = time.monotonic() + 90.0
        while not api_file.exists():
            if app.poll() is not None:
                alog_fh.flush()
                log_txt = app_log.read_text(errors="replace")
                if "no Metal device" in log_txt or "renderer could not start" in log_txt:
                    raise Skip("this machine has no Metal device")
                raise Fail(f"caliper exited early ({app.returncode}):\n{log_txt[-1200:]}")
            if time.monotonic() > deadline:
                raise Fail("caliper wrote no api.json within 90 s")
            time.sleep(0.05)

        mcp = McpClient([mcp_exe, "--api-file", str(api_file)], env)
        procs.append(mcp.p)
        mcp.request("server/discover", {})
        s = AgentSession(mcp, approvals, transcript)

        # 1. Start canonical mnist.py via caliper-mcp and build the UI piece instrument.
        s.call("blueprint_new", {"title": "MNIST Training Control"})
        started = s.call("run_start", {
            "script": "mnist.py",
            "args": [
                "--epochs", "14",
                "--probe-every", "1",
                "--probe-size", "512",
                "--seed", "1",
                "--pace", "0.025",
                "--print-lr",
                "--log-every", "1",
                "--data-dir", str(data_dir),
            ],
        })
        run_id = started["run"]["id"]
        s.until(
            "MNIST run running and attached",
            lambda: (lambda r: r and r["state"] == "running" and r.get("attached"))(s.runs().get(run_id)),
            120.0,
        )
        pids.update(pids_of(ws / "mnist.py"))

        s.until(
            "live:loss in catalog",
            lambda: not s.call("catalog_describe", {"id": "live:loss"}, allow_error=True).get("isError"),
            90.0,
        )

        # Check and publish both UI pieces strictly through caliper-mcp.
        ctrl_piece = {
            "name": "mnist_training_control",
            "description": "Training controls, live loss plot, per-class bars/table, and linked digit pick.",
            "ui": {"frame_ms": 8.0},
            "files": {"ui": TRAINING_CONTROL_UI_LUAU},
        }
        detail_piece = {
            "name": "mnist_digit_detail",
            "description": "Linked digit canvas badge, recall bar, and predicted class breakdown.",
            "ui": {"frame_ms": 8.0},
            "files": {"ui": DIGIT_DETAIL_UI_LUAU},
        }
        for piece_def in (ctrl_piece, detail_piece):
            chk = s.call("piece_check", {"piece": piece_def})
            if not chk.get("ok", True):
                raise Fail(f"piece_check refused {piece_def['name']}: {chk}")
            s.call("piece_update", {"piece": piece_def})

        # State variables and GPU confusion-counts tensor program over probe.logits & probe.labels.
        s.call("state_create", {
            "id": "target_lr", "type": "number", "default": 1.0, "min": 0.005, "max": 2.0, "title": "Target LR",
        })
        s.call("state_create", {
            "id": "selected_digit", "type": "integer", "default": 0, "min": 0, "max": 9, "title": "Selected Digit",
        })
        s.call("program_create", {
            "id": "confusion_counts",
            "title": "Per-Class Confusion Counts",
            "wgsl": CONFUSION_COUNTS_WGSL,
            "inputs": [
                {"var": "logits", "source": "live:probe.logits"},
                {"var": "labels", "source": "live:probe.labels"},
            ],
            "output": {"kind": "tensor", "shape": [10, 10]},
        })
        s.call("panel_create", {
            "id": "digit_samples",
            "primitive": "scene",
            "title": "Probe Digits (Linked Selection)",
            "bind": {"scene": "live:model"},
            "options": {"exclude": ["**"]},
        })

        # Wait for GPU confusion tensor to compile and appear in catalog.
        s.until(
            "live:program.confusion_counts in catalog",
            lambda: not s.call("catalog_describe", {"id": "live:program.confusion_counts"}, allow_error=True).get("isError"),
            90.0,
        )

        s.call("source_add", {"id": "loss_raw", "catalog": "live:loss", "history": 2048})
        s.call("source_add", {"id": "loss_win", "from": "loss_raw", "transform": [{"op": "window", "steps": 2048}]})
        s.call("source_add", {"id": "confusion_src", "catalog": "live:program.confusion_counts"})

        # Create primary UI piece panel (exercising widened custom bind slots + options.select) and companion UI panel.
        s.call("panel_create", {
            "id": "mnist_ctrl",
            "primitive": "ui",
            "title": "MNIST Training Control (UI Piece)",
            "bind": {
                "loss": "loss_win",
                "confusion": "confusion_src",
            },
            "options": {
                "select": {"state": "selected_digit", "field": "index"},
            },
        })
        s.call("panel_create", {
            "id": "digit_detail",
            "primitive": "ui",
            "title": "Selected Digit Confusion Breakdown",
            "bind": {
                "confusion": "confusion_src",
            },
        })

        s.call("program_create", {
            "id": "mnist_ctrl_prog",
            "title": "MNIST Training Control",
            "piece": {"name": "mnist_training_control", "version": 1, "from": "workspace"},
            "panel": "mnist_ctrl",
        })
        s.call("program_create", {
            "id": "digit_samples_grid",
            "title": "Probe Digits Grid",
            "piece": {"name": "image_grid", "version": 1, "from": "library"},
            "panel": "digit_samples",
            "bind": {
                "images": "live:probe.images",
                "targets": "live:probe.labels",
                "logits": "live:probe.logits",
            },
            "params": {
                "only_errors": 0,
                "page": {"selection": "mnist_ctrl", "field": "index", "default": 0},
                "cols": 4,
                "rows": 4,
                "scale": 1.0,
            },
        })
        s.call("panel_patch", {
            "id": "digit_samples",
            "patch": {"bind": {"scene": None}, "options": {"exclude": None}},
        })
        s.call("program_create", {
            "id": "digit_detail_prog",
            "title": "Selected Digit Breakdown",
            "piece": {"name": "mnist_digit_detail", "version": 1, "from": "workspace"},
            "panel": "digit_detail",
        })

        s.call("layout_set", {
            "layout": {
                "root": "root",
                "nodes": [
                    {"id": "root", "split": "horizontal", "children": ["mnist_ctrl", "right_col"], "ratio": 0.58},
                    {"id": "right_col", "split": "vertical", "children": ["digit_samples", "digit_detail"], "ratio": 0.48},
                ],
            },
        })

        # Wait for GPU grid compilation and ~30 training steps so loss curve and probe accuracies are populated.
        s.until("training reaches step 30", lambda: s.run_step(run_id) >= 30, 120.0)
        s.call("instrument_save", {"id": "mnist_ui_control", "overwrite": True})

        # 2. Release BlueprintUiDriver in hidden Caliper App to test Pause, Step, LR, Pick, and Resume!
        g_ready.write_text("ok\n", encoding="utf-8")

        # 2a. Pause via cmd.run -> review card -> approve -> paused
        s.wait_file("Pause review card shown", g_pause_card, app, app_log)
        review_shot_src = ui_shots / "app_review_card.png"
        if not review_shot_src.is_file():
            raise Fail("app_review_card.png was not written when Pause review card was shown")
        s.approve_ui_piece_cmd("run.pause")
        s.until("MNIST run paused via UI piece cmd.run", lambda: s.runs()[run_id]["state"] == "paused", 60.0)
        paused_step = s.run_step(run_id)
        g_pause_done.write_text("ok\n", encoding="utf-8")

        # 2b. Step via cmd.run -> review card -> approve -> +1 step and paused
        s.wait_file("Step review card shown", g_step_card, app, app_log)
        s.approve_ui_piece_cmd("run.pause")
        s.until(
            f"MNIST run stepped past {paused_step} and paused",
            lambda: s.run_step(run_id) >= paused_step + 1 and s.runs()[run_id]["state"] == "paused",
            60.0,
        )
        stepped_step = s.run_step(run_id)
        g_step_done.write_text("ok\n", encoding="utf-8")

        # 2c. Learning-rate preset (0.25) + Apply LR via cmd.run -> review card -> approve
        s.wait_file("Apply LR review card shown", g_lr_card, app, app_log)
        s.approve_ui_piece_cmd("run.set_param")
        # Advance 1 step via MCP so mnist.py applies the pending lr=0.25 at checkpoint and logs "lr 0.25 step ...".
        s.call("run_pause", {"op": "step", "count": 1, "run": run_id})
        s.until(
            "MNIST run applied lr=0.25",
            lambda: any(
                re.search(r"\blr 0\.25\b", ln.get("text", "") if isinstance(ln, dict) else str(ln))
                for ln in s.call("run_logs", {"run": run_id}).get("lines", [])
            ),
            60.0,
        )
        g_lr_done.write_text("ok\n", encoding="utf-8")

        # 2d. Digit 3 pick via picks.select -> verify selection_get, state_get, step 1 so GPU grid syncs to page 3, and capture app_instrument
        s.wait_file("Pick Digit 3 clicked", g_pick_done, app, app_log)
        sel = s.call("selection_get", {"panel": "mnist_ctrl"}).get("fields") or {}
        if sel.get("index") != 3:
            raise Fail(f"expected selection_get(mnist_ctrl).index == 3 after Pick Digit 3, got: {sel}")
        states_list = s.call("state_get", {"ids": ["selected_digit"]}).get("states") or []
        st_digit = states_list[0].get("value") if states_list else None
        if st_digit != 3:
            raise Fail(f"expected state selected_digit == 3 via options.select, got: {states_list}")
        detail_pd = s.call("panel_data", {"panel": "digit_detail"})
        if ((detail_pd.get("data") or {}).get("states") or {}).get("selected_digit") != 3:
            raise Fail(f"companion panel digit_detail did not observe selected_digit == 3: {detail_pd}")

        # Step 2 steps so image_grid@1 derive pass runs with page=3 from {selection="mnist_ctrl", field="index"}.
        sync_target = s.run_step(run_id) + 2
        s.call("run_pause", {"op": "step", "count": 2, "run": run_id})
        s.until(
            "image_grid synced with page=3",
            lambda: s.run_step(run_id) >= sync_target and s.runs()[run_id]["state"] == "paused",
            60.0,
        )

        # 2e. Capture app_instrument and click Resume via cmd.run -> review card -> approve -> running & advancing
        resume_base_step = s.run_step(run_id)
        g_resume_go.write_text("ok\n", encoding="utf-8")
        s.wait_file("Resume review card shown", g_resume_card, app, app_log)
        app_shot_src = ui_shots / "app_instrument.png"
        if not app_shot_src.is_file():
            raise Fail("app_instrument.png was not written")
        s.approve_ui_piece_cmd("run.pause")
        s.until(
            f"MNIST run resumed and advanced past {resume_base_step + 3}",
            lambda: s.runs()[run_id]["state"] == "running" and s.run_step(run_id) >= resume_base_step + 3,
            60.0,
        )

        # Pause cleanly and re-save so Caliper Web views steady live tensors & series.
        s.call("run_pause", {"op": "pause", "run": run_id})
        s.until("MNIST run paused for Web verification", lambda: s.runs()[run_id]["state"] == "paused", 60.0)
        s.call("instrument_save", {"id": "mnist_ui_control", "overwrite": True})
        g_all_done.write_text("ok\n", encoding="utf-8")

        # Copy and validate Caliper App screenshots.
        app_shot_dst = capture_dir / "mnist_ui_piece_app.png"
        review_shot_dst = capture_dir / "mnist_ui_piece_app_review_card.png"
        shutil.copy2(app_shot_src, app_shot_dst)
        shutil.copy2(review_shot_src, review_shot_dst)
        app_w, app_h, app_cols = inspect_png(app_shot_dst)
        rev_w, rev_h, rev_cols = inspect_png(review_shot_dst)
        if app_w < 1280 or app_h < 800 or app_cols < 4:
            raise Fail(f"invalid app screenshot {app_shot_dst.name}: {app_w}x{app_h}, colors={app_cols}")
        if rev_w < 1280 or rev_h < 800 or rev_cols < 4:
            raise Fail(f"invalid review card screenshot {review_shot_dst.name}: {rev_w}x{rev_h}, colors={rev_cols}")

        # Verify journal records UI piece cmd.run origin/approvals cleanly.
        alog_fh.flush()
        log_txt = app_log.read_text(errors="replace")
        if "[approval]" not in log_txt or "run.pause (agent) approved" not in log_txt or "run.set_param (agent) approved" not in log_txt:
            raise Fail(f"app log missing expected UI piece cmd.run approval records:\n{log_txt[-1500:]}")

        summary: dict = {
            "run_id": run_id,
            "paused_step": paused_step,
            "stepped_step": stepped_step,
            "final_step": s.run_step(run_id),
            "app_pick_digit": sel.get("index"),
            "app_screenshot": str(app_shot_dst),
            "app_review_card_screenshot": str(review_shot_dst),
            "web_ran": web_ready,
        }

        # 3. Verify in Caliper Web (headless Chromium) when browser + WASM views are present.
        if web_ready:
            api_info = json.loads(api_file.read_text(encoding="utf-8"))
            viewer_url = api_info["blueprint_url"] + "&instrument=mnist_ui_control"
            web_results = {}
            for idx_p, project in enumerate(p.strip() for p in args.projects.split(",") if p.strip()):
                web_shot = (
                    capture_dir / "mnist_ui_piece_web.png"
                    if idx_p == 0
                    else capture_dir / f"mnist_ui_piece_web_{project}.png"
                )
                wres = run_web_viewer(viewer_url, project, web_shot)
                if wres.get("writeCommands"):
                    raise Fail(f"Caliper Web ({project}) sent unexpected write commands: {wres['writeCommands']}")
                if (wres.get("commandsQueued") or 0) != 0:
                    raise Fail(f"Caliper Web ({project}) queued outbound cmd.run commands: {wres}")
                if (wres.get("afterPick") or {}).get("index") != 7 or wres.get("selectedDigitState") != 7:
                    raise Fail(f"Caliper Web ({project}) local Pick Digit 7 did not link across panels: {wres}")
                ui_pixels = (wres.get("counts") or {}).get("uiNonBg") or {}
                scene_pixels = (wres.get("counts") or {}).get("sceneCounts") or {}
                if (ui_pixels.get("mnist_ctrl") or 0) < 1000 or (ui_pixels.get("digit_detail") or 0) < 500:
                    raise Fail(f"Caliper Web ({project}) UI piece canvases drew too few pixels: {ui_pixels}")
                if (scene_pixels.get("digit_samples") or 0) < 400:
                    raise Fail(f"Caliper Web ({project}) linked scene panel drew too few pixels: {scene_pixels}")
                web_w, web_h, web_cols = inspect_png(web_shot)
                if web_w < 1280 or web_h < 800 or web_cols < 4:
                    raise Fail(f"invalid web screenshot {web_shot.name}: {web_w}x{web_h}, colors={web_cols}")
                web_results[project] = {
                    "shot": str(web_shot),
                    "afterPick": wres.get("afterPick"),
                    "selectedDigitState": wres.get("selectedDigitState"),
                    "ctrlStats": wres.get("ctrlStats"),
                    "detailStats": wres.get("detailStats"),
                    "counts": wres.get("counts"),
                }
            summary["web"] = web_results

        s.call("run_stop", {"run": run_id})
        s.until("MNIST run stopped", lambda: s.runs()[run_id]["state"] in ("stopped", "exited", "finished"), 60.0)
        return summary
    finally:
        transcript.close()
        for p in reversed(procs):
            try:
                if p.stdin:
                    p.stdin.close()
            except OSError:
                pass
            stop_proc(p)
        alog_fh.close()
        left = [pid for pid in sorted(pids) if alive(pid)]
        if left and sys.exc_info()[0] is None:
            for pid in left:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            raise Fail(f"child training processes left behind: {left}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Agent-built MNIST training-control UI piece acceptance demo.")
    ap.add_argument("capture_dir", nargs="?", default="mnist-ui-piece-captures")
    ap.add_argument("--app", default=None)
    ap.add_argument("--mcp", default=None)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--work", default="mnist-ui-piece-work")
    ap.add_argument("--projects", default="swiftshader")
    ap.add_argument("--require-web", action="store_true")
    ap.add_argument("--limit-s", type=int, default=300)
    ap.add_argument("--ctest", action="store_true")
    args = ap.parse_args(argv)

    try:
        summary = drive(args)
    except Skip as exc:
        print(f"caliper_mnist_ui_piece_acceptance skipped: {exc}", flush=True)
        return 77 if args.ctest else 2
    except Fail as exc:
        print(f"caliper_mnist_ui_piece_acceptance FAILED: {exc}", file=sys.stderr, flush=True)
        return 1

    print(json.dumps(summary, indent=2), flush=True)
    print("caliper_mnist_ui_piece_acceptance passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
