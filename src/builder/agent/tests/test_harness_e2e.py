"""End to end through the real C++ ACP client.

`caliper-acp-harness` (the acp module's headless tool, which drives
`caliper_builder::acp::AcpClient`) runs the sidecar as its agent, with a fake
key passed by `--env` and the scripted Claude API transport, against a fake
Caliper API. The test reads the harness's transcript. ctest passes the
harness's path in CALIPER_ACP_HARNESS; without it the test is skipped.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import (COMMAND_TABLE, FAKE_KEY, FAKE_TOKEN, PYTHON_DIR, FakeCaliper, message, read_requests, text,
                      thinking, tool_use, write_script)
from caliper._env_gen import (
    CALIPER_ACP_HARNESS,
    CALIPER_AGENT_OFFLINE,
    CALIPER_AGENT_TEST_SCRIPT,
)

HARNESS = os.environ.get(CALIPER_ACP_HARNESS, "")


@pytest.mark.skipif(not HARNESS or not Path(HARNESS).is_file(),
                    reason=f"{CALIPER_ACP_HARNESS} does not name a built caliper-acp-harness")
def test_a_turn_through_the_cpp_client(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    fake = FakeCaliper(tmp_path)
    steps = [
        message(thinking("Start with the catalog."), text("I will look at the catalog first."),
                tool_use("toolu_list", "catalog_list", {"kind": "table"}), stop="tool_use",
                usage={"input_tokens": 30, "output_tokens": 10, "cache_creation_input_tokens": 9000}),
        message(text("Adding the panel and saving."),
                tool_use("toolu_panel", "panel_create", {"id": "loss", "primitive": "series",
                                                         "bind": {"y": "metrics.loss"}}),
                tool_use("toolu_save", "instrument_save", {"id": "demo"}), stop="tool_use",
                usage={"input_tokens": 20, "output_tokens": 15, "cache_read_input_tokens": 9000}),
        message(tool_use("toolu_capture", "capture_frame", {}), stop="tool_use"),
        message(text("The loss panel is in the blueprint and the instrument is saved.")),
    ]
    # The anthropic route: the real Anthropic model behind the stubbed transport.
    script, record = write_script(tmp_path, steps, route="anthropic")
    agent = " ".join(shlex.quote(a) for a in [sys.executable, "-P", "-m", "caliper.agent",
                                               "--command-table", str(COMMAND_TABLE), "--api-file", str(fake.api_file)])
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
    env["PYTHONPATH"] = str(PYTHON_DIR)
    env[CALIPER_AGENT_OFFLINE] = "1"
    try:
        proc = subprocess.run(
            [HARNESS, "--agent", agent, "--cwd", str(workspace),
             "--env", f"ANTHROPIC_API_KEY={FAKE_KEY}", "--env", f"{CALIPER_AGENT_TEST_SCRIPT}={script}",
             "--env", "PYTHONPATH", "--env", CALIPER_AGENT_OFFLINE, "--prompt", "Plot the loss and save the instrument.",
             "--permission", "allow", "--timeout", "90"],
            capture_output=True, text=True, env=env, timeout=120)
    finally:
        fake.close()

    assert FAKE_KEY not in proc.stdout and FAKE_KEY not in proc.stderr
    assert FAKE_TOKEN not in proc.stdout and FAKE_TOKEN not in proc.stderr
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    by_type: dict[str, list[dict]] = {}
    for line in lines:
        by_type.setdefault(line["type"], []).append(line)

    assert by_type["harness"][0]["env_names"] == ["ANTHROPIC_API_KEY", CALIPER_AGENT_TEST_SCRIPT, "PYTHONPATH",
                                                  CALIPER_AGENT_OFFLINE]
    init = by_type["initialized"][0]
    assert init["protocol_version"] == 1 and init["agent"]["name"] == "caliper-agent"
    assert by_type["session"][0]["session_id"].startswith("byok-")
    assert any(t["text"] == "Start with the catalog." for t in by_type["agent_thought_chunk"])
    said = "".join(m["text"] for m in by_type["agent_message_chunk"])
    assert said.startswith("I will look at the catalog first.")
    assert said.endswith("The loss panel is in the blueprint and the instrument is saved.")

    started = [t["tool_call"]["id"] for t in by_type["tool_call"]]
    assert started == ["toolu_list", "toolu_panel", "toolu_save", "toolu_capture"]
    final = {}
    for update in by_type["tool_call_update"]:
        call = update["tool_call"]
        if call.get("status") in ("completed", "failed"):
            final[call["id"]] = call
    assert {k: v["status"] for k, v in final.items()} == {
        "toolu_list": "completed", "toolu_panel": "completed", "toolu_save": "completed",
        "toolu_capture": "completed"}
    panel_diff = [c for c in final["toolu_panel"]["content"] if c["type"] == "diff"]
    assert panel_diff and panel_diff[0]["path"] == str(workspace / "instruments/demo/demo.blueprint.toml")
    assert 'id = "loss"' in panel_diff[0]["new_text"]
    assert any(c.get("content_type") == "image" for c in final["toolu_capture"]["content"])

    asked = [p["tool_call"]["id"] for p in by_type["permission_request"]]
    assert asked == ["toolu_panel", "toolu_save"]
    # The panel's permission request shows the change before it is made.
    preview = [c for c in by_type["permission_request"][0]["tool_call"]["content"] if c["type"] == "diff"]
    assert preview and preview[0]["new_text"] == panel_diff[0]["new_text"]
    assert all(a["option_kind"] == "allow_once" for a in by_type["permission_answer"])

    result = by_type["result"][0]
    assert result["ok"] is True and result["stop_reason"] == "end_turn"

    commands = [(c["path"], c["origin"], bool((c["args"] or {}).get("dry_run"))) for c in fake.calls
                if c["path"].startswith("/v0/commands/")
                and c["path"] not in ("/v0/commands/blueprint.get", "/v0/commands/review.status")]
    assert commands == [("/v0/commands/catalog.list", "agent", False), ("/v0/commands/panel.create", "agent", True),
                        ("/v0/commands/panel.create", "agent", False), ("/v0/commands/instrument.save", "agent", False)]
    assert fake.calls[-1]["path"] == "/v0/capture.png"

    requests = read_requests(record)
    assert len(requests) == 4 and {r["host"] for r in requests} == {"api.anthropic.com"}
    assert all(r["has_credential"] for r in requests)
    assert FAKE_KEY not in record.read_text()


@pytest.mark.skipif(not HARNESS or not Path(HARNESS).is_file(),
                    reason=f"{CALIPER_ACP_HARNESS} does not name a built caliper-acp-harness")
def test_agent_builds_mnist_dashboard_instrument(tmp_path):
    """Agent builds the MNIST dashboard UI piece instrument (cf. tests/fixtures/mnist_dashboard/)."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    fake = FakeCaliper(tmp_path)
    fake.handlers["piece.check"] = lambda _a: {"ok": True, "result": {"ok": True, "hash": "sha256:" + "a" * 64, "errors": []}}
    fake.handlers["piece.update"] = lambda _a: {"ok": True, "result": {"name": "mnist_training_control", "version": 1,
                                                                       "path": "pieces/mnist_training_control/1",
                                                                       "hash": "sha256:" + "a" * 64}}
    fake.handlers["program.create"] = lambda a: fake._edit(
        a, fake.blueprint_text + f'\n[[program]]\nid = "{a["id"]}"\npanel = "{a["panel"]}"\n', {"id": a["id"]}
    )

    ui_luau = (
        "--!strict\n"
        "local function draw(_ctx: UiContext): ()\n"
        "    local lr, changed = ui.slider(\"LR\", 1.0, 0.01, 2.0, { logarithmic = true })\n"
        "    if changed then cmd.run(\"run.set_param\", { name = \"lr\", value = lr }) end\n"
        "    if ui.button(\"Pause\") then cmd.run(\"run.pause\", { op = \"pause\" }) end\n"
        "    if ui.button(\"Step\") then cmd.run(\"run.pause\", { op = \"step\", count = 1 }) end\n"
        "    if ui.button(\"Resume\") then cmd.run(\"run.pause\", { op = \"resume\" }) end\n"
        "    local loss = sources.series(\"loss\")\n"
        "    if loss ~= nil and plot.begin(\"Loss\") then plot.line(\"loss\", loss.x, loss.y); plot.finish() end\n"
        "    local cm = sources.tensor(\"confusion\")\n"
        "    if cm ~= nil and plot.begin(\"Confusion Matrix\") then\n"
        "        plot.heatmap(\"cm\", cm, { colormap = \"magma\", x_min = 0, x_max = 10, y_min = 0, y_max = 10 })\n"
        "        if plot.hovered() then\n"
        "            local mx, my = plot.mouse_pos()\n"
        "            ui.tooltip(string.format(\"Hover %.0f, %.0f\", mx, my))\n"
        "        end\n"
        "        local clicked, px, py = plot.clicked()\n"
        "        if clicked and px >= 0 and px < 10 and py >= 0 and py < 10 then\n"
        "            picks.select({ row = 9 - math.floor(py), column = math.floor(px), index = 9 - math.floor(py) })\n"
        "        end\n"
        "        plot.finish()\n"
        "    end\n"
        "end\n"
        "return { draw = draw }\n"
    )
    piece_def = {
        "name": "mnist_training_control",
        "description": "MNIST training control UI piece",
        "ui": {"frame_ms": 8.0},
        "files": {"ui": ui_luau},
    }
    steps = [
        message(
            text("Checking and saving the MNIST UI piece."),
            tool_use("toolu_chk", "piece_check", {"piece": piece_def}),
            tool_use("toolu_upd", "piece_update", {"piece": piece_def}),
            stop="tool_use",
        ),
        message(
            text("Creating the UI panel with custom bind slots and attaching the piece."),
            tool_use("toolu_panel", "panel_create", {
                "id": "mnist_ctrl",
                "primitive": "ui",
                "title": "MNIST Training Control",
                "bind": {"loss": "loss_win", "logits": "logits", "labels": "labels"},
                "options": {"select": {"state": "selected_digit", "field": "index"}},
            }),
            tool_use("toolu_prog", "program_create", {
                "id": "mnist_ctrl_prog",
                "piece": {"name": "mnist_training_control", "version": 1, "from": "workspace"},
                "panel": "mnist_ctrl",
            }),
            tool_use("toolu_save", "instrument_save", {"id": "mnist_ui_control"}),
            stop="tool_use",
        ),
        message(text("Built and saved the MNIST training-control UI piece instrument.")),
    ]
    script, _ = write_script(tmp_path, steps, route="anthropic")
    agent = " ".join(shlex.quote(a) for a in [sys.executable, "-P", "-m", "caliper.agent",
                                               "--command-table", str(COMMAND_TABLE), "--api-file", str(fake.api_file)])
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
    env["PYTHONPATH"] = str(PYTHON_DIR)
    env[CALIPER_AGENT_OFFLINE] = "1"
    try:
        proc = subprocess.run(
            [HARNESS, "--agent", agent, "--cwd", str(workspace),
             "--env", f"ANTHROPIC_API_KEY={FAKE_KEY}", "--env", f"{CALIPER_AGENT_TEST_SCRIPT}={script}",
             "--env", "PYTHONPATH", "--env", CALIPER_AGENT_OFFLINE,
             "--prompt", "Build the MNIST training-control UI piece instrument and save it.",
             "--permission", "allow", "--timeout", "90"],
            capture_output=True, text=True, env=env, timeout=120)
    finally:
        fake.close()

    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    final = {
        u["tool_call"]["id"]: u["tool_call"]["status"]
        for u in lines if u["type"] == "tool_call_update" and u["tool_call"].get("status") in ("completed", "failed")
    }
    assert final == {
        "toolu_chk": "completed",
        "toolu_upd": "completed",
        "toolu_panel": "completed",
        "toolu_prog": "completed",
        "toolu_save": "completed",
    }
    panel_calls = fake.commands("panel.create", dry=False)
    assert len(panel_calls) == 1
    assert panel_calls[0]["args"]["primitive"] == "ui"
    assert panel_calls[0]["args"]["bind"] == {"loss": "loss_win", "logits": "logits", "labels": "labels"}

