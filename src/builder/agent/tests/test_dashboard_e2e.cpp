// The BYOK agent on the real command layer, end to end and headless:
// caliper-acp-harness (the real C++ ACP client) drives the caliper-agent
// sidecar, whose tools call a running caliper-builder-host over a fresh
// workspace that holds a Parquet and a safetensors file. The model is scripted
// through Pydantic AI's FunctionModel (the sidecar's test switch, route
// "function"), with a fake key: its conversation imports
// the files, runs their loaders, builds the three-panel dashboard of the blueprint
// fixture dashboard.blueprint.toml source by source and panel by panel, sets the
// layout and saves the instrument. The stand-in host reviews the agent's blueprint
// edits and holds its destructive commands, as the app does, and approves
// each one; the sidecar reads review.status and so sends no permission request
// of its own. The test checks the host's approvals (each blueprint edit approved
// once, with its diff), the transcript (no permission request, each edit
// completed with its diff), the saved blueprint on disk against the fixture, and
// the journal.
//
// It needs CALIPER_BUILDER_TEST_PYTHON, an interpreter with the sidecar's
// dependencies; without it the test says it is skipped.
#include <caliper_builder/acp/subprocess.h>
#include <caliper_builder/commands/journal.h>
#include <caliper_builder/session/blueprint_edit.h>
#include <caliper_builder/blueprint/format.h>

#include <doctest/doctest.h>

#include <chrono>
#include <cstdio>
#include <map>
#include <thread>

#include "../../session/tests/helpers.h"
#include "../../session/tests/parquet_writer.h"

using namespace caliper_builder;
using namespace session_test;
using nlohmann::json;

namespace {

const char* const kFakeKey = "sk-ant-api03-TESTONLY-e2e-0123456789abcdefABCDEF-fakeAA";

json text_block(const std::string& t) { return {{"type", "text"}, {"text", t}}; }

json tool(const std::string& id, const std::string& name, const json& input) {
    return {{"type", "tool_use"}, {"id", id}, {"name", name}, {"input", input}};
}

json step(json::array_t content, const std::string& stop, int cache_read) {
    return {{"message",
             {{"content", json(std::move(content))},
              {"stop_reason", stop},
              {"usage", {{"input_tokens", 40}, {"output_tokens", 20}, {"cache_read_input_tokens", cache_read},
                         {"cache_creation_input_tokens", cache_read ? 50 : 9000}}}}}};
}

std::string tool_name(const std::string& command) {
    std::string n = command;
    n[n.find('.')] = '_';
    return n;
}

}  // namespace

#ifndef _WIN32

TEST_CASE("the BYOK agent builds the dashboard through caliper-builder-host") {
    const std::string python = CALIPER_BUILDER_TEST_PYTHON;
    if (python.empty()) {
        std::printf("builder_agent_e2e skipped: set CALIPER_BUILDER_TEST_PYTHON to a Python with pydantic-ai\n");
        std::fflush(stdout);
        return;
    }
    const std::string root = fresh_dir("byok-dashboard");
    const std::string ws = root + "/workspace";
    write_parquet(ws + "/data/run42_metrics.parquet",
                  "SELECT range AS step, 1.0 / CAST(range + 1 AS DOUBLE) AS loss, CAST(range AS DOUBLE) / 10 AS accuracy "
                  "FROM range(10)");
    std::vector<float> w(96);
    for (int i = 0; i < 96; ++i) w[i] = static_cast<float>(i);
    write_safetensors_f32(ws + "/data/attn.safetensors", "weights", {2, 3, 4, 4}, w);
    const blueprint::Blueprint dashboard = parse_fixture("dashboard.blueprint.toml");
    const std::string canonical = blueprint::to_toml(dashboard);

    // The scripted conversation: the tool calls a model would make.
    std::map<std::string, std::string> command_of;  // tool call id -> command
    int next = 1;
    auto call = [&](const std::string& command, const json& input) {
        const std::string id = "toolu_" + std::to_string(next++);
        command_of[id] = command;
        return tool(id, tool_name(command), input);
    };
    json steps = json::array();
    steps.push_back(step({{{"type", "thinking"}, {"thinking", "Import the files first."}, {"signature", "sig-1"}},
                          text_block("I will import the two files and run their loaders."),
                          call("data.import", {{"paths", {"data/run42_metrics.parquet", "data/attn.safetensors"}},
                                               {"run", false}})},
                         "tool_use", 0));
    steps.push_back(step({call("loader.run", {{"id", "run42_metrics"}}), call("loader.run", {{"id", "attn"}})},
                         "tool_use", 9000));
    json instrument = json::object();
    if (dashboard.instrument.title) instrument["title"] = *dashboard.instrument.title;
    if (dashboard.instrument.description) instrument["description"] = *dashboard.instrument.description;
    steps.push_back(step({text_block("Now the blueprint."), call("blueprint.new", instrument)}, "tool_use", 9000));
    json::array_t sources;
    for (const auto& s : dashboard.sources) sources.push_back(call("source.add", source_command_args(s)));
    steps.push_back(step(std::move(sources), "tool_use", 9000));
    json::array_t panels;
    for (const auto& p : dashboard.panels) panels.push_back(call("panel.create", panel_command_args(p)));
    steps.push_back(step(std::move(panels), "tool_use", 9000));
    REQUIRE(dashboard.layout);
    steps.push_back(step({call("layout.set", {{"layout", layout_to_flat(*dashboard.layout, dashboard)}})},
                         "tool_use", 9000));
    steps.push_back(step({call("instrument.save", {{"id", "run42-dashboard"}})}, "tool_use", 9000));
    steps.push_back(step({text_block("The dashboard is built and saved as run42-dashboard.")}, "end_turn", 9000));
    const std::string script = root + "/script.json";
    const std::string record = root + "/requests.jsonl";
    write_text(script, json{{"steps", steps}, {"record", record}, {"backoff_scale", 0}}.dump());

    // The stand-in for the app's command endpoints, reviewing the agent's
    // blueprint edits as the app does by default. It approves what it holds and
    // prints a line for each approval, which a thread reads.
    acp::SpawnOptions host_options;
    host_options.argv = {CALIPER_BUILDER_HOST_EXE, "--workspace", ws, "--api-dir", root + "/api",
                         "--origin", "agent", "--approve", "allow", "--review", "agent,mcp"};
    Error spawn_error;
    std::unique_ptr<acp::Process> host = acp::Process::spawn(host_options, &spawn_error);
    REQUIRE_MESSAGE(host, spawn_error.message);
    std::string host_out;
    std::thread host_reader([&] {
        char buf[16384];
        for (;;) {
            std::size_t got = 0;
            const acp::IoStatus st = host->read_stdout(buf, sizeof buf, &got, 200);
            if (st == acp::IoStatus::ok) host_out.append(buf, got);
            else if (st != acp::IoStatus::timeout) break;
        }
    });
    const std::string api_file = root + "/api/api.json";
    for (int i = 0; i < 400 && !fs::exists(api_file); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(25));
    REQUIRE(fs::exists(api_file));

    const std::string builder = CALIPER_BUILDER_SOURCE_DIR;
    const std::string python_dir = (fs::path(builder) / ".." / ".." / "python").lexically_normal().string();
    acp::SpawnOptions harness;
    harness.argv = {CALIPER_ACP_HARNESS,
                    "--agent",
                    "'" + python + "' -P -m caliper.agent --command-table '" + builder +
                        "/commands/command_table.json' --api-file '" + api_file + "'",
                    "--cwd", ws,
                    "--env", std::string("ANTHROPIC_API_KEY=") + kFakeKey,
                    "--env", "CALIPER_AGENT_TEST_SCRIPT=" + script,
                    "--env", "PYTHONPATH=" + python_dir,
                    "--env", "PYTHONDONTWRITEBYTECODE=1",
                    "--env", "CALIPER_AGENT_OFFLINE=1",  // no model server off loopback (offline.py)
                    "--prompt", "Build the run 42 dashboard from the files in data, and save it.",
                    "--permission", "allow",
                    "--timeout", "150"};
    harness.env_remove = {"ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "CALIPER_DATA_DIR"};
    acp::RunLimits limits;
    limits.timeout_ms = 180000;
    const acp::RunResult run = acp::run_process(harness, limits);
    REQUIRE_MESSAGE(run.error.ok(), run.error.message);
    const acp::ExitStatus host_status = host->terminate(10000);
    host_reader.join();
    INFO("harness stdout tail: " << run.out.substr(run.out.size() > 6000 ? run.out.size() - 6000 : 0));
    INFO("harness stderr tail: " << run.err.substr(run.err.size() > 3000 ? run.err.size() - 3000 : 0));
    CHECK(run.out.find(kFakeKey) == std::string::npos);
    CHECK(run.err.find(kFakeKey) == std::string::npos);
    REQUIRE(run.status.exited);
    REQUIRE(run.status.code == 0);
    CHECK(host_status.exited);
    CHECK(host_status.code == 0);

    // The transcript.
    std::vector<json> lines;
    std::size_t start = 0;
    while (start < run.out.size()) {
        const std::size_t end = run.out.find('\n', start);
        const std::string line = run.out.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (!line.empty()) lines.push_back(json::parse(line));
        if (end == std::string::npos) break;
        start = end + 1;
    }
    REQUIRE(!lines.empty());
    CHECK(lines.back()["type"] == "result");
    CHECK(lines.back()["ok"] == true);
    CHECK(lines.back()["stop_reason"] == "end_turn");

    std::map<std::string, std::size_t> asked_at, done_at;
    std::map<std::string, json> preview_of, change_of;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const json& l = lines[i];
        const std::string type = l["type"];
        if (type != "permission_request" && type != "tool_call_update") continue;
        const json& tc = l["tool_call"];
        const std::string id = tc["id"];
        json diff;
        for (const auto& c : tc.value("content", json::array()))
            if (c["type"] == "diff") diff = c;
        if (type == "permission_request") {
            asked_at[id] = i;
            preview_of[id] = diff;
        } else if (tc.value("status", "") == "completed") {
            done_at[id] = i;
            change_of[id] = diff;
        } else if (tc.value("status", "") == "failed") {
            FAIL("the tool call " << id << " (" << command_of[id] << ") failed: " << tc.dump());
        }
    }
    CHECK(done_at.size() == command_of.size());

    // No double prompt: the sidecar asked nothing itself, since the host
    // reviews its edits and holds its destructive commands.
    CHECK(asked_at.empty());

    // The host held and approved each blueprint edit once, with its diff, and the
    // two loader runs, in the order the agent sent them; saving a new instrument
    // needs no approval.
    std::vector<json> approvals;
    std::size_t at = 0;
    while (at < host_out.size()) {
        const std::size_t end = host_out.find('\n', at);
        const json j = json::parse(host_out.substr(at, end == std::string::npos ? std::string::npos : end - at),
                                   nullptr, false);
        if (j.is_object() && j.contains("approval")) approvals.push_back(j);
        if (end == std::string::npos) break;
        at = end + 1;
    }
    std::vector<std::string> held;
    for (int n = 1; n < next; ++n) {
        const std::string& command = command_of["toolu_" + std::to_string(n)];
        if (command == "source.add" || command == "panel.create" || command == "layout.set" || command == "loader.run")
            held.push_back(command);
    }
    REQUIRE(approvals.size() == held.size());
    for (std::size_t i = 0; i < approvals.size(); ++i) {
        CAPTURE(i);
        const json& a = approvals[i];
        CHECK(a["name"] == held[i]);
        CHECK(a["origin"] == "agent");
        CHECK(a["decided"] == "allow");
        if (held[i] == "loader.run") {
            CHECK(a["review"].is_null());
        } else {
            REQUIRE(a["review"].is_object());
            const std::string diff = a["review"]["diff"].get<std::string>();
            CHECK(diff.rfind("--- a/", 0) == 0);
            CHECK(diff.find("\n+") != std::string::npos);
            CHECK(a["review"]["warnings"].is_array());
        }
    }

    // Every blueprint edit completed with its diff, and the diffs chain from the
    // blueprint that blueprint.new made to the fixture's canonical text.
    std::string previous;
    int edits = 0;
    for (int n = 1; n < next; ++n) {
        const std::string id = "toolu_" + std::to_string(n);
        const std::string& command = command_of[id];
        CAPTURE(id);
        CAPTURE(command);
        const bool edit = command == "source.add" || command == "panel.create" || command == "layout.set";
        if (!edit) continue;
        ++edits;
        REQUIRE(done_at.count(id));
        const json& change = change_of[id];
        REQUIRE_MESSAGE(change.is_object(), "no diff in the completed call");
        CHECK(change["path"] == ws + "/open.blueprint.toml");
        CHECK(change["new_text"] != change["old_text"]);
        if (!previous.empty()) CHECK(change["old_text"] == previous);
        previous = change["new_text"];
    }
    CHECK(edits == static_cast<int>(dashboard.sources.size() + dashboard.panels.size() + 1));
    CHECK(previous == canonical);

    // The saved instrument on disk is the fixture.
    const std::string saved = read_text(ws + "/instruments/run42-dashboard/run42-dashboard.blueprint.toml");
    CHECK(saved == canonical);
    auto parsed = blueprint::parse_toml(saved);
    REQUIRE(parsed.ok());
    CHECK(parsed.blueprint == dashboard);
    CHECK(fs::exists(ws + "/instruments/run42-dashboard/run42-dashboard.caliper.toml"));

    // The journal: every command from the agent, and no line for a dry run.
    const JournalRead journal = read_journal(ws + "/journal/commands.jsonl");
    std::map<std::string, int> done;
    for (const auto& e : journal.events) {
        CHECK(e.origin == CommandOrigin::agent);
        if (e.event == "do" && e.ok) ++done[e.name];
    }
    CHECK(done["panel.create"] == 3);
    CHECK(done["source.add"] == static_cast<int>(dashboard.sources.size()));
    CHECK(done["layout.set"] == 1);

    // One model request per step, all answered by the scripted FunctionModel,
    // and the key in none of them.
    const std::string requests = read_text(record);
    CHECK(requests.find(kFakeKey) == std::string::npos);
    std::size_t count = 0;
    for (std::size_t p = 0; (p = requests.find('\n', p)) != std::string::npos; ++p) ++count;
    CHECK(count == steps.size());
    std::size_t function_route = 0;
    for (std::size_t p = 0; (std::string::npos != (p = requests.find("\"route\": \"function\"", p))); ++p)
        ++function_route;
    CHECK(function_route == steps.size());
}

TEST_CASE("the BYOK agent builds the MNIST training-control UI piece instrument through caliper-builder-host") {
    const std::string python = CALIPER_BUILDER_TEST_PYTHON;
    if (python.empty()) {
        std::printf("builder_agent_e2e skipped: set CALIPER_BUILDER_TEST_PYTHON to a Python with pydantic-ai\n");
        std::fflush(stdout);
        return;
    }
    // Mirrors the UI piece layout in tests/fixtures/mnist_dashboard/.
    const std::string root = fresh_dir("byok-mnist-dashboard");
    const std::string ws = root + "/workspace";
    write_parquet(ws + "/data/mnist_loss.parquet",
                  "SELECT range AS step, 2.3 / CAST(range + 1 AS DOUBLE) AS loss FROM range(20)");
    std::vector<float> logits(64 * 10, 0.0f);
    std::vector<float> labels(64, 0.0f);
    for (int i = 0; i < 64; ++i) {
        const int d = i % 10;
        labels[static_cast<std::size_t>(i)] = static_cast<float>(d);
        for (int c = 0; c < 10; ++c)
            logits[static_cast<std::size_t>(i * 10 + c)] = (c == d) ? -0.15f : -2.8f;
    }
    write_safetensors_f32(ws + "/data/probe_logits.safetensors", "logits", {64, 10}, logits);
    write_safetensors_f32(ws + "/data/probe_labels.safetensors", "labels", {64}, labels);

    const std::string ui_luau =
        "--!strict\n"
        "local function draw(_ctx: UiContext): ()\n"
        "    local raw_lr = state.get(\"target_lr\")\n"
        "    local lr_val: number = 1.0\n"
        "    local parsed = if type(raw_lr) == \"number\" then tonumber(raw_lr) else nil\n"
        "    if parsed ~= nil then lr_val = parsed end\n"
        "    local next_lr, changed = ui.slider(\"Learning Rate\", lr_val, 0.005, 2.0, { logarithmic = true })\n"
        "    if changed then state.set(\"target_lr\", next_lr) end\n"
        "    ui.row(function()\n"
        "        if ui.button(\"Apply LR\") then cmd.run(\"run.set_param\", { name = \"lr\", value = next_lr }) end\n"
        "        if ui.button(\"Pause\") then cmd.run(\"run.pause\", { op = \"pause\" }) end\n"
        "        if ui.button(\"Step\") then cmd.run(\"run.pause\", { op = \"step\", count = 1 }) end\n"
        "        if ui.button(\"Resume\") then cmd.run(\"run.pause\", { op = \"resume\" }) end\n"
        "    end)\n"
        "    local loss = sources.series(\"loss\")\n"
        "    if loss ~= nil and plot.begin(\"Training Loss\") then\n"
        "        plot.line(\"loss\", loss.x, loss.y)\n"
        "        plot.finish()\n"
        "    end\n"
        "    local lg = sources.tensor(\"logits\")\n"
        "    local lb = sources.tensor(\"labels\")\n"
        "    local cm: { number } = table.create(100, 0)\n"
        "    local xs: { number } = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }\n"
        "    local acc: { number } = table.create(10, 0)\n"
        "    if lg ~= nil and lb ~= nil then\n"
        "        local n = math.min(#lb.values, math.floor(#lg.values / 10))\n"
        "        for i = 0, n - 1 do\n"
        "            local t = math.clamp(math.floor((lb.values[i + 1] or 0) + 0.5), 0, 9)\n"
        "            local best = 0\n"
        "            local bv = lg.values[i * 10 + 1] or 0\n"
        "            for c = 1, 9 do\n"
        "                local v = lg.values[i * 10 + c + 1] or 0\n"
        "                if v > bv then bv = v; best = c end\n"
        "            end\n"
        "            cm[t * 10 + best + 1] += 1\n"
        "            if best == t then acc[t + 1] += 1 end\n"
        "        end\n"
        "    end\n"
        "    if plot.begin(\"Confusion Matrix\", { x_min = 0, x_max = 10, y_min = 0, y_max = 10, legend = false }) then\n"
        "        plot.heatmap(\"cm\", cm, 10, 10, { colormap = \"magma\", x_min = 0, x_max = 10, y_min = 0, y_max = 10 })\n"
        "        if plot.hovered() then\n"
        "            local mx, my = plot.mouse_pos()\n"
        "            if mx >= 0 and mx < 10 and my >= 0 and my < 10 then\n"
        "                local hc = math.floor(mx)\n"
        "                local hr = 9 - math.floor(my)\n"
        "                ui.tooltip(string.format(\"Hover: T%d -> P%d (%d)\", hr, hc, cm[hr * 10 + hc + 1] or 0))\n"
        "            end\n"
        "        end\n"
        "        local clicked, px, py = plot.clicked()\n"
        "        if clicked and px >= 0 and px < 10 and py >= 0 and py < 10 then\n"
        "            local cc = math.floor(px)\n"
        "            local cr = 9 - math.floor(py)\n"
        "            picks.select({ entity = \"confusion_matrix\", row = cr, column = cc, index = cr })\n"
        "        end\n"
        "        plot.finish()\n"
        "    end\n"
        "    if plot.begin(\"Class Accuracy\", { x_min = -0.5, x_max = 9.5, legend = false }) then\n"
        "        plot.bars(\"acc\", xs, acc, { color = theme.accent, bar_size = 0.65 })\n"
        "        local bclick, bx, _by = plot.clicked()\n"
        "        if bclick and bx >= -0.5 and bx <= 9.5 then\n"
        "            local d = math.clamp(math.floor(bx + 0.5), 0, 9)\n"
        "            picks.select({ entity = \"class_accuracy\", row = d, column = -1, index = d })\n"
        "        end\n"
        "        plot.finish()\n"
        "    end\n"
        "end\n"
        "return { draw = draw }\n";

    const json piece_def = {
        {"name", "mnist_training_control"},
        {"description", "MNIST training control UI piece"},
        {"ui", {{"frame_ms", 8.0}}},
        {"files", {{"ui", ui_luau}}},
    };

    int next = 1;
    auto call = [&](const std::string& command, const json& input) {
        return tool("toolu_" + std::to_string(next++), tool_name(command), input);
    };

    json steps = json::array();
    steps.push_back(step({call("data.import", {{"paths", {"data/mnist_loss.parquet", "data/probe_logits.safetensors",
                                                          "data/probe_labels.safetensors"}}})},
                         "tool_use", 0));
    steps.push_back(step({call("blueprint.new", {{"title", "MNIST Training Control"}}),
                          call("piece.check", {{"piece", piece_def}}),
                          call("piece.update", {{"piece", piece_def}})},
                         "tool_use", 9000));
    steps.push_back(step({call("state.create", {{"id", "target_lr"}, {"type", "number"}, {"default", 1.0}}),
                          call("state.create", {{"id", "selected_digit"}, {"type", "integer"}, {"default", 0}}),
                          call("source.add", {{"id", "loss_tbl"}, {"catalog", "table:mnist_loss"}}),
                          call("source.add", {{"id", "logits"}, {"catalog", "tensor:probe_logits_logits"}}),
                          call("source.add", {{"id", "labels"}, {"catalog", "tensor:probe_labels_labels"}}),
                          call("source.add", {{"id", "digit_logits"},
                                              {"from", "logits"},
                                              {"transform", {{{"op", "slice"},
                                                              {"axis", 0},
                                                              {"index", {{"selection", "mnist_ctrl"},
                                                                         {"field", "index"},
                                                                         {"default", 0}}}}}}})},
                         "tool_use", 9000));
    steps.push_back(step({call("panel.create",
                               {{"id", "mnist_ctrl"},
                                {"primitive", "ui"},
                                {"title", "MNIST Training Control"},
                                {"bind", {{"loss", "loss_tbl.loss"}, {"logits", "logits"}, {"labels", "labels"}}},
                                {"options", {{"select", {{"state", "selected_digit"}, {"field", "index"}}}}}}),
                          call("panel.create",
                               {{"id", "linked_probs"},
                                {"primitive", "histogram"},
                                {"title", "Picked Sample Logits"},
                                {"bind", {{"values", "digit_logits"}}}}),
                          call("program.create",
                               {{"id", "mnist_ctrl_prog"},
                                {"piece", {{"name", "mnist_training_control"}, {"version", 1}, {"from", "workspace"}}},
                                {"panel", "mnist_ctrl"}}),
                          call("layout.set",
                               {{"layout",
                                 {{"root", "root"},
                                  {"nodes",
                                   {{{"id", "root"},
                                     {"split", "horizontal"},
                                     {"children", {"mnist_ctrl", "linked_probs"}},
                                     {"ratio", 0.65}}}}}}}),
                          call("instrument.save", {{"id", "mnist-ui-control"}})},
                         "tool_use", 9000));
    steps.push_back(step({text_block("MNIST training-control UI piece instrument saved.")}, "end_turn", 9000));

    const std::string script = root + "/script.json";
    write_text(script, json{{"steps", steps}, {"backoff_scale", 0}}.dump());

    acp::SpawnOptions host_options;
    host_options.argv = {CALIPER_BUILDER_HOST_EXE, "--workspace", ws, "--api-dir", root + "/api",
                         "--origin", "agent", "--approve", "allow", "--review", "agent,mcp"};
    Error spawn_error;
    std::unique_ptr<acp::Process> host = acp::Process::spawn(host_options, &spawn_error);
    REQUIRE_MESSAGE(host, spawn_error.message);
    std::string host_out;
    std::thread host_reader([&] {
        char buf[16384];
        for (;;) {
            std::size_t got = 0;
            const acp::IoStatus st = host->read_stdout(buf, sizeof buf, &got, 200);
            if (st == acp::IoStatus::ok) host_out.append(buf, got);
            else if (st != acp::IoStatus::timeout) break;
        }
    });
    const std::string api_file = root + "/api/api.json";
    for (int i = 0; i < 400 && !fs::exists(api_file); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(25));
    REQUIRE(fs::exists(api_file));

    const std::string builder = CALIPER_BUILDER_SOURCE_DIR;
    const std::string python_dir = (fs::path(builder) / ".." / ".." / "python").lexically_normal().string();
    acp::SpawnOptions harness;
    harness.argv = {CALIPER_ACP_HARNESS,
                    "--agent",
                    "'" + python + "' -P -m caliper.agent --command-table '" + builder +
                        "/commands/command_table.json' --api-file '" + api_file + "'",
                    "--cwd", ws,
                    "--env", std::string("ANTHROPIC_API_KEY=") + kFakeKey,
                    "--env", "CALIPER_AGENT_TEST_SCRIPT=" + script,
                    "--env", "PYTHONPATH=" + python_dir,
                    "--env", "PYTHONDONTWRITEBYTECODE=1",
                    "--env", "CALIPER_AGENT_OFFLINE=1",
                    "--prompt", "Build the MNIST training-control UI piece instrument and save it.",
                    "--permission", "allow",
                    "--timeout", "150"};
    harness.env_remove = {"ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "CALIPER_DATA_DIR"};
    acp::RunLimits limits;
    limits.timeout_ms = 180000;
    const acp::RunResult run = acp::run_process(harness, limits);
    REQUIRE_MESSAGE(run.error.ok(), run.error.message);
    const acp::ExitStatus host_status = host->terminate(10000);
    host_reader.join();
    INFO("harness stdout tail: " << run.out.substr(run.out.size() > 6000 ? run.out.size() - 6000 : 0));
    INFO("harness stderr tail: " << run.err.substr(run.err.size() > 3000 ? run.err.size() - 3000 : 0));
    REQUIRE(run.status.exited);
    REQUIRE(run.status.code == 0);
    CHECK(host_status.exited);
    CHECK(host_status.code == 0);

    CHECK(fs::exists(ws + "/pieces/mnist_training_control/1/ui.luau"));
    CHECK(read_text(ws + "/pieces/mnist_training_control/1/ui.luau") == ui_luau);
    const std::string saved_toml =
        read_text(ws + "/instruments/mnist-ui-control/mnist-ui-control.blueprint.toml");
    auto parsed = blueprint::parse_toml(saved_toml);
    REQUIRE(parsed.ok());
    const blueprint::Panel* ui_panel = parsed.blueprint.find_panel("mnist_ctrl");
    REQUIRE(ui_panel != nullptr);
    CHECK(ui_panel->primitive == blueprint::Primitive::ui);
    CHECK(ui_panel->bind.count("loss") == 1);
    CHECK(ui_panel->bind.count("logits") == 1);
    CHECK(ui_panel->bind.count("labels") == 1);
    REQUIRE(ui_panel->options.select.has_value());
    CHECK(ui_panel->options.select->state == "selected_digit");
    REQUIRE(parsed.blueprint.find_program("mnist_ctrl_prog") != nullptr);
}

#endif
