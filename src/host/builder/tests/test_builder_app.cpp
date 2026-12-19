// Building by hand in the hidden app: `caliper --hidden` on an empty
// workspace, with the person's input played by CALIPER_TEST_BLUEPRINT_UI. A
// Parquet file and a safetensors file are dropped on the landing (the drop
// step calls the function GLFW's drop callback calls, since a hidden window
// receives no real drop), which makes a new blueprint and opens it in build mode
// with the two sources imported; the blueprint is named, the three-panel
// dashboard is built through the builder pane, the text strip and the side
// chat are opened in build mode, the instrument is saved with ⌘S, the page goes
// Home, and the dashboard is opened again from the landing's command line.
// The saved blueprint equals dashboard.blueprint.toml.
//
// It needs the caliper executable (CALIPER_TEST_CALIPER_EXE, set by its ctest
// entry) and a Metal device; without them it says it is skipped.
#include <stb_image.h>

#include "../../env_gen.h"
#include "blueprint_test_workspace.h"

#include "metrics_store.h"
#include "demo_workspace.h"
#include "../../../builder/workspace_files.h"
#include "open_url.h"

#include <caliper_builder/acp/subprocess.h>
#include <caliper_builder/commands/journal.h>
#include <caliper_builder/blueprint/format.h>

#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "../../../../tests/test_wait.h"

#ifndef _WIN32
#include <arpa/inet.h>
#ifdef __APPLE__
#include <libproc.h>
#include <sys/sysctl.h>
#endif
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

using namespace blueprint_test;
using nlohmann::json;

#ifndef _WIN32

namespace {

// The acceptance by hand, as one input script.
std::string acceptance_script(const std::string& data) {
    const std::string steps[] = {
        "page landing",
        "drop " + data + "/run42_metrics.parquet " + data + "/attn.safetensors",
        "page blueprint",
        "pane source table:run42_metrics",
        "pane source tensor:attn_weights",
        "wait 20", "leave", "wait 5", "shot app-builder-1-dropped",
        // The blueprint's title and description, with nothing focused.
        "key escape",
        "click prop:blueprint.title", "key cmd+a", "type Run 42", "key enter",
        "click prop:blueprint.description",
        "type Loss and accuracy of run 42, the attention of its first layer,\\nand the metrics as a table.",
        "click canvas 0.5 0.5",
        // The curves: the metrics table, named, as a series.
        "click source:table:run42_metrics 0.6 0.5",
        "click prop:source.id", "type metrics", "key enter",
        "click primitive:series", "pane focus series",
        "click prop:id", "type curves", "key enter", "pane focus curves",
        "click prop:title", "type Loss and accuracy", "key enter",
        "click option:x_label", "type Step", "key enter",
        "click option:y_log",
        "wait 10", "leave", "wait 10", "shot app-builder-2-series",
        // The attention: its source and three transforms, the heatmap beside the curves.
        "click source:tensor:attn_weights 0.6 0.5",
        "click prop:source.id", "type attn", "key enter",
        "click transform:add:slice", "click transform:add:reduce", "click transform:add:normalise",
        "drag primitive:heatmap to panel:curves -40 0.55", "pane focus heatmap",
        "click prop:id", "type attention", "key enter", "pane focus attention",
        "click prop:title", "type Mean attention of layer 0", "key enter",
        "click colormap:magma",
        "click option:range:min", "type 0", "key enter",
        "click option:x_label", "type Key", "key enter",
        "click option:y_label", "type Query", "key enter",
        // The table under everything, its columns, the root divider.
        "click source:blueprint:metrics 0.6 0.5",
        "drag primitive:table to canvas 0.5 -4", "pane focus table",
        "click prop:id", "type rows", "key enter", "pane focus rows",
        "click option:columns:accuracy",
        "drag divider: 0.5 0.0 to canvas 0.5 0.65",
        "wait 10", "leave", "wait 10", "shot app-builder-3-three-panels",
        // The blueprint text, then the side chat under Properties.
        "click bar:text", "click panel:curves 0.5 0.6", "wait 10", "leave", "wait 10", "shot app-builder-4-text",
        "chat open", "wait 40", "leave", "wait 10", "shot app-builder-5-with-chat", "chat close",
        // Saved (the first save asks for the name, prefilled with the title),
        // Home, and the project opened again from the landing's command line,
        // whose Enter shows the open instrument without a second read of its
        // file; then New Instrument and the saved tab read it again from the
        // file, with Don't Save for the empty Untitled.
        "key cmd+s", "dialog Save Instrument", "key enter", "tab ready run-42",
        "click page:home", "page landing", "landing recent ws:OPEN",
        "key cmd+k", "type ws", "command-line ws", "key enter",
        "page blueprint", "click page:new-instrument", "item canvas present", "click tab:run-42", "save dont-save", "tab run-42",
        "leave", "shot app-builder-6-reopened",
        "quit"};
    std::string out;
    for (const auto& s : steps) out += (out.empty() ? "" : "; ") + s;
    return out;
}

// One HTTP request to 127.0.0.1:<port>; the status and the body, 0 when
// nothing answered.
struct Answer {
    int status = 0;
    std::string body;
};
Answer http(int port, const std::string& method, const std::string& target, const std::string& extra = {},
            const std::string& body = {}) {
    Answer a;
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return a;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    timeval tv{10, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    if (::connect(fd, (sockaddr*)&addr, sizeof addr) != 0) {
        ::close(fd);
        return a;
    }
    const std::string req = method + " " + target + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                            "\r\nConnection: close\r\n" + extra + "\r\n" + body;
    (void)::send(fd, req.data(), req.size(), 0);
    std::string raw;
    char buf[65536];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof buf, 0);
        if (n <= 0) break;
        raw.append(buf, (size_t)n);
    }
    ::close(fd);
    const size_t end = raw.find("\r\n\r\n");
    if (raw.size() < 12 || end == std::string::npos) return a;
    a.status = std::atoi(raw.substr(9, 3).c_str());
    a.body = raw.substr(end + 4);
    return a;
}

// The value of `key` in a URL's query, "" when it has none.
std::string query_value(const std::string& url, const std::string& key) {
    const size_t q = url.find('?');
    if (q == std::string::npos) return {};
    std::string rest = url.substr(q + 1);
    while (!rest.empty()) {
        const size_t amp = rest.find('&');
        const std::string part = rest.substr(0, amp);
        if (part.rfind(key + "=", 0) == 0) return part.substr(key.size() + 1);
        if (amp == std::string::npos) break;
        rest = rest.substr(amp + 1);
    }
    return {};
}

// The token after `mark` in `text`, as the API's start line prints it.
std::string token_after(const std::string& text, const std::string& mark) {
    const size_t at = text.find(mark);
    if (at == std::string::npos) return {};
    size_t e = at + mark.size();
    while (e < text.size() && (std::isalnum((unsigned char)text[e]) || text[e] == '_' || text[e] == '-')) ++e;
    return text.substr(at + mark.size(), e - at - mark.size());
}

// A workspace with a saved dashboard, run42-dashboard, of one series panel
// over a CSV table, built by a command script that opens it at the start.
void saved_dashboard(const std::string& root) {
    std::filesystem::create_directories(root + "/ws/data");
    {
        std::ofstream csv(root + "/ws/data/run42_metrics.csv");
        csv << "step,loss,accuracy\n";
        for (int i = 0; i < 100; ++i) csv << i << "," << 2.0 / (1 + i) << "," << i / 100.0 << "\n";
    }
    std::ofstream f(root + "/build.jsonl");
    f << R"({"name":"data.import","args":{"paths":["data/run42_metrics.csv"],"run":true}})" << "\n"
      << R"({"name":"blueprint.new","args":{"title":"Run 42"}})" << "\n"
      << R"({"name":"source.add","args":{"id":"metrics","catalog":"table:run42_metrics"}})" << "\n"
      << R"({"name":"panel.create","args":{"id":"curves","primitive":"series","bind":{"x":"metrics.step","y":["metrics.loss"]}}})"
      << "\n"
      << R"({"name":"instrument.save","args":{"id":"run42-dashboard","overwrite":true}})" << "\n"
      << R"({"name":"instrument.open","args":{"id":"run42-dashboard"}})" << "\n";
}

// One run of the hidden app on root/ws, with root/data and root/apps, the
// switch every sidecar needs, and `env` and `args` added.
caliper_builder::acp::SpawnOptions app_options(const std::string& exe, const std::string& root, const std::string& script,
                                        std::vector<caliper_builder::acp::EnvVar> env = {},
                                        std::vector<std::string> args = {}) {
    caliper_builder::acp::SpawnOptions o;
    o.argv = {exe, "--hidden", "--workspace", root + "/ws"};
    for (auto& a : args) o.argv.push_back(a);
    o.env = {{caliper_env::kDataDir, root + "/data"},
             {caliper_env::kUserInstrumentsDir, root + "/apps"},
             {caliper_env::kWindowSize, "1440x900"},
             {caliper_env::kAgentOffline, "1"},
             {caliper_env::kTestBlueprintUi, script},
             {caliper_env::kTestBlueprintUiShots, root + "/shots"}};
    // A variable of `env` replaces the default of the same name.
    for (auto& e : env) {
        auto same = std::find_if(o.env.begin(), o.env.end(), [&](const auto& d) { return d.name == e.name; });
        if (same != o.env.end()) *same = e;
        else o.env.push_back(e);
    }
    o.env_remove = {caliper_env::kApi};
    return o;
}

caliper_builder::acp::RunResult run_app(const std::string& exe, const std::string& root, const std::string& script,
                                       std::vector<caliper_builder::acp::EnvVar> env = {},
                                       std::vector<std::string> args = {}) {
    env.insert(env.begin(), caliper_builder::acp::EnvVar{caliper_env::kExitAfter, "150"});
    const auto o = app_options(exe, root, script, std::move(env), std::move(args));
    caliper_builder::acp::RunLimits lim;
    lim.timeout_ms = 200000;
    lim.max_output_bytes = 16u << 20;
    return caliper_builder::acp::run_process(o, lim);
}

// The test's root folder with the folders run_app() uses; "" when the case
// cannot run here (it says why).
std::string app_root(const char* exe, const std::string& name) {
    if (!exe || !*exe) {
        std::printf("caliper_builder_app skipped: needs %s\n", caliper_env::kTestCaliperExe);
        return {};
    }
    const std::string root = fresh_dir(name);
    for (const auto& d : {root + "/shots", root + "/data", root + "/apps", root + "/ws"})
        std::filesystem::create_directories(d);
    return root;
}

}  // namespace

TEST_CASE("builder app: the dashboard built by hand in the hidden app, saved and opened again" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    if (!exe || !*exe) {
        std::printf("caliper_builder_app skipped: needs %s\n", caliper_env::kTestCaliperExe);
        return;
    }
    const char* offline = std::getenv(caliper_env::kAgentOffline);
    REQUIRE_MESSAGE((offline && std::string(offline) == "1"), "run this test through ctest, which sets the switch");
    const std::string root = fresh_dir("builder-app");
    const std::string ws = root + "/ws", data = root + "/files", shots = root + "/shots";
    for (const auto& d : {shots, root + "/data", root + "/apps"}) std::filesystem::create_directories(d);
    write_parquet(data + "/run42_metrics.parquet",
                  "SELECT range AS step, 0.1 + 2.0 * exp(-range / 50.0) AS loss, "
                  "0.1 + 0.8 * (1 - exp(-range / 40.0)) AS accuracy FROM range(200)");
    std::vector<float> w(2 * 3 * 8 * 8, 0.0f);
    for (int l = 0; l < 2; ++l)
        for (int h = 0; h < 3; ++h)
            for (int q = 0; q < 8; ++q) w[((l * 3 + h) * 8 + q) * 8 + q] = 1.0f + (float)h;
    write_safetensors_f32(data + "/attn.safetensors", "weights", {2, 3, 8, 8}, w);

    caliper_builder::acp::SpawnOptions o;
    o.argv = {exe, "--hidden", "--workspace", ws};
    o.env = {{caliper_env::kDataDir, root + "/data"},
             {caliper_env::kUserInstrumentsDir, root + "/apps"},
             {caliper_env::kWindowSize, "1440x900"},
             {caliper_env::kAgentOffline, "1"},
             {caliper_env::kTestBlueprintUi, acceptance_script(data)},
             {caliper_env::kTestBlueprintUiShots, shots},
             {caliper_env::kExitAfter, "200"}};
    caliper_builder::acp::RunLimits lim;
    lim.timeout_ms = 300000;
    lim.max_output_bytes = 64u << 20;
    const auto run = caliper_builder::acp::run_process(o, lim);
    INFO("stderr tail: " << run.err.substr(run.err.size() > 8000 ? run.err.size() - 8000 : 0));
    REQUIRE(run.error.ok());
    if (run.err.find("[renderer] metal") == std::string::npos) {
        std::printf("caliper_builder_app skipped: no Metal device\n");
        return;
    }
    CHECK(run.status.success());
    CHECK(run.err.find("[ui] done") != std::string::npos);

    // The saved instrument is the fixture.
    const std::string saved = ws + "/instruments/run-42/run-42.blueprint.toml";
    REQUIRE(std::filesystem::is_regular_file(saved));
    auto parsed = caliper_builder::blueprint::parse_toml(read_text(saved));
    REQUIRE(parsed.ok());
    CHECK(parsed.blueprint == dashboard_fixture());

    // The journal: the new blueprint and the import from the person's ui, the
    // build from the builder, the save, and the instrument opened again after it.
    const auto journal = caliper_builder::read_journal(ws + "/journal/commands.jsonl");
    bool made = false, imported = false, saved_line = false, reopened = false;
    size_t built = 0, ui_saves = 0;
    for (const auto& e : journal.events) {
        if (e.name == "blueprint.new") made = made || e.origin == caliper_builder::CommandOrigin::ui;
        if (e.name == "data.import") imported = imported || (e.ok && e.origin == caliper_builder::CommandOrigin::ui);
        if (e.origin == caliper_builder::CommandOrigin::builder && e.ok) ++built;
        if (e.name == "instrument.save" && e.ok && e.origin == caliper_builder::CommandOrigin::ui) ++ui_saves;
        if (e.name == "instrument.save" && e.ok) saved_line = true;
        if (e.name == "instrument.open" && e.ok && saved_line) reopened = true;
    }
    CHECK(made);
    CHECK(imported);
    // The script's edits make 37 commands: 36 of the builder origin, 15 of them
    // layout.set from its drags, and the first save, which the Save dialog
    // sends from the ui origin.
    CHECK(built == 36);
    CHECK(ui_saves == 1);
    CHECK(saved_line);
    CHECK(reopened);

    // The six captures, at the window's size in points or pixels.
    for (const char* name : {"app-builder-1-dropped", "app-builder-2-series", "app-builder-3-three-panels",
                             "app-builder-4-text", "app-builder-5-with-chat", "app-builder-6-reopened"}) {
        int iw = 0, ih = 0, n = 0;
        const std::string file = shots + "/" + name + ".png";
        unsigned char* px = stbi_load(file.c_str(), &iw, &ih, &n, 4);
        CHECK_MESSAGE(px != nullptr, file);
        if (px) stbi_image_free(px);
        CHECK(((iw == 1440 && ih == 900) || (iw == 2880 && ih == 1800)));
    }
}

// The command line that found a project is empty when the person comes back
// Home: a search that opens a project ends with it (JetBrains' Welcome screen
// comes back with an empty search), also while the line has the keyboard, whose
// own text would win over the cleared buffer. New Instrument is the
// workspace's, and asks "Save changes to <name>?" before it replaces an
// unsaved instrument.
TEST_CASE("builder app: opening a project from the command line leaves it empty, and New Instrument makes an "
          "instrument in the workspace" * doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    if (!exe || !*exe) {
        std::printf("caliper_builder_app skipped: needs %s\n", caliper_env::kTestCaliperExe);
        return;
    }
    const char* offline = std::getenv(caliper_env::kAgentOffline);
    REQUIRE_MESSAGE((offline && std::string(offline) == "1"), "run this test through ctest, which sets the switch");
    const std::string root = fresh_dir("builder-app-new");
    for (const auto& d : {root + "/data", root + "/apps"}) std::filesystem::create_directories(d);
    const std::string script =
        "page landing; landing recent ws:OPEN; "
        "key cmd+f; type ws; command-line ws; key enter; page blueprint; click page:new-instrument; item canvas present; click page:home; page landing; "
        "command-line none; "
        // The first instrument was never saved, so the second New Instrument asks first.
        "key cmd+k; type ws; key enter; page blueprint; click page:new-instrument; save dont-save; page blueprint; item canvas present; click page:home; "
        "page landing; command-line none; "
        "quit";
    caliper_builder::acp::SpawnOptions o;
    o.argv = {exe, "--hidden", "--workspace", root + "/ws"};
    o.env = {{caliper_env::kDataDir, root + "/data"},
             {caliper_env::kUserInstrumentsDir, root + "/apps"},
             {caliper_env::kWindowSize, "1440x900"},
             {caliper_env::kAgentOffline, "1"},
             {caliper_env::kTestBlueprintUi, script},
             {caliper_env::kExitAfter, "120"}};
    caliper_builder::acp::RunLimits lim;
    lim.timeout_ms = 180000;
    lim.max_output_bytes = 16u << 20;
    const auto run = caliper_builder::acp::run_process(o, lim);
    INFO("stderr tail: " << run.err.substr(run.err.size() > 4000 ? run.err.size() - 4000 : 0));
    REQUIRE(run.error.ok());
    if (run.err.find("[renderer] metal") == std::string::npos) {
        std::printf("caliper_builder_app skipped: no Metal device\n");
        return;
    }
    CHECK(run.status.success());
    CHECK(run.err.find("[ui] done") != std::string::npos);
    // Both instruments were made from the person's origin, untitled: New
    // Instrument takes no title (the start screen's command line no longer gives one).
    std::vector<std::string> titles;
    for (const auto& e : caliper_builder::read_journal(root + "/ws/journal/commands.jsonl").events)
        if (e.name == "blueprint.new" && e.ok && e.origin == caliper_builder::CommandOrigin::ui)
            titles.push_back(e.args.value("title", std::string()));
    CHECK(titles == std::vector<std::string>{"Untitled", "Untitled"});
}

// Metrics in Sources, grouped by run, in the app's own data folder: twelve
// runs in its metrics store, a new dashboard, the newest five runs closed
// with Show all, the newest run opened and its loss made a series panel.
// CALIPER_TEST_WINDOW sets the window size (1440x900) and CALIPER_TEST_SHOTS
// a folder for the captures, metric-runs-<collapsed|expanded>-<W>x<H>.png.
TEST_CASE("builder app: a panel from a metric of a run opened in Sources" * doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    const std::string root = app_root(exe, "builder-app-metric-runs");
    if (root.empty()) return;
    std::string window = "1440x900", shots = root + "/shots";
    if (const char* w = std::getenv(caliper_env::kTestWindow); w && *w) window = w;
    if (const char* d = std::getenv(caliper_env::kTestShots); d && *d) shots = d;
    std::uint64_t newest = 0;
    {
        caliper_host::MetricsStore store;
        REQUIRE(store.open(root + "/data/metrics.duckdb"));
        for (int i = 1; i <= 12; ++i) {
            newest = store.begin_run("sweep", "lr-" + std::to_string(i));
            for (int step = 0; step < 60; ++step) {
                store.scalar(newest, "loss", step, 2.0 / (1.0 + 0.05 * i * step));
                store.scalar(newest, "accuracy", step, 1.0 - 1.0 / (1.0 + 0.04 * i * step));
            }
            store.end_run(newest);
        }
        store.close();
    }
    const std::string run = std::to_string(newest), metric = "metric:" + run + "/loss";
    const std::string script = "page landing; landing recent ws:OPEN; key enter; page blueprint; click page:new-instrument; pane source " + metric +
                               "; wait 10; drag scroll:sources 0.5 2 to scroll:sources 0.5 -1; "
                               "leave; wait 5; shot metric-runs-collapsed-" + window +
                               "; click run:" + run + "; click source:" + metric +
                               " 0.6 0.5; click primitive:series; pane focus series; wait 20; leave; wait 10; "
                               "shot metric-runs-expanded-" + window + "; quit";
    const auto result = run_app(exe, root, script, {{caliper_env::kWindowSize, window}, {caliper_env::kTestBlueprintUiShots, shots}});
    INFO("stderr tail: " << result.err.substr(result.err.size() > 4000 ? result.err.size() - 4000 : 0));
    REQUIRE(result.error.ok());
    if (result.err.find("[renderer] metal") == std::string::npos) {
        std::printf("caliper_builder_app skipped: no Metal device\n");
        return;
    }
    CHECK(result.status.success());
    CHECK(result.err.find("[ui] done") != std::string::npos);
    CHECK(std::filesystem::is_regular_file(shots + "/metric-runs-expanded-" + window + ".png"));
    // The pane added the metric as a source and a series panel over it.
    bool added = false, panel = false;
    for (const auto& e : caliper_builder::read_journal(root + "/ws/journal/commands.jsonl").events) {
        if (e.name == "source.add" && e.ok && e.args.value("catalog", std::string()) == metric) added = true;
        if (e.name == "panel.create" && e.ok && e.args.value("primitive", std::string()) == "series") panel = true;
    }
    CHECK(added);
    CHECK(panel);
}

// Pieces in Sources: two pieces in the workspace's pieces folder, a new
// dashboard in build mode, and the row of one selected in the group Pieces.
// CALIPER_TEST_WINDOW sets the window size (1440x900) and CALIPER_TEST_SHOTS
// a folder for the capture, pieces-<W>x<H>.png.
TEST_CASE("builder app: the workspace's pieces in Sources" * doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    const std::string root = app_root(exe, "builder-app-pieces");
    if (root.empty()) return;
    std::string window = "1440x900", shots = root + "/shots";
    if (const char* w = std::getenv(caliper_env::kTestWindow); w && *w) window = w;
    if (const char* d = std::getenv(caliper_env::kTestShots); d && *d) shots = d;
    auto piece = [&](const std::string& name, const std::string& manifest, const std::string& draw) {
        const std::string dir = root + "/ws/pieces/" + name + "/1";
        std::filesystem::create_directories(dir);
        std::ofstream(dir + "/piece.toml") << manifest;
        std::ofstream(dir + "/draw.wgsl") << draw;
    };
    piece("glow",
          "name = \"glow\"\nversion = 1\ndescription = \"A soft glow over the panel\"\n\n"
          "[draw]\ncamera = \"none\"\npasses = [{ kind = \"render\", fragment = \"shade\" }]\n",
          "@fragment fn shade() -> @location(0) vec4<f32> { return vec4<f32>(0.2, 0.6, 1.0, 1.0); }\n");
    piece("rings",
          "name = \"rings\"\nversion = 1\ndescription = \"Rings around the selected item\"\n\n"
          "[draw]\ncamera = \"orbit\"\npasses = [{ kind = \"render\", fragment = \"ring\" }]\n",
          "@fragment fn ring() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.8, 0.2, 1.0); }\n");
    {
        std::ofstream f(root + "/build.jsonl");
        f << R"({"name":"blueprint.new","args":{"title":"Glow"}})" << "\n"
          << R"({"name":"panel.create","args":{"id":"world","primitive":"scene","bind":{"scene":"live:model"}}})" << "\n"
          << R"({"name":"program.create","args":{"id":"field","piece":{"name":"glow","from":"workspace"},"panel":"world"}})" << "\n"
          << R"({"name":"instrument.save","args":{"id":"original"}})" << "\n"
          << R"({"name":"instrument.open","args":{"id":"original"}})" << "\n";
    }
    const std::string key = "piece:workspace/glow@1";
    const std::string script =
        "page blueprint; click bar:build; pane source " + key +
        "; click filter; type glow; click source:" + key + " 0.3 0.5; leave; shot pieces-" + window +
        "; click actions:" + key + "; click piece:show; click piece:file:draw.wgsl; click piece:close; "
        "menu source:" + key + "; click piece:fork; click piece:name; key cmd+a; type glow_local; click piece:confirm-fork; "
        "pane source piece:workspace/glow_local@1; click actions:piece:workspace/glow_local@1; "
        "click piece:remove; click piece:confirm-remove; click actions:" + key +
        "; click piece:new; click piece:file:draw.wgsl; click piece:confirm-version; pane source piece:workspace/glow@2; "
        "click actions:" + key + "; click piece:remove; click piece:confirm-remove; click piece:refusal; click piece:close; quit";
    const auto result = run_app(exe, root, script,
                                {{caliper_env::kCommandScript, root + "/build.jsonl"}, {caliper_env::kWindowSize, window},
                                 {caliper_env::kTestBlueprintUiShots, shots}});
    INFO("stderr tail: " << result.err.substr(result.err.size() > 4000 ? result.err.size() - 4000 : 0));
    REQUIRE(result.error.ok());
    if (result.err.find("[renderer] metal") == std::string::npos) {
        std::printf("caliper_builder_app skipped: no Metal device\n");
        return;
    }
    CHECK(result.status.success());
    CHECK(result.err.find("[ui] done") != std::string::npos);
    CHECK(std::filesystem::is_regular_file(shots + "/pieces-" + window + ".png"));
    CHECK(std::filesystem::is_regular_file(root + "/ws/pieces/glow/1/draw.wgsl"));
    CHECK(std::filesystem::is_regular_file(root + "/ws/pieces/glow/2/draw.wgsl"));
    CHECK_FALSE(std::filesystem::exists(root + "/ws/pieces/glow_local/1"));
    std::vector<std::string> actions;
    for (const auto& e : caliper_builder::read_journal(root + "/ws/journal/commands.jsonl").events) {
        if (e.origin != caliper_builder::CommandOrigin::builder || e.name.rfind("piece.", 0) != 0) continue;
        actions.push_back(e.ok ? e.name : e.error);
    }
    CHECK(actions == std::vector<std::string>{"piece.copy", "piece.remove", "piece.update", "piece.in_use"});
}

// Removing a panel from the dashboard page, outside build mode: the × on its
// strip, Remove panel in its menu and ⌫ on the focused panel, each a
// panel.remove from the ui origin that ⌘Z takes back. The dashboard has a
// panel beside two tabs. CALIPER_TEST_WINDOW and CALIPER_TEST_SHOTS as above;
// the capture is panel-remove-hover-<W>x<H>.png, the × on the hovered panel.
TEST_CASE("builder app: a panel removed with its x, its menu and the delete key, and brought back with undo" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    const std::string root = app_root(exe, "builder-app-remove-panel");
    if (root.empty()) return;
    std::string window = "1440x900", shots = root + "/shots";
    if (const char* w = std::getenv(caliper_env::kTestWindow); w && *w) window = w;
    if (const char* d = std::getenv(caliper_env::kTestShots); d && *d) shots = d;
    std::filesystem::create_directories(root + "/ws/data");
    {
        std::ofstream csv(root + "/ws/data/run42_metrics.csv");
        csv << "step,loss,accuracy\n";
        for (int i = 0; i < 100; ++i) csv << i << "," << 2.0 / (1 + i) << "," << i / 100.0 << "\n";
    }
    {
        std::ofstream f(root + "/build.jsonl");
        f << R"({"name":"data.import","args":{"paths":["data/run42_metrics.csv"],"run":true}})" << "\n"
          << R"({"name":"blueprint.new","args":{"title":"Run 42"}})" << "\n"
          << R"({"name":"source.add","args":{"id":"metrics","catalog":"table:run42_metrics"}})" << "\n"
          << R"({"name":"panel.create","args":{"id":"curves","primitive":"series","bind":{"x":"metrics.step","y":["metrics.loss"]}}})"
          << "\n"
          << R"({"name":"panel.create","args":{"id":"accuracy","primitive":"series","bind":{"x":"metrics.step","y":["metrics.accuracy"]}}})"
          << "\n"
          << R"({"name":"panel.create","args":{"id":"rows","primitive":"table","bind":{"rows":"metrics"}}})" << "\n"
          << R"({"name":"layout.set","args":{"layout":{"root":"main","nodes":[)"
          << R"({"id":"main","split":"horizontal","ratio":0.6,"children":["curves","side"]},)"
          << R"({"id":"side","split":"tabs","children":["accuracy","rows"]}]}}})" << "\n"
          << R"({"name":"instrument.save","args":{"id":"run42-dashboard","overwrite":true}})" << "\n"
          << R"({"name":"instrument.open","args":{"id":"run42-dashboard"}})" << "\n";
    }
    const std::string script =
        "wait 60; page blueprint; wait 30; focus curves; wait 10; shot panel-remove-hover-" + window +
        "; click remove:curves; wait 10; key cmd+z; wait 10; "
        "menu panel:accuracy; wait 5; click menu:remove; wait 10; key cmd+z; wait 10; "
        "focus curves; key backspace; wait 10; key cmd+z; wait 10; leave; wait 5; quit";
    const auto result = run_app(exe, root, script,
                                {{caliper_env::kCommandScript, root + "/build.jsonl"}, {caliper_env::kWindowSize, window},
                                 {caliper_env::kTestBlueprintUiShots, shots}});
    INFO("stderr tail: " << result.err.substr(result.err.size() > 4000 ? result.err.size() - 4000 : 0));
    REQUIRE(result.error.ok());
    if (result.err.find("[renderer] metal") == std::string::npos) {
        std::printf("caliper_builder_app skipped: no Metal device\n");
        return;
    }
    CHECK(result.status.success());
    CHECK(result.err.find("[ui] done") != std::string::npos);
    CHECK(std::filesystem::is_regular_file(shots + "/panel-remove-hover-" + window + ".png"));
    // Three removals from the person's ui origin, each taken back by ⌘Z.
    std::vector<std::string> removed;
    size_t undone = 0;
    for (const auto& e : caliper_builder::read_journal(root + "/ws/journal/commands.jsonl").events) {
        if (e.name == "panel.remove" && e.event == "do" && e.ok) {
            CHECK(e.origin == caliper_builder::CommandOrigin::ui);
            removed.push_back(e.args.value("id", std::string()));
        }
        if (e.event == "undo" && e.ok) ++undone;
    }
    CHECK(removed == std::vector<std::string>{"curves", "accuracy", "curves"});
    CHECK(undone == 3);
}

TEST_CASE("builder app: non-closable panel and Lock Layout hide close controls and refuse removal" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    const std::string root = app_root(exe, "builder-app-lock-closable");
    if (root.empty()) return;
    std::string window = "1440x900", shots = root + "/shots";
    if (const char* w = std::getenv(caliper_env::kTestWindow); w && *w) window = w;
    if (const char* d = std::getenv(caliper_env::kTestShots); d && *d) shots = d;
    std::filesystem::create_directories(root + "/ws/data");
    {
        std::ofstream csv(root + "/ws/data/run42_metrics.csv");
        csv << "step,loss\n";
        for (int i = 0; i < 40; ++i) csv << i << "," << 1.0 / (1 + i) << "\n";
    }
    {
        std::ofstream f(root + "/build.jsonl");
        f << R"({"name":"data.import","args":{"paths":["data/run42_metrics.csv"],"run":true}})" << "\n"
          << R"({"name":"blueprint.new","args":{"title":"Lock Test"}})" << "\n"
          << R"({"name":"source.add","args":{"id":"metrics","catalog":"table:run42_metrics"}})" << "\n"
          << R"({"name":"panel.create","args":{"id":"curves","primitive":"series","closable":false,"bind":{"x":"metrics.step","y":["metrics.loss"]}}})"
          << "\n"
          << R"({"name":"panel.create","args":{"id":"rows","primitive":"table","bind":{"rows":"metrics"}}})" << "\n"
          << R"({"name":"instrument.save","args":{"id":"lock-test","overwrite":true}})" << "\n"
          << R"({"name":"instrument.open","args":{"id":"lock-test"}})" << "\n";
    }
    // 1) Non-closable `curves` ignores Delete/Backspace and exposes no remove:curves.
    // 2) Clicking Lock Layout locks the instrument so even closable `rows` ignores Delete/Backspace.
    // 3) Clicking Lock Layout again unlocks so `remove:rows` works and undo restores it.
    const std::string script =
        "wait 60; page blueprint; wait 30; focus curves; key backspace; wait 10; "
        "click bar:lock; wait 10; focus rows; key backspace; wait 10; "
        "click bar:lock; wait 10; click remove:rows; wait 10; key cmd+z; wait 10; leave; wait 5; quit";
    const auto result = run_app(exe, root, script,
                                {{caliper_env::kCommandScript, root + "/build.jsonl"}, {caliper_env::kWindowSize, window},
                                 {caliper_env::kTestBlueprintUiShots, shots}});
    INFO("stderr tail: " << result.err.substr(result.err.size() > 4000 ? result.err.size() - 4000 : 0));
    REQUIRE(result.error.ok());
    if (result.err.find("[renderer] metal") == std::string::npos) {
        std::printf("caliper_builder_app skipped: no Metal device\n");
        return;
    }
    CHECK(result.status.success());
    CHECK(result.err.find("[ui] done") != std::string::npos);
    std::vector<std::string> removed;
    std::vector<bool> lock_states;
    for (const auto& e : caliper_builder::read_journal(root + "/ws/journal/commands.jsonl").events) {
        if (e.name == "panel.remove" && e.event == "do" && e.ok)
            removed.push_back(e.args.value("id", std::string()));
        if (e.name == "layout.lock" && e.event == "do" && e.ok)
            lock_states.push_back(e.args.value("locked", false));
    }
    CHECK(lock_states == std::vector<bool>{true, false});
    CHECK(removed == std::vector<std::string>{"rows"});
}

#ifdef __APPLE__
// The command lines of every process whose arguments this user can read
// (KERN_PROCARGS2), read without starting a process.
static std::string all_command_lines() {
    std::vector<pid_t> pids(4096);
    const int bytes = proc_listallpids(pids.data(), (int)(pids.size() * sizeof(pid_t)));
    const int n = bytes > 0 ? std::min<int>(bytes, (int)pids.size()) : 0;
    int argmax = 0;
    size_t len = sizeof argmax;
    int max_mib[2] = {CTL_KERN, KERN_ARGMAX};
    if (sysctl(max_mib, 2, &argmax, &len, nullptr, 0) != 0 || argmax <= 0) argmax = 1 << 20;
    std::string all, buf((size_t)argmax, '\0');
    for (int i = 0; i < n; ++i) {
        int mib[3] = {CTL_KERN, KERN_PROCARGS2, pids[i]};
        size_t size = buf.size();
        if (pids[i] > 0 && sysctl(mib, 3, buf.data(), &size, nullptr, 0) == 0) all.append(buf.data(), size).push_back('\n');
    }
    return all;
}

static std::string g_opened;   // what the test's opener was handed

// The link of Open in browser carries a launch code, which a command line
// would show to every local user (ps): it goes to the browser in this process,
// and no process holds it on its command line. The system's opener would open
// the person's browser, thus the test hands the link to its own.
TEST_CASE("builder app: Open in browser's link reaches the browser with no process holding it on a command line") {
    const std::string code = "opener_test_code_" + std::to_string((long)getpid()) + "_abcdefghijklmnop";
    const std::string url = "http://127.0.0.1:7341/v0/blueprint?token=" + code + "&instrument=training-run";
    REQUIRE(all_command_lines().find(code) == std::string::npos);
    caliper_host::set_url_opener([](const std::string& link, std::string*) {
        g_opened = link;
        return true;
    });
    std::vector<pid_t> children(256);
    const int before = proc_listchildpids(getpid(), children.data(), (int)(children.size() * sizeof(pid_t)));
    std::string why;
    const bool opened = caliper_host::open_in_default_browser(url, &why);
    const int after = proc_listchildpids(getpid(), children.data(), (int)(children.size() * sizeof(pid_t)));
    const std::string lines = all_command_lines();
    caliper_host::set_url_opener(nullptr);
    CHECK(opened);
    CHECK(g_opened == url);
    CHECK(after == before);
    CHECK(lines.find(code) == std::string::npos);
}
#endif

// Open in browser hands the browser only a link of the viewer on this
// machine's loopback API, in the characters such a link holds.
TEST_CASE("builder app: only a link of the browser viewer on loopback goes to the browser") {
    using caliper_host::viewer_link_openable;
    CHECK(viewer_link_openable("http://127.0.0.1:7341/v0/blueprint?token=abc_DEF-123&instrument=training-run"));
    CHECK_FALSE(viewer_link_openable("http://127.0.0.1:7341/v0/info?token=abc"));
    CHECK_FALSE(viewer_link_openable("http://localhost:7341/v0/blueprint?token=abc"));
    CHECK_FALSE(viewer_link_openable("https://127.0.0.1:7341/v0/blueprint?token=abc"));
    CHECK_FALSE(viewer_link_openable("http://127.0.0.1:/v0/blueprint?token=abc"));
    CHECK_FALSE(viewer_link_openable("http://127.0.0.1:123456/v0/blueprint?token=abc"));
    CHECK_FALSE(viewer_link_openable("http://127.0.0.1:7341/v0/blueprint?token=abc&instrument=x;rm"));
    CHECK_FALSE(viewer_link_openable("http://127.0.0.1:7341/v0/blueprint?token=a b"));
    std::string why;
    CHECK_FALSE(caliper_host::open_in_default_browser("file:///etc/hosts", &why));
    CHECK(why == "not a link of Caliper Web");
    // The instrument a link names is a workspace's instrument id: a lower-case letter,
    // then lower-case letters, digits, _ or -, 64 at most; never . or ..
    using caliper_host::viewer_instrument_id;
    CHECK(viewer_instrument_id("training-run"));
    CHECK(viewer_instrument_id("a_1"));
    CHECK(viewer_instrument_id(std::string(64, 'a')));
    const std::vector<std::string> bad_ids = {".", "..", "", "Run", "1run", "-run", "run.42", "run/42",
                                              std::string(65, 'a')};
    for (const std::string& bad : bad_ids) {
        CHECK_FALSE_MESSAGE(viewer_instrument_id(bad), bad);
        CHECK_FALSE_MESSAGE(viewer_link_openable("http://127.0.0.1:7341/v0/blueprint?token=abc&instrument=" + bad), bad);
    }
    CHECK_FALSE(viewer_link_openable("http://127.0.0.1:7341/v0/blueprint?token=abc&instrument=run&instrument=.."));
}

// The browser's opener is started with the standard descriptors only: a
// descriptor of the app that is not marked close-on-exec, such as a listening
// socket's, never reaches it or the browser it starts.
TEST_CASE("builder app: the browser's opener gets only the standard descriptors") {
    const std::string root = fresh_dir("builder-app-opener");
    const std::string out = root + "/fds.txt";
    int p[2];
    REQUIRE(::pipe(p) == 0);
    // Two descriptors without close-on-exec, as a careless one is, at numbers
    // the child's own (the listing's directory) never take.
    REQUIRE(::dup2(p[0], 57) == 57);
    REQUIRE(::dup2(p[1], 58) == 58);
    std::string why;
    REQUIRE_MESSAGE(caliper_host::spawn_detached({"/bin/sh", "-c", "ls /dev/fd > '" + out + "'"}, &why), why);
    std::string listed;
    for (int i = 0; i < 200 && listed.find('\n') == std::string::npos; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        listed = std::filesystem::exists(out) ? read_text(out) : std::string();
    }
    ::close(57);
    ::close(58);
    ::close(p[0]);
    ::close(p[1]);
    INFO("the child's descriptors: " << listed);
    std::vector<std::string> fds;
    {
        std::istringstream in(listed);
        for (std::string f; in >> f;) fds.push_back(f);
    }
    REQUIRE_FALSE(fds.empty());
    CHECK(std::find(fds.begin(), fds.end(), "57") == fds.end());
    CHECK(std::find(fds.begin(), fds.end(), "58") == fds.end());
    for (const char* std_fd : {"0", "1", "2"}) CHECK(std::find(fds.begin(), fds.end(), std_fd) != fds.end());
}

// Home from an instrument just made and saved: the start screen shows the
// project marked open, and Enter on its row returns to the instrument, the
// project's tab, while the start screen lists projects only.
TEST_CASE("builder app: Home from a new instrument shows its project open, and opening the project returns to it" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    if (!exe || !*exe) {
        std::printf("caliper_builder_app skipped: needs %s\n", caliper_env::kTestCaliperExe);
        return;
    }
    const char* offline = std::getenv(caliper_env::kAgentOffline);
    REQUIRE_MESSAGE((offline && std::string(offline) == "1"), "run this test through ctest, which sets the switch");
    const std::string root = fresh_dir("builder-app-home");
    const std::string data = root + "/files", shots = root + "/shots";
    for (const auto& d : {shots, root + "/data", root + "/apps"}) std::filesystem::create_directories(d);
    write_parquet(data + "/run42_metrics.parquet",
                  "SELECT range AS step, 0.1 + 2.0 * exp(-range / 50.0) AS loss FROM range(100)");
    const std::string script =
        "page landing; landing recent ws:OPEN; "
        "key enter; page blueprint; tabs none; click empty:new-instrument; page blueprint; "
        "click prop:blueprint.title; key cmd+a; type Training run; key enter; "
        "drop " + data + "/run42_metrics.parquet; pane source table:run42_metrics; "
        "click source:table:run42_metrics 0.6 0.5; click primitive:series; pane focus series; "
        "key cmd+s; dialog Save Instrument; key enter; tab ready training-run; click page:home; page landing; "
        "landing recent ws:OPEN; leave; shot home; "
        "key enter; page blueprint; tabs training-run; tab training-run; quit";
    caliper_builder::acp::SpawnOptions o;
    o.argv = {exe, "--hidden", "--workspace", root + "/ws"};
    o.env = {{caliper_env::kDataDir, root + "/data"},
             {caliper_env::kUserInstrumentsDir, root + "/apps"},
             {caliper_env::kWindowSize, "1440x900"},
             {caliper_env::kAgentOffline, "1"},
             {caliper_env::kTestBlueprintUi, script},
             {caliper_env::kTestBlueprintUiShots, shots},
             {caliper_env::kExitAfter, "150"}};
    caliper_builder::acp::RunLimits lim;
    lim.timeout_ms = 200000;
    lim.max_output_bytes = 16u << 20;
    const auto run = caliper_builder::acp::run_process(o, lim);
    INFO("stderr tail: " << run.err.substr(run.err.size() > 4000 ? run.err.size() - 4000 : 0));
    REQUIRE(run.error.ok());
    if (run.err.find("[renderer] metal") == std::string::npos) {
        std::printf("caliper_builder_app skipped: no Metal device\n");
        return;
    }
    CHECK(run.status.success());
    CHECK(run.err.find("[ui] Projects lists recent ws:OPEN") != std::string::npos);
    CHECK(run.err.find("[ui] the project tabs are training-run") != std::string::npos);
    CHECK(run.err.find("[ui] selected project tab training-run") != std::string::npos);
    CHECK(run.err.find("[ui] done") != std::string::npos);
    CHECK(std::filesystem::is_regular_file(root + "/ws/instruments/training-run/training-run.blueprint.toml"));
    CHECK(std::filesystem::is_regular_file(shots + "/home.png"));
}

// New Project asks "Save changes?" before it makes its folder, so Cancel
// leaves nothing on disk.
TEST_CASE("builder app: Open Project and New Project open their folder as the workspace and put it first in the recent "
          "projects"
#ifdef __APPLE__
          " (F2 for Open Project)"
#endif
          * doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    const std::string root = app_root(exe, "recent-projects");
    if (root.empty()) return;
    // Another project with one instrument, for Open Project.
    const std::string board = root + "/beta/instruments/board";
    std::filesystem::create_directories(board);
    std::ofstream(board + "/board.caliper.toml") << "[instrument]\nid = 'local.board'\nname = 'Board'\nversion = '1.0.0'\n"
                                                    "kind = 'blueprint'\nblueprint = 'board.blueprint.toml'\n";
    std::ofstream(board + "/board.blueprint.toml") << "caliper_blueprint = 4\n[instrument]\ntitle = 'Board'\n";
    const auto run = run_app(exe, root,
        "page landing; landing recent ws:OPEN; "
#ifdef __APPLE__
        "key f2; "
#else
        "click button:open-project; "
#endif
        "landing choose " + root + "/beta; page blueprint; tabs board; tab board; click page:home; page landing; "
        "landing recent beta:OPEN,ws; "
        "click button:new-project; click new-project:name; type gamma; click new-project:location; type " + root +
        "; click new-project:create; page blueprint; tabs none; click page:home; page landing; "
        "landing recent gamma:OPEN,beta,ws; "
        // New Project over unsaved changes asks first, and Cancel makes no folder.
        "key enter; page blueprint; click empty:new-instrument; hold empty:new-instrument until canvas; click page:home; page landing; "
        "click button:new-project; click new-project:name; type delta; click new-project:location; type " + root +
        "; click new-project:create; save until; save cancel; page landing; landing recent gamma:OPEN,beta,ws; quit");
    INFO("stderr tail: " << run.err.substr(run.err.size() > 4000 ? run.err.size() - 4000 : 0));
    REQUIRE(run.error.ok());
    if (run.err.find("[renderer] metal") == std::string::npos) {
        std::printf("caliper_builder_app skipped: no Metal device\n");
        return;
    }
    CHECK(run.status.success());
    CHECK(run.err.find("[ui] Projects lists recent beta:OPEN,ws") != std::string::npos);
    CHECK(run.err.find("[ui] selected project tab board") != std::string::npos);
    CHECK(run.err.find("[ui] the project tabs are none") != std::string::npos);
    CHECK(run.err.find("[ui] Projects lists recent gamma:OPEN,beta,ws") != std::string::npos);
    CHECK(run.err.find("[ui] done") != std::string::npos);
    CHECK(std::filesystem::is_directory(root + "/gamma"));
    CHECK(run.err.find("[save] Cancel: open delta is not done") != std::string::npos);
    CHECK_FALSE(std::filesystem::exists(root + "/delta"));
    // The list's file in the app-data folder, newest first.
    std::ifstream in(root + "/data/recent-projects.json");
    std::stringstream text;
    text << in.rdbuf();
    const std::string list = text.str();
    const size_t gamma = list.find("/gamma\""), beta = list.find("/beta\""), ws = list.find("/ws\"");
    REQUIRE(gamma != std::string::npos);
    REQUIRE(beta != std::string::npos);
    REQUIRE(ws != std::string::npos);
    CHECK(gamma < beta);
    CHECK(beta < ws);
}

// A project tab's menu holds the file actions that the start screen's
// Inspector held (Open as Copy, Duplicate, Rename, Remove), with the same
// dialogs and checks; a tab shows Original and unsaved as its marks.
TEST_CASE("builder app: a project tab's file actions preserve the original and save edited copies" * doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    const std::string root = app_root(exe, "saved-row-actions");
    if (root.empty()) return;
    caliper_host::BuiltInDemo demo;
    demo.id = "sample";
    demo.source_dir = root + "/source";
    const std::string folder = demo.source_dir + "/instruments/meter";
    std::filesystem::create_directories(folder);
    std::ofstream(demo.source_dir + "/demo.toml") << "caliper_demo = 1\n";
    const std::string original = "caliper_blueprint = 4\n[instrument]\ntitle = 'Meter'\n";
    std::ofstream(folder + "/meter.blueprint.toml") << original;
    std::ofstream(folder + "/meter.caliper.toml") <<
        "[instrument]\nid = 'sample.meter'\nname = 'Meter'\nversion = '1.0.0'\n"
        "kind = 'blueprint'\nblueprint = 'meter.blueprint.toml'\n";
    std::string workspace, error;
    REQUIRE_MESSAGE(caliper_host::materialize_demo_workspace(demo, root + "/demos", &workspace, &error), error);
    std::filesystem::copy(workspace, root + "/ws", std::filesystem::copy_options::recursive);

    const auto extra = root + "/ws/instruments/meter/alternate.caliper.toml";
    std::ofstream(extra) << "[instrument]\nid = 'sample.alternate'\nname = 'Alternate'\nversion = '1.0.0'\n"
                            "kind = 'blueprint'\nblueprint = 'meter.blueprint.toml'\n";
    const auto busy = root + "/lock-ready", held = root + "/lock-held", displayed = root + "/loading-shown";
    const auto proposed = root + "/copy-proposed", taken = root + "/copy-taken";
    const auto options = app_options(exe, root,
        // The project opens in its workspace on its first tab, the bundled original. The
        // alternate manifest is not a saved instrument: it has no tab and so no file actions.
        "setup dismiss; page landing; key enter; page blueprint; tab meter; tabs meter; tab marks meter Original; "
        "menu tab:meter; click tab-menu:open-copy; "
        "dialog Open as Copy; type Racing Copy; touch " + proposed + "; wait-file " + taken + "; "
        "key enter; dialog Open as Copy; key escape; menu tab:meter; click tab-menu:open-copy; "
        "dialog Open as Copy; type Meter; key enter; dialog Open as Copy; key escape; "
        "menu tab:meter; click tab-menu:open-copy; dialog Open as Copy; key enter; page blueprint; "
        "tab meter_copy; click tab:meter; tab meter; click tab:meter_copy; tab meter_copy; "
        "click bar:build; click prop:blueprint.description; type Tab edit; key enter; "
        "click tab:meter; save cancel; tab meter_copy; click tab:meter; save save; tab meter; click tab:meter_copy; tab meter_copy; "
        // Don't Save switches tabs. The focused race case in the page fixture
        // controls when the pending navigation completes.
        "click bar:build; click prop:blueprint.description; type Discard this; key enter; "
        "click tab:meter; save dont-save; tab meter; click tab:meter_copy; tab meter_copy; "
        "click page:home; page landing; key enter; page blueprint; tab meter_copy; "
        "tab marks meter_copy none; tab ready meter_copy; menu tab:meter_copy; "
        "click tab-menu:duplicate; dialog Duplicate; key enter; tab marks meter_copy_copy none; tab ready meter_copy_copy; "
        "menu tab:meter_copy_copy; click tab-menu:rename; dialog Rename; type spare; key enter; tab marks spare none; tab ready spare; "
        "menu tab:meter_copy; click tab-menu:duplicate; dialog Duplicate; key enter; tab marks meter_copy_copy_2 none; tab ready meter_copy_copy_2; "
        "menu tab:spare; click tab-menu:remove; dialog Remove; key enter; "
        "tabs meter,meter_copy,meter_copy_copy_2; worker idle; click tab:meter; tab meter; click bar:build; "
        "click prop:blueprint.title; key cmd+a; type Edited Meter; key enter; tab marks meter Original · unsaved; "
        // Home while another process holds the workspace's lock: the start screen
        // lists no project instruments, so it has no loading state. Enter on the
        // open project shows its page at once, with the loading cover until the
        // page can read the instrument, and then the instrument with its marks.
        "touch " + busy + "; wait-file " + held + "; click page:home; page landing; "
        "key enter; page blueprint; hold load:cover until load:cover; touch " + displayed + "; "
        "tab marks meter Original · unsaved; click bar:build; key cmd+z; "
        "click page:home; page landing; key enter; page blueprint; tab marks meter Original; click bar:build; key cmd+shift+z; "
        "click page:home; page landing; key enter; page blueprint; tab marks meter Original · unsaved; "
        "click bar:build; key cmd+s; dialog Save as Copy; type edited; key enter; page blueprint; tab marks edited none; tab ready edited; "
        "tab marks meter Original; click tab:meter; tab meter; click bar:build; click prop:blueprint.title; key cmd+a; "
        "type Before Leave; key enter; tab marks meter Original · unsaved; click page:new-instrument; "
        "save save; dialog Save as Copy; type retained; key enter; page blueprint; tab marks retained none; tab ready retained; quit");
    using namespace caliper_builder::acp;
    caliper_builder::Error spawn_error;
    auto app = Process::spawn(options, &spawn_error);
    REQUIRE_MESSAGE(app, spawn_error.message);
    app->close_stdin();
    // Read stderr events from the driver. EOF also ends the sequence when
    // the app exits before a checkpoint.
    std::thread stdout_reader([&] {
        char bytes[4096];
        size_t size = 0;
        for (;;) {
            const auto result = app->read_stdout(bytes, sizeof bytes, &size, -1);
            if (result == IoStatus::eof || result == IoStatus::error) return;
        }
    });
    std::optional<caliper_workspace::WorkspaceLock> lock;
    std::string log, partial;
    const std::string copy_event = "[ui] touch copy-proposed";
    const std::string lock_event = "[ui] touch lock-ready";
    const std::string cover_event = "[ui] touch loading-shown";
    std::vector<std::string> events;
    char bytes[4096];
    size_t size = 0;
    IoStatus read_status;
    for (;;) {
        read_status = app->read_stderr(bytes, sizeof bytes, &size, -1);
        if (read_status == IoStatus::eof || read_status == IoStatus::error) break;
        if (read_status != IoStatus::ok) continue;
        log.append(bytes, size);
        partial.append(bytes, size);
        size_t newline;
        while ((newline = partial.find('\n')) != std::string::npos) {
            const std::string line = partial.substr(0, newline);
            partial.erase(0, newline + 1);
            if (line == copy_event) {
                events.push_back(line);
                std::error_code ec;
                CHECK(std::filesystem::create_directory(root + "/ws/instruments/racing_copy", ec));
                std::ofstream{taken};
            } else if (line == lock_event) {
                events.push_back(line);
                std::error_code ec;
                lock.emplace(root + "/ws", ec);
                CHECK_FALSE(ec);
                std::ofstream{held};
            } else if (line == cover_event) {
                events.push_back(line);
                lock.reset();
            } else if (line.rfind("[ui] stopped:", 0) == 0) {
                ::kill(app->pid(), SIGTERM);
            }
        }
    }
    lock.reset();
    if (read_status == IoStatus::error) ::kill(app->pid(), SIGTERM);
    stdout_reader.join();
    ExitStatus status;
    REQUIRE(app->wait_for(-1, &status));
    INFO(log);
    if (log.find("[renderer] metal") == std::string::npos) {
        std::printf("caliper_builder_app skipped: no Metal device\n");
        return;
    }
    REQUIRE(status.success());
    REQUIRE(log.find("[ui] done") != std::string::npos);
    CHECK(events == std::vector<std::string>{copy_event, lock_event, cover_event});
    const auto files = root + "/ws/instruments/";
    CHECK(read_text(files + "meter/meter.blueprint.toml") == original);
    CHECK(std::filesystem::is_empty(files + "racing_copy"));
    const auto journal = caliper_builder::read_journal(root + "/ws/journal/commands.jsonl");
    std::vector<std::string> refused;
    for (const auto& event : journal.events)
        if (event.name == "instrument.copy" && !event.ok) refused.push_back(event.args.at("id").get<std::string>());
    CHECK(refused == std::vector<std::string>{"racing_copy"});
    CHECK(read_text(files + "meter_copy/meter_copy.blueprint.toml").find("Meter Copy") != std::string::npos);
    CHECK(read_text(files + "meter_copy/meter_copy.blueprint.toml").find("Tab edit") != std::string::npos);
    CHECK(read_text(files + "meter_copy/meter_copy.caliper.toml").find("Meter Copy") != std::string::npos);
    CHECK(read_text(files + "meter_copy_copy_2/meter_copy_copy_2.blueprint.toml").find("Meter Copy Copy 2") != std::string::npos);
    CHECK(read_text(files + "edited/edited.blueprint.toml").find("Edited Meter") != std::string::npos);
    CHECK_FALSE(std::filesystem::exists(files + "meter_copy_copy"));
    CHECK_FALSE(std::filesystem::exists(files + "spare"));
    CHECK(read_text(files + "retained/retained.blueprint.toml").find("Before Leave") != std::string::npos);
}

// Open in browser on a saved dashboard, in an app started without --api:
// the app starts Caliper API on loopback as the side chat does, and gives the
// link of the browser session to the test hook in place of the browser. The
// link carries a single-use launch code, never the person's session token,
// the API file's or the viewer's: it opens the blueprint page, which exchanges
// it once for the browser session, whose token reads the dashboard and
// nothing outside the person's own page.
// Without the hook, a hidden app refuses, says so, and starts nothing.
TEST_CASE("builder app: Open in browser gives a browser session's link, with the API it starts, to the test hook" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    if (!exe || !*exe) {
        std::printf("caliper_builder_app skipped: needs %s\n", caliper_env::kTestCaliperExe);
        return;
    }
    const char* offline = std::getenv(caliper_env::kAgentOffline);
    REQUIRE_MESSAGE((offline && std::string(offline) == "1"), "run this test through ctest, which sets the switch");
    const std::string root = fresh_dir("builder-app-browser");
    const std::string shots = root + "/shots", link_file = root + "/link.txt", done = root + "/done";
    for (const auto& d : {shots, root + "/data", root + "/apps"}) std::filesystem::create_directories(d);
    saved_dashboard(root);
    auto spawn = [&](bool hook, const std::string& script) {
        caliper_builder::acp::SpawnOptions o;
        o.argv = {exe, "--hidden", "--workspace", root + "/ws"};
        o.env = {{caliper_env::kDataDir, root + "/data"},
                 {caliper_env::kUserInstrumentsDir, root + "/apps"},
                 {caliper_env::kWindowSize, "1440x900"},
                 {caliper_env::kAgentOffline, "1"},
                 {caliper_env::kCommandScript, root + "/build.jsonl"},
                 {caliper_env::kTestBlueprintUi, script},
                 {caliper_env::kTestBlueprintUiShots, shots},
                 {caliper_env::kExitAfter, "150"}};
        if (hook) o.env.push_back({caliper_env::kTestOpenUrl, link_file});
        o.env_remove = {caliper_env::kApi};
        caliper_builder::acp::RunLimits lim;
        lim.timeout_ms = 200000;
        lim.max_output_bytes = 16u << 20;
        return caliper_builder::acp::run_process(o, lim);
    };

    // With the hook: the app runs on while the test opens the link.
    caliper_builder::acp::RunResult run;
    std::atomic<bool> ended{false};
    std::thread app([&] {
        run = spawn(true, "wait 60; page blueprint; wait 20; click page:browser; wait 20; leave; wait 5; shot browser; "
                          "wait-file " + done + "; quit");
        ended = true;
    });
    std::string url;
    for (int i = 0; i < 1800 && url.empty() && !ended; ++i) {
        std::ifstream in(link_file);
        std::string line;
        if (std::getline(in, line) && line.find("instrument=") != std::string::npos) url = line;
        else std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    // The link: the blueprint page on loopback, for this dashboard.
    const std::string base = "http://127.0.0.1:";
    int port = 0;
    std::string token, session;
    if (!url.empty()) {
        CHECK(url.rfind(base, 0) == 0);
        port = std::atoi(url.c_str() + base.size());
        CHECK(url.find("/v0/blueprint?") != std::string::npos);
        CHECK(query_value(url, "instrument") == "run42-dashboard");
        token = query_value(url, "token");   // the launch code
        // caliper_net::random_token() makes each token: 32 characters of
        // base64url from 24 random bytes (src/host/net/hub.h).
        CHECK(token.size() == 32);
        // It opens the page, which exchanges it once for the browser session.
        const std::string target = url.substr(url.find("/v0/blueprint"));
        const Answer page = http(port, "GET", target);
        CHECK(page.status == 200);
        CHECK(page.body.find("<html") != std::string::npos);
        const Answer exchanged = http(port, "POST", "/v0/session", "Authorization: Bearer " + token + "\r\nContent-Length: 0\r\n");
        REQUIRE(exchanged.status == 200);
        session = json::parse(exchanged.body, nullptr, false).value("token", std::string());
        CHECK(session.size() == 32);
        // The session reads the dashboard's blueprint as the person's own page does.
        const std::string body = R"({"instrument":"run42-dashboard"})";
        const Answer blueprint = http(port, "POST", "/v0/commands/blueprint.get",
                                 "Authorization: Bearer " + session + "\r\nContent-Type: application/json\r\nContent-Length: " +
                                     std::to_string(body.size()) + "\r\n",
                                 body);
        CHECK(blueprint.status == 200);
        CHECK(blueprint.body.find("\"ok\":true") != std::string::npos);
        CHECK(blueprint.body.find("curves") != std::string::npos);
        // Nothing else: the API's other endpoints refuse the session and the used code.
        CHECK(http(port, "GET", "/v0/info", "Authorization: Bearer " + session + "\r\n").status == 403);
        CHECK(http(port, "GET", "/v0/instruments", "Authorization: Bearer " + session + "\r\n").status == 403);
        CHECK(http(port, "GET", "/v0/info?token=" + token).status == 401);
        // Neither is the API file's token, which outside agents use, nor the
        // viewer token of the file's read-only blueprint_url.
        const json api_file = json::parse(read_text(root + "/data/api.json"), nullptr, false);
        REQUIRE(api_file.is_object());
        CHECK(api_file.value("port", 0) == port);
        CHECK(api_file.value("token", std::string()) != token);
        CHECK(api_file.value("token", std::string()) != session);
        CHECK(api_file.value("blueprint_url", std::string()).find(token) == std::string::npos);
        CHECK(api_file.value("blueprint_url", std::string()).find(session) == std::string::npos);
        // A second exchange of the code is refused, and it ends the session it opened.
        CHECK(http(port, "POST", "/v0/session", "Authorization: Bearer " + token + "\r\nContent-Length: 0\r\n").status == 401);
        CHECK(http(port, "POST", "/v0/commands/blueprint.get",
                   "Authorization: Bearer " + session + "\r\nContent-Type: application/json\r\nContent-Length: " +
                       std::to_string(body.size()) + "\r\n",
                   body).status == 401);
    }
    std::ofstream(done).close();
    app.join();
    INFO("stderr tail: " << run.err.substr(run.err.size() > 4000 ? run.err.size() - 4000 : 0));
    REQUIRE(run.error.ok());
    if (run.err.find("[renderer] metal") == std::string::npos) {
        std::printf("caliper_builder_app skipped: no Metal device\n");
        return;
    }
    REQUIRE_FALSE(url.empty());
    CHECK(run.status.success());
    CHECK(run.err.find("[ui] done") != std::string::npos);
    // The API was started for the browser, on loopback, with the line --api
    // prints; the person's session token is on that line and not in the link.
    CHECK(run.err.find("[browser] Caliper API started on 127.0.0.1:" + std::to_string(port)) != std::string::npos);
    const std::string person = token_after(run.out, "with the session token ");
    CHECK(person.size() == 32);   // caliper_net::random_token(), as above
    CHECK(person != token);
    CHECK(url.find(person) == std::string::npos);
    // The tokens are never written to standard error or into Activity's lines.
    CHECK(run.err.find(token) == std::string::npos);
    if (!session.empty()) CHECK(run.err.find(session) == std::string::npos);
    CHECK(std::filesystem::is_regular_file(shots + "/browser.png"));

    // Without the hook a hidden app opens nothing, says so, and starts no API.
    std::filesystem::remove(link_file);
    const auto refused = spawn(false, "wait 60; page blueprint; wait 20; click page:browser; wait 20; quit");
    INFO("stderr tail: " << refused.err.substr(refused.err.size() > 4000 ? refused.err.size() - 4000 : 0));
    CHECK(refused.status.success());
    CHECK(refused.err.find("[ui] done") != std::string::npos);
    CHECK(refused.err.find("[browser] not opened: the app runs hidden") != std::string::npos);
    CHECK(refused.out.find("[api] Caliper API on") == std::string::npos);
    CHECK_FALSE(std::filesystem::exists(link_file));
}

// The app holds one browser session at most. A second Open in browser
// ends the session of the first link, the page's return to the app (the
// driver's `browser back`, which the app's plate will send) ends the second,
// and quit takes the API with it. Each ended token is refused at once.
TEST_CASE("builder app: the browser session ends at a new link, at the page's return to the app and at quit" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    if (!exe || !*exe) {
        std::printf("caliper_builder_app skipped: needs %s\n", caliper_env::kTestCaliperExe);
        return;
    }
    const char* offline = std::getenv(caliper_env::kAgentOffline);
    REQUIRE_MESSAGE((offline && std::string(offline) == "1"), "run this test through ctest, which sets the switch");
    const std::string root = fresh_dir("builder-app-browser-session");
    const std::string link_file = root + "/link.txt";
    for (const auto& d : {root + "/data", root + "/apps"}) std::filesystem::create_directories(d);
    saved_dashboard(root);
    caliper_builder::acp::SpawnOptions o;
    o.argv = {exe, "--hidden", "--workspace", root + "/ws"};
    o.env = {{caliper_env::kDataDir, root + "/data"},
             {caliper_env::kUserInstrumentsDir, root + "/apps"},
             {caliper_env::kWindowSize, "1440x900"},
             {caliper_env::kAgentOffline, "1"},
             {caliper_env::kCommandScript, root + "/build.jsonl"},
             {caliper_env::kTestOpenUrl, link_file},
             {caliper_env::kTestBlueprintUi,
              "wait 60; page blueprint; wait 20; click page:browser; wait-file " + root + "/first; click page:browser; "
              "wait-file " + root + "/second; browser back; wait-file " + root + "/back; quit"},
             {caliper_env::kExitAfter, "150"}};
    o.env_remove = {caliper_env::kApi};
    caliper_builder::acp::RunLimits lim;
    lim.timeout_ms = 200000;
    lim.max_output_bytes = 16u << 20;
    caliper_builder::acp::RunResult run;
    std::atomic<bool> ended{false};
    std::thread app([&] {
        run = caliper_builder::acp::run_process(o, lim);
        ended = true;
    });
    // The nth link the app handed to the hook, once it is there; "" when the app ended first.
    auto link = [&](size_t n) {
        while (!ended) {
            std::ifstream in(link_file);
            std::vector<std::string> lines;
            for (std::string line; std::getline(in, line);)
                if (line.find("instrument=") != std::string::npos) lines.push_back(line);
            if (lines.size() >= n) return lines[n - 1];
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        return std::string();
    };
    int port = 0;
    auto open_session = [&](const std::string& url) {
        port = std::atoi(url.c_str() + std::string("http://127.0.0.1:").size());
        const Answer a = http(port, "POST", "/v0/session",
                              "Authorization: Bearer " + query_value(url, "token") + "\r\nContent-Length: 0\r\n");
        return a.status == 200 ? json::parse(a.body, nullptr, false).value("token", std::string()) : std::string();
    };
    auto page = [&](const std::string& t) { return http(port, "GET", "/v0/blueprint", "Authorization: Bearer " + t + "\r\n").status; };
    std::string first, second;
    const std::string first_link = link(1);
    if (!first_link.empty()) {
        first = open_session(first_link);
        CHECK(first.size() == 32);
        CHECK(page(first) == 200);
    }
    std::ofstream(root + "/first").close();
    const std::string second_link = link(2);
    if (!second_link.empty()) {
        // The new link ended the first session; its code still opens the second.
        CHECK(page(first) == 401);
        second = open_session(second_link);
        CHECK(second.size() == 32);
        CHECK(page(second) == 200);
        CHECK(open_session(first_link).empty());
    }
    std::ofstream(root + "/second").close();
    if (!second.empty()) {
        // Hang guard: bounds the wait for the driver's step, not a speed bar.
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (page(second) == 200 && std::chrono::steady_clock::now() < end && !ended)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        CHECK(page(second) == 401);
        CHECK(http(port, "DELETE", "/v0/session", "Authorization: Bearer " + second + "\r\n").status == 401);
    }
    std::ofstream(root + "/back").close();
    app.join();
    INFO("stderr tail: " << run.err.substr(run.err.size() > 4000 ? run.err.size() - 4000 : 0));
    REQUIRE(run.error.ok());
    if (run.err.find("[renderer] metal") == std::string::npos) {
        std::printf("caliper_builder_app skipped: no Metal device\n");
        return;
    }
    REQUIRE_FALSE(second.empty());
    CHECK(run.status.success());
    CHECK(run.err.find("[ui] done") != std::string::npos);
    CHECK(run.err.find("[browser] the browser session ended: the page came back to the app") != std::string::npos);
    // After quit nothing answers on the port, the session's token included.
    CHECK(page(second) == 0);
    CHECK(run.err.find(first) == std::string::npos);
    CHECK(run.err.find(second) == std::string::npos);
}

// Open in browser when the app cannot hand over a link (here the test hook's
// file cannot be written) gives no link out, so it stops the API that it
// alone started, and its API file goes with it, while the app runs on.
TEST_CASE("builder app: Open in browser stops the API it started when no link is handed over" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    const std::string root = app_root(exe, "builder-app-browser-refused");
    if (root.empty()) return;
    saved_dashboard(root);
    const auto run = run_app(exe, root,
                             "wait 60; page blueprint; wait 20; click page:browser; wait 20; files " + root +
                                 "/data api.json 0; quit",
                             {{caliper_env::kCommandScript, root + "/build.jsonl"},
                              {caliper_env::kTestOpenUrl, root + "/no-such-folder/link.txt"}});
    INFO("stderr tail: " << run.err.substr(run.err.size() > 4000 ? run.err.size() - 4000 : 0));
    REQUIRE(run.error.ok());
    if (run.err.find("[renderer] metal") == std::string::npos) {
        std::printf("caliper_builder_app skipped: no Metal device\n");
        return;
    }
    CHECK(run.status.success());
    CHECK(run.err.find("[browser] Caliper API started on 127.0.0.1:") != std::string::npos);
    CHECK(run.err.find("[browser] Caliper API stopped on 127.0.0.1:") != std::string::npos);
    CHECK(run.err.find("[ui] done") != std::string::npos);
    CHECK_FALSE(std::filesystem::exists(root + "/data/api.json"));
}

// An agent that opens the dashboard the blueprint page already shows keeps its row
// ACTIVE: the page matches the shown instrument's entry whether it is READY or
// already ACTIVE.
TEST_CASE("builder app: an agent's instrument.open of the dashboard on screen keeps its row ACTIVE" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    const std::string root = app_root(exe, "builder-app-active");
    if (root.empty()) return;
    saved_dashboard(root);
    const std::string ready = root + "/ready", done = root + "/done";
    caliper_builder::acp::RunResult run;
    std::atomic<bool> ended{false};
    std::thread app([&] {
        run = run_app(exe, root, "wait 60; page blueprint; wait 30; touch " + ready + "; wait-file " + done + "; quit",
                      {{caliper_env::kCommandScript, root + "/build.jsonl"}}, {"--api", "--api-port", "0"});
        ended = true;
    });
    for (int i = 0; i < 1800 && !ended && !std::filesystem::exists(ready); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    std::string before, after;
    bool opened = false;
    if (std::filesystem::exists(ready)) {
        const json api = json::parse(read_text(root + "/data/api.json"), nullptr, false);
        const int port = api.is_object() ? api.value("port", 0) : 0;
        const std::string auth = "Authorization: Bearer " + (api.is_object() ? api.value("token", std::string()) : "") + "\r\n";
        const auto status_of = [&] {
            const Answer a = http(port, "GET", "/v0/instruments", auth);
            const json j = json::parse(a.body, nullptr, false);
            if (j.is_object() && j.contains("instruments"))
                for (const auto& e : j["instruments"])
                    if (e.value("id", std::string()) == "local.run42-dashboard") return e.value("status", std::string());
            return std::string("missing");
        };
        before = status_of();
        const std::string body = R"({"id":"run42-dashboard"})";
        const Answer open = http(port, "POST", "/v0/commands/instrument.open",
                                 auth + "Content-Type: application/json\r\nContent-Length: " +
                                     std::to_string(body.size()) + "\r\n",
                                 body);
        opened = open.status == 200 && open.body.find("\"ok\":true") != std::string::npos;
        after = status_of();   // a later frame than the one that ran the open
    }
    std::ofstream(done).close();
    app.join();
    INFO("stderr tail: " << run.err.substr(run.err.size() > 4000 ? run.err.size() - 4000 : 0));
    REQUIRE(run.error.ok());
    if (run.err.find("[renderer] metal") == std::string::npos) {
        std::printf("caliper_builder_app skipped: no Metal device\n");
        return;
    }
    CHECK(before == "ACTIVE");
    CHECK(opened);
    CHECK(after == "ACTIVE");
    CHECK(run.status.success());
    CHECK(run.err.find("[ui] done") != std::string::npos);
}

// An agent's new dashboard never ends the person's running instrument: on an
// instrument library's page the blueprint opens in the session, the page stays, and
// the app says so; Home, then F6 Dashboard on the landing, shows it. The
// instrument is the first one with a library beside the app.
TEST_CASE("builder app: an agent's new dashboard leaves the person's instrument page" * doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    const std::string root = app_root(exe, "builder-app-agent-instrument");
    if (root.empty()) return;
    // An instrument with a library beside the app, whichever the build made: the host
    // names none, so its id comes from its manifest.
    std::string instrument;
    std::error_code ec;
    for (const auto& f : std::filesystem::directory_iterator(std::filesystem::path(exe).parent_path() / "instruments", ec)) {
        if (!instrument.empty() || f.path().string().find(".caliper.toml") == std::string::npos) continue;
        std::istringstream in(read_text(f.path().string()));
        for (std::string line; std::getline(in, line) && instrument.empty();) {
            const size_t q = line.find('"');
            if (line.rfind("id", 0) == 0 && q != std::string::npos && line.find('"', q + 1) != std::string::npos)
                instrument = line.substr(q + 1, line.find('"', q + 1) - q - 1);
        }
    }
    if (instrument.empty()) {
        std::printf("caliper_builder_app: the instrument page case is not run: no instrument with a library beside the app\n");
        return;
    }
    const std::string results = root + "/results.jsonl";
    std::ofstream(root + "/agent.jsonl")
        << R"({"name":"blueprint.new","origin":"agent","args":{"title":"Agent board"}})" << "\n";
    const auto run = run_app(exe, root,
                             "page instrument; wait-file " + results + "; page instrument; leave; "
                             "shot instrument; click page:home; page landing; key enter; page blueprint; item bar:build present; shot back; quit",
                             {{caliper_env::kAutolaunch, instrument},
                              {caliper_env::kCommandScript, root + "/agent.jsonl"},
                              {caliper_env::kCommandResults, results}});
    INFO("stderr tail: " << run.err.substr(run.err.size() > 4000 ? run.err.size() - 4000 : 0));
    REQUIRE(run.error.ok());
    if (run.err.find("[renderer] metal") == std::string::npos) {
        std::printf("caliper_builder_app skipped: no Metal device\n");
        return;
    }
    CHECK(run.status.success());
    CHECK(read_text(results).find("\"ok\":true") != std::string::npos);
    CHECK(run.err.find("[blueprint] an agent opened Agent board; the instrument's page stays") != std::string::npos);
    CHECK(run.err.find("[ui] done") != std::string::npos);
}

// Open in browser opens the saved file, so once a link is out and the dashboard has
// unsaved changes, the page says that the browser shows the saved instrument.
TEST_CASE("builder app: with unsaved changes the page says the browser shows the saved instrument" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    const std::string root = app_root(exe, "builder-app-browser-note");
    if (root.empty()) return;
    saved_dashboard(root);
    const std::string link = root + "/link.txt";
    const auto run = run_app(exe, root,
                             "page blueprint; browser note none; click page:browser; wait-file " + link +
                                 "; browser note none; click bar:build; click prop:blueprint.title; key cmd+a; "
                                 "type Run 43; key enter; browser note the browser shows the saved instrument; "
                                 "leave; shot note; quit",
                             {{caliper_env::kCommandScript, root + "/build.jsonl"}, {caliper_env::kTestOpenUrl, link}});
    INFO("stderr tail: " << run.err.substr(run.err.size() > 4000 ? run.err.size() - 4000 : 0));
    REQUIRE(run.error.ok());
    if (run.err.find("[renderer] metal") == std::string::npos) {
        std::printf("caliper_builder_app skipped: no Metal device\n");
        return;
    }
    CHECK(run.status.success());
    CHECK(run.err.find("[ui] the browser note is \"the browser shows the saved instrument\"") != std::string::npos);
    CHECK(run.err.find("[ui] done") != std::string::npos);
}

#endif
