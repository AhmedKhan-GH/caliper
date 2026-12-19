// The widget agent's settings in the hidden app (suite "app"), with the
// person's input played by CALIPER_TEST_BLUEPRINT_UI:
//   - ⌘K on a panel with no provider set up offers Setup, and Setup opens the
//     settings, which then show "No provider"; nothing starts an agent and no
//     key store but the hidden app's in-memory one is used;
//   - with the Ollama preset on loopback chosen in widget-agent.json, the
//     settings show the Shared GPU note while the app is attached to the
//     stream of caliper-attention-producer, and not after the stream is
//     detached (Detach on the live page; Home keeps it attached).
// It needs the caliper executable (CALIPER_TEST_CALIPER_EXE), and the second
// case the producer (CALIPER_TEST_PRODUCER_EXE) and the built instruments
// (CALIPER_TEST_INSTRUMENTS), as the side chat's live case; without Metal both
// say they are skipped. No case reaches a model or uses a key.
#include "../../env_gen.h"
#include "builder/agent_settings.h"
#include "builder/tests/fake_model_server.h"

#include "blueprint_test_workspace.h"

#include <caliper_builder/acp/subprocess.h>

#include <doctest/doctest.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <string>

using namespace blueprint_test;
using nlohmann::json;
namespace acp = caliper_builder::acp;

#ifndef _WIN32

namespace {

bool metal(const std::string& err) { return err.find("[renderer] metal") != std::string::npos; }

}  // namespace

TEST_CASE("agent settings app: Setup in ⌘K's no-provider state opens the settings" * doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    if (!exe || !*exe) {
        std::printf("caliper_agent_settings_app skipped: needs %s\n", caliper_env::kTestCaliperExe);
        return;
    }
    const char* offline = std::getenv(caliper_env::kAgentOffline);
    REQUIRE_MESSAGE((offline && std::string(offline) == "1"), "run this test through ctest, which sets the switch");
    const std::string root = fresh_dir("agent-settings-app");
    const std::string ws = root + "/ws";
    {
        auto s = dashboard_workspace(ws, root + "/data-files");
        ok(*s, "instrument.save", {{"id", "run42-dashboard"}, {"overwrite", true}});
        s->close();
    }
    std::filesystem::create_directories(root + "/data");
    std::filesystem::create_directories(root + "/apps");
    std::filesystem::create_directories(root + "/shots");
    acp::SpawnOptions o;
    o.argv = {exe, "--hidden", "--api", "--api-port", "0", "--workspace", ws};
    o.env = {{caliper_env::kDataDir, root + "/data"},
             {caliper_env::kUserInstrumentsDir, root + "/apps"},
             {caliper_env::kWindowSize, "960x600"},
             {caliper_env::kAutolaunch, "local.run42-dashboard"},
             {caliper_env::kAgentOffline, "1"},
             {caliper_env::kAgentPython, CALIPER_BUILDER_TEST_PYTHON},
             {caliper_env::kTestBlueprintUi,
              "wait 60; focus curves; wait 3; key cmd+k; until unavailable; wait 5; widget Setup; settings until open; "
              "settings until state No provider; wait 5; shot setup; key escape; wait 5; settings close; quit"},
             {caliper_env::kTestBlueprintUiShots, root + "/shots"},
             {caliper_env::kExitAfter, "100"}};
    o.env_remove = {caliper_env::kAgentTestScript, "ANTHROPIC_API_KEY", caliper_env::kModelApiKey, "OPENAI_API_KEY"};
    acp::RunLimits lim;
    lim.timeout_ms = 150000;
    const auto run = acp::run_process(o, lim);
    INFO("stderr tail: " << run.err.substr(run.err.size() > 6000 ? run.err.size() - 6000 : 0));
    REQUIRE(run.error.ok());
    if (!metal(run.err)) {
        std::printf("caliper_agent_settings_app skipped: no Metal device\n");
        return;
    }
    CHECK(run.status.success());
    CHECK(run.err.find("[ui] the surface is unavailable") != std::string::npos);
    CHECK(run.err.find("[ui] pressed Setup") != std::string::npos);
    CHECK(run.err.find("[ui] the settings are open") != std::string::npos);
    CHECK(run.err.find("[ui] the settings' state is No provider") != std::string::npos);
    CHECK(run.err.find("settings open") != std::string::npos);   // the shot's facts
    CHECK(run.err.find("[ui] done") != std::string::npos);
    // Nothing was stored: no preset was chosen, so the settings file is absent
    // or holds no provider, and never a key.
    const std::string file = root + "/data/widget-agent.json";
    if (std::filesystem::exists(file)) CHECK(read_text(file).find("sk-") == std::string::npos);
}

TEST_CASE("agent settings app: a changed setting ends the widget agent at once, and the next ⌘K makes it anew" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    if (!exe || !*exe) {
        std::printf("caliper_agent_settings_app skipped: needs %s\n", caliper_env::kTestCaliperExe);
        return;
    }
    if (std::string(CALIPER_BUILDER_TEST_PYTHON).empty()) {
        // Not a skip of the whole entry: the other cases still count.
        std::printf("caliper_agent_settings_app: the settings-change case is not run: it needs "
                    "CALIPER_BUILDER_TEST_PYTHON for the agent the second ⌘K makes\n");
        return;
    }
    const char* offline = std::getenv(caliper_env::kAgentOffline);
    REQUIRE_MESSAGE((offline && std::string(offline) == "1"), "run this test through ctest, which sets the switch");
    const std::string root = fresh_dir("agent-settings-change");
    const std::string ws = root + "/ws";
    {
        auto s = dashboard_workspace(ws, root + "/data-files");
        ok(*s, "instrument.save", {{"id", "run42-dashboard"}, {"overwrite", true}});
        s->close();
    }
    const std::string data = root + "/data";
    std::filesystem::create_directories(data);
    std::filesystem::create_directories(root + "/apps");
    // ⌘K with no provider, then Setup; choosing a preset with the prompt still
    // open closes it at once. ⌘K after the settings close makes the agent from
    // them (a server on loopback, which is never asked anything here), and
    // holds an API file of the sidecar's own; changing the model again drops
    // that agent at once, and its file and token go with it.
    const std::string files = "files " + data + " api-agent- ";
    acp::SpawnOptions o;
    o.argv = {exe, "--hidden", "--api", "--api-port", "0", "--workspace", ws};
    o.env = {{caliper_env::kDataDir, data},
             {caliper_env::kUserInstrumentsDir, root + "/apps"},
             {caliper_env::kWindowSize, "960x600"},
             {caliper_env::kAutolaunch, "local.run42-dashboard"},
             {caliper_env::kAgentOffline, "1"},
             {caliper_env::kAgentPython, CALIPER_BUILDER_TEST_PYTHON},
             {caliper_env::kTestBlueprintUi,
              "wait 60; focus curves; wait 3; key cmd+k; until unavailable; " + files + "0; widget Setup; "
              "settings until open; settings preset ollama; until idle; settings model local-model; settings close; "
              "wait 3; key cmd+k; until prompt; " + files + "1; settings model other-model; until idle; " + files +
              "0; key cmd+k; until prompt; " + files + "1; quit"},
             {caliper_env::kExitAfter, "100"}};
    o.env_remove = {caliper_env::kAgentTestScript, "ANTHROPIC_API_KEY", caliper_env::kModelApiKey, "OPENAI_API_KEY"};
    acp::RunLimits lim;
    lim.timeout_ms = 150000;
    const auto run = acp::run_process(o, lim);
    INFO("stderr tail: " << run.err.substr(run.err.size() > 6000 ? run.err.size() - 6000 : 0));
    REQUIRE(run.error.ok());
    if (!metal(run.err)) {
        std::printf("caliper_agent_settings_app skipped: no Metal device\n");
        return;
    }
    CHECK(run.status.success());
    const size_t unavailable = run.err.find("[ui] the surface is unavailable");
    const size_t chosen = run.err.find("[ui] settings preset ollama");
    const size_t closed = run.err.find("[ui] the surface is idle", chosen == std::string::npos ? 0 : chosen);
    const size_t prompt = run.err.find("[ui] the surface is prompt");
    CHECK(unavailable != std::string::npos);
    CHECK(chosen != std::string::npos);
    CHECK(closed != std::string::npos);
    CHECK(prompt != std::string::npos);
    CHECK(unavailable < chosen);
    CHECK(chosen < closed);
    CHECK(closed < prompt);
    CHECK(run.err.find("[ui] 1 file api-agent-*") != std::string::npos);
    CHECK(run.err.find("[ui] done") != std::string::npos);
    // The settings hold the last choice, and never a key.
    const std::string saved = read_text(data + "/widget-agent.json");
    CHECK(saved.find("other-model") != std::string::npos);
    CHECK(saved.find("sk-") == std::string::npos);
}

TEST_CASE("agent settings app: List and Probe from the input driver, and a wait that ends at a settled state" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    if (!exe || !*exe || std::string(CALIPER_BUILDER_TEST_PYTHON).empty()) {
        std::printf("caliper_agent_settings_app: the List and Probe case is not run: it needs "
                    "%s and CALIPER_BUILDER_TEST_PYTHON\n",
                    caliper_env::kTestCaliperExe);
        return;
    }
    const char* offline = std::getenv(caliper_env::kAgentOffline);
    REQUIRE_MESSAGE((offline && std::string(offline) == "1"), "run this test through ctest, which sets the switch");
    std::string why;
    auto server = caliper_host::test::FakeModelServer::start(CALIPER_BUILDER_TEST_PYTHON,
                                                             std::string(CALIPER_BUILDER_SOURCE_DIR) + "/agent",
                                                             {"--models", "local-a,local-b", "--ollama-show"}, &why);
    REQUIRE_MESSAGE(server, why);
    const std::string root = fresh_dir("agent-settings-probe");
    const std::string ws = root + "/ws";
    {
        auto s = dashboard_workspace(ws, root + "/data-files");
        ok(*s, "instrument.save", {{"id", "run42-dashboard"}, {"overwrite", true}});
        s->close();
    }
    std::filesystem::create_directories(root + "/data");
    std::filesystem::create_directories(root + "/apps");
    // The Ollama preset on the fake server, chosen before the app starts.
    caliper_host::AgentSettingsData d;
    d.preset = "ollama";
    d.providers["ollama"] = {server->base_url(), "local-b", ""};
    REQUIRE(caliper_host::write_agent_settings(root + "/data/widget-agent.json", d));
    // ⌘K without --api has no agent to start: the wait for the prompt ends at
    // once on unavailable, a state that does not change by itself.
    acp::SpawnOptions o;
    o.argv = {exe, "--hidden", "--workspace", ws};
    o.env = {{caliper_env::kDataDir, root + "/data"},
             {caliper_env::kUserInstrumentsDir, root + "/apps"},
             {caliper_env::kWindowSize, "960x600"},
             {caliper_env::kAutolaunch, "local.run42-dashboard"},
             {caliper_env::kAgentOffline, "1"},
             {caliper_env::kAgentPython, CALIPER_BUILDER_TEST_PYTHON},
             {caliper_env::kTestBlueprintUi,
              "wait 60; settings open; settings list; settings until done 60; settings probe; settings until done 60; "
              "settings close; focus curves; wait 3; key cmd+k; until prompt 600"},
             {caliper_env::kExitAfter, "100"}};
    o.env_remove = {caliper_env::kAgentTestScript, "ANTHROPIC_API_KEY", caliper_env::kModelApiKey, "OPENAI_API_KEY"};
    acp::RunLimits lim;
    lim.timeout_ms = 150000;
    const auto t0 = std::chrono::steady_clock::now();
    const auto run = acp::run_process(o, lim);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    INFO("stderr tail: " << run.err.substr(run.err.size() > 6000 ? run.err.size() - 6000 : 0));
    REQUIRE(run.error.ok());
    if (!metal(run.err)) {
        std::printf("caliper_agent_settings_app skipped: no Metal device\n");
        return;
    }
    // The list, then the probe's answer as the settings show it.
    CHECK(run.err.find("[ui] settings list") != std::string::npos);
    CHECK(run.err.find("[ui] the settings are done: tools unknown (unknown), vision unknown (unknown), context 32768 "
                       "(preset), 2 models, state none") != std::string::npos);
    CHECK(run.err.find("[ui] the settings are done: tools yes (probe), vision yes (probe), context 32768 (preset), "
                       "2 models, state none") != std::string::npos);
    // The wait of 600 seconds ended at once, on a state that does not change
    // by itself: the driver says so, where a wait that ran out says only
    // what the surface showed.
    CHECK(run.err.find("[ui] stopped: until prompt 600: the surface is unavailable, not prompt, a state that does "
                       "not change by itself") != std::string::npos);
    // A backstop only: the app closes itself at CALIPER_EXIT_AFTER, well
    // inside the process's limit and the wait's 600 seconds.
    CHECK_FALSE(run.timed_out);
    CHECK(seconds < 600);
}

TEST_CASE("agent settings app: the Shared GPU note while a live run is attached" * doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    const char* producer_exe = std::getenv(caliper_env::kTestProducerExe);
    const char* instruments = std::getenv(caliper_env::kTestInstruments);
    if (!exe || !*exe || !producer_exe || !*producer_exe || !instruments || !*instruments) {
        // Not a skip of the whole entry: the first case still counts.
        std::printf("caliper_agent_settings_app: the live case is not run: it needs %s and "
                    "%s (macOS)\n",
                    caliper_env::kTestProducerExe, caliper_env::kTestInstruments);
        return;
    }
    const std::string root = fresh_dir("agent-settings-live");
    std::filesystem::create_directories(root + "/data");
    std::filesystem::create_directories(root + "/apps");
    std::filesystem::create_directories(root + "/ws");
    // The Ollama preset on loopback; no request is made to it.
    caliper_host::AgentSettingsData d;
    d.preset = "ollama";
    d.providers["ollama"] = {"http://127.0.0.1:9/v1", "local-model", ""};
    REQUIRE(caliper_host::write_agent_settings(root + "/data/widget-agent.json", d));

    // The training script's stand-in.
    acp::SpawnOptions po;
    po.argv = {producer_exe, "--layers", "2", "--heads", "4", "--tokens", "16", "--hz", "8"};
    caliper_builder::Error e;
    std::unique_ptr<acp::Process> producer = acp::Process::spawn(po, &e);
    REQUIRE_MESSAGE(producer, e.message);
    std::string out, link;
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (link.empty() && std::chrono::steady_clock::now() < until) {
        char b[4096];
        std::size_t got = 0;
        if (producer->read_stdout(b, sizeof b, &got, 100) == acp::IoStatus::ok) out.append(b, got);
        if (producer->read_stderr(b, sizeof b, &got, 10) == acp::IoStatus::ok) out.append(b, got);
        const size_t at = out.find("[producer] hub ");
        if (at != std::string::npos && out.find('\n', at) != std::string::npos) {
            const size_t s = at + std::string("[producer] hub ").size();
            link = out.substr(s, out.find('\n', at) - s);
        }
    }
    REQUIRE_MESSAGE(!link.empty(), out);

    acp::SpawnOptions o;
    o.argv = {exe, "--hidden", "--instruments", instruments, "--url", link, "--workspace", root + "/ws"};
    o.env = {{caliper_env::kDataDir, root + "/data"},
             {caliper_env::kUserInstrumentsDir, root + "/apps"},
             {caliper_env::kWindowSize, "960x600"},
             {caliper_env::kAgentOffline, "1"},
             {caliper_env::kTestBlueprintUi,
              "page live; settings until note Shared GPU; settings open; wait 5; shot live; settings close; "
              "click page:detach; page landing; settings until note none; quit"},
             {caliper_env::kTestBlueprintUiShots, root},
             {caliper_env::kExitAfter, "100"}};
    o.env_remove = {caliper_env::kAgentTestScript, "ANTHROPIC_API_KEY", caliper_env::kModelApiKey, "OPENAI_API_KEY"};
    acp::RunLimits lim;
    lim.timeout_ms = 150000;
    const auto run = acp::run_process(o, lim);
    producer->terminate(2000);
    INFO("stderr tail: " << run.err.substr(run.err.size() > 6000 ? run.err.size() - 6000 : 0));
    REQUIRE(run.error.ok());
    if (!metal(run.err)) {
        std::printf("caliper_agent_settings_app skipped: no Metal device\n");
        return;
    }
    CHECK(run.status.success());
    const size_t attached = run.err.find("[ui] the settings' note is Shared GPU");
    const size_t detached = run.err.find("[ui] the settings' note is none");
    CHECK(attached != std::string::npos);
    CHECK(detached != std::string::npos);
    CHECK(attached < detached);
    CHECK(run.err.find("[ui] done") != std::string::npos);
}

TEST_CASE("agent settings app: first-run local Ollama offers Use Ollama for ⌘K and the side chat" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    if (!exe || !*exe || std::string(CALIPER_BUILDER_TEST_PYTHON).empty()) {
        std::printf("caliper_agent_settings_app: the Ollama offer case is not run: it needs "
                    "%s and CALIPER_BUILDER_TEST_PYTHON\n",
                    caliper_env::kTestCaliperExe);
        return;
    }
    const char* offline = std::getenv(caliper_env::kAgentOffline);
    REQUIRE_MESSAGE((offline && std::string(offline) == "1"), "run this test through ctest, which sets the switch");
    std::string why;
    auto server = caliper_host::test::FakeModelServer::start(
        CALIPER_BUILDER_TEST_PYTHON, std::string(CALIPER_BUILDER_SOURCE_DIR) + "/agent",
        {"--models", "local-qwen", "--ollama-tags"}, &why);
    REQUIRE_MESSAGE(server, why);

    // 1. ⌘K first run: no widget-agent.json, local Ollama answers -> NO PROVIDER offers Use Ollama -> prompt.
    {
        const std::string root = fresh_dir("agent-ollama-first-run-widget");
        const std::string ws = root + "/ws";
        {
            auto s = dashboard_workspace(ws, root + "/data-files");
            ok(*s, "instrument.save", {{"id", "run42-dashboard"}, {"overwrite", true}});
            s->close();
        }
        std::filesystem::create_directories(root + "/data");
        std::filesystem::create_directories(root + "/apps");
        acp::SpawnOptions o;
        o.argv = {exe, "--hidden", "--api", "--api-port", "0", "--workspace", ws};
        o.env = {{caliper_env::kDataDir, root + "/data"},
                 {caliper_env::kUserInstrumentsDir, root + "/apps"},
                 {caliper_env::kWindowSize, "960x600"},
                 {caliper_env::kAutolaunch, "local.run42-dashboard"},
                 {caliper_env::kAgentOffline, "1"},
                 {caliper_env::kAgentPython, CALIPER_BUILDER_TEST_PYTHON},
                 {caliper_env::kTestOllamaUrl, server->base_url()},
                 {caliper_env::kTestBlueprintUi,
                  "wait 60; settings until ollama; focus curves; wait 3; key cmd+k; until unavailable; "
                  "widget Use Ollama; until prompt; quit"},
                 {caliper_env::kExitAfter, "100"}};
        o.env_remove = {caliper_env::kAgentTestScript, "ANTHROPIC_API_KEY", caliper_env::kModelApiKey, "OPENAI_API_KEY"};
        acp::RunLimits lim;
        lim.timeout_ms = 150000;
        const auto run = acp::run_process(o, lim);
        INFO("stderr tail: " << run.err.substr(run.err.size() > 6000 ? run.err.size() - 6000 : 0));
        REQUIRE(run.error.ok());
        if (!metal(run.err)) {
            std::printf("caliper_agent_settings_app skipped: no Metal device\n");
            return;
        }
        CHECK(run.status.success());
        CHECK(run.err.find("[ui] the settings detected local Ollama") != std::string::npos);
        CHECK(run.err.find("[ui] pressed Use Ollama") != std::string::npos);
        CHECK(run.err.find("[ui] the surface is prompt") != std::string::npos);
        CHECK(run.err.find("[ui] done") != std::string::npos);
        caliper_host::AgentSettingsData saved;
        REQUIRE(caliper_host::read_agent_settings(root + "/data/widget-agent.json", &saved));
        CHECK(saved.preset == "ollama");
        CHECK(saved.current().model == "local-qwen");
    }

    // 2. Side chat first run: empty PATH (no CLI agent), no settings files -> Use Ollama -> idle, both files saved.
    {
        const std::string root = fresh_dir("agent-ollama-first-run-chat");
        const std::string ws = root + "/ws";
        {
            auto s = dashboard_workspace(ws, root + "/data-files");
            ok(*s, "instrument.save", {{"id", "run42-dashboard"}, {"overwrite", true}});
            s->close();
        }
        std::filesystem::create_directories(root + "/data");
        std::filesystem::create_directories(root + "/apps");
        std::filesystem::create_directories(root + "/empty-bin");
        acp::SpawnOptions o;
        o.argv = {exe, "--hidden", "--workspace", ws};
        o.env = {{caliper_env::kDataDir, root + "/data"},
                 {caliper_env::kUserInstrumentsDir, root + "/apps"},
                 {"PATH", root + "/empty-bin"},
                 {caliper_env::kWindowSize, "960x600"},
                 {caliper_env::kAutolaunch, "local.run42-dashboard"},
                 {caliper_env::kAgentOffline, "1"},
                 {caliper_env::kAgentPython, CALIPER_BUILDER_TEST_PYTHON},
                 {caliper_env::kTestOllamaUrl, server->base_url()},
                 {caliper_env::kTestBlueprintUi,
                  "wait 60; settings until ollama; chat open; chat until no_agent; chat until ollama; "
                  "chat use-ollama; chat until idle; quit"},
                 {caliper_env::kExitAfter, "100"}};
        o.env_remove = {caliper_env::kAgentTestScript, "ANTHROPIC_API_KEY", caliper_env::kModelApiKey, "OPENAI_API_KEY"};
        acp::RunLimits lim;
        lim.timeout_ms = 150000;
        const auto run = acp::run_process(o, lim);
        INFO("stderr tail: " << run.err.substr(run.err.size() > 6000 ? run.err.size() - 6000 : 0));
        REQUIRE(run.error.ok());
        CHECK(run.status.success());
        CHECK(run.err.find("[ui] the chat is no_agent") != std::string::npos);
        CHECK(run.err.find("[ui] the chat offers Ollama") != std::string::npos);
        CHECK(run.err.find("[ui] chat use-ollama") != std::string::npos);
        CHECK(run.err.find("[ui] the chat is idle") != std::string::npos);
        CHECK(run.err.find("[ui] done") != std::string::npos);
        caliper_host::AgentSettingsData saved_widget;
        REQUIRE(caliper_host::read_agent_settings(root + "/data/widget-agent.json", &saved_widget));
        CHECK(saved_widget.preset == "ollama");
        CHECK(saved_widget.current().model == "local-qwen");
        const std::string chat_json = read_text(root + "/data/side-chat.json");
        CHECK(chat_json.find("\"ollama\"") != std::string::npos);
        CHECK(chat_json.find("http://") == std::string::npos);
    }
}

#endif
