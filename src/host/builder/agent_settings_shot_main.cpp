// caliper-agent-settings-shot: a development tool that draws the widget
// agent's settings (agent_settings.h) offscreen in a named state and writes a
// PNG of the canvas, as caliper-widget-shot does for the inline surface. It
// opens no window, is not installed, and never touches the system's key
// store: its keys live in an in-memory store, and every caliper-agent it
// starts runs with CALIPER_AGENT_OFFLINE=1 against a fake model server on
// loopback.
//
//   caliper-agent-settings-shot --scenario NAME --out FILE --data-dir DIR [options]
//
// Scenarios:
//   claude               the Claude preset with no key: Key "Not set"
//   key-set              the Claude preset after a fake key is saved in the in-memory
//                        store: Key "Set", with Replace and Remove
//   local                the Ollama preset on a fake server: its listed models and the
//                        probe's answer
//   no-tools             the Ollama preset on a fake server that refuses tools: the
//                        probe finds no tool calling
//   gpu-note             as local, with a live run attached: the Shared GPU note
//   large-cache          as local, on a fake Ollama server whose model metadata gives
//                        the cache a token takes, after the person raised the context
//                        length to 262,144 tokens: the cache note
//   demos-overview       Python Features (with Installed + Remove and Install) and
//                        Demos (MNIST Built in, Circuit Trace and Stable Diffusion Not installed)
//   demos-license-prompt as demos-overview, with Circuit Trace inline license prompt open
//   demos-states         custom catalog showing Built in, Update available, Installed,
//                        and Installing... with live progress line
//   demos-error          custom catalog showing a wrapped Demos error note above rows
// Options:
//   --size WxH         the canvas (1440x900; 1440x1260 for demos-* when omitted)
//   --python PATH      the interpreter with caliper-agent's dependencies
//                      (local, no-tools and gpu-note)
//   --agent-dir DIR    src/builder/agent, where caliper-agent and the fake
//                      server are (local, no-tools and gpu-note)
//   --frames N         frames drawn (4)
//
// It prints one JSON object: the file, the scenario, the settings' state and
// what the surface shows (never a key).
#include "builder/agent_settings.h"
#include "builder/tests/fake_model_server.h"
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_runtime.h"

#include "env_gen.h"
#include "export_service.h"

#include <caliper_builder/acp/subprocess.h>
#include <caliper_builder/agent/key_store.h>

#include <imgui.h>

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace fs = std::filesystem;
namespace acp = caliper_builder::acp;
using nlohmann::json;
using namespace caliper_host;

namespace {

int usage(const char* why) {
    std::fprintf(stderr, "caliper-agent-settings-shot: %s\n", why);
    std::fprintf(stderr,
                 "usage: caliper-agent-settings-shot --scenario claude|key-set|local|no-tools|gpu-note|large-cache|\n"
                 "                                              demos-overview|demos-license-prompt|demos-states|demos-error\n"
                 "                                   --out FILE --data-dir DIR [--size WxH] [--python PATH]\n"
                 "                                   [--agent-dir DIR] [--frames N]\n");
    return 2;
}

int fail(const std::string& message) {
    std::fprintf(stderr, "caliper-agent-settings-shot: %s\n", message.c_str());
    return 1;
}

// Waits for the settings' probe to answer, polling as the app's frame does.
bool settle(AgentSettings& s, int timeout_s) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
    while (s.busy() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    s.frame();
    return !s.busy();
}

bool settle_setup_and_demos(AgentSettings& s, int timeout_s) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
    while ((s.features_busy() || s.demos_busy()) && std::chrono::steady_clock::now() < deadline) {
        s.frame();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    s.frame();
    return !s.features_busy() && !s.demos_busy();
}

void write_text_file(const fs::path& path, const std::string& content) {
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << content;
}

void write_executable(const fs::path& path, const std::string& content) {
    write_text_file(path, content);
    std::error_code ec;
    fs::permissions(path,
                    fs::perms::owner_read | fs::perms::owner_write | fs::perms::owner_exec |
                        fs::perms::group_read | fs::perms::group_exec |
                        fs::perms::others_read | fs::perms::others_exec,
                    fs::perm_options::replace, ec);
}

std::string trim_copy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && static_cast<unsigned char>(s[a]) <= 0x20) ++a;
    size_t b = s.size();
    while (b > a && static_cast<unsigned char>(s[b - 1]) <= 0x20) --b;
    return s.substr(a, b - a);
}

std::string find_git() {
    for (const char* p : {"/usr/bin/git", "/opt/homebrew/bin/git", "/usr/local/bin/git"}) {
        std::error_code ec;
        if (fs::is_regular_file(p, ec)
#ifndef _WIN32
            && ::access(p, X_OK) == 0
#endif
        ) {
            return p;
        }
    }
    return "git";
}

bool run_git(const std::vector<std::string>& args, std::string* stdout_out, std::string* why) {
    acp::SpawnOptions o;
    o.argv.push_back(find_git());
    o.argv.insert(o.argv.end(), args.begin(), args.end());
    o.inherit_environment = true;
    o.env = {{"GIT_CONFIG_NOSYSTEM", "1"},
             {"GIT_AUTHOR_NAME", "Caliper Shot"},
             {"GIT_AUTHOR_EMAIL", "shot@caliper.invalid"},
             {"GIT_COMMITTER_NAME", "Caliper Shot"},
             {"GIT_COMMITTER_EMAIL", "shot@caliper.invalid"}};
    o.env_remove = {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"};
    acp::RunLimits lim;
    lim.timeout_ms = 30000;
    const acp::RunResult r = acp::run_process(o, lim);
    if (!r.error.ok() || !r.status.success()) {
        if (why) *why = !r.error.ok() ? r.error.message : (!r.err.empty() ? r.err : "git command failed");
        return false;
    }
    if (stdout_out) *stdout_out = trim_copy(r.out);
    return true;
}

void write_stub_runtime(const fs::path& rt, const std::string& uv_script) {
    // Stub Python reporting PyTorch and Examples installed, Interpretability and Notebook Widgets not installed.
    write_executable(
        rt / "venv" / "bin" / "python",
        "#!/bin/sh\n"
        "printf '{\"caliper\":true,\"caliper.agent\":true,\"torch\":true,\"torchvision\":true,\"caliper.finish\":true,"
        "\"transformers\":false,\"transformer_lens\":false,\"sae_lens\":false,\"nnsight\":false,"
        "\"circuit_tracer\":false,\"anywidget\":false}\\n'\n");
    write_executable(rt / "bin" / "uv", uv_script);
}

bool setup_demos_scenario(const std::string& scenario, const fs::path& data_dir,
                          fs::path* rt_out, std::string* catalog_out, std::string* why) {
    const fs::path rt = data_dir / "rt";
    std::error_code ec;
    fs::remove_all(rt, ec);
    *rt_out = rt;
    catalog_out->clear();

    if (scenario == "demos-overview" || scenario == "demos-license-prompt") {
        write_stub_runtime(rt, "#!/bin/sh\nexit 0\n");
        return true;
    }

    if (scenario == "demos-error") {
        write_stub_runtime(rt, "#!/bin/sh\nexit 0\n");
        const fs::path cat_path = data_dir / "demos-error.json";
        const json cat = {
            {"schema_version", 1},
            {"demos",
             json::array({
                 {{"id", "mnist"},
                  {"title", "MNIST"},
                  {"kind", "built in"},
                  {"summary", "Built-in handwritten digit training and live inspection demo."},
                  {"bundled_path", "examples/mnist"},
                  {"license", "Apache-2.0"},
                  {"python_features", {"examples"}},
                  {"downloads",
                   json::array({{{"id", "mnist-idx"},
                                 {"title", "MNIST Handwritten Digits Dataset"},
                                 {"kind", "torchvision"},
                                 {"source_repo", "torchvision.datasets.MNIST"},
                                 {"approximate_bytes", 66568192ULL},
                                 {"estimate", false},
                                 {"license", "CC-BY-SA-3.0"}}})}},
                 {{"id", "circuit-trace"},
                  {"example_id", "ai.caliperapp.circuit-trace"},
                  {"title", "Circuit Trace"},
                  {"kind", "external"},
                  {"summary", "Attribution graphs and live feature interventions on Gemma 2 2B."},
                  {"repository", "https://github.com/AhmedKhan-GH/caliper-circuit-trace"},
                  {"commit", "58fd56a64525b9ad1090a434e7dd3aea162b885a"},
                  {"caliper_min", "99.0.0"},
                  {"python_version", "3.12"},
                  {"license", "Apache-2.0"},
                  {"python_features", {"interp"}},
                  {"downloads",
                   json::array({{{"id", "gemma-2-2b"},
                                 {"title", "Gemma 2 2B"},
                                 {"kind", "huggingface"},
                                 {"source_repo", "google/gemma-2-2b"},
                                 {"approximate_bytes", 5000000000ULL},
                                 {"estimate", true},
                                 {"license", "Gemma Terms of Use"},
                                 {"gated", true}},
                                {{"id", "gemma-scope-2b-pt-transcoders"},
                                 {"title", "Gemma Scope 2B Transcoders"},
                                 {"kind", "huggingface"},
                                 {"source_repo", "google/gemma-scope-2b-pt-transcoders"},
                                 {"approximate_bytes", 9500000000ULL},
                                 {"estimate", true},
                                 {"license", "CC-BY-4.0"},
                                 {"gated", false}}})}},
             })},
        };
        write_text_file(cat_path, cat.dump(2) + "\n");
        *catalog_out = cat_path.string();
        return true;
    }

    if (scenario == "demos-states") {
        // Stub uv pauses during venv setup after emitting a progress line so we capture the live state.
        write_stub_runtime(
            rt,
            "#!/bin/sh\n"
            "printf 'Installing packages for Activation Atlas (torch, safetensors)...\\n'\n"
            "sleep 30\n");

        const fs::path fixture_repo = data_dir / "fixture-repo";
        fs::remove_all(fixture_repo, ec);
        fs::create_directories(fixture_repo, ec);
        std::string head;
        if (!run_git({"init", fixture_repo.string()}, nullptr, why) ||
            !run_git({"-C", fixture_repo.string(), "config", "commit.gpgsign", "false"}, nullptr, why) ||
            !run_git({"-C", fixture_repo.string(), "commit", "--allow-empty", "-m", "Fixture"}, nullptr, why) ||
            !run_git({"-C", fixture_repo.string(), "rev-parse", "HEAD"}, &head, why)) {
            return false;
        }

        // 1. Pre-populate Circuit Trace with an outdated commit -> Update available.
        const fs::path ct_dir = rt / "demos" / "circuit-trace";
        write_text_file(
            ct_dir / "demo.json",
            json{{"id", "circuit-trace"},
                 {"installed_commit", "0000000000000000000000000000000000000001"},
                 {"pinned_commit", "0000000000000000000000000000000000000001"},
                 {"accepted_licenses", {"Apache-2.0", "Gemma Terms of Use", "CC-BY-4.0"}},
                 {"models_downloaded", true}}
                .dump(2) + "\n");

        // 2. Pre-populate Stable Diffusion with a matching cloned repo, venv python, and receipt -> Installed.
        const fs::path sd_dir = rt / "demos" / "stable-diffusion";
        fs::create_directories(sd_dir, ec);
        if (!run_git({"clone", fixture_repo.string(), (sd_dir / "repo").string()}, nullptr, why)) {
            return false;
        }
        write_executable(sd_dir / "venv" / "bin" / "python", "#!/bin/sh\nexit 0\n");
        write_text_file(
            sd_dir / "demo.json",
            json{{"id", "stable-diffusion"},
                 {"installed_commit", head},
                 {"pinned_commit", head},
                 {"accepted_licenses", {"Apache-2.0", "CreativeML OpenRAIL-M"}},
                 {"models_downloaded", true}}
                .dump(2) + "\n");

        const fs::path cat_path = data_dir / "demos-states.json";
        const json cat = {
            {"schema_version", 1},
            {"demos",
             json::array({
                 {{"id", "mnist"},
                  {"title", "MNIST"},
                  {"kind", "built in"},
                  {"bundled_path", "examples/mnist"},
                  {"license", "Apache-2.0"},
                  {"python_features", {"examples"}},
                  {"downloads",
                   json::array({{{"id", "mnist-idx"},
                                 {"title", "MNIST Handwritten Digits Dataset"},
                                 {"kind", "torchvision"},
                                 {"source_repo", "torchvision.datasets.MNIST"},
                                 {"approximate_bytes", 66568192ULL},
                                 {"estimate", false},
                                 {"license", "CC-BY-SA-3.0"}}})}},
                 {{"id", "circuit-trace"},
                  {"example_id", "ai.caliperapp.circuit-trace"},
                  {"title", "Circuit Trace"},
                  {"kind", "external"},
                  {"repository", fixture_repo.string()},
                  {"commit", head},
                  {"python_version", "3.12"},
                  {"license", "Apache-2.0"},
                  {"python_features", {"interp"}},
                  {"downloads",
                   json::array({{{"id", "gemma-2-2b"},
                                 {"title", "Gemma 2 2B"},
                                 {"kind", "huggingface"},
                                 {"source_repo", "google/gemma-2-2b"},
                                 {"approximate_bytes", 5000000000ULL},
                                 {"estimate", true},
                                 {"license", "Gemma Terms of Use"},
                                 {"gated", true}},
                                {{"id", "gemma-scope-2b-pt-transcoders"},
                                 {"title", "Gemma Scope 2B Transcoders"},
                                 {"kind", "huggingface"},
                                 {"source_repo", "google/gemma-scope-2b-pt-transcoders"},
                                 {"approximate_bytes", 9500000000ULL},
                                 {"estimate", true},
                                 {"license", "CC-BY-4.0"},
                                 {"gated", false}}})}},
                 {{"id", "stable-diffusion"},
                  {"title", "Stable Diffusion"},
                  {"kind", "external"},
                  {"repository", fixture_repo.string()},
                  {"commit", head},
                  {"python_version", "3.12"},
                  {"license", "Apache-2.0"},
                  {"python_features", {"torch"}},
                  {"downloads",
                   json::array({{{"id", "sd-v1-5-fp16"},
                                 {"title", "Stable Diffusion 1.5 (fp16)"},
                                 {"kind", "diffusers"},
                                 {"source_repo", "stable-diffusion-v1-5/stable-diffusion-v1-5"},
                                 {"approximate_bytes", 2743164928ULL},
                                 {"estimate", false},
                                 {"license", "CreativeML OpenRAIL-M"},
                                 {"gated", false}}})}},
                 {{"id", "activation-atlas"},
                  {"title", "Activation Atlas"},
                  {"kind", "external"},
                  {"repository", fixture_repo.string()},
                  {"commit", head},
                  {"python_version", "3.12"},
                  {"license", "Apache-2.0"},
                  {"downloads",
                   json::array({{{"id", "atlas-features"},
                                 {"title", "Atlas Feature Bank"},
                                 {"kind", "huggingface"},
                                 {"source_repo", "example/atlas-features"},
                                 {"approximate_bytes", 1200000000ULL},
                                 {"estimate", true},
                                 {"license", "CC-BY-4.0"}}})}},
             })},
        };
        write_text_file(cat_path, cat.dump(2) + "\n");
        *catalog_out = cat_path.string();
        return true;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    std::string scenario, out, data_dir, python, agent_dir;
    int width = 1440, height = 900, frames = 4;
    bool custom_size = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const char* v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) return usage(("missing a value after " + a).c_str());
        if (a == "--scenario") scenario = v;
        else if (a == "--out") out = v;
        else if (a == "--data-dir") data_dir = v;
        else if (a == "--python") python = v;
        else if (a == "--agent-dir") agent_dir = v;
        else if (a == "--frames") frames = std::atoi(v);
        else if (a == "--size") {
            if (std::sscanf(v, "%dx%d", &width, &height) != 2) return usage("--size takes WxH, such as 1440x900");
            custom_size = true;
        } else return usage(("unknown option " + a).c_str());
        ++i;
    }
    const bool local = scenario == "local" || scenario == "no-tools" || scenario == "gpu-note" ||
                       scenario == "large-cache";
    const bool demos = scenario == "demos-overview" || scenario == "demos-license-prompt" ||
                       scenario == "demos-states" || scenario == "demos-error";
    if (scenario != "claude" && scenario != "key-set" && !local && !demos) return usage("unknown --scenario");
    if (out.empty() || data_dir.empty()) return usage("--out and --data-dir are required");
    if (local && (python.empty() || agent_dir.empty())) return usage("this scenario needs --python and --agent-dir");
    if (demos && !custom_size) height = 1260;
    if (width < 64 || height < 64 || width > 8192 || height > 8192) return usage("--size must be from 64x64 to 8192x8192");
    if (frames < 1 || frames > 120) return usage("--frames must be from 1 to 120");
    std::error_code ec;
    fs::create_directories(data_dir, ec);

    // The keys of this tool live in memory only.
    caliper_builder::agent::MemoryKeyStore keys;
    std::unique_ptr<test::FakeModelServer> server;
    if (local) {
        std::string why;
        std::vector<std::string> args = {"--models", "local-small,local-large", "--context", "32768"};
        if (scenario == "no-tools") args = {"--models", "local-text-only", "--refuse-tools"};
        if (scenario == "large-cache") args = {"--models", "local-small,local-large", "--ollama-show"};
        server = test::FakeModelServer::start(python, agent_dir, args, &why);
        if (!server) return fail("the fake model server: " + why);
    }

    fs::path demos_rt;
    std::string demos_catalog;
    if (demos) {
        std::string why;
        if (!setup_demos_scenario(scenario, fs::path(data_dir), &demos_rt, &demos_catalog, &why)) {
            return fail("cannot set up demos scenario: " + why);
        }
    }

    AgentSettings settings;
    AgentSettings::Options o;
    o.settings_path = (fs::path(data_dir) / "widget-agent.json").string();
    o.cache_dir = data_dir;
    o.keys = &keys;
    o.python = python;
    if (!agent_dir.empty()) {
        fs::path p(agent_dir);
        while (!p.empty()) {
            if (fs::is_directory(p / "python" / "caliper" / "agent", ec)) {
                o.source = p.string();
                break;
            }
            const fs::path up = p.parent_path();
            if (up == p) break;
            p = up;
        }
    }
    o.probe_env = {{caliper_env::kAgentOffline, "1"}};
    const bool live = scenario == "gpu-note";
    o.live_attached = [live] { return live; };
    if (demos) {
        o.setup_runtime_dir = demos_rt.string();
        o.demo_catalog_path = demos_catalog;
    }
    settings.start(o);
    settings.set_open(true);

    if (scenario == "claude" || scenario == "key-set" || demos) {
        settings.choose_preset("anthropic");
        settings.set_model("claude-haiku-5-5");
        settings.set_effort("low");
        if (scenario == "key-set" || demos) {
            settings.begin_key_entry();
            settings.set_key_text("sk-ant-api03-TESTONLY-settings-shot-0123456789abcdef");
            if (!settings.save_key()) return fail("the fake key was not saved: " + settings.key_problem());
        }
        if (demos) {
            if (!settle_setup_and_demos(settings, 30)) return fail("setup/demos probe did not finish");
            if (scenario == "demos-license-prompt") {
                if (!settings.request_install_demo("circuit-trace"))
                    return fail("could not open inline license prompt for circuit-trace");
            } else if (scenario == "demos-states") {
                if (!settings.install_demo("activation-atlas"))
                    return fail("could not start activation-atlas demo install: " + settings.demo_note());
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
                while (std::chrono::steady_clock::now() < deadline) {
                    settings.frame();
                    if (!settings.demos_busy()) break;
                    if (settings.demo_progress().find("Installing packages") != std::string::npos) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                }
                if (!settings.demos_busy()) {
                    return fail("activation-atlas install finished early: " + settings.demo_note());
                }
            } else if (scenario == "demos-error") {
                if (!settings.install_demo("circuit-trace"))
                    return fail("could not trigger demos-error install");
                if (!settle_setup_and_demos(settings, 30)) return fail("demos-error action did not settle");
                if (settings.demo_note().empty()) return fail("demos-error produced no error note");
            }
        }
    } else {
        settings.choose_preset("ollama");
        settings.set_base_url(server->base_url());
        settings.list_models();
        if (!settle(settings, 120)) return fail("the model list did not come");
        settings.set_model(scenario == "no-tools" ? "local-text-only" : "local-large");
        settings.probe(true);
        if (!settle(settings, 180)) return fail("the probe did not answer");
        if (scenario == "large-cache") {
            // As the person typing 262144 into the Context length field.
            settings.set_override("context_length", "262144");
            if (!settle(settings, 120)) return fail("the override did not answer");
        }
    }

    std::string why;
    std::unique_ptr<BlueprintOffscreen> canvas = BlueprintOffscreen::create(width, height, 1.0f, &why);
    if (!canvas) {
        settings.shutdown();
        return fail("cannot draw offscreen: " + why);
    }
    std::vector<uint8_t> rgba;
    const bool ok = canvas->render(frames, [&](const ImRect& area) {
        settings.draw(area.Min.x, area.Min.y, area.GetWidth(), area.GetHeight(), canvas->look());
    }, &rgba, &why);
    if (!ok) {
        canvas->with_context([&] { settings.shutdown(); });
        return fail("the canvas: " + why);
    }
    if (!export_write_png_atomic(out, rgba.data(), (uint32_t)width, (uint32_t)height, &why)) {
        canvas->with_context([&] { settings.shutdown(); });
        return fail("cannot write " + out + ": " + why);
    }

    json shown = json::array();
    for (const auto& t : settings.visible_text()) shown.push_back(t);
    json result{{"file", out},
                {"scenario", scenario},
                {"size", {width, height}},
                {"state", settings.state()},
                {"key", settings.key_status() == AgentSettings::KeyStatus::set ? "set" : "not set"},
                {"gpu_note", settings.gpu_note()},
                {"cache_note", settings.cache_note()},
                {"demo_note", settings.demo_note()},
                {"demo_progress", settings.demo_progress()},
                {"pending_license_demo", settings.pending_license_demo_id()},
                {"models", settings.model_choices()},
                {"shown", shown}};
    canvas->with_context([&] { settings.shutdown(); });
    canvas.reset();
    std::printf("%s\n", result.dump().c_str());
    return 0;
}
