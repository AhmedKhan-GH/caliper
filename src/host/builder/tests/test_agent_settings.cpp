// Tests of the widget agent's settings (agent_settings.h): the state for each
// preset, the key row's write-only behaviour through the KeyStore interface,
// the settings file, the sidecar's start-up options and environment, the
// remote-address warning, the GPU note, the probe's answer and the layout at
// two sizes (headless); the probe through caliper-agent against a fake model
// server on loopback (suite "agent"); and caliper-agent-settings-shot as a
// process (suite "gpu"). No test touches the system's key store, reaches a
// host off loopback or uses a real key.
#include "app/desktop_settings.h"
#include "blueprint_runtime/blueprint_runtime.h"
#include "builder/agent_settings.h"
#include "builder/tests/fake_model_server.h"
#include "builder/widget_agent_acp.h"
#include "builder/widget_app.h"
#include "names_gen.h"

#include <caliper_builder/acp/subprocess.h>
#include <caliper_builder/agent/key_store.h>

#include <doctest/doctest.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <nlohmann/json.hpp>
#include <stb_image.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <thread>
#include <tuple>
#include "../../../../tests/test_wait.h"

#ifndef _WIN32
#include <csignal>
#include <cerrno>
#include <sys/types.h>
#endif

using namespace caliper_host;
namespace agent = caliper_builder::agent;
namespace acp = caliper_builder::acp;
namespace fs = std::filesystem;
using nlohmann::json;

namespace {

const std::string kKey = "sk-ant-api03-TESTONLY-settings-0123456789abcdefABCDEF";

std::string tmp_dir(const std::string& name) {
    const fs::path d = fs::path(CALIPER_BLUEPRINT_TEST_TMP) / "agent-settings" / name;
    std::error_code ec;
    fs::remove_all(d, ec);
    fs::create_directories(d);
    return d.string();
}

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void write_text(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
    out.close();
    REQUIRE(out.good());
}

// A key store that counts what is asked of it, and holds keys in memory. Its
// do_read() is reached only through place_key_in_environment(), a friend of
// the interface; the settings must never reach it.
class SpyKeyStore final : public agent::KeyStore {
public:
    int sets = 0, has_calls = 0, removes = 0, reads = 0;
    std::map<std::string, std::string> keys;

protected:
    caliper_builder::Error do_set(const std::string& p, const std::string& k) override {
        ++sets;
        keys[p] = k;
        return {};
    }
    agent::KeyPresence do_has(const std::string& p) override {
        ++has_calls;
        return {{}, keys.count(p) != 0};
    }
    caliper_builder::Error do_remove(const std::string& p) override {
        ++removes;
        keys.erase(p);
        return {};
    }
    caliper_builder::Error do_read(const std::string& p, std::string* out) override {
        ++reads;
        auto it = keys.find(p);
        if (it == keys.end()) return {"keystore.not_found", "none"};
        *out = it->second;
        return {};
    }
};

AgentSettings::Options options_in(const std::string& dir, agent::KeyStore* keys) {
    AgentSettings::Options o;
    o.settings_path = (fs::path(dir) / "widget-agent.json").string();
    o.cache_dir = dir;
    o.keys = keys;
    o.now = [] { return 2.0e9; };
    return o;
}

bool contains(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }

void write_cache(const std::string& dir, const std::string& base_url, const std::string& model, json result,
                 json overrides = json::object(), double probed_at = 2.0e9 - 60) {
    json entry = {{"base_url", base_url}, {"model", model}, {"used_at", probed_at}, {"result", result},
                  {"overrides", overrides}};
    if (probed_at > 0) entry["probed_at"] = probed_at;
    std::ofstream(fs::path(dir) / "model-capabilities.json") << json{{"version", 1}, {"entries", {entry}}}.dump();
}

void set_env(const char* name, const char* value) {
    if (value) setenv(name, value, 1);
    else unsetenv(name);
}

const acp::EnvVar* find_var(const acp::SpawnOptions& s, const std::string& name) {
    for (const auto& v : s.env)
        if (v.name == name) return &v;
    return nullptr;
}

// Waits on the settings' state until no probe runs, then takes its answer. The
// deadline is sized for a slow runner; a probe still running after it fails
// the test here instead of letting it go on with no answer.
void settle(AgentSettings& s) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(caliper_test::scaled_wait(150));
    while (s.busy() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    REQUIRE_MESSAGE(!s.busy(), "the probe did not answer within 150 s");
    s.frame();
}

// Sets variables in this process's environment and puts back what was there.
class EnvGuard {
public:
    void set(const std::string& name, const char* value) {
        if (!saved_.count(name)) {
            const char* old = std::getenv(name.c_str());
            saved_[name] = old ? std::optional<std::string>(old) : std::nullopt;
        }
        set_env(name.c_str(), value);
    }
    ~EnvGuard() {
        for (const auto& [name, value] : saved_) set_env(name.c_str(), value ? value->c_str() : nullptr);
    }

private:
    std::map<std::string, std::optional<std::string>> saved_;
};

// A store that has a key but cannot read it, as a locked keychain.
class LockedKeyStore final : public agent::KeyStore {
protected:
    caliper_builder::Error do_set(const std::string&, const std::string&) override { return {}; }
    agent::KeyPresence do_has(const std::string&) override { return {{}, true}; }
    caliper_builder::Error do_remove(const std::string&) override { return {}; }
    caliper_builder::Error do_read(const std::string&, std::string*) override {
        return {"keystore.failed", "The store is locked."};
    }
};

// A stand-in for caliper-agent's probe: a package caliper.agent under
// `source`/python that writes its process id to FAKE_PROBE_PID_FILE, waits
// until the file FAKE_PROBE_GATE exists (at most ten minutes), then prints
// FAKE_PROBE_ANSWER as its answer.
void write_fake_probe(const std::string& source) {
    const fs::path caliper_pkg = fs::path(source) / "python" / "caliper";
    const fs::path pkg = caliper_pkg / "agent";
    fs::create_directories(pkg);
    std::ofstream(caliper_pkg / "__init__.py") << "";
    std::ofstream(pkg / "__init__.py") << "";
    std::ofstream(pkg / "__main__.py") << R"(import os, time
pid_file = os.environ.get("FAKE_PROBE_PID_FILE", "")
if pid_file:
    with open(pid_file + ".tmp", "w") as out:
        out.write(str(os.getpid()))
    os.replace(pid_file + ".tmp", pid_file)
gate = os.environ.get("FAKE_PROBE_GATE", "")
deadline = time.monotonic() + 600
while gate and not os.path.exists(gate) and time.monotonic() < deadline:
    time.sleep(0.02)
print(os.environ.get("FAKE_PROBE_ANSWER", "{}"), flush=True)
)";
}

#ifndef _WIN32
bool alive(long pid) { return pid > 0 && (::kill((pid_t)pid, 0) == 0 || errno == EPERM); }

void write_executable_script(const fs::path& path, const std::string& content) {
    fs::create_directories(path.parent_path());
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << content;
    }
    fs::permissions(path,
                    fs::perms::owner_read | fs::perms::owner_write | fs::perms::owner_exec |
                        fs::perms::group_read | fs::perms::group_exec |
                        fs::perms::others_read | fs::perms::others_exec,
                    fs::perm_options::replace);
}

// The interpreter for a test that runs write_fake_probe()'s package. The probe runs as `python -P -m caliper.agent`
// with PYTHONPATH set to the fake, but a test Python with an editable install of caliper (a worktree's venv) has an
// import hook in its site packages that comes before PYTHONPATH, thus the real probe would run and the fake would
// not. A wrapper that adds -S starts the interpreter without the site packages, so no hook loads and the fake wins
// whatever the test Python has installed. The fake needs only the standard library.
std::string fake_probe_python(const std::string& dir, const std::string& python) {
    const fs::path wrapper = fs::path(dir) / "python-without-site";
    write_executable_script(wrapper, "#!/bin/sh\nexec '" + python + "' -S \"$@\"\n");
    return wrapper.string();
}
#else
std::string fake_probe_python(const std::string&, const std::string& python) { return python; }
#endif

// Waits until `ready()` is true, at most `limit`.
template <class F>
bool wait_until(F ready, std::chrono::seconds limit) {
    const auto deadline = std::chrono::steady_clock::now() + caliper_test::scaled_wait(limit);
    while (!ready()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return true;
}

}  // namespace

TEST_SUITE_BEGIN("settings");

TEST_CASE("agent settings: the rows of each preset") {
    const std::string dir = tmp_dir("presets");
    agent::MemoryKeyStore keys;
    AgentSettings s;
    s.start(options_in(dir, &keys));
    CHECK(s.state() == "No provider");
    CHECK(s.key_status() == AgentSettings::KeyStatus::none);
    for (const auto& p : agent::provider_presets()) {
        CAPTURE(p.id);
        s.choose_preset(p.id);
        const AgentSettingsLayoutInput in = s.layout_input({0, 0, 1440, 900});
        CHECK(in.presets.size() == 7);
        CHECK(in.base_url_field == (p.local || p.id == "custom"));
        CHECK(in.key_row == (p.key != agent::KeyNeed::none && p.id != "custom"));   // Custom: after its address
        CHECK(in.efforts.size() == (p.id == "anthropic" ? 5u : 0u));
        CHECK(s.model_choices().size() == (p.id == "anthropic" ? 4u : 0u));
        CHECK(s.choice().base_url_editable == (p.local || p.id == "custom"));
        if (p.local) CHECK(s.choice().base_url == p.base_url.substr(0, p.base_url.size() - (p.base_url.back() == '/')));
    }
    s.choose_preset("custom");
    s.set_base_url("https://models.example.com/v1/");
    CHECK(s.choice().base_url == "https://models.example.com/v1");
    CHECK(s.key_status() == AgentSettings::KeyStatus::not_set);   // Custom's key, named by its address
    CHECK(s.choice().account == agent::custom_key_account("https://models.example.com/v1"));
    CHECK(s.state() == "No model");
    s.set_model("served-model");
    CHECK(s.state().empty());   // a Custom key is optional
    // Hosted presets keep their documented address.
    s.choose_preset("gemini");
    s.set_base_url("https://elsewhere.example.com/v1");
    CHECK(s.choice().base_url == "https://generativelanguage.googleapis.com/v1beta/openai");
    // The effort only where the preset takes one.
    s.set_effort("high");
    CHECK(s.data().current().effort.empty());
    s.choose_preset("anthropic");
    s.set_effort("medium");
    CHECK(s.choice().effort == "medium");
    s.set_effort("extreme");
    CHECK(s.choice().effort == "medium");
}

TEST_CASE("agent settings: the key row only ever writes") {
    const std::string dir = tmp_dir("key");
    SpyKeyStore keys;
    AgentSettings s;
    s.start(options_in(dir, &keys));
    s.choose_preset("anthropic");
    CHECK(s.key_status() == AgentSettings::KeyStatus::not_set);
    CHECK(s.state() == "No key");

    s.begin_key_entry();
    CHECK(s.key_editing());
    s.set_key_text(kKey);
    CHECK_FALSE(s.key_text_empty());
    CHECK(s.save_key());
    CHECK(s.key_text_empty());   // the field's text is wiped
    CHECK_FALSE(s.key_editing());
    CHECK(s.key_status() == AgentSettings::KeyStatus::set);
    CHECK(keys.keys.at("anthropic") == kKey);
    for (const std::string& t : s.visible_text()) CHECK(t.find(kKey) == std::string::npos);
    CHECK(contains(s.visible_text(), "Set"));
    CHECK(contains(s.visible_text(), "Replace"));
    CHECK(contains(s.visible_text(), "Remove"));
    const AgentSettingsLayoutInput in = s.layout_input({0, 0, 1440, 900});
    CHECK(in.key_set);
    CHECK_FALSE(in.key_field);

    // Replace, then Cancel: nothing written, the text wiped.
    s.begin_key_entry();
    s.set_key_text("sk-ant-api03-TESTONLY-other-0123456789");
    s.cancel_key();
    CHECK(s.key_text_empty());
    CHECK(keys.sets == 1);
    // A malformed key is refused and not kept.
    s.begin_key_entry();
    s.set_key_text("has a space 0123456789");
    CHECK_FALSE(s.save_key());
    CHECK(s.key_problem() == "Malformed key");
    CHECK(s.key_text_empty());
    // Remove.
    CHECK(s.remove_key());
    CHECK(s.key_status() == AgentSettings::KeyStatus::not_set);
    CHECK(keys.removes == 1);
    // One key per provider: OpenAI's is its own.
    s.choose_preset("openai");
    s.begin_key_entry();
    s.set_key_text("sk-TESTONLY-openai-0123456789");
    CHECK(s.save_key());
    CHECK(keys.keys.count("openai") == 1);
    CHECK(keys.keys.count("anthropic") == 0);
    // No local server has a key row, and its key cannot be entered.
    s.choose_preset("ollama");
    CHECK(s.key_status() == AgentSettings::KeyStatus::none);
    s.begin_key_entry();
    CHECK_FALSE(s.key_editing());
    // Nothing above asked the store for a key's text.
    CHECK(keys.reads == 0);
}

TEST_CASE("agent settings: widget-agent.json holds the choice and never a key") {
    const std::string dir = tmp_dir("file");
    agent::MemoryKeyStore keys;
    {
        AgentSettings s;
        s.start(options_in(dir, &keys));
        s.choose_preset("lmstudio");
        s.set_base_url("http://127.0.0.1:1234/v1");
        s.set_model("local-model");
        s.choose_preset("anthropic");
        s.set_model("claude-sonnet-5-5");
        s.begin_key_entry();
        s.set_key_text(kKey);
        REQUIRE(s.save_key());
    }
    const std::string text = read_text((fs::path(dir) / "widget-agent.json").string());
    CHECK(text.find(kKey) == std::string::npos);
    CHECK(text.find("sk-") == std::string::npos);
    AgentSettingsData d;
    REQUIRE(read_agent_settings((fs::path(dir) / "widget-agent.json").string(), &d));
    CHECK(d.preset == "anthropic");
    CHECK(d.providers.at("anthropic").model == "claude-sonnet-5-5");
    CHECK(d.providers.at("lmstudio").base_url == "http://127.0.0.1:1234/v1");
    CHECK(d.providers.at("lmstudio").model == "local-model");
    // A file that does not parse leaves the defaults; unknown presets are dropped.
    const std::string bad = (fs::path(dir) / "bad.json").string();
    std::ofstream(bad) << "{not json";
    std::string why;
    CHECK_FALSE(read_agent_settings(bad, &d, &why));
    CHECK(d.preset.empty());
    CHECK_FALSE(why.empty());
    std::ofstream(bad, std::ios::trunc) << R"({"version": 1, "preset": "nope", "providers": {"nope": {"model": "x"}}})";
    CHECK(read_agent_settings(bad, &d));
    CHECK(d.preset.empty());
    CHECK(d.providers.empty());
    // A missing file is the defaults.
    CHECK(read_agent_settings((fs::path(dir) / "missing.json").string(), &d));
}

TEST_CASE("agent settings: the sidecar's start-up options") {
    const std::string dir = tmp_dir("launch");
    agent::MemoryKeyStore keys;
    const double now = 2.0e9;
    AgentSettingsData d;
    CHECK(agent_launch(d, &keys, dir, now).why == "No provider");

    d.preset = "anthropic";
    CHECK(agent_launch(d, &keys, dir, now).why == "No key");
    REQUIRE(keys.set("anthropic", kKey).ok());
    d.providers["anthropic"].effort = "low";
    AgentLaunch L = agent_launch(d, &keys, dir, now);
    CHECK(L.usable);
    CHECK(L.args == std::vector<std::string>{"--preset", "anthropic", "--effort", "low", "--cache-dir", dir});
    CHECK(L.account == "anthropic");
    CHECK(L.key_required);
    CHECK_FALSE(L.local);

    d.preset = "ollama";
    CHECK(agent_launch(d, &keys, dir, now).why == "No model");
    d.providers["ollama"].model = "local-model";
    L = agent_launch(d, &keys, dir, now);
    CHECK(L.usable);
    CHECK(L.args == std::vector<std::string>{"--preset", "ollama", "--base-url", "http://localhost:11434/v1", "--model",
                                             "local-model", "--cache-dir", dir});
    CHECK(L.account == "ollama");
    CHECK_FALSE(L.key_required);
    CHECK(L.local);

    d.preset = "custom";
    d.providers["custom"].model = "m";
    CHECK(agent_launch(d, &keys, dir, now).why == "Invalid address");
    d.providers["custom"].base_url = "http://user:pw@127.0.0.1/v1";
    CHECK(agent_launch(d, &keys, dir, now).why == "Invalid address");
    d.providers["custom"].base_url = "https://models.example.com/v1";
    L = agent_launch(d, &keys, dir, now);
    CHECK(L.usable);
    CHECK(L.account == agent::custom_key_account("https://models.example.com/v1"));

    // A model the probe found without tool calling cannot drive Caliper.
    d.preset = "ollama";
    write_cache(dir, "http://localhost:11434/v1", "local-model", {{"tools", {{"value", false}, {"source", "probe"}}}});
    CHECK(agent_launch(d, &keys, dir, now).why == "No tool calling");
    // A stale answer is not relied on; the person's override is, without one.
    write_cache(dir, "http://localhost:11434/v1", "local-model", {{"tools", {{"value", false}, {"source", "probe"}}}},
                json::object(), now - 40.0 * 24 * 3600);
    CHECK(agent_launch(d, &keys, dir, now).usable);
    write_cache(dir, "http://localhost:11434/v1", "local-model", json::object(), {{"tools", false}}, -1);
    CHECK(agent_launch(d, &keys, dir, now).why == "No tool calling");
    write_cache(dir, "http://localhost:11434/v1", "local-model", {{"tools", {{"value", false}, {"source", "probe"}}}},
                {{"tools", true}});
    CHECK(agent_launch(d, &keys, dir, now).usable);
}

TEST_CASE("agent settings: the app's agent from the settings, and its environment") {
    const std::string dir = tmp_dir("app");
    agent::KeyStore* keys = app_key_store(true);   // a hidden app's: in memory
    REQUIRE(keys != nullptr);
    CHECK(dynamic_cast<agent::MemoryKeyStore*>(keys) != nullptr);   // never the system's store
    CHECK(keys == app_key_store(true));
    AppWidgetEnv env;
    env.hidden = true;
    env.workspace = dir;
    env.python = "python3";
    env.source = CALIPER_REPO_ROOT;
    env.api_file = (fs::path(dir) / "api.json").string();
    env.settings_path = (fs::path(dir) / "widget-agent.json").string();
    env.cache_dir = dir;
    bool live = false;
    env.live_attached = [&live] { return live; };
    AcpWidgetAgentOptions o;
    std::string why;

    // No settings and no test script: no provider in a hidden app.
    CHECK_FALSE(app_widget_agent_options(env, &o, &why));
    CHECK_FALSE(why.empty());

    // Ollama on loopback: no key, the GPU note while a run is live.
    AgentSettingsData d;
    d.preset = "ollama";
    d.providers["ollama"] = {"http://127.0.0.1:11434/v1", "local-model", ""};
    REQUIRE(write_agent_settings(env.settings_path, d));
    REQUIRE(app_widget_agent_options(env, &o, &why));
    CHECK(o.keys == keys);
    CHECK(o.provider == "ollama");
    CHECK_FALSE(o.key_required);
    CHECK(std::find(o.argv.begin(), o.argv.end(), "--preset") != o.argv.end());
    CHECK(std::find(o.argv.begin(), o.argv.end(), "local-model") != o.argv.end());
    CHECK(std::find(o.env_remove.begin(), o.env_remove.end(), "CALIPER_AGENT_TEST_SCRIPT") != o.env_remove.end());
    REQUIRE(o.note);
    CHECK(o.note().empty());
    live = true;
    CHECK(o.note() == "Shared GPU");
    {
        AcpWidgetAgent a(o);   // made, not started
        CHECK(a.model_label() == "Shared GPU");
        CHECK(a.available(nullptr));
    }
    live = false;
    acp::SpawnOptions spawn;
    spawn.env = {{"ANTHROPIC_API_KEY", "inherited-0123456789"}, {"CALIPER_MODEL_API_KEY", "inherited-0123456789"}};
    set_env("CALIPER_AGENT_OFFLINE", "1");
    REQUIRE(agent::place_key_in_environment(*o.keys, o.provider, &spawn).ok());
    CHECK(find_var(spawn, "ANTHROPIC_API_KEY") == nullptr);
    CHECK(find_var(spawn, "CALIPER_MODEL_API_KEY") == nullptr);
    REQUIRE(find_var(spawn, "CALIPER_AGENT_OFFLINE") != nullptr);
    CHECK(find_var(spawn, "CALIPER_AGENT_OFFLINE")->value == "1");

    // The Claude preset: the key only in ANTHROPIC_API_KEY, never in argv.
    d.preset = "anthropic";
    REQUIRE(write_agent_settings(env.settings_path, d));
    CHECK_FALSE(app_widget_agent_options(env, &o, &why));
    CHECK(why == "No key");
    REQUIRE(keys->set("anthropic", kKey).ok());
    REQUIRE(app_widget_agent_options(env, &o, &why));
    CHECK(o.key_required);
    CHECK_FALSE(o.note);   // not a local server
    for (const auto& a : o.argv) CHECK(a.find(kKey) == std::string::npos);
    acp::SpawnOptions claude;
    REQUIRE(agent::place_key_in_environment(*o.keys, o.provider, &claude).ok());
    REQUIRE(find_var(claude, "ANTHROPIC_API_KEY") != nullptr);
    CHECK(find_var(claude, "ANTHROPIC_API_KEY")->value == kKey);
    CHECK(find_var(claude, "CALIPER_MODEL_API_KEY") == nullptr);
    CHECK(std::count(claude.env_remove.begin(), claude.env_remove.end(), std::string("CALIPER_MODEL_API_KEY")) == 1);
    REQUIRE(keys->remove("anthropic").ok());
    set_env("CALIPER_AGENT_OFFLINE", "1");
}

TEST_CASE("agent settings: the address's warnings") {
    AgentSettingsData d;
    d.preset = "ollama";
    d.providers["ollama"].base_url = "http://192.0.2.10:11434/v1";
    CHECK(agent_base_url_warnings(agent_choice(d)) == std::vector<std::string>{"Remote address", "Unencrypted"});
    d.providers["ollama"].base_url = "https://gpu.example.com/v1";
    CHECK(agent_base_url_warnings(agent_choice(d)) == std::vector<std::string>{"Remote address"});
    d.providers["ollama"].base_url = "http://127.0.0.1:11434/v1";
    CHECK(agent_base_url_warnings(agent_choice(d)).empty());
    d.providers["ollama"].base_url = "http://[::1]:11434/v1";
    CHECK(agent_base_url_warnings(agent_choice(d)).empty());
    d.providers["ollama"].base_url = "ftp://127.0.0.1/v1";
    CHECK(agent_base_url_warnings(agent_choice(d)) == std::vector<std::string>{"Invalid address"});
    d.preset = "custom";
    d.providers["custom"].base_url = "https://models.example.com/v1";
    CHECK(agent_base_url_warnings(agent_choice(d)) == std::vector<std::string>{"Remote address"});
    d.preset = "openai";   // a hosted preset: data leaves by design, no warning
    CHECK(agent_base_url_warnings(agent_choice(d)).empty());
    for (const char* bad : {"http://h/v1?key=1", "http://h/v1#x", "http://h:99999/v1", "http://h /v1", "h/v1", ""})
        CHECK_FALSE(agent_base_url_valid(bad));
    CHECK(agent_url_is_loopback("http://localhost:1234/v1"));
    CHECK(agent_url_is_loopback("http://127.0.0.1/v1"));
    CHECK_FALSE(agent_url_is_loopback("http://127.example.com/v1"));
    CHECK_FALSE(agent_url_is_loopback("http://10.0.0.1/v1"));
}

TEST_CASE("agent settings: the GPU note's condition") {
    AgentSettingsData d;
    CHECK(agent_gpu_note(true, agent_choice(d)).empty());
    d.preset = "ollama";
    CHECK(agent_gpu_note(true, agent_choice(d)) == "Shared GPU");
    CHECK(agent_gpu_note(false, agent_choice(d)).empty());
    d.providers["ollama"].base_url = "http://192.0.2.10:11434/v1";   // another machine's GPU
    CHECK(agent_gpu_note(true, agent_choice(d)).empty());
    d.preset = "custom";
    d.providers["custom"].base_url = "http://127.0.0.1:8080/v1";
    CHECK(agent_gpu_note(true, agent_choice(d)) == "Shared GPU");
    d.preset = "anthropic";
    CHECK(agent_gpu_note(true, agent_choice(d)).empty());
    // Through the component, with its live switch.
    const std::string dir = tmp_dir("gpu");
    agent::MemoryKeyStore keys;
    bool live = true;
    AgentSettings s;
    AgentSettings::Options o = options_in(dir, &keys);
    o.live_attached = [&live] { return live; };
    s.start(o);
    s.choose_preset("lmstudio");
    CHECK(s.gpu_note() == "Shared GPU");
    CHECK(s.layout_input({0, 0, 1440, 900}).note);
    live = false;
    CHECK(s.gpu_note().empty());
}

TEST_CASE("agent settings: the cache note's condition") {
    AgentSettingsData d;
    d.preset = "ollama";
    AgentCapabilities caps;
    caps.context = 262144;
    CHECK(agent_cache_note(agent_choice(d), caps).empty());   // the cache a token takes is unknown
    caps.kv_bytes_per_token = 69632;
    CHECK(agent_cache_note(agent_choice(d), caps) == "Context cache about 18 GB");
    caps.context = 16384;   // about 1.1 GB
    CHECK(agent_cache_note(agent_choice(d), caps).empty());
    caps.context = 57444;   // just under 4 GB
    CHECK(agent_cache_note(agent_choice(d), caps).empty());
    caps.context = 57445;
    CHECK(agent_cache_note(agent_choice(d), caps) == "Context cache about 4 GB");
    caps.context = 262144;
    d.providers["ollama"].base_url = "http://192.0.2.10:11434/v1";   // another machine's memory
    CHECK(agent_cache_note(agent_choice(d), caps).empty());
    d.preset = "custom";   // an Ollama server reached as Custom
    d.providers["custom"].base_url = "http://127.0.0.1:11434/v1";
    CHECK(agent_cache_note(agent_choice(d), caps) == "Context cache about 18 GB");
    d.preset = "anthropic";
    CHECK(agent_cache_note(agent_choice(d), caps).empty());
    // From the probe's answer, and from the cache.
    const AgentProbeAnswer a = parse_probe_answer(R"({"version": 1, "capabilities": {"context_length":
        {"value": 262144, "source": "server"}}, "quirks": {"kv_bytes_per_token": 69632}})");
    CHECK(a.caps.kv_bytes_per_token == std::optional<long long>(69632));
    const std::string dir = tmp_dir("cache-note");
    write_cache(dir, "http://127.0.0.1:1/v1", "m",
                {{"context_length", {{"value", 16384}, {"source", "preset"}}}, {"quirks", {{"kv_bytes_per_token", 69632}}}},
                json::object());
    const AgentCapabilities c = read_cached_capabilities(dir, "http://127.0.0.1:1/v1", "m", 2.0e9);
    CHECK(c.kv_bytes_per_token == std::optional<long long>(69632));
    CHECK(c.context_source == "preset");
}

TEST_CASE("agent settings: the probe's answer and the cache") {
    const AgentProbeAnswer a = parse_probe_answer(R"({"version": 1, "models": ["a", "b"],
        "capabilities": {"tools": {"value": true, "source": "probe"}, "vision": {"value": false, "source": "override"},
                         "context_length": {"value": 32768, "source": "server"}},
        "overrides": {"vision": false}, "errors": [{"capability": "vision", "code": "probe.cut_off", "message": "x"}],
        "warnings": ["w"], "can_drive_caliper": true})");
    CHECK(a.ran);
    CHECK(a.models == std::vector<std::string>{"a", "b"});
    CHECK(a.caps.tools == std::optional<bool>(true));
    CHECK(a.caps.vision == std::optional<bool>(false));
    CHECK(a.caps.vision_source == "override");
    CHECK(a.caps.context == std::optional<long long>(32768));
    CHECK(a.problems == std::vector<std::string>{"Reply cut off"});
    CHECK(parse_probe_answer("not json").failure == "No answer");
    CHECK(probe_problem_name("probe.unreachable") == "Server unreachable");
    CHECK(probe_problem_name("agent.offline") == "Offline");

    const std::string dir = tmp_dir("cache");
    write_cache(dir, "http://127.0.0.1:1/v1", "m",
                {{"tools", {{"value", true}, {"source", "probe"}}}, {"context_length", {{"value", 4096}, {"source", "server"}}}},
                {{"vision", false}});
    const AgentCapabilities c = read_cached_capabilities(dir, "http://127.0.0.1:1/v1/", "m", 2.0e9);
    CHECK(c.tools == std::optional<bool>(true));
    CHECK(c.vision == std::optional<bool>(false));
    CHECK(c.vision_source == "override");
    CHECK(c.context == std::optional<long long>(4096));
    CHECK_FALSE(read_cached_capabilities(dir, "http://127.0.0.1:1/v1", "other", 2.0e9).tools.has_value());
    std::ofstream(fs::path(dir) / "model-capabilities.json", std::ios::trunc) << "garbage";
    CHECK_FALSE(read_cached_capabilities(dir, "http://127.0.0.1:1/v1", "m", 2.0e9).tools.has_value());
}

TEST_CASE("agent settings: the layout at two sizes") {
    const std::string dir = tmp_dir("layout");
    agent::MemoryKeyStore keys;
    AgentSettings s;
    AgentSettings::Options o = options_in(dir, &keys);
    o.live_attached = [] { return true; };
    s.start(o);
    s.choose_preset("lmstudio");
    s.set_base_url("http://192.0.2.10:1234/v1");   // two warnings
    const WidgetMeasure measure = [](const std::string& t, WidgetFont) { return 8.0f * (float)t.size(); };
    for (const auto& size : std::vector<std::pair<float, float>>{{1440, 900}, {2560, 1440}, {900, 640}}) {
        const float w = size.first, h = size.second;
        CAPTURE(w);
        const AgentSettingsLayoutInput in = s.layout_input({0, 30, w, h - 60});
        const AgentSettingsLayout L = layout_agent_settings(in, AgentSettingsMetrics::for_text_scale(1.0f), measure);
        const WidgetRect area{0, 30, w, h - 60};
        CHECK(area.contains(L.window));
        CHECK(L.window.w >= std::min(560.0f, area.w - 48));
        if (w >= 1440) CHECK(L.window.w == doctest::Approx(std::round(w * 0.62f)).epsilon(0.01));
        CHECK(L.two_columns == (w >= 1440));
        std::vector<WidgetRect> rects = L.presets;
        for (const auto& r : {L.base_url, L.model, L.list, L.tools, L.vision, L.context, L.probe})
            rects.push_back(r);
        for (const auto& r : L.warnings) rects.push_back(r);
        for (const auto& r : L.tools_buttons) rects.push_back(r);
        for (const auto& r : rects) CHECK(L.window.contains(r));
        // Fields and buttons never overlap one another (a row and its own
        // buttons are drawn over each other on purpose, so rows are left out).
        std::vector<WidgetRect> solid = L.presets;
        for (const auto& r : {L.base_url, L.model, L.list, L.probe}) solid.push_back(r);
        for (const auto& r : L.tools_buttons) solid.push_back(r);
        for (const auto& r : L.vision_buttons) solid.push_back(r);
        for (size_t i = 0; i < solid.size(); ++i)
            for (size_t j = i + 1; j < solid.size(); ++j) CHECK_FALSE(solid[i].overlaps(solid[j]));
        // The capabilities sit beside the model in two columns, under it in one.
        if (L.two_columns) CHECK(L.caps.x >= L.model.right());
        else CHECK(L.caps.y >= L.model.bottom());
        CHECK(L.warnings.size() == 2);
        CHECK(L.note.empty());   // another machine's GPU: no note
        // One placement: the top at 12 % of the work area's height, whatever
        // the content, while it fits.
        AgentSettingsLayoutInput fewer = in;
        fewer.warnings = 0;
        fewer.efforts.clear();
        const AgentSettingsLayout F = layout_agent_settings(fewer, AgentSettingsMetrics::for_text_scale(1.0f), measure);
        if (w >= 1440) {
            CHECK(L.window.y == doctest::Approx(30 + std::round((h - 60) * 0.12f)));
            CHECK(F.window.y == doctest::Approx(L.window.y));
            CHECK(F.window.h <= L.window.h);
        }
        // On this machine, with a live run: the note under the presets.
        AgentSettingsLayoutInput local = in;
        local.note = true;
        local.warnings = 0;
        const AgentSettingsLayout N = layout_agent_settings(local, AgentSettingsMetrics::for_text_scale(1.0f), measure);
        CHECK(N.window.contains(N.note));
        CHECK(N.note.y >= N.presets.back().bottom());
        CHECK(N.base_url.y >= N.note.bottom());
    }
}

TEST_CASE("agent settings: Interface Size maps both axes to the full framebuffer at one density") {
    ImGuiIO io;
    sternbild::DesktopZoom zoom;
    const std::vector<float> factors{1.0f, 1.0954451f, 1.2f, 1.3145341f, 1.44f};
    CHECK(zoom.factor() == doctest::Approx(1.2f));
    const auto check = [&](int w, int h, int fw, int fh) {
        io.DisplaySize = ImVec2(float(w), float(h));
        io.DisplayFramebufferScale = ImVec2(float(fw) / w, float(fh) / h);
        const ImVec2 units = zoom.apply(io);
        const float dpi = io.DisplayFramebufferScale.x;
        CHECK(io.DisplayFramebufferScale.y == dpi);
        CHECK(dpi == doctest::Approx(float(fw) / w * zoom.factor()));
        CHECK(io.DisplaySize.x == doctest::Approx(w * units.x));
        CHECK(io.DisplaySize.y == doctest::Approx(h * units.y));
        // Metal and Vulkan truncate these products. The SDK uses one dpi_scale.
        CHECK(int(io.DisplaySize.x * dpi) == fw);
        CHECK(int(io.DisplaySize.y * dpi) == fh);
    };
    for (zoom.half_steps = zoom.minimum; zoom.half_steps <= zoom.maximum; ++zoom.half_steps) {
        CAPTURE(zoom.half_steps);
        CHECK(zoom.factor() == doctest::Approx(factors.at(zoom.half_steps - zoom.minimum)));
        check(800, 1000, 1600, 2000);
        check(1201, 741, 1201, 741);
        check(1001, 701, 1251, 876);
    }
}

TEST_CASE("agent settings: Interface Size stays above the scroll area") {
    DesktopSettings desktop;
    desktop.start(tmp_dir("desktop-layout"));
    AgentSettings s;
    AgentSettings::Options options;
    const WidgetMeasure measure = [](const std::string& text, WidgetFont) { return 8.0f * text.size(); };
    const AgentSettingsMetrics metrics = AgentSettingsMetrics::for_text_scale(1.0f);
    const auto without_zoom = layout_agent_settings(s.layout_input({0, 0, 1440, 900}), metrics, measure);
    CHECK(without_zoom.zoom_label.empty());
    CHECK(without_zoom.zoom_combo.empty());
    options.desktop_settings = &desktop;
    s.start(options);

    for (const float width : {1440.0f, 460.0f, 265.0f}) {
        CAPTURE(width);
        const auto input = s.layout_input({0, 30, width, 240});
        const auto layout = layout_agent_settings(input, metrics, measure);
        REQUIRE_FALSE(layout.presets.empty());
        CHECK(layout.content_h > layout.window.h);
        CHECK(layout.window.contains(layout.zoom_label));
        CHECK(layout.window.contains(layout.zoom_combo));
        CHECK(layout.zoom_label.w >= measure("Interface Size", WidgetFont::label));
        CHECK_FALSE(layout.zoom_label.overlaps(layout.zoom_combo));
        const bool title_row = width == 1440.0f;
        const bool compact = width == 265.0f;
        if (title_row) {
            CHECK(layout.zoom_label.y == layout.title.y);
            CHECK(layout.zoom_label.x >= layout.title.x +
                  measure(std::string(caliper_names::kProductAgentTitle), WidgetFont::label));
        } else {
            CHECK(layout.zoom_label.y >= layout.title.bottom());
        }
        CHECK(layout.zoom_combo.y == (compact ? layout.zoom_label.bottom() + metrics.gap : layout.zoom_label.y));
        for (const auto& rect : {layout.zoom_label, layout.zoom_combo, layout.zoom_out, layout.zoom_in, layout.zoom_reset}) {
            CHECK_FALSE(rect.overlaps(layout.close));
            if (!rect.empty()) CHECK(rect.bottom() < layout.presets.front().y);
        }
        CHECK(layout.zoom_out.empty() == compact);
        CHECK(layout.zoom_in.empty() == compact);
        CHECK(layout.zoom_reset.empty() == compact);
    }
}

TEST_CASE("agent settings: Interface Size selects the shared desktop zoom") {
    const fs::path dir = tmp_dir("desktop-selector");
    const auto path = dir / "settings.json";
    write_text(path, R"({"interface_size":120})");
    DesktopSettings desktop;
    desktop.start(dir);
    const auto zoom = desktop.zoom();
    AgentSettings s;
    AgentSettings::Options options;
    options.desktop_settings = &desktop;
    s.start(options);
    s.set_open(true);

    ImGuiContext* ctx = ImGui::CreateContext();
    struct ContextGuard {
        ImGuiContext* ctx;
        ~ContextGuard() { ImGui::DestroyContext(ctx); }
    } guard{ctx};
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    const WidgetRect area{0, 0, 320, 260};
    io.DisplaySize = ImVec2(area.w, area.h);
    const BlueprintLook look;
    const auto draw = [&](bool capture_text = false) {
        desktop.refresh();
        ImGui::NewFrame();
        if (capture_text) ImGui::LogToBuffer();
        s.draw(area.x, area.y, area.w, area.h, look);
        std::string text;
        if (capture_text) {
            text = ctx->LogBuffer.c_str();
            ImGui::LogFinish();
        }
        ImGui::Render();
        for (ImTextureData* texture : ImGui::GetPlatformIO().Textures) {
            if (texture->Status == ImTextureStatus_WantCreate || texture->Status == ImTextureStatus_WantUpdates) {
                texture->SetTexID(1);
                texture->SetStatus(ImTextureStatus_OK);
            }
        }
        return text;
    };
    const auto click = [&](float x, float y) {
        io.AddMousePosEvent(x, y);
        draw();
        io.AddMouseButtonEvent(0, true);
        draw();
        io.AddMouseButtonEvent(0, false);
        draw();
    };
    draw();
    const WidgetMeasure measure = [&](const std::string& text, WidgetFont font) {
        const float size = font == WidgetFont::mono ? look.mono_size : look.ui_size;
        return ImGui::GetFont()->CalcTextSizeA(size, FLT_MAX, 0.0f, text.c_str()).x;
    };
    const auto input = s.layout_input(area);
    const auto layout = layout_agent_settings(input, AgentSettingsMetrics::for_text_scale(look.text_scale), measure);
    const std::vector<std::string> labels{"83%", "91%", "100%", "110%", "120%"};
    REQUIRE(input.zoom_choices == labels);
    REQUIRE_FALSE(layout.zoom_combo.empty());
    const float combo_x = layout.zoom_combo.x + layout.zoom_combo.w * 0.5f;
    const float combo_y = layout.zoom_combo.y + layout.zoom_combo.h * 0.5f;
    const float row_height = look.ui_size + ImGui::GetStyle().ItemSpacing.y;
    for (int step = zoom.minimum; step <= zoom.maximum; ++step) {
        CAPTURE(step);
        const auto& percent = labels.at(step - zoom.minimum);

        click(combo_x, combo_y);
        draw();
        REQUIRE(ctx->OpenPopupStack.Size == 1);
        const ImGuiWindow* popup = ctx->OpenPopupStack.back().Window;
        REQUIRE(popup != nullptr);
        const float first_y = popup->DC.CursorStartPos.y;
        const float last_y = first_y + row_height * (zoom.maximum - zoom.minimum);
        const float text_x = popup->DC.CursorStartPos.x;
        CHECK(popup->InnerClipRect.Contains(ImVec2(text_x, first_y)));
        CHECK(popup->InnerClipRect.Contains(ImVec2(text_x + measure(percent, WidgetFont::label), last_y + look.ui_size - 1)));
        CHECK(popup->ScrollMax.y == 0.0f);

        click(popup->Pos.x + popup->Size.x * 0.5f, first_y + row_height * (step - zoom.minimum) + look.ui_size * 0.5f);
        CHECK(desktop.zoom().half_steps == step);
        CHECK(json::parse(read_text(path.string())).at("interface_size") == std::stoi(percent));
        CHECK(ctx->OpenPopupStack.empty());
        CHECK(draw(true).find(percent) != std::string::npos);
    }
    desktop.set_zoom({});
    CHECK(draw(true).find("100%") != std::string::npos);

    // The popup starts on the current step and accepts a keyboard selection.
    click(combo_x, combo_y);
    draw();
    const auto key = [&](ImGuiKey key) {
        io.AddKeyEvent(key, true);
        draw();
        io.AddKeyEvent(key, false);
        draw();
    };
    const bool next = zoom.default_steps < zoom.maximum;
    key(next ? ImGuiKey_DownArrow : ImGuiKey_UpArrow);
    key(ImGuiKey_Enter);
    CHECK(desktop.zoom().half_steps == zoom.default_steps + (next ? 1 : -1));
    CHECK(ctx->OpenPopupStack.empty());

    write_text(path, R"({"interface_size":12})");
    CHECK(draw(true).find("Fix interface_size in settings.json.") != std::string::npos);
    CHECK(desktop.zoom().percent() == 100);
    const auto error_layout = layout_agent_settings(s.layout_input(area),
        AgentSettingsMetrics::for_text_scale(look.text_scale), measure);
    CHECK(error_layout.window.contains(error_layout.zoom_note));
    CHECK(error_layout.zoom_note.y >= error_layout.zoom_combo.bottom());
    CHECK(error_layout.zoom_note.bottom() < error_layout.presets.front().y);
    CHECK(error_layout.zoom_note.w >= measure("settings.json.", WidgetFont::label));
    click(combo_x, combo_y);
    CHECK(ctx->OpenPopupStack.empty());
    CHECK(read_text(path.string()) == R"({"interface_size":12})");

    write_text(path, R"({"interface_size":83})");
    const auto repaired = draw(true);
    CHECK(repaired.find("83%") != std::string::npos);
    CHECK(repaired.find("Fix interface_size") == std::string::npos);
    CHECK(s.is_open());
}

TEST_CASE("desktop settings: disk edits and replacement take precedence over stale zoom changes") {
    const fs::path dir = tmp_dir("desktop-reload");
    const auto path = dir / "settings.json";
    DesktopSettings desktop;
    desktop.start(dir);
    CHECK(desktop.zoom().percent() == 100);
    CHECK_FALSE(fs::exists(path));

    write_text(path, R"({"interface_size":110,"future":{"mode":[1,true]}})");
    desktop.refresh();
    CHECK(desktop.zoom().percent() == 110);
    const auto timestamp = fs::last_write_time(path);
    const auto replacement = dir / "replacement";
    const std::string other = R"({"interface_size":120,"future":{"mode":[2,true]}})";
    write_text(replacement, other);
    fs::last_write_time(replacement, timestamp);
    fs::rename(replacement, path);
    desktop.refresh();
    CHECK(desktop.zoom().percent() == 120);

    write_text(path, R"({"interface_size":91,"future":{"mode":[3,true]}})");
    desktop.set_zoom({});
    CHECK(desktop.zoom().percent() == 91);
    CHECK(read_text(path.string()) == R"({"interface_size":91,"future":{"mode":[3,true]}})");
    desktop.set_zoom({});
    CHECK(desktop.zoom().percent() == 100);
    CHECK(json::parse(read_text(path.string())) == json::parse(R"({"interface_size":100,"future":{"mode":[3,true]}})"));

    fs::remove(path);
    desktop.refresh();
    CHECK(desktop.zoom().percent() == 100);
    CHECK(desktop.note().empty());
    CHECK_FALSE(fs::exists(path));
    desktop.set_zoom({sternbild::DesktopZoom::maximum});
    DesktopSettings reopened;
    reopened.start(dir);
    CHECK(reopened.zoom().percent() == 120);
    write_text(path, "{}");
    reopened.refresh();
    CHECK(reopened.zoom().percent() == 100);
    CHECK(reopened.zoom_editable());
}

TEST_CASE("desktop settings: invalid and unreadable files keep defaults and retain their contents") {
    const fs::path dir = tmp_dir("desktop-invalid");
    const auto path = dir / "settings.json";
    DesktopSettings desktop;
    desktop.start(dir);
    for (const std::string invalid : {"", "{", "[]", R"({"interface_size":110.0})",
                                       R"({"interface_size":"110"})", R"({"interface_size":111})"}) {
        CAPTURE(invalid);
        write_text(path, R"({"interface_size":120})");
        desktop.refresh();
        REQUIRE(desktop.zoom().percent() == 120);
        write_text(path, invalid);
        desktop.set_zoom({sternbild::DesktopZoom::minimum});
        CHECK(desktop.zoom().percent() == 100);
        CHECK_FALSE(desktop.zoom_editable());
        CHECK_FALSE(desktop.note().empty());
        desktop.set_zoom({sternbild::DesktopZoom::maximum});
        CHECK(read_text(path.string()) == invalid);
    }

    write_text(path, R"({"interface_size":120})");
    desktop.refresh();
    fs::permissions(path, fs::perms::none);
    if (!std::ifstream(path)) {  // A privileged test user can still read the file.
        desktop.refresh();
        CHECK(desktop.zoom().percent() == 100);
        CHECK_FALSE(desktop.zoom_editable());
        desktop.set_zoom({sternbild::DesktopZoom::minimum});
    }
    fs::permissions(path, fs::perms::owner_read | fs::perms::owner_write);
    desktop.refresh();
    CHECK(desktop.zoom().percent() == 120);
    CHECK(desktop.zoom_editable());
    CHECK(desktop.note().empty());

    fs::remove(path);
    fs::create_directory(path);
    write_text(path / "keep.txt", "keep");
    desktop.refresh();
    CHECK(desktop.zoom().percent() == 100);
    CHECK_FALSE(desktop.zoom_editable());
    desktop.set_zoom({sternbild::DesktopZoom::maximum});
    CHECK(read_text((path / "keep.txt").string()) == "keep");
}

TEST_CASE("desktop settings: a save preserves permissions and truncates shorter JSON") {
    const fs::path dir = tmp_dir("desktop-write");
    const auto path = dir / "settings.json";
    const std::string original = R"({ "interface_size": 120, "future": true })" + std::string(100, ' ');
    write_text(path, original);
    const auto mode = fs::perms::owner_read | fs::perms::group_read;
    fs::permissions(path, mode);
    DesktopSettings desktop;
    desktop.start(dir);
    if (!std::fstream(path, std::ios::in | std::ios::out)) {
        desktop.set_zoom({sternbild::DesktopZoom::minimum});
        CHECK(desktop.zoom().percent() == 120);
        CHECK_FALSE(desktop.note().empty());
        CHECK(read_text(path.string()) == original);
    }

    fs::permissions(path, mode | fs::perms::owner_write);
    desktop.refresh();
    CHECK(desktop.note().empty());
    desktop.set_zoom({sternbild::DesktopZoom::minimum});
    CHECK(desktop.zoom().percent() == 83);
    CHECK(fs::status(path).permissions() == (mode | fs::perms::owner_write));
    CHECK(read_text(path.string()) == "{\"future\":true,\"interface_size\":83}\n");

    const auto backup = dir / "backup";
    fs::rename(path, backup);
    fs::create_symlink(backup.filename(), path);
    desktop.set_zoom({sternbild::DesktopZoom::maximum});
    CHECK_FALSE(desktop.zoom_editable());
    CHECK(fs::is_symlink(path));
    CHECK(read_text(backup.string()) == "{\"future\":true,\"interface_size\":83}\n");
}

TEST_CASE("desktop settings: out-of-range numbers never lose their original values") {
    const fs::path dir = tmp_dir("desktop-number-range");
    const auto path = dir / "settings.json";
    DesktopSettings desktop;
    desktop.start(dir);
    for (const std::string number : {"1e400", "1e-400", "18446744073709551616"}) {
        CAPTURE(number);
        const std::string original = R"({"interface_size":110,"future":[{"number":)" + number + "}]}";
        write_text(path, original);
        desktop.refresh();
        desktop.set_zoom({sternbild::DesktopZoom::maximum});
        CHECK(desktop.zoom().percent() == 100);
        CHECK_FALSE(desktop.zoom_editable());
        CHECK(desktop.note() == "Fix out-of-range numbers in settings.json.");
        CHECK(read_text(path.string()) == original);
    }

    write_text(path, R"({"interface_size":110,"future":[18446744073709551615,1e300,0e-400,"\"1e400"]})");
    desktop.refresh();
    CHECK(desktop.note().empty());
    CHECK(desktop.zoom_editable());
    desktop.set_zoom({sternbild::DesktopZoom::maximum});
    CHECK(desktop.zoom().percent() == 120);
    CHECK(json::parse(read_text(path.string()))["future"] ==
          json::parse(R"([18446744073709551615,1e300,0e-400,"\"1e400"])"));
}

TEST_CASE("desktop settings: legacy zoom migrates only once and keeps the original files") {
    const fs::path dir = tmp_dir("desktop-migration");
    const auto path = dir / "settings.json";
    const auto legacy = dir / "desktop-zoom.json";
    const auto backup = dir / "desktop-zoom.json.bak";
    write_text(legacy, R"({"half_steps":1})");
    write_text(backup, "keep");

    write_text(path, "{");
    DesktopSettings blocked;
    blocked.start(dir);
    CHECK(blocked.zoom().percent() == 100);
    CHECK_FALSE(blocked.zoom_editable());
    CHECK(read_text(path.string()) == "{");
    fs::remove(path);
    blocked.refresh();
    CHECK_FALSE(fs::exists(path));

    fs::permissions(legacy, fs::perms::none);
    if (!std::ifstream(legacy)) {
        DesktopSettings unreadable;
        unreadable.start(dir);
        CHECK(unreadable.zoom().percent() == 100);
        CHECK_FALSE(fs::exists(path));
    }
    fs::permissions(legacy, fs::perms::owner_read | fs::perms::owner_write);

    // An interrupted staged write leaves no published file or completed marker.
    const auto stage = dir / ".settings-write-interrupted";
    fs::create_directory(stage);
    write_text(stage / "settings.json", "{");
    DesktopSettings desktop;
    desktop.start(dir);
    CHECK(desktop.zoom().percent() == 91);
    CHECK(json::parse(read_text(path.string())) == json::parse(R"({"interface_size":91})"));
    CHECK(read_text(legacy.string()) == R"({"half_steps":1})");
    CHECK(read_text(backup.string()) == "keep");
    CHECK(read_text((stage / "settings.json").string()) == "{");

    fs::remove(path);
    desktop.refresh();
    CHECK(desktop.zoom().percent() == 100);
    DesktopSettings reopened;
    reopened.start(dir);
    CHECK(reopened.zoom().percent() == 100);
    CHECK_FALSE(fs::exists(path));
}

TEST_CASE("agent settings: probe_local_ollama enforces loopback-only addresses without network calls") {
    for (const std::string& bad : {"", "http://example.com:11434/v1", "https://localhost:11434/v1",
                                   "http://user:pass@127.0.0.1:11434/v1", "http://192.168.1.5:11434/v1",
                                   "http://10.0.0.1:11434", "ftp://127.0.0.1:11434"}) {
        CAPTURE(bad);
        const LocalOllamaOffer offer = probe_local_ollama(bad, 200);
        CHECK_FALSE(offer.detected);
        CHECK(offer.models.empty());
        CHECK(offer.model.empty());
    }
    // Loopback port with nothing listening fails cleanly within the short timeout.
    const LocalOllamaOffer none = probe_local_ollama("http://127.0.0.1:9/v1", 200);
    CHECK_FALSE(none.detected);
    CHECK(none.models.empty());
}

TEST_CASE("agent settings: probe timeout defaults to the progress watchdog silence limit") {
    EnvGuard env;
    env.set("CALIPER_PROBE_SILENCE_MS", nullptr);
    env.set("CALIPER_WATCHDOG_SILENCE_MS", nullptr);
    {
        AgentSettings::Options o;
        CHECK(o.probe_timeout_ms == static_cast<int>(kDefaultSilenceMs));
    }
    env.set("CALIPER_WATCHDOG_SILENCE_MS", "45000");
    {
        AgentSettings::Options o;
        CHECK(o.probe_timeout_ms == 45000);
    }
    env.set("CALIPER_PROBE_SILENCE_MS", "12s");
    {
        AgentSettings::Options o;
        CHECK(o.probe_timeout_ms == 12000);
    }
}

TEST_CASE("agent settings: default options hide Python Features without probing") {
    const std::string dir = tmp_dir("python-features-default");
    agent::MemoryKeyStore keys;
    AgentSettings s;
    s.start(options_in(dir, &keys));
    CHECK_FALSE(s.has_setup_controls());
    CHECK_FALSE(s.has_python_features());
    CHECK_FALSE(s.has_first_launch_offer());
    CHECK(s.first_launch_visible_text().empty());
    CHECK_FALSE(s.features_busy());
    CHECK(s.python_features().empty());
    CHECK(s.installing_step().empty());
    CHECK(s.installing_feature().empty());
    CHECK(s.removing_feature().empty());
    CHECK(s.feature_note().empty());
    CHECK_FALSE(s.has_demos());
    CHECK_FALSE(s.demos_busy());
    CHECK(s.demos_state().demos.empty());
    CHECK(s.active_demo_id().empty());
    CHECK(s.active_demo_verb().empty());
    CHECK(s.demo_progress().empty());
    CHECK(s.demo_note().empty());
    CHECK(s.pending_license_demo_id().empty());
    CHECK_FALSE(contains(s.visible_text(), "Python Features"));
    CHECK_FALSE(contains(s.visible_text(), "Command Line & Python"));
    CHECK_FALSE(contains(s.visible_text(), "Demos"));
    const AgentSettingsLayoutInput in = s.layout_input({0, 0, 1280, 800});
    CHECK(in.feature_titles.empty());
    CHECK(in.feature_actions.empty());
    CHECK_FALSE(in.show_demos);
    CHECK(in.demos.empty());
    const WidgetMeasure measure = [](const std::string& t, WidgetFont) { return 8.0f * (float)t.size(); };
    const AgentSettingsLayout lay =
        layout_agent_settings(in, AgentSettingsMetrics::for_text_scale(1.0f), measure);
    CHECK(lay.features_title.empty());
    CHECK(lay.feature_labels.empty());
    CHECK(lay.feature_buttons.empty());
    CHECK(lay.feature_secondary_buttons.empty());
    CHECK(lay.demos_title.empty());
    CHECK(lay.demo_rows.empty());
    CHECK_FALSE(s.install_feature("torch"));
    CHECK_FALSE(s.remove_feature("torch"));
    CHECK_FALSE(s.install_cli());
    CHECK_FALSE(s.install_runtime());
    CHECK_FALSE(s.request_install_demo("circuit-trace"));
    CHECK_FALSE(s.install_demo("circuit-trace"));
    CHECK_FALSE(s.update_demo("circuit-trace"));
    CHECK_FALSE(s.remove_demo("circuit-trace"));
}

#ifndef _WIN32
TEST_CASE("agent settings: Python Features probe, layout, install success and failure") {
    const std::string dir = tmp_dir("python-features");
    const fs::path rt = fs::path(dir) / "rt";
    const fs::path py = rt / "venv" / "bin" / "python";
    const fs::path uv = rt / "bin" / "uv";
    const fs::path torch_flag = rt / "torch.installed";
    const fs::path uv_log = rt / "uv-invoked.txt";

    write_executable_script(
        py,
        "#!/bin/sh\n"
        "if [ -f '" + torch_flag.string() + "' ]; then\n"
        "  printf '{\"caliper\":true,\"caliper.agent\":true,\"torch\":true,\"torchvision\":false,\"caliper.finish\":false,"
        "\"transformers\":false,\"transformer_lens\":false,\"sae_lens\":false,\"nnsight\":false,"
        "\"circuit_tracer\":false,\"anywidget\":false}\\n'\n"
        "else\n"
        "  printf '{\"caliper\":true,\"caliper.agent\":true,\"torch\":false,\"torchvision\":false,\"caliper.finish\":false,"
        "\"transformers\":false,\"transformer_lens\":false,\"sae_lens\":false,\"nnsight\":false,"
        "\"circuit_tracer\":false,\"anywidget\":false}\\n'\n"
        "fi\n");

    write_executable_script(
        uv,
        "#!/bin/sh\n"
        "{\n"
        "  printf 'ARGS:%s\\n' \"$*\"\n"
        "  printf 'UV_PYTHON_INSTALL_DIR=%s\\n' \"$UV_PYTHON_INSTALL_DIR\"\n"
        "} > '" + uv_log.string() + "'\n"
        "case \"$*\" in\n"
        "  *torch*)\n"
        "    : > '" + torch_flag.string() + "'\n"
        "    exit 0\n"
        "    ;;\n"
        "  *anywidget*|*notebook*)\n"
        "    printf 'network error: offline\\n' >&2\n"
        "    exit 1\n"
        "    ;;\n"
        "esac\n"
        "exit 0\n");

    agent::MemoryKeyStore keys;
    std::vector<std::tuple<std::string, std::string, std::string>> logs;
    AgentSettings s;
    AgentSettings::Options o = options_in(dir, &keys);
    o.setup_runtime_dir = rt.string();
    o.log = [&](const std::string& e, const std::string& obj, const std::string& det) {
        logs.emplace_back(e, obj, det);
    };
    s.start(o);

    REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
    s.frame();

    REQUIRE(s.has_python_features());
    REQUIRE(s.python_features().size() == 4);
    CHECK(s.feature_note().empty());
    for (const auto& f : s.python_features()) CHECK_FALSE(f.installed);

    const std::vector<std::string> text_before = s.visible_text();
    CHECK(contains(text_before, "Python Features"));
    CHECK(contains(text_before, "PyTorch"));
    CHECK(contains(text_before, "Install"));

    // Verify layout at 1280x800 and 800x600: well-formed, inside bounds, non-overlapping.
    const WidgetMeasure measure = [](const std::string& t, WidgetFont) { return 8.0f * (float)t.size(); };
    for (const auto& size : std::vector<std::pair<float, float>>{{1280, 800}, {800, 600}}) {
        const float w = size.first, h = size.second;
        CAPTURE(w);
        CAPTURE(h);
        const WidgetRect area{0, 0, w, h};
        const AgentSettingsLayoutInput in = s.layout_input(area);
        REQUIRE(in.feature_titles.size() == 4);
        REQUIRE(in.feature_actions.size() == 4);
        const AgentSettingsLayout L =
            layout_agent_settings(in, AgentSettingsMetrics::for_text_scale(1.0f), measure);
        CHECK(area.contains(L.window));
        CHECK_FALSE(L.features_title.empty());
        REQUIRE(L.feature_labels.size() == 4);
        REQUIRE(L.feature_buttons.size() == 4);

        const WidgetRect content_box{L.window.x, L.window.y, L.window.w, std::max(L.window.h, L.content_h)};
        std::vector<WidgetRect> feature_rects = {L.features_title};
        for (size_t i = 0; i < 4; ++i) {
            CHECK(L.feature_labels[i].w > 0.0f);
            CHECK(L.feature_labels[i].h > 0.0f);
            CHECK(L.feature_buttons[i].w > 0.0f);
            CHECK(L.feature_buttons[i].h > 0.0f);
            feature_rects.push_back(L.feature_labels[i]);
            feature_rects.push_back(L.feature_buttons[i]);
        }
        for (const auto& r : feature_rects) {
            CHECK(r.x >= L.window.x);
            CHECK(r.right() <= L.window.right() + 0.01f);
            CHECK(content_box.contains(r));
            if (L.content_h <= L.window.h + 0.01f) CHECK(L.window.contains(r));
        }
        for (size_t i = 0; i < feature_rects.size(); ++i) {
            for (size_t j = i + 1; j < feature_rects.size(); ++j) {
                CHECK_FALSE(feature_rects[i].overlaps(feature_rects[j]));
            }
        }
        // Features sit below the capabilities block and never overlap Probe.
        CHECK(L.features_title.y >= L.probe.bottom());
    }

    // Install torch: succeeds, updates status atomically, and passes expected args + env to uv.
    const int rev_before_torch = s.revision();
    REQUIRE(s.install_feature("torch"));
    CHECK(s.installing_feature() == "torch");
    CHECK(contains(s.visible_text(), "Installing..."));
    CHECK_FALSE(s.install_feature("notebook"));   // busy while installing
    REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
    s.frame();

    CHECK(s.revision() == rev_before_torch + 1);
    CHECK(s.installing_feature().empty());
    CHECK(s.feature_note().empty());
    bool torch_installed = false;
    for (const auto& f : s.python_features()) {
        if (f.id == "torch") torch_installed = f.installed;
    }
    CHECK(torch_installed);
    CHECK(contains(s.visible_text(), "Installed"));
    CHECK_FALSE(s.install_feature("torch"));   // already installed

    const std::string invoked = read_text(uv_log.string());
    CHECK(invoked.find("pip install --python " + py.string()) != std::string::npos);
    CHECK(invoked.find("pip install --python " + py.string() + " --compile-bytecode") != std::string::npos);
    CHECK(invoked.find("UV_PYTHON_INSTALL_DIR=" + (rt / "python").string()) != std::string::npos);
    REQUIRE_FALSE(logs.empty());
    CHECK(logs.back() == std::make_tuple(std::string("python feature"), std::string("PyTorch"),
                                         std::string("installed")));

    // Install notebook: fails with stderr message, records feature_note_, stays uninstalled.
    const int rev_before_nb = s.revision();
    REQUIRE(s.install_feature("notebook"));
    REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
    s.frame();

    CHECK(s.revision() == rev_before_nb + 1);
    CHECK(s.installing_feature().empty());
    CHECK(s.feature_note().find("network error: offline") != std::string::npos);
    CHECK(contains(s.visible_text(), s.feature_note()));
    bool nb_installed = false;
    for (const auto& f : s.python_features()) {
        if (f.id == "notebook") nb_installed = f.installed;
    }
    CHECK_FALSE(nb_installed);
    CHECK(logs.back() == std::make_tuple(std::string("python feature"), std::string("Notebook Widgets"),
                                         s.feature_note()));

    // Missing uv binary reports Unavailable and refuses install cleanly.
    {
        fs::remove(uv);
        EnvGuard env;
        env.set("PATH", "");
        s.refresh_features();
        REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
        s.frame();
        CHECK(s.has_python_features());
        CHECK(contains(s.visible_text(), "Unavailable"));
        CHECK_FALSE(s.install_feature("notebook"));
        CHECK_FALSE(s.feature_note().empty());
    }
}

TEST_CASE("agent settings: shutdown kills active feature install quickly") {
    const std::string dir = tmp_dir("python-features-shutdown");
    const fs::path rt = fs::path(dir) / "rt";
    const fs::path py = rt / "venv" / "bin" / "python";
    const fs::path uv = rt / "bin" / "uv";
    const fs::path pid_file = rt / "uv.pid";

    write_executable_script(
        py,
        "#!/bin/sh\n"
        "printf '{\"caliper\":true,\"caliper.agent\":true,\"torch\":false,\"torchvision\":false,\"caliper.finish\":false,"
        "\"transformers\":false,\"transformer_lens\":false,\"sae_lens\":false,\"nnsight\":false,"
        "\"circuit_tracer\":false,\"anywidget\":false}\\n'\n");

    write_executable_script(
        uv,
        "#!/bin/sh\n"
        "printf '%s\\n' \"$$\" > '" + pid_file.string() + ".tmp'\n"
        "mv '" + pid_file.string() + ".tmp' '" + pid_file.string() + "'\n"
        "sleep 30\n");

    agent::MemoryKeyStore keys;
    AgentSettings s;
    AgentSettings::Options o = options_in(dir, &keys);
    o.setup_runtime_dir = rt.string();
    s.start(o);
    REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
    s.frame();
    REQUIRE(s.has_python_features());

    REQUIRE(s.install_feature("torch"));
    REQUIRE(wait_until([&] { return fs::exists(pid_file); }, std::chrono::seconds(15)));
    const long pid = std::stol(read_text(pid_file.string()));
    REQUIRE(alive(pid));

    const auto t0 = std::chrono::steady_clock::now();
    s.shutdown();
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    CHECK(elapsed_ms < 1000);
    CHECK_FALSE(s.features_busy());
    CHECK(s.installing_feature().empty());

    const bool ended = wait_until([&] { return !alive(pid); }, std::chrono::seconds(5));
    CHECK(ended);
    if (!ended) ::kill((pid_t)pid, SIGKILL);
}

TEST_CASE("agent settings: First-Launch Setup offer, skip persistence, installer flow, and feature unlock") {
    const std::string dir = tmp_dir("first-launch-setup");
    const fs::path rt = fs::path(dir) / "rt";
    const fs::path home = fs::path(dir) / "home";
    const fs::path first_launch_file = fs::path(dir) / "first-launch.json";
    const fs::path installer = fs::path(dir) / "Resources" / "install.sh";
    const fs::path dummy_app_bin = fs::path(dir) / "MacOS" / "caliper";
    const fs::path install_log = fs::path(dir) / "installer.log";
    const fs::path examples_flag = rt / "examples.installed";
    const fs::path fail_flag = fs::path(dir) / "fail-next";

    fs::create_directories(rt);
    fs::create_directories(home);
    write_executable_script(dummy_app_bin, "#!/bin/sh\nexit 0\n");

    write_executable_script(
        installer,
        "#!/bin/sh\n"
        "set -eu\n"
        "{\n"
        "  printf 'ARG=%s\\n' \"$1\"\n"
        "  printf 'HOME=%s\\n' \"${HOME:-}\"\n"
        "  printf 'DATA_DIR=%s\\n' \"${CALIPER_DATA_DIR:-}\"\n"
        "  printf 'UV_PYTHON_INSTALL_DIR=%s\\n' \"${UV_PYTHON_INSTALL_DIR:-}\"\n"
        "} > '" + install_log.string() + "'\n"
        "if [ -f '" + fail_flag.string() + "' ]; then\n"
        "  printf 'mock installer failed: offline\\n' >&2\n"
        "  exit 1\n"
        "fi\n"
        "if [ \"$1\" = '--cli-only' ]; then\n"
        "  mkdir -p \"$HOME/.local/bin\"\n"
        "  ln -sfn '" + dummy_app_bin.string() + "' \"$HOME/.local/bin/caliper\"\n"
        "  printf 'export PATH=\"$HOME/.local/bin:$PATH\"\\n' >> \"$HOME/.zprofile\"\n"
        "  exit 0\n"
        "fi\n"
        "if [ \"$1\" = '--runtime-only' ]; then\n"
        "  mkdir -p \"$CALIPER_DATA_DIR/venv/bin\" \"$CALIPER_DATA_DIR/bin\"\n"
        "  cat <<'PYEOF' > \"$CALIPER_DATA_DIR/venv/bin/python\"\n"
        "#!/bin/sh\n"
        "if [ -f '" + examples_flag.string() + "' ]; then\n"
        "  printf '{\"caliper\":true,\"caliper.agent\":true,\"torch\":true,\"torchvision\":true,\"caliper.finish\":true,"
        "\"transformers\":false,\"transformer_lens\":false,\"sae_lens\":false,\"nnsight\":false,"
        "\"circuit_tracer\":false,\"anywidget\":false}\\n'\n"
        "else\n"
        "  printf '{\"caliper\":true,\"caliper.agent\":true,\"torch\":false,\"torchvision\":false,\"caliper.finish\":false,"
        "\"transformers\":false,\"transformer_lens\":false,\"sae_lens\":false,\"nnsight\":false,"
        "\"circuit_tracer\":false,\"anywidget\":false}\\n'\n"
        "fi\n"
        "PYEOF\n"
        "  chmod +x \"$CALIPER_DATA_DIR/venv/bin/python\"\n"
        "  cat <<'UVEOF' > \"$CALIPER_DATA_DIR/bin/uv\"\n"
        "#!/bin/sh\n"
        "case \"$*\" in\n"
        "  *torchvision*|*examples*) : > '" + examples_flag.string() + "' ;;\n"
        "esac\n"
        "exit 0\n"
        "UVEOF\n"
        "  chmod +x \"$CALIPER_DATA_DIR/bin/uv\"\n"
        "  exit 0\n"
        "fi\n"
        "exit 1\n");

    agent::MemoryKeyStore keys;
    std::vector<std::tuple<std::string, std::string, std::string>> logs;
    auto make_opts = [&] {
        AgentSettings::Options o = options_in(dir, &keys);
        o.setup_runtime_dir = rt.string();
        o.installer_script = installer.string();
        o.setup_home_dir = home.string();
        o.first_launch_path = first_launch_file.string();
        o.log = [&](const std::string& e, const std::string& obj, const std::string& det) {
            logs.emplace_back(e, obj, det);
        };
        return o;
    };

    const WidgetMeasure measure = [](const std::string& t, WidgetFont) { return 8.0f * (float)t.size(); };

    // 1. Fresh start offers First-Launch Setup with plain-text change summaries and valid layout.
    {
        AgentSettings s;
        s.start(make_opts());
        REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
        s.frame();

        CHECK(s.has_setup_controls());
        CHECK_FALSE(s.has_python_features());
        CHECK(s.has_first_launch_offer());

        const std::string expected_cli_sum = cli_setup_change_summary(s.setup_state());
        const std::string expected_py_sum = runtime_setup_change_summary(s.setup_state());
        const auto fl_text = s.first_launch_visible_text();
        CHECK(contains(fl_text, "First-Launch Setup"));
        CHECK(contains(fl_text, "Later"));
        CHECK_FALSE(contains(fl_text, "esc Later"));
        CHECK(contains(fl_text, "caliper Command"));
        CHECK(contains(fl_text, "Private Python Environment"));
        CHECK(contains(fl_text, expected_cli_sum));
        CHECK(contains(fl_text, expected_py_sum));
        CHECK(contains(fl_text, "Install"));
        CHECK(contains(fl_text, "Set Up"));
        CHECK(contains(fl_text, "Skip"));

        // Settings also offers both setup rows before Python exists.
        const auto st_text = s.visible_text();
        CHECK(contains(st_text, "Close"));
        CHECK_FALSE(contains(st_text, "esc Close"));
        CHECK(contains(st_text, "Command Line & Python"));
        CHECK(contains(st_text, "caliper Command"));
        CHECK(contains(st_text, "Python Environment"));
        CHECK(contains(st_text, expected_cli_sum));
        CHECK(contains(st_text, expected_py_sum));
        CHECK(contains(st_text, "Install"));
        CHECK(contains(st_text, "Set Up"));

        for (const auto& size : std::vector<std::pair<float, float>>{{1280, 800}, {800, 600}}) {
            const WidgetRect area{0, 0, size.first, size.second};
            const FirstLaunchLayout fl =
                layout_first_launch_setup(s.first_launch_layout_input(area), AgentSettingsMetrics::for_text_scale(1.0f),
                                          measure);
            CHECK(area.contains(fl.window));
            const WidgetRect fl_box{fl.window.x, fl.window.y, fl.window.w, std::max(fl.window.h, fl.content_h)};
            const std::vector<WidgetRect> rects = {fl.title, fl.close, fl.subtitle, fl.cli_title, fl.cli_summary,
                                                   fl.cli_action, fl.cli_skip, fl.python_title, fl.python_summary,
                                                   fl.python_action, fl.python_skip};
            for (const auto& r : rects) {
                CHECK(r.w > 0.0f);
                CHECK(r.h > 0.0f);
                CHECK(fl_box.contains(r));
            }
            for (size_t i = 0; i < rects.size(); ++i)
                for (size_t j = i + 1; j < rects.size(); ++j) CHECK_FALSE(rects[i].overlaps(rects[j]));

            const AgentSettingsLayout sl =
                layout_agent_settings(s.layout_input(area), AgentSettingsMetrics::for_text_scale(1.0f), measure);
            CHECK(area.contains(sl.window));
            REQUIRE(sl.feature_labels.size() == 2);
            REQUIRE(sl.feature_buttons.size() == 2);
            for (size_t i = 0; i < 2; ++i) {
                CHECK_FALSE(sl.feature_labels[i].overlaps(sl.feature_buttons[i]));
            }
            CHECK_FALSE(sl.feature_labels[0].overlaps(sl.feature_labels[1]));
        }

        // 2. Skip CLI persists in first-launch.json and remains available in Settings.
        const int rev_before = s.revision();
        s.skip_cli_setup();
        CHECK(s.revision() == rev_before + 1);
        CHECK(s.cli_skipped());
        CHECK_FALSE(s.python_skipped());
        CHECK(s.has_first_launch_offer());
        CHECK(contains(s.first_launch_visible_text(), "Skipped"));
        CHECK(contains(s.visible_text(), "caliper Command"));
        CHECK(contains(s.visible_text(), "Install"));

        const json saved = json::parse(read_text(first_launch_file.string()));
        CHECK(saved.at("cli_skipped").get<bool>());
        CHECK_FALSE(saved.at("python_skipped").get<bool>());
    }

    // 3. Reload preserves cli_skipped; skipping Python too hides First-Launch Setup while Settings keeps both steps.
    {
        AgentSettings s;
        s.start(make_opts());
        REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
        s.frame();
        CHECK(s.cli_skipped());
        CHECK_FALSE(s.python_skipped());
        CHECK(s.has_first_launch_offer());

        s.skip_python_setup();
        CHECK(s.python_skipped());
        CHECK_FALSE(s.has_first_launch_offer());
        CHECK(s.first_launch_visible_text().empty());
        CHECK(s.has_setup_controls());
        CHECK(contains(s.visible_text(), "caliper Command"));
        CHECK(contains(s.visible_text(), "Install"));
        CHECK(contains(s.visible_text(), "Python Environment"));
        CHECK(contains(s.visible_text(), "Set Up"));
    }

    // Relaunch with both skipped stays quiet on first launch.
    {
        AgentSettings s;
        s.start(make_opts());
        REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
        s.frame();
        CHECK_FALSE(s.has_first_launch_offer());
        CHECK(s.has_setup_controls());
    }

    // 4. Full install flow: CLI failure surfaces note, then CLI + Python succeed, unlock features, and install examples.
    fs::remove(first_launch_file);
    {
        AgentSettings s;
        s.start(make_opts());
        REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
        s.frame();
        REQUIRE(s.has_first_launch_offer());

        // Failure path records stderr note and logs it.
        std::ofstream(fail_flag) << "1";
        REQUIRE(s.install_cli());
        CHECK(s.installing_step() == "cli");
        CHECK(contains(s.first_launch_visible_text(), "Installing..."));
        CHECK_FALSE(s.install_runtime());   // busy while CLI installs
        REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
        s.frame();
        CHECK(s.installing_step().empty());
        CHECK_FALSE(s.setup_state().has_cli);
        CHECK(s.feature_note().find("mock installer failed: offline") != std::string::npos);
        CHECK(contains(s.first_launch_visible_text(), s.feature_note()));
        REQUIRE_FALSE(logs.empty());
        CHECK(logs.back() == std::make_tuple(std::string("setup"), std::string("caliper command"), s.feature_note()));
        fs::remove(fail_flag);

        // CLI install succeeds.
        REQUIRE(s.install_cli());
        REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
        s.frame();
        CHECK(s.feature_note().empty());
        CHECK(s.setup_state().has_cli);
        CHECK(s.has_first_launch_offer());
        CHECK(logs.back() == std::make_tuple(std::string("setup"), std::string("caliper command"),
                                             std::string("installed")));
        const std::string cli_inv = read_text(install_log.string());
        CHECK(cli_inv.find("ARG=--cli-only") != std::string::npos);
        CHECK(cli_inv.find("HOME=" + home.string()) != std::string::npos);
        CHECK(cli_inv.find("DATA_DIR=" + rt.string()) != std::string::npos);

        // Python runtime install succeeds, updates options().python, and unlocks Python Features on First-Launch card.
        REQUIRE(s.install_runtime());
        CHECK(s.installing_step() == "python");
        CHECK(contains(s.first_launch_visible_text(), "Setting up..."));
        REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
        s.frame();
        CHECK(s.installing_step().empty());
        CHECK(s.feature_note().empty());
        CHECK(s.setup_state().has_python);
        CHECK(s.has_python_features());
        CHECK(s.options().python == (rt / "venv" / "bin" / "python").string());
        CHECK(s.has_first_launch_offer());
        CHECK(logs.back() == std::make_tuple(std::string("setup"), std::string("Python environment"),
                                             std::string("installed")));
        const std::string py_inv = read_text(install_log.string());
        CHECK(py_inv.find("ARG=--runtime-only") != std::string::npos);
        CHECK(py_inv.find("HOME=" + home.string()) != std::string::npos);
        CHECK(py_inv.find("DATA_DIR=" + rt.string()) != std::string::npos);
        CHECK(py_inv.find("UV_PYTHON_INSTALL_DIR=" + (rt / "python").string()) != std::string::npos);

        const auto unlocked = s.first_launch_visible_text();
        CHECK(contains(unlocked, "Done"));
        CHECK(contains(unlocked, "Python Features"));
        CHECK(contains(unlocked, "PyTorch"));
        CHECK(contains(unlocked, "Examples"));
        CHECK(contains(unlocked, "Interpretability"));
        CHECK(contains(unlocked, "Notebook Widgets"));

        // Verify layout with unlocked features has zero overlaps.
        for (const auto& size : std::vector<std::pair<float, float>>{{1280, 800}, {800, 600}}) {
            const WidgetRect area{0, 0, size.first, size.second};
            const FirstLaunchLayout fl =
                layout_first_launch_setup(s.first_launch_layout_input(area), AgentSettingsMetrics::for_text_scale(1.0f),
                                          measure);
            CHECK(area.contains(fl.window));
            REQUIRE(fl.feature_labels.size() == 4);
            REQUIRE(fl.feature_buttons.size() == 4);
            const WidgetRect fl_box{fl.window.x, fl.window.y, fl.window.w, std::max(fl.window.h, fl.content_h)};
            std::vector<WidgetRect> rects = {fl.title, fl.close, fl.subtitle, fl.cli_title, fl.cli_summary,
                                             fl.cli_action, fl.python_title, fl.python_summary, fl.python_action,
                                             fl.features_title};
            for (size_t i = 0; i < 4; ++i) {
                rects.push_back(fl.feature_labels[i]);
                rects.push_back(fl.feature_buttons[i]);
            }
            for (const auto& r : rects) CHECK(fl_box.contains(r));
            for (size_t i = 0; i < rects.size(); ++i)
                for (size_t j = i + 1; j < rects.size(); ++j) CHECK_FALSE(rects[i].overlaps(rects[j]));
        }

        // Install an optional feature from the unlocked session.
        REQUIRE(s.install_feature("examples"));
        REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
        s.frame();
        CHECK(s.feature_note().empty());
        bool examples_installed = false;
        for (const auto& f : s.python_features()) {
            if (f.id == "examples") examples_installed = f.installed;
        }
        CHECK(examples_installed);

        // Dismiss closes the card for this session.
        s.dismiss_first_launch();
        CHECK_FALSE(s.has_first_launch_offer());
        CHECK(s.first_launch_visible_text().empty());
    }

    // 5. Relaunch after CLI + Python are installed no longer offers First-Launch Setup.
    {
        AgentSettings s;
        s.start(make_opts());
        REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
        s.frame();
        CHECK_FALSE(s.has_first_launch_offer());
        CHECK(s.has_setup_controls());
        CHECK(s.has_python_features());
        CHECK(s.setup_state().has_cli);
        CHECK(s.setup_state().has_python);
        // Setup rows (caliper Command, Python Environment) must NOT carry a Remove button,
        // while installed Python Features (PyTorch, Examples) DO carry a Remove button.
        const AgentSettingsLayoutInput in = s.layout_input({0, 0, 1280, 900});
        REQUIRE(in.feature_titles.size() == 6);
        REQUIRE(in.feature_secondary_actions.size() == 6);
        CHECK(in.feature_secondary_actions[0].empty());   // caliper Command
        CHECK(in.feature_secondary_actions[1].empty());   // Python Environment
        CHECK(in.feature_secondary_actions[2] == "Remove");   // PyTorch
        CHECK(in.feature_secondary_actions[3] == "Remove");   // Examples
        CHECK(in.feature_secondary_actions[4].empty());   // Interpretability
        CHECK(in.feature_secondary_actions[5].empty());   // Notebook Widgets
    }
}

namespace {

std::string find_test_git() {
    for (const char* p : {"/usr/bin/git", "/opt/homebrew/bin/git", "/usr/local/bin/git"}) {
        std::error_code ec;
        if (fs::is_regular_file(p, ec)) return p;
    }
    return "git";
}

std::string run_git_checked(const std::vector<std::string>& args) {
    acp::SpawnOptions o;
    o.argv.push_back(find_test_git());
    o.argv.insert(o.argv.end(), args.begin(), args.end());
    o.inherit_environment = true;
    o.env = {{"GIT_CONFIG_NOSYSTEM", "1"},
             {"GIT_AUTHOR_NAME", "Caliper Test"},
             {"GIT_AUTHOR_EMAIL", "test@caliper.invalid"},
             {"GIT_COMMITTER_NAME", "Caliper Test"},
             {"GIT_COMMITTER_EMAIL", "test@caliper.invalid"}};
    o.env_remove = {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"};
    acp::RunLimits lim;
    lim.timeout_ms = 30000;
    const acp::RunResult r = acp::run_process(o, lim);
    REQUIRE_MESSAGE((r.error.ok() && r.status.success()), r.error.message << " / " << r.err);
    std::string out = r.out;
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) out.pop_back();
    return out;
}

void write_fixture_catalog(const fs::path& path, const fs::path& repo_dir, const std::string& commit,
                           const std::string& caliper_min = "0.6.0") {
    const json cat = {
        {"schema_version", 1},
        {"demos",
         json::array({
             {{"id", "mnist"},
              {"title", "MNIST"},
              {"kind", "built in"},
              {"summary", "Built-in handwritten digit demo."},
              {"bundled_path", "examples/mnist"},
              {"license", "Apache-2.0"},
              {"python_features", {"examples"}},
              {"downloads",
               json::array({{{"id", "mnist-idx"},
                             {"title", "MNIST Dataset"},
                             {"kind", "torchvision"},
                             {"source_repo", "torchvision.datasets.MNIST"},
                             {"approximate_bytes", 66568192ULL},
                             {"estimate", false},
                             {"license", "CC-BY-SA-3.0"}}})}},
             {{"id", "fixture-ext"},
              {"example_id", "ai.caliperapp.fixture-ext"},
              {"title", "Fixture External"},
              {"kind", "external"},
              {"summary", "Local fixture external demo."},
              {"repository", repo_dir.string()},
              {"commit", commit},
              {"caliper_min", caliper_min},
              {"python_version", "3.12"},
              {"license", "Apache-2.0"},
              {"install_args", json::array({"-e", "."})},
              {"downloads",
               json::array({{{"id", "weights"},
                             {"title", "Fixture Weights"},
                             {"kind", "file"},
                             {"source_repo", "weights/model.bin"},
                             {"approximate_bytes", 1200000000ULL},
                             {"estimate", true},
                             {"license", "CC-BY-4.0"}}})}},
         })},
    };
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary | std::ios::trunc) << cat.dump(2) << "\n";
}

}  // namespace

TEST_CASE("agent settings: Python Features Remove layout, Removing... state, uv pip uninstall, and re-probe") {
    const std::string dir = tmp_dir("python-features-remove");
    const fs::path rt = fs::path(dir) / "rt";
    const fs::path py = rt / "venv" / "bin" / "python";
    const fs::path uv = rt / "bin" / "uv";
    const fs::path torch_flag = rt / "torch.installed";
    const fs::path tv_flag = rt / "torchvision.installed";
    const fs::path fail_flag = rt / "remove.fail";
    const fs::path gate_flag = rt / "remove.gate";
    const fs::path uv_log = rt / "uv-remove.log";

    fs::create_directories(rt);
    std::ofstream(torch_flag) << "1";
    std::ofstream(tv_flag) << "1";

    write_executable_script(
        py,
        "#!/bin/sh\n"
        "t=false; tv=false\n"
        "[ -f '" + torch_flag.string() + "' ] && t=true\n"
        "[ -f '" + tv_flag.string() + "' ] && tv=true\n"
        "printf '{\"caliper\":true,\"caliper.agent\":true,\"torch\":%s,\"torchvision\":%s,\"caliper.finish\":%s,"
        "\"transformers\":false,\"transformer_lens\":false,\"sae_lens\":false,\"nnsight\":false,"
        "\"circuit_tracer\":false,\"anywidget\":false}\\n' \"$t\" \"$tv\" \"$tv\"\n");

    write_executable_script(
        uv,
        "#!/bin/sh\n"
        "printf 'ARGS:%s\\n' \"$*\" > '" + uv_log.string() + "'\n"
        "if [ -f '" + gate_flag.string() + "' ]; then\n"
        "  i=0\n"
        "  while [ -f '" + gate_flag.string() + "' ] && [ $i -lt 500 ]; do\n"
        "    sleep 0.02\n"
        "    i=$((i + 1))\n"
        "  done\n"
        "fi\n"
        "if [ -f '" + fail_flag.string() + "' ]; then\n"
        "  printf 'permission denied removing package\\n' >&2\n"
        "  exit 1\n"
        "fi\n"
        "for a in \"$@\"; do\n"
        "  [ \"$a\" = 'torchvision' ] && rm -f '" + tv_flag.string() + "'\n"
        "  [ \"$a\" = 'torch' ] && rm -f '" + torch_flag.string() + "' '" + tv_flag.string() + "'\n"
        "done\n"
        "exit 0\n");

    agent::MemoryKeyStore keys;
    std::vector<std::tuple<std::string, std::string, std::string>> logs;
    AgentSettings s;
    AgentSettings::Options o = options_in(dir, &keys);
    o.setup_runtime_dir = rt.string();
    o.log = [&](const std::string& e, const std::string& obj, const std::string& det) {
        logs.emplace_back(e, obj, det);
    };
    s.start(o);
    REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
    s.frame();

    REQUIRE(s.has_python_features());
    REQUIRE(s.python_features().size() == 4);
    CHECK(s.python_features()[0].installed);   // torch
    CHECK(s.python_features()[1].installed);   // examples
    CHECK_FALSE(s.python_features()[2].installed);
    CHECK_FALSE(s.python_features()[3].installed);
    CHECK(contains(s.visible_text(), "Installed"));
    CHECK(contains(s.visible_text(), "Remove"));

    // Verify Remove button layout at two sizes: non-empty for installed features, empty for others, zero overlaps.
    const WidgetMeasure measure = [](const std::string& t, WidgetFont) { return 8.0f * (float)t.size(); };
    for (const auto& size : std::vector<std::pair<float, float>>{{1280, 900}, {800, 640}}) {
        const WidgetRect area{0, 0, size.first, size.second};
        const AgentSettingsLayoutInput in = s.layout_input(area);
        REQUIRE(in.feature_secondary_actions.size() == 4);
        CHECK(in.feature_secondary_actions[0] == "Remove");
        CHECK(in.feature_secondary_actions[1] == "Remove");
        CHECK(in.feature_secondary_actions[2].empty());
        CHECK(in.feature_secondary_actions[3].empty());
        const AgentSettingsLayout L = layout_agent_settings(in, AgentSettingsMetrics::for_text_scale(1.0f), measure);
        REQUIRE(L.feature_secondary_buttons.size() == 4);
        CHECK_FALSE(L.feature_secondary_buttons[0].empty());
        CHECK_FALSE(L.feature_secondary_buttons[1].empty());
        CHECK(L.feature_secondary_buttons[2].empty());
        CHECK(L.feature_secondary_buttons[3].empty());
        const WidgetRect box{L.window.x, L.window.y, L.window.w, std::max(L.window.h, L.content_h)};
        std::vector<WidgetRect> rects = {L.features_title};
        for (size_t i = 0; i < 4; ++i) {
            rects.push_back(L.feature_labels[i]);
            rects.push_back(L.feature_buttons[i]);
            if (!L.feature_secondary_buttons[i].empty()) rects.push_back(L.feature_secondary_buttons[i]);
        }
        for (const auto& r : rects) CHECK(box.contains(r));
        for (size_t i = 0; i < rects.size(); ++i)
            for (size_t j = i + 1; j < rects.size(); ++j) CHECK_FALSE(rects[i].overlaps(rects[j]));
    }

    // Cannot remove an uninstalled feature.
    CHECK_FALSE(s.remove_feature("notebook"));

    // Start removing examples while gated: shows Removing... and blocks concurrent feature/demo actions.
    std::ofstream(gate_flag) << "1";
    const int rev_before = s.revision();
    REQUIRE(s.remove_feature("examples"));
    CHECK(s.removing_feature() == "examples");
    CHECK(contains(s.visible_text(), "Removing..."));
    CHECK_FALSE(s.install_feature("notebook"));
    CHECK_FALSE(s.remove_feature("torch"));
    CHECK_FALSE(s.request_install_demo("circuit-trace"));
    fs::remove(gate_flag);

    REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
    s.frame();

    CHECK(s.revision() == rev_before + 1);
    CHECK(s.removing_feature().empty());
    CHECK(s.feature_note().empty());
    CHECK(s.python_features()[0].installed);         // torch preserved
    CHECK_FALSE(s.python_features()[1].installed);   // examples removed
    const std::string invoked = read_text(uv_log.string());
    CHECK(invoked.find("pip uninstall --python " + py.string() + " torchvision") != std::string::npos);
    CHECK(invoked.find(" torch\n") == std::string::npos);
    REQUIRE_FALSE(logs.empty());
    CHECK(logs.back() == std::make_tuple(std::string("python feature"), std::string("Examples"),
                                         std::string("removed")));

    // Removal failure surfaces stderr error in feature_note_ and keeps torch installed.
    std::ofstream(fail_flag) << "1";
    REQUIRE(s.remove_feature("torch"));
    REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
    s.frame();
    CHECK(s.feature_note().find("permission denied removing package") != std::string::npos);
    CHECK(s.python_features()[0].installed);
    fs::remove(fail_flag);

    // Removal of torch succeeds and clears feature_note_.
    REQUIRE(s.remove_feature("torch"));
    REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
    s.frame();
    CHECK(s.feature_note().empty());
    CHECK_FALSE(s.python_features()[0].installed);
    CHECK(s.layout_input({0, 0, 1280, 900}).feature_secondary_actions[0].empty());
}

TEST_CASE("agent settings: Demos layout, all 4 statuses, inline license prompt, install/update/remove, and errors") {
    const std::string dir = tmp_dir("demos-lifecycle");
    const fs::path rt = fs::path(dir) / "rt";
    const fs::path py = rt / "venv" / "bin" / "python";
    const fs::path uv = rt / "bin" / "uv";
    const fs::path repo = fs::path(dir) / "fixture-repo";
    const fs::path catalog = fs::path(dir) / "catalog.json";
    const fs::path uv_gate = fs::path(dir) / "uv.gate";

    // Create local fixture git repo with Commit A.
    fs::create_directories(repo / "weights");
    run_git_checked({"init", repo.string()});
    run_git_checked({"-C", repo.string(), "config", "commit.gpgsign", "false"});
    std::ofstream(repo / "weights" / "model.bin") << "weights-v1\n";
    std::ofstream(repo / "local.txt") << "shipped\n";
    run_git_checked({"-C", repo.string(), "add", "-A"});
    run_git_checked({"-C", repo.string(), "commit", "-m", "Commit A"});
    const std::string commit_a = run_git_checked({"-C", repo.string(), "rev-parse", "HEAD"});
    REQUIRE(commit_a.size() == 40);

    write_fixture_catalog(catalog, repo, commit_a);

    write_executable_script(
        py,
        "#!/bin/sh\n"
        "printf '{\"caliper\":true,\"caliper.agent\":true,\"torch\":true,\"torchvision\":true,\"caliper.finish\":true,"
        "\"transformers\":false,\"transformer_lens\":false,\"sae_lens\":false,\"nnsight\":false,"
        "\"circuit_tracer\":false,\"anywidget\":false}\\n'\n");

    // Offline stub uv: creates <venv>/bin/python on `uv venv` and emits a progress line on `uv pip install`.
    write_executable_script(
        uv,
        "#!/bin/sh\n"
        "if [ \"$1\" = 'venv' ]; then\n"
        "  last=''\n"
        "  for a in \"$@\"; do last=\"$a\"; done\n"
        "  mkdir -p \"$last/bin\"\n"
        "  printf '#!/bin/sh\\nexit 0\\n' > \"$last/bin/python\"\n"
        "  chmod +x \"$last/bin/python\"\n"
        "  exit 0\n"
        "fi\n"
        "printf 'Installing fixture packages...\\n'\n"
        "if [ -f '" + uv_gate.string() + "' ]; then\n"
        "  i=0\n"
        "  while [ -f '" + uv_gate.string() + "' ] && [ $i -lt 500 ]; do\n"
        "    sleep 0.02\n"
        "    i=$((i + 1))\n"
        "  done\n"
        "fi\n"
        "exit 0\n");

    agent::MemoryKeyStore keys;
    std::vector<std::tuple<std::string, std::string, std::string>> logs;
    AgentSettings s;
    AgentSettings::Options o = options_in(dir, &keys);
    o.setup_runtime_dir = rt.string();
    o.demo_catalog_path = catalog.string();
    o.log = [&](const std::string& e, const std::string& obj, const std::string& det) {
        logs.emplace_back(e, obj, det);
    };
    s.start(o);
    REQUIRE(wait_until([&] { return !s.features_busy() && !s.demos_busy(); }, std::chrono::seconds(15)));
    s.frame();

    REQUIRE(s.has_demos());
    REQUIRE(s.demos_state().demos.size() == 2);
    CHECK(s.demo_note().empty());
    CHECK(s.demos_state().demos[0].status == DemoInstallStatus::BuiltIn);
    CHECK(s.demos_state().demos[1].status == DemoInstallStatus::NotInstalled);

    const auto vt = s.visible_text();
    CHECK(contains(vt, "Demos"));
    CHECK(contains(vt, "MNIST"));
    CHECK(contains(vt, "Built in"));
    CHECK(contains(vt, "66.6 MB"));
    CHECK(contains(vt, "Apache-2.0, CC-BY-SA-3.0"));
    CHECK(contains(vt, "Fixture External"));
    CHECK(contains(vt, "External"));
    CHECK(contains(vt, "~1.2 GB"));
    CHECK(contains(vt, "Apache-2.0, CC-BY-4.0"));
    CHECK(contains(vt, "Not installed"));
    CHECK(contains(vt, "Install"));

    // Built-in demo cannot be installed, updated, or removed.
    CHECK_FALSE(s.request_install_demo("mnist"));
    CHECK_FALSE(s.install_demo("mnist"));
    CHECK_FALSE(s.update_demo("mnist"));
    CHECK_FALSE(s.remove_demo("mnist"));

    const WidgetMeasure measure = [](const std::string& t, WidgetFont) { return 8.0f * (float)t.size(); };
    auto check_demos_layout = [&](const AgentSettings& st) {
        for (const auto& size : std::vector<std::pair<float, float>>{{1440, 1180}, {800, 640}}) {
            CAPTURE(size.first);
            CAPTURE(size.second);
            const WidgetRect area{0, 0, size.first, size.second};
            const AgentSettingsLayout L =
                layout_agent_settings(st.layout_input(area), AgentSettingsMetrics::for_text_scale(1.0f), measure);
            CHECK(area.contains(L.window));
            CHECK_FALSE(L.demos_title.empty());
            const WidgetRect box{L.window.x, L.window.y, L.window.w, std::max(L.window.h, L.content_h)};
            std::vector<WidgetRect> rects = {L.demos_title};
            if (!L.demos_note.empty()) rects.push_back(L.demos_note);
            if (!L.demos_progress.empty()) rects.push_back(L.demos_progress);
            for (const DemoRowLayout& dr : L.demo_rows) {
                CHECK_FALSE(dr.label.empty());
                rects.push_back(dr.label);
                if (!dr.status.empty()) rects.push_back(dr.status);
                if (!dr.primary_button.empty()) rects.push_back(dr.primary_button);
                if (!dr.secondary_button.empty()) rects.push_back(dr.secondary_button);
                if (!dr.license_box.empty()) {
                    CHECK(box.contains(dr.license_box));
                    CHECK(dr.license_box.contains(dr.license_text));
                    CHECK(dr.license_box.contains(dr.license_accept));
                    CHECK(dr.license_box.contains(dr.license_cancel));
                    CHECK_FALSE(dr.license_text.overlaps(dr.license_accept));
                    CHECK_FALSE(dr.license_text.overlaps(dr.license_cancel));
                    CHECK_FALSE(dr.license_accept.overlaps(dr.license_cancel));
                    rects.push_back(dr.license_box);
                }
            }
            for (const auto& r : rects) CHECK(box.contains(r));
            for (size_t i = 0; i < rects.size(); ++i)
                for (size_t j = i + 1; j < rects.size(); ++j) CHECK_FALSE(rects[i].overlaps(rects[j]));
            if (!L.feature_labels.empty()) {
                CHECK(L.demos_title.y >= L.feature_labels.back().bottom());
            }
        }
    };
    check_demos_layout(s);

    // Inline license prompt: Install -> Cancel does nothing.
    REQUIRE(s.request_install_demo("fixture-ext"));
    CHECK(s.pending_license_demo_id() == "fixture-ext");
    CHECK(contains(s.visible_text(), "License: Apache-2.0, CC-BY-4.0"));
    CHECK(contains(s.visible_text(), "Accept & Install"));
    CHECK(contains(s.visible_text(), "Cancel"));
    check_demos_layout(s);

    s.cancel_demo_license();
    CHECK(s.pending_license_demo_id().empty());
    CHECK_FALSE(s.demos_busy());
    CHECK_FALSE(fs::exists(rt / "demos" / "fixture-ext"));

    // Inline license prompt: Install -> Accept & Install runs async install with progress.
    std::ofstream(uv_gate) << "1";
    REQUIRE(s.request_install_demo("ai.caliperapp.fixture-ext"));
    CHECK(s.pending_license_demo_id() == "fixture-ext");
    const int rev_before_install = s.revision();
    REQUIRE(s.confirm_install_demo());
    CHECK(s.pending_license_demo_id().empty());
    CHECK(s.demos_busy());
    CHECK(s.active_demo_id() == "fixture-ext");
    CHECK(s.active_demo_verb() == "Installing...");
    CHECK(contains(s.visible_text(), "Installing..."));
    CHECK_FALSE(s.install_feature("notebook"));   // concurrent feature button disabled
    CHECK_FALSE(s.remove_feature("torch"));       // concurrent remove button disabled

    REQUIRE(wait_until([&] {
        s.frame();
        return s.demo_progress().find("Installing fixture packages") != std::string::npos;
    }, std::chrono::seconds(15)));
    CHECK(contains(s.visible_text(), s.demo_progress()));
    check_demos_layout(s);

    fs::remove(uv_gate);
    REQUIRE(wait_until([&] { return !s.demos_busy(); }, std::chrono::seconds(15)));
    s.frame();

    CHECK(s.revision() == rev_before_install + 1);
    CHECK(s.demo_note().empty());
    CHECK(s.demo_progress().empty());
    CHECK(s.active_demo_id().empty());
    REQUIRE(s.demos_state().demos.size() == 2);
    CHECK(s.demos_state().demos[1].status == DemoInstallStatus::Installed);
    CHECK(s.demos_state().demos[1].installed_commit == commit_a);
    CHECK(fs::is_regular_file(rt / "demos" / "fixture-ext" / "demo.json"));
    CHECK(fs::is_regular_file(rt / "demos" / "fixture-ext" / "models" / "weights"));
    CHECK(contains(s.visible_text(), "Installed"));
    CHECK(contains(s.visible_text(), "Remove"));
    check_demos_layout(s);
    REQUIRE_FALSE(logs.empty());
    CHECK(logs.back() == std::make_tuple(std::string("demo"), std::string("Fixture External"),
                                         std::string("installed")));

    // Commit B in repo + updated catalog -> Update available -> Update -> Installed at Commit B.
    std::ofstream(repo / "weights" / "model.bin") << "weights-v2\n";
    run_git_checked({"-C", repo.string(), "add", "-A"});
    run_git_checked({"-C", repo.string(), "commit", "-m", "Commit B"});
    const std::string commit_b = run_git_checked({"-C", repo.string(), "rev-parse", "HEAD"});
    REQUIRE(commit_b != commit_a);
    write_fixture_catalog(catalog, repo, commit_b);

    s.refresh_demos();
    REQUIRE(wait_until([&] { return !s.demos_busy(); }, std::chrono::seconds(15)));
    s.frame();
    CHECK(s.demos_state().demos[1].status == DemoInstallStatus::UpdateAvailable);
    CHECK(contains(s.visible_text(), "Update available"));
    CHECK(contains(s.visible_text(), "Update"));
    CHECK(contains(s.visible_text(), "Remove"));
    check_demos_layout(s);

    REQUIRE(s.update_demo("fixture-ext"));
    CHECK(s.active_demo_verb() == "Updating...");
    CHECK(contains(s.visible_text(), "Updating..."));
    REQUIRE(wait_until([&] { return !s.demos_busy(); }, std::chrono::seconds(15)));
    s.frame();
    CHECK(s.demo_note().empty());
    CHECK(s.demos_state().demos[1].status == DemoInstallStatus::Installed);
    CHECK(s.demos_state().demos[1].installed_commit == commit_b);
    CHECK(read_text((rt / "demos" / "fixture-ext" / "models" / "weights").string()) == "weights-v2\n");
    CHECK(logs.back() == std::make_tuple(std::string("demo"), std::string("Fixture External"),
                                         std::string("updated")));

    // Projects can request repair at the current pin when a launch file is absent.
    const auto installed_repo = rt / "demos" / "fixture-ext" / "repo";
    fs::remove(installed_repo / "weights/model.bin");
    std::ofstream(installed_repo / "local.txt") << "local edit\n";
    REQUIRE(s.update_demo("fixture-ext"));
    REQUIRE(wait_until([&] { return !s.demos_busy(); }, std::chrono::seconds(15)));
    s.frame();
    CHECK(s.demo_note().empty());
    CHECK(read_text((installed_repo / "weights/model.bin").string()) == "weights-v2\n");
    CHECK(read_text((installed_repo / "local.txt").string()) == "local edit\n");

    // Remove external demo -> deletes folder and returns status to Not installed.
    REQUIRE(s.remove_demo("fixture-ext"));
    CHECK(s.active_demo_verb() == "Removing...");
    REQUIRE(wait_until([&] { return !s.demos_busy(); }, std::chrono::seconds(15)));
    s.frame();
    CHECK(s.demo_note().empty());
    CHECK(s.demos_state().demos[1].status == DemoInstallStatus::NotInstalled);
    CHECK_FALSE(fs::exists(rt / "demos" / "fixture-ext"));
    CHECK(logs.back() == std::make_tuple(std::string("demo"), std::string("Fixture External"),
                                         std::string("removed")));

    // Action error note display (caliper_min mismatch).
    write_fixture_catalog(catalog, repo, commit_b, "99.0.0");
    s.refresh_demos();
    REQUIRE(wait_until([&] { return !s.demos_busy(); }, std::chrono::seconds(15)));
    s.frame();
    REQUIRE(s.install_demo("fixture-ext"));
    REQUIRE(wait_until([&] { return !s.demos_busy(); }, std::chrono::seconds(15)));
    s.frame();
    CHECK(s.demo_note().find("99.0.0") != std::string::npos);
    CHECK(contains(s.visible_text(), s.demo_note()));
    check_demos_layout(s);

    // Invalid catalog JSON surfaces catalog error note cleanly.
    std::ofstream(catalog, std::ios::binary | std::ios::trunc) << "{broken json";
    s.refresh_demos();
    REQUIRE(wait_until([&] { return !s.demos_busy(); }, std::chrono::seconds(15)));
    s.frame();
    CHECK(s.has_demos());
    CHECK_FALSE(s.demo_note().empty());
    CHECK(contains(s.visible_text(), s.demo_note()));

    // Missing uv reports Unavailable on external demo and refuses request_install_demo.
    write_fixture_catalog(catalog, repo, commit_b);
    fs::remove(uv);
    {
        EnvGuard env;
        env.set("PATH", "");
        s.refresh_demos();
        REQUIRE(wait_until([&] { return !s.demos_busy(); }, std::chrono::seconds(15)));
        s.frame();
        CHECK(contains(s.visible_text(), "Unavailable"));
        CHECK_FALSE(s.request_install_demo("fixture-ext"));
        CHECK_FALSE(s.demo_note().empty());
    }
}

TEST_CASE("agent settings: shutdown kills active demo subprocess quickly") {
    const std::string dir = tmp_dir("demos-shutdown");
    const fs::path rt = fs::path(dir) / "rt";
    const fs::path py = rt / "venv" / "bin" / "python";
    const fs::path uv = rt / "bin" / "uv";
    const fs::path repo = fs::path(dir) / "fixture-repo";
    const fs::path catalog = fs::path(dir) / "catalog.json";
    const fs::path pid_file = rt / "uv-demo.pid";

    fs::create_directories(repo / "weights");
    run_git_checked({"init", repo.string()});
    run_git_checked({"-C", repo.string(), "config", "commit.gpgsign", "false"});
    std::ofstream(repo / "weights" / "model.bin") << "weights\n";
    run_git_checked({"-C", repo.string(), "add", "-A"});
    run_git_checked({"-C", repo.string(), "commit", "-m", "Init"});
    const std::string commit = run_git_checked({"-C", repo.string(), "rev-parse", "HEAD"});
    write_fixture_catalog(catalog, repo, commit);

    write_executable_script(
        py,
        "#!/bin/sh\n"
        "printf '{\"caliper\":true,\"caliper.agent\":true,\"torch\":false,\"torchvision\":false,\"caliper.finish\":false,"
        "\"transformers\":false,\"transformer_lens\":false,\"sae_lens\":false,\"nnsight\":false,"
        "\"circuit_tracer\":false,\"anywidget\":false}\\n'\n");

    write_executable_script(
        uv,
        "#!/bin/sh\n"
        "printf '%s\\n' \"$$\" > '" + pid_file.string() + ".tmp'\n"
        "mv '" + pid_file.string() + ".tmp' '" + pid_file.string() + "'\n"
        "sleep 30\n");

    agent::MemoryKeyStore keys;
    AgentSettings s;
    AgentSettings::Options o = options_in(dir, &keys);
    o.setup_runtime_dir = rt.string();
    o.demo_catalog_path = catalog.string();
    s.start(o);
    REQUIRE(wait_until([&] { return !s.features_busy() && !s.demos_busy(); }, std::chrono::seconds(15)));
    s.frame();
    REQUIRE(s.has_demos());

    REQUIRE(s.install_demo("fixture-ext"));
    REQUIRE(wait_until([&] { return fs::exists(pid_file); }, std::chrono::seconds(15)));
    const long pid = std::stol(read_text(pid_file.string()));
    REQUIRE(alive(pid));

    const auto t0 = std::chrono::steady_clock::now();
    s.shutdown();
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    CHECK(elapsed_ms < 1000);
    CHECK_FALSE(s.demos_busy());
    CHECK(s.active_demo_id().empty());

    const bool ended = wait_until([&] { return !alive(pid); }, std::chrono::seconds(5));
    CHECK(ended);
    if (!ended) ::kill((pid_t)pid, SIGKILL);
}

TEST_CASE("agent settings: ImGui clicks drive Python feature Remove and Demos inline license prompt") {
    const std::string dir = tmp_dir("demos-imgui-clicks");
    const fs::path rt = fs::path(dir) / "rt";
    const fs::path py = rt / "venv" / "bin" / "python";
    const fs::path uv = rt / "bin" / "uv";
    const fs::path repo = fs::path(dir) / "fixture-repo";
    const fs::path catalog = fs::path(dir) / "catalog.json";
    const fs::path tv_flag = rt / "torchvision.installed";

    fs::create_directories(rt);
    std::ofstream(tv_flag) << "1";
    fs::create_directories(repo / "weights");
    run_git_checked({"init", repo.string()});
    run_git_checked({"-C", repo.string(), "config", "commit.gpgsign", "false"});
    std::ofstream(repo / "weights" / "model.bin") << "weights\n";
    run_git_checked({"-C", repo.string(), "add", "-A"});
    run_git_checked({"-C", repo.string(), "commit", "-m", "Init"});
    const std::string commit = run_git_checked({"-C", repo.string(), "rev-parse", "HEAD"});
    write_fixture_catalog(catalog, repo, commit);

    write_executable_script(
        py,
        "#!/bin/sh\n"
        "tv=false; [ -f '" + tv_flag.string() + "' ] && tv=true\n"
        "printf '{\"caliper\":true,\"caliper.agent\":true,\"torch\":true,\"torchvision\":%s,\"caliper.finish\":%s,"
        "\"transformers\":false,\"transformer_lens\":false,\"sae_lens\":false,\"nnsight\":false,"
        "\"circuit_tracer\":false,\"anywidget\":false}\\n' \"$tv\" \"$tv\"\n");
    write_executable_script(
        uv,
        "#!/bin/sh\n"
        "if [ \"$1\" = 'venv' ]; then\n"
        "  last=''; for a in \"$@\"; do last=\"$a\"; done\n"
        "  mkdir -p \"$last/bin\"\n"
        "  printf '#!/bin/sh\\nexit 0\\n' > \"$last/bin/python\"\n"
        "  chmod +x \"$last/bin/python\"\n"
        "  exit 0\n"
        "fi\n"
        "for a in \"$@\"; do [ \"$a\" = 'torchvision' ] && rm -f '" + tv_flag.string() + "'; done\n"
        "exit 0\n");

    agent::MemoryKeyStore keys;
    AgentSettings s;
    AgentSettings::Options o = options_in(dir, &keys);
    o.setup_runtime_dir = rt.string();
    o.demo_catalog_path = catalog.string();
    s.start(o);
    s.set_open(true);
    s.choose_preset("anthropic");
    REQUIRE(wait_until([&] { return !s.features_busy() && !s.demos_busy(); }, std::chrono::seconds(15)));
    s.frame();

    ImGuiContext* ctx = ImGui::CreateContext();
    struct CtxGuard {
        ImGuiContext* c;
        ~CtxGuard() { ImGui::DestroyContext(c); }
    } guard{ctx};
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
    constexpr float kW = 1440.0f, kH = 1180.0f;
    io.DisplaySize = ImVec2(kW, kH);
    io.DeltaTime = 1.0f / 60.0f;
    BlueprintLook look;

    auto draw_once = [&] {
        ImGui::NewFrame();
        s.draw(0.0f, 0.0f, kW, kH, look);
        ImGui::Render();
        for (ImTextureData* tex : ImGui::GetPlatformIO().Textures) {
            if (tex->Status == ImTextureStatus_WantCreate || tex->Status == ImTextureStatus_WantUpdates) {
                tex->SetTexID((ImTextureID)(intptr_t)1);
                tex->SetStatus(ImTextureStatus_OK);
            } else if (tex->Status == ImTextureStatus_WantDestroy) {
                tex->SetTexID(ImTextureID_Invalid);
                tex->SetStatus(ImTextureStatus_Destroyed);
            }
        }
    };
    auto measure = [&look](const std::string& t, WidgetFont f) {
        ImFont* font = f == WidgetFont::mono ? look.mono : look.ui;
        if (!font) font = ImGui::GetFont();
        const float sz = f == WidgetFont::mono ? look.mono_size : look.ui_size;
        return font->CalcTextSizeA(sz, FLT_MAX, 0.0f, t.c_str()).x;
    };
    auto current_layout = [&] {
        return layout_agent_settings(s.layout_input({0.0f, 0.0f, kW, kH}),
                                     AgentSettingsMetrics::for_text_scale(look.text_scale), measure);
    };
    auto click_rect = [&](const WidgetRect& r) {
        REQUIRE_FALSE(r.empty());
        const float cx = r.x + r.w * 0.5f;
        const float cy = r.y + r.h * 0.5f;
        io.AddMousePosEvent(cx, cy);
        draw_once();
        io.AddMouseButtonEvent(0, true);
        draw_once();
        io.AddMouseButtonEvent(0, false);
        draw_once();
    };

    // Initial frame so fonts/window are ready.
    draw_once();

    // 1. Click Remove on Examples (feature row 1).
    {
        const AgentSettingsLayout lay = current_layout();
        REQUIRE(lay.feature_secondary_buttons.size() == 4);
        REQUIRE_FALSE(lay.feature_secondary_buttons[1].empty());
        click_rect(lay.feature_secondary_buttons[1]);
        CHECK(s.removing_feature() == "examples");
        REQUIRE(wait_until([&] { return !s.features_busy(); }, std::chrono::seconds(15)));
        s.frame();
        CHECK_FALSE(s.python_features()[1].installed);
    }

    // 2. Click Install on Fixture External -> opens inline license prompt -> click Cancel -> stays NotInstalled.
    {
        const AgentSettingsLayout lay = current_layout();
        REQUIRE(lay.demo_rows.size() == 2);
        click_rect(lay.demo_rows[1].primary_button);
        CHECK(s.pending_license_demo_id() == "fixture-ext");

        const AgentSettingsLayout lay_prompt = current_layout();
        click_rect(lay_prompt.demo_rows[1].license_cancel);
        CHECK(s.pending_license_demo_id().empty());
        CHECK_FALSE(s.demos_busy());
        CHECK_FALSE(fs::exists(rt / "demos" / "fixture-ext"));
    }

    // 3. Click Install -> click Accept & Install -> installs fixture demo -> click Remove -> removes it.
    {
        const AgentSettingsLayout lay = current_layout();
        click_rect(lay.demo_rows[1].primary_button);
        REQUIRE(s.pending_license_demo_id() == "fixture-ext");

        const AgentSettingsLayout lay_prompt = current_layout();
        click_rect(lay_prompt.demo_rows[1].license_accept);
        CHECK(s.pending_license_demo_id().empty());
        REQUIRE(wait_until([&] { return !s.demos_busy(); }, std::chrono::seconds(15)));
        s.frame();
        CHECK(s.demos_state().demos[1].status == DemoInstallStatus::Installed);

        const AgentSettingsLayout lay_installed = current_layout();
        click_rect(lay_installed.demo_rows[1].secondary_button);
        REQUIRE(wait_until([&] { return !s.demos_busy(); }, std::chrono::seconds(15)));
        s.frame();
        CHECK(s.demos_state().demos[1].status == DemoInstallStatus::NotInstalled);
    }
}
#endif

TEST_SUITE_END();

// ---- the probe through caliper-agent, against a fake model server on loopback ----------

TEST_SUITE_BEGIN("agent");

TEST_CASE("agent settings: List and Probe through caliper-agent on a fake local server") {
    const std::string python = CALIPER_BUILDER_TEST_PYTHON;
    if (python.empty()) {
        MESSAGE("caliper_agent_settings_agent skipped: no CALIPER_BUILDER_TEST_PYTHON");
        return;
    }
    const std::string agent_dir = std::string(CALIPER_BUILDER_SOURCE_DIR) + "/agent";
    std::string why;
    auto server = test::FakeModelServer::start(
        python, agent_dir, {"--models", "local-a,local-b", "--context", "65536", "--ollama-show"}, &why);
    REQUIRE_MESSAGE(server, why);
    const std::string dir = tmp_dir("probe");
    agent::MemoryKeyStore keys;
    AgentSettings s;
    AgentSettings::Options o = options_in(dir, &keys);
    o.now = {};
    o.python = python;
    o.source = CALIPER_REPO_ROOT;
    o.probe_env = {{"CALIPER_AGENT_OFFLINE", "1"}};
    s.start(o);
    s.choose_preset("ollama");
    s.set_base_url(server->base_url());
    s.list_models();
    settle(s);
    CHECK(s.model_choices() == std::vector<std::string>{"local-a", "local-b"});
    s.set_model("local-b");
    s.probe(true);
    settle(s);
    AgentCapabilities c = s.capabilities();
    CHECK(c.tools == std::optional<bool>(true));
    CHECK(c.tools_source == "probe");
    CHECK(c.vision == std::optional<bool>(true));
    // The Ollama preset loads the model with its own context length, not the
    // 65,536 the server lists, and the probe read the cache a token takes.
    CHECK(c.context == std::optional<long long>(32768));
    CHECK(c.context_source == "preset");
    CHECK(c.kv_bytes_per_token == std::optional<long long>(17 * 4 * 512 * 2));
    CHECK(s.state().empty());
    CHECK(s.cache_note().empty());   // 32,768 tokens: about 2.3 GB
    // The person raises the context length: the note says what it costs.
    s.set_override("context_length", "262144");
    settle(s);
    CHECK(s.capabilities().context == std::optional<long long>(262144));
    CHECK(s.cache_note() == "Context cache about 18 GB");
    s.set_override("context_length", "auto");
    settle(s);
    CHECK(s.cache_note().empty());
    // The person's override, kept in the probe's cache, which the app's agent reads too.
    s.set_override("tools", "no");
    settle(s);
    CHECK(s.state() == "No tool calling");
    const double now =
        (double)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    CHECK(agent_launch(s.data(), &keys, dir, now).why == "No tool calling");
    s.set_override("tools", "auto");
    settle(s);
    CHECK(s.state().empty());
    // A server that refuses tools.
    auto no_tools = test::FakeModelServer::start(python, agent_dir, {"--models", "text-only", "--refuse-tools"}, &why);
    REQUIRE_MESSAGE(no_tools, why);
    s.set_base_url(no_tools->base_url());
    s.set_model("text-only");
    s.probe(true);
    settle(s);
    CHECK(s.capabilities().tools == std::optional<bool>(false));
    CHECK(s.state() == "No tool calling");
    const std::string cache = read_text((fs::path(dir) / "model-capabilities.json").string());
    CHECK(cache.find("sk-") == std::string::npos);
}

TEST_CASE("agent settings: the probe never passes on a key or an endpoint from the app's own environment") {
    const std::string python = CALIPER_BUILDER_TEST_PYTHON;
    if (python.empty()) {
        MESSAGE("caliper_agent_settings_agent skipped: no CALIPER_BUILDER_TEST_PYTHON");
        return;
    }
    const std::string agent_dir = std::string(CALIPER_BUILDER_SOURCE_DIR) + "/agent";
    const std::string dir = tmp_dir("probe-env");
    const std::string record = dir + "/requests.jsonl";
    std::string why;
    auto server = test::FakeModelServer::start(python, agent_dir, {"--models", "local-a", "--record", record}, &why);
    REQUIRE_MESSAGE(server, why);
    // The app's own environment holds keys and endpoints of its own; none may
    // reach the server the person chose.
    const std::string inherited = "sk-TESTONLY-inherited-0123456789abcdef";
    EnvGuard env;
    for (const char* name : {"CALIPER_MODEL_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"}) env.set(name, inherited.c_str());
    env.set("OPENAI_BASE_URL", "http://127.0.0.1:9/v1");
    env.set("ANTHROPIC_BASE_URL", "http://127.0.0.1:9");
    env.set("CALIPER_AGENT_OFFLINE", "1");
    auto requests = [&] {
        std::vector<json> out;
        std::istringstream lines(read_text(record));
        for (std::string line; std::getline(lines, line);)
            if (!line.empty()) out.push_back(json::parse(line));
        return out;
    };
    auto options = [&](const std::string& name, agent::KeyStore* keys) {
        AgentSettings::Options o = options_in(tmp_dir("probe-env-" + name), keys);
        o.now = {};
        o.python = python;
        o.source = CALIPER_REPO_ROOT;
        o.probe_env = {{"CALIPER_AGENT_OFFLINE", "1"}};
        return o;
    };

    // A store that holds the Custom entry's key but cannot read it: the probe
    // does not run, as the sidecar's start would not, and nothing reaches the
    // server.
    {
        LockedKeyStore locked;
        AgentSettings s;
        s.start(options("locked", &locked));
        s.choose_preset("custom");
        s.set_base_url(server->base_url());
        s.set_model("local-a");
        s.probe(true);
        settle(s);
        CHECK(s.probe_answer().failure == "Unreadable key");
        CHECK_FALSE(s.probe_answer().ran);
        CHECK(requests().empty());
    }
    // No store at all, and a Custom entry, whose key is optional: the server
    // is still listed and probed, with no key from the environment.
    {
        AgentSettings s;
        s.start(options("no-store", nullptr));
        s.choose_preset("custom");
        s.set_base_url(server->base_url());
        s.list_models();
        settle(s);
        CHECK(s.model_choices() == std::vector<std::string>{"local-a"});
        s.set_model("local-a");
        s.probe(true);
        settle(s);
        CHECK(s.probe_answer().ran);
        CHECK(s.capabilities().tools == std::optional<bool>(true));
    }
    // A local server through the store, which needs no key: probed, no key.
    {
        agent::MemoryKeyStore keys;
        AgentSettings s;
        s.start(options("local", &keys));
        s.choose_preset("lmstudio");
        s.set_base_url(server->base_url());
        s.set_model("local-a");
        s.probe(true);
        settle(s);
        CHECK(s.probe_answer().ran);
    }
    const std::vector<json> seen = requests();
    // At least the list, then a model list and a test call from each of the two probes.
    CHECK(seen.size() >= 1 + 2 * 2);
    for (const json& r : seen) {
        CAPTURE(r.dump());
        const std::string auth = r["authorization"].is_string() ? r["authorization"].get<std::string>() : std::string();
        CHECK(auth.find(inherited) == std::string::npos);
        CHECK(auth.find("TESTONLY") == std::string::npos);
    }
    // A provider that requires a key, with none stored: refused at once,
    // before any child starts, as the sidecar's start refuses.
    {
        agent::MemoryKeyStore keys;
        AgentSettings s;
        s.start(options("required", &keys));
        s.choose_preset("openai");
        s.set_model("gpt-test");
        s.probe(true);
        CHECK_FALSE(s.busy());
        CHECK(s.probe_answer().failure == "No key");
        AgentSettings none;
        none.start(options("required-no-store", nullptr));
        none.choose_preset("gemini");
        none.set_model("gemini-test");
        none.probe(true);
        CHECK_FALSE(none.busy());
        CHECK(none.probe_answer().failure == "No key");
    }
}

#ifndef _WIN32
TEST_CASE("agent settings: the probe's child ends when the app shuts the settings down or they go") {
    const std::string python = CALIPER_BUILDER_TEST_PYTHON;
    if (python.empty()) {
        MESSAGE("caliper_agent_settings_agent skipped: no CALIPER_BUILDER_TEST_PYTHON");
        return;
    }
    const std::string dir = tmp_dir("probe-quit");
    write_fake_probe(dir + "/src");
    agent::MemoryKeyStore keys;
    for (const bool destroy : {false, true}) {
        CAPTURE(destroy);
        const std::string pid_file = dir + (destroy ? "/destroy.pid" : "/shutdown.pid");
        auto s = std::make_unique<AgentSettings>();
        AgentSettings::Options o = options_in(dir, &keys);
        o.python = fake_probe_python(dir, python);
        o.source = dir + "/src";
        o.probe_env = {{"CALIPER_AGENT_OFFLINE", "1"}, {"FAKE_PROBE_PID_FILE", pid_file},
                       {"FAKE_PROBE_GATE", dir + "/never"}};
        s->start(o);
        s->choose_preset("ollama");
        s->set_model("local-model");
        s->probe(true);
        REQUIRE(s->busy());
        REQUIRE(wait_until([&] { return fs::exists(pid_file); }, std::chrono::seconds(60)));
        const long pid = std::stol(read_text(pid_file));
        REQUIRE(alive(pid));
        // The app quits mid-probe (shutdown()), or the settings go: neither
        // waits for the child, and the child ends. The call needs no time
        // bar: end_child (agent_settings.cpp) sends SIGKILL to the child and
        // its process group without a wait, and the `ended` check below
        // confirms that the child ends.
        if (destroy) s.reset();
        else s->shutdown();
        if (!destroy) CHECK_FALSE(s->busy());
        const bool ended = wait_until([&] { return !alive(pid); }, std::chrono::seconds(30));
        CHECK(ended);
        if (!ended) ::kill((pid_t)pid, SIGKILL);   // the test's own child, by its pid
    }
}
#endif

TEST_CASE("agent settings: a late answer for a model no longer chosen leaves the current tags") {
    const std::string python = CALIPER_BUILDER_TEST_PYTHON;
    if (python.empty()) {
        MESSAGE("caliper_agent_settings_agent skipped: no CALIPER_BUILDER_TEST_PYTHON");
        return;
    }
    const std::string dir = tmp_dir("probe-late");
    write_fake_probe(dir + "/src");
    agent::MemoryKeyStore keys;
    AgentSettings s;
    AgentSettings::Options o = options_in(dir, &keys);
    o.python = fake_probe_python(dir, python);
    o.source = dir + "/src";
    const std::string gate = dir + "/gate";
    o.probe_env = {{"CALIPER_AGENT_OFFLINE", "1"},
                   {"FAKE_PROBE_GATE", gate},
                   {"FAKE_PROBE_ANSWER", R"({"version": 1, "capabilities": {"tools": {"value": false, "source": "probe"}},
                                             "errors": [{"code": "probe.unreachable", "message": "x"}]})"}};
    s.start(o);
    s.choose_preset("ollama");
    s.set_model("first-model");
    s.probe(true);
    REQUIRE(s.busy());
    const int revision = s.revision();
    s.set_model("second-model");   // chosen while the first model's probe runs
    std::ofstream(gate) << "";
    settle(s);
    CHECK(s.probe_answer().problems.empty());
    CHECK_FALSE(contains(s.visible_text(), "Server unreachable"));
    CHECK(s.state().empty());
    CHECK(s.revision() == revision + 1);   // the model's change only
    // The answer for the model chosen now is taken.
    s.probe(true);
    settle(s);
    CHECK(s.probe_answer().problems == std::vector<std::string>{"Server unreachable"});
    CHECK(s.capabilities().tools == std::optional<bool>(false));
    CHECK(s.state() == "No tool calling");
}

TEST_CASE("agent settings: first-run local Ollama detection and offer against a fake local server") {
    const std::string python = CALIPER_BUILDER_TEST_PYTHON;
    if (python.empty()) {
        MESSAGE("caliper_agent_settings_agent skipped: no CALIPER_BUILDER_TEST_PYTHON");
        return;
    }
    const std::string agent_dir = std::string(CALIPER_BUILDER_SOURCE_DIR) + "/agent";
    std::string why;
    auto ollama = test::FakeModelServer::start(
        python, agent_dir, {"--models", "local-qwen,local-llama", "--ollama-tags"}, &why);
    REQUIRE_MESSAGE(ollama, why);
    auto non_ollama = test::FakeModelServer::start(python, agent_dir, {"--models", "other"}, &why);
    REQUIRE_MESSAGE(non_ollama, why);

    // Direct loopback probe: succeeds on an Ollama server and rejects a plain OpenAI server.
    const LocalOllamaOffer hit = probe_local_ollama(ollama->base_url(), 2000);
    CHECK(hit.detected);
    CHECK(hit.base_url == ollama->base_url());
    CHECK(hit.models == std::vector<std::string>{"local-qwen", "local-llama"});
    CHECK(hit.model == "local-qwen");

    const LocalOllamaOffer miss = probe_local_ollama(non_ollama->base_url(), 1000);
    CHECK_FALSE(miss.detected);

    // AgentSettings detects local Ollama asynchronously on first run when no provider is set up.
    const std::string dir = tmp_dir("ollama-first-run");
    agent::MemoryKeyStore keys;
    AgentSettings s;
    AgentSettings::Options o = options_in(dir, &keys);
    o.ollama_detect_url = ollama->base_url();
    o.ollama_detect_timeout_ms = 2000;
    s.start(o);
    REQUIRE(wait_until([&] {
        s.frame();
        return !s.ollama_detecting();
    }, std::chrono::seconds(10)));
    s.frame();
    CHECK(s.has_ollama_offer());
    CHECK(s.state() == "No provider");   // still not auto-activated until accepted
    CHECK(contains(s.visible_text(), "Ollama detected"));
    CHECK(contains(s.visible_text(), "Use Ollama"));
    const WidgetMeasure meas = [](const std::string& t, WidgetFont) { return (float)t.size() * 7.0f; };
    const AgentSettingsLayout lay = layout_agent_settings(s.layout_input({0, 0, 1280, 800}),
                                                          AgentSettingsMetrics::for_text_scale(1.0f), meas);
    CHECK(lay.ollama_tag.w > 0);
    CHECK(lay.use_ollama.w > 0);

    // Accepting the offer writes widget-agent.json and prepares a usable launch.
    const int rev = s.revision();
    REQUIRE(s.accept_ollama_offer());
    CHECK(s.revision() == rev + 1);
    CHECK_FALSE(s.has_ollama_offer());
    CHECK(s.data().preset == "ollama");
    CHECK(s.choice().model == "local-qwen");
    CHECK(s.model_choices() == std::vector<std::string>{"local-qwen", "local-llama"});
    CHECK(s.state().empty());
    const AgentLaunch launch = agent_launch(s.data(), &keys, dir, 1000.0);
    CHECK(launch.usable);
    CHECK(launch.local);
    CHECK(std::find(launch.args.begin(), launch.args.end(), "ollama") != launch.args.end());
    CHECK(std::find(launch.args.begin(), launch.args.end(), "local-qwen") != launch.args.end());

    // Restarting with widget-agent.json already configured skips detection.
    AgentSettings second;
    second.start(o);
    CHECK_FALSE(second.ollama_detecting());
    second.frame();
    CHECK_FALSE(second.has_ollama_offer());
    CHECK(second.data().preset == "ollama");
    CHECK(second.choice().model == "local-qwen");
}

TEST_CASE("agent settings: probe child stays alive on stderr heartbeats and times out on silence") {
    const std::string python = CALIPER_BUILDER_TEST_PYTHON;
    if (python.empty()) {
        MESSAGE("caliper_agent_settings_agent skipped: no CALIPER_BUILDER_TEST_PYTHON");
        return;
    }
    const std::string dir = tmp_dir("probe-watchdog");
    const fs::path caliper_pkg = fs::path(dir) / "src" / "python" / "caliper";
    const fs::path pkg = caliper_pkg / "agent";
    fs::create_directories(pkg);
    std::ofstream(caliper_pkg / "__init__.py") << "";
    std::ofstream(pkg / "__init__.py") << "";
    std::ofstream(pkg / "__main__.py") << R"(import os, sys, time
mode = os.environ.get("FAKE_WATCHDOG_MODE", "heartbeat")
if mode == "heartbeat":
    if os.environ.get("CALIPER_PROBE_HEARTBEAT") != "1":
        sys.exit(2)
    for i in range(18):
        sys.stderr.write(f"[probe] tick {i}\n")
        sys.stderr.flush()
        time.sleep(0.05)
    print('{"version": 1, "capabilities": {"tools": {"value": true, "source": "probe"}}}', flush=True)
else:
    time.sleep(10.0)
)";

    agent::MemoryKeyStore keys;
    // Heartbeats on stderr keep the probe alive well past probe_timeout_ms.
    {
        AgentSettings s;
        AgentSettings::Options o = options_in(tmp_dir("probe-watchdog-live"), &keys);
        o.python = fake_probe_python(dir, python);
        o.source = dir + "/src";
        o.probe_timeout_ms = 500;
        o.probe_env = {{"CALIPER_AGENT_OFFLINE", "1"}, {"FAKE_WATCHDOG_MODE", "heartbeat"}};
        s.start(o);
        s.choose_preset("ollama");
        s.set_model("slow-model");
        s.probe(true);
        settle(s);
        CHECK(s.probe_answer().ran);
        CHECK_MESSAGE(s.probe_answer().failure.empty(), "failure: ", s.probe_answer().failure);
        CHECK(s.capabilities().tools == std::optional<bool>(true));
    }
    // Complete silence past probe_timeout_ms times out cleanly.
    {
        AgentSettings s;
        AgentSettings::Options o = options_in(tmp_dir("probe-watchdog-stall"), &keys);
        o.python = fake_probe_python(dir, python);
        o.source = dir + "/src";
        o.probe_timeout_ms = 250;
        o.probe_env = {{"CALIPER_AGENT_OFFLINE", "1"}, {"FAKE_WATCHDOG_MODE", "stall"}};
        s.start(o);
        s.choose_preset("ollama");
        s.set_model("stalled-model");
        s.probe(true);
        settle(s);
        CHECK_FALSE(s.probe_answer().ran);
        CHECK(s.probe_answer().failure == "Timeout");
    }
}

TEST_SUITE_END();

// ---- caliper-agent-settings-shot as a process --------------------------------------------

TEST_SUITE_BEGIN("gpu");

TEST_CASE("agent settings: caliper-agent-settings-shot draws the Claude preset and a saved key") {
    const std::string dir = tmp_dir("shot");
    for (const std::string scenario : {"claude", "key-set"}) {
        CAPTURE(scenario);
        acp::SpawnOptions o;
        const std::string file = (fs::path(dir) / (scenario + ".png")).string();
        o.argv = {CALIPER_AGENT_SETTINGS_SHOT_EXE, "--scenario", scenario, "--out", file, "--data-dir",
                  (fs::path(dir) / scenario).string(), "--size", "960x600"};
        o.env = {{"CALIPER_AGENT_OFFLINE", "1"}};
        acp::RunLimits limits;
        limits.timeout_ms = 120000;
        const acp::RunResult run = acp::run_process(o, limits);
        if (run.out.empty() && run.err.find("cannot draw offscreen") != std::string::npos) {
            MESSAGE("caliper_agent_settings_gpu skipped: no offscreen canvas");
            return;
        }
        REQUIRE_MESSAGE(run.status.success(), run.err);
        const json j = json::parse(run.out);
        CHECK(j["key"] == (scenario == "key-set" ? "set" : "not set"));
        CHECK(run.out.find("TESTONLY") == std::string::npos);
        int w = 0, h = 0, n = 0;
        unsigned char* px = stbi_load(file.c_str(), &w, &h, &n, 4);
        REQUIRE(px != nullptr);
        CHECK(w == 960);
        CHECK(h == 600);
        stbi_image_free(px);
    }
}

TEST_CASE("agent settings: caliper-agent-settings-shot draws the cache note of a raised context length") {
    const std::string python = CALIPER_BUILDER_TEST_PYTHON;
    if (python.empty()) {
        MESSAGE("caliper_agent_settings_gpu: the cache note's shot is not run: no CALIPER_BUILDER_TEST_PYTHON");
        return;
    }
    const std::string dir = tmp_dir("shot-cache");
    const std::string file = (fs::path(dir) / "large-cache.png").string();
    acp::SpawnOptions o;
    o.argv = {CALIPER_AGENT_SETTINGS_SHOT_EXE, "--scenario", "large-cache", "--out", file, "--data-dir",
              (fs::path(dir) / "data").string(), "--size", "1440x900", "--python", python, "--agent-dir",
              std::string(CALIPER_BUILDER_SOURCE_DIR) + "/agent"};
    o.env = {{"CALIPER_AGENT_OFFLINE", "1"}};
    acp::RunLimits limits;
    limits.timeout_ms = 240000;
    const acp::RunResult run = acp::run_process(o, limits);
    if (run.out.empty() && run.err.find("cannot draw offscreen") != std::string::npos) {
        MESSAGE("caliper_agent_settings_gpu skipped: no offscreen canvas");
        return;
    }
    REQUIRE_MESSAGE(run.status.success(), run.err);
    const json j = json::parse(run.out);
    CHECK(j["cache_note"] == "Context cache about 18 GB");
    bool shown = false;
    for (const auto& t : j["shown"]) shown = shown || t == "Context cache about 18 GB";
    CHECK(shown);
    int w = 0, h = 0, n = 0;
    unsigned char* px = stbi_load(file.c_str(), &w, &h, &n, 4);
    REQUIRE(px != nullptr);
    CHECK(w == 1440);
    CHECK(h == 900);
    stbi_image_free(px);
}

#ifndef _WIN32
TEST_CASE("agent settings: caliper-agent-settings-shot draws the Demos scenarios") {
    const std::string dir = tmp_dir("shot-demos");
    const std::string fake_caliper_data = (fs::path(dir) / "caliper-data").string();
    fs::create_directories(fake_caliper_data);
    for (const std::string scenario :
         {"demos-overview", "demos-license-prompt", "demos-states", "demos-error"}) {
        CAPTURE(scenario);
        acp::SpawnOptions o;
        const std::string file = (fs::path(dir) / (scenario + ".png")).string();
        o.argv = {CALIPER_AGENT_SETTINGS_SHOT_EXE, "--scenario", scenario, "--out", file, "--data-dir",
                  (fs::path(dir) / scenario).string()};
        o.env = {{"CALIPER_AGENT_OFFLINE", "1"}, {"CALIPER_DATA_DIR", fake_caliper_data}};
        acp::RunLimits limits;
        limits.timeout_ms = 120000;
        const acp::RunResult run = acp::run_process(o, limits);
        if (run.out.empty() && run.err.find("cannot draw offscreen") != std::string::npos) {
            MESSAGE("caliper_agent_settings_gpu skipped: no offscreen canvas");
            return;
        }
        REQUIRE_MESSAGE(run.status.success(), run.err);
        const json j = json::parse(run.out);
        CHECK(j["scenario"] == scenario);
        CHECK(run.out.find("TESTONLY") == std::string::npos);
        auto has_shown = [&](const std::string& needle) {
            for (const auto& t : j["shown"]) {
                if (t == needle) return true;
            }
            return false;
        };
        CHECK(has_shown("Python Features"));
        CHECK(has_shown("Demos"));
        CHECK(has_shown("MNIST"));
        CHECK(has_shown("Built in"));
        CHECK(has_shown("Circuit Trace"));
        CHECK(has_shown("Remove"));
        if (scenario == "demos-overview") {
            CHECK(has_shown("66.6 MB"));
            CHECK(has_shown("~14.5 GB"));
            CHECK(has_shown("Stable Diffusion"));
            CHECK(has_shown("2.7 GB"));
            CHECK(has_shown("Not installed"));
            CHECK(has_shown("Install"));
        } else if (scenario == "demos-license-prompt") {
            CHECK(j["pending_license_demo"] == "circuit-trace");
            CHECK(has_shown("Stable Diffusion"));
            CHECK(has_shown("Accept & Install"));
            CHECK(has_shown("Cancel"));
        } else if (scenario == "demos-states") {
            CHECK(has_shown("Update available"));
            CHECK(has_shown("Update"));
            CHECK(has_shown("Stable Diffusion"));
            CHECK(has_shown("Installed"));
            CHECK(has_shown("Installing..."));
            CHECK_FALSE(j["demo_progress"].get<std::string>().empty());
        } else if (scenario == "demos-error") {
            CHECK_FALSE(j["demo_note"].get<std::string>().empty());
            CHECK(has_shown(j["demo_note"].get<std::string>()));
        }
        int w = 0, h = 0, n = 0;
        unsigned char* px = stbi_load(file.c_str(), &w, &h, &n, 4);
        REQUIRE(px != nullptr);
        CHECK(w == 1440);
        CHECK(h == 1260);
        stbi_image_free(px);
    }
}
#endif

TEST_SUITE_END();
