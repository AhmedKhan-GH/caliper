// The side chat in the hidden app (the hidden-app pattern of
// docs/development/testing.md), with the stub agents: no real agent and no
// model runs, and CALIPER_AGENT_OFFLINE=1 is set for the app. Two cases:
//
//   - The blueprint page: a dashboard built by a command script, the chat opened
//     with ⌘L Chat's toggle, a turn in which the stub agent adds a panel
//     through caliper-mcp, held for review and approved through the
//     approval cards' test-only decisions file, the conversation read back
//     through chat.get as a second window reads it, Ask in chat from ⌘K
//     with its draft, and the agent ending. The app was started without --api, so the
//     chat starts Caliper API, on 127.0.0.1 whatever its settings file says,
//     and stops it when the agent ends.
//   - The acceptance case "plot attention entropy per layer while it trains":
//     the app attached to caliper-attention-producer's stream and started
//     with --api, and the person's message is that sentence. The agent is a
//     script (caliper_chat_stub_agent): it lists the live sources and builds
//     the blueprint through caliper-mcp, each edit approved on the cards, and
//     opens it; the panels then follow the stream. The per-head entropy is
//     computed by the producer; the blueprint computes the entropy of each layer's
//     head-mean attention. The chat leaves the API alone, since the person
//     started it.
//
// They need the caliper executable (CALIPER_TEST_CALIPER_EXE) and a Metal
// device, and the second the producer (CALIPER_TEST_PRODUCER_EXE) and the
// test instruments (CALIPER_TEST_INSTRUMENTS); without them they say they are skipped.
#include <stb_image.h>

#include "../../env_gen.h"

#include <caliper_builder/acp/subprocess.h>
#include <caliper_builder/commands/journal.h>

#include <doctest/doctest.h>
#include <nlohmann/json.hpp>

#include <cctype>
#include <cstdio>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;
namespace acp = caliper_builder::acp;

#ifndef _WIN32

namespace {

fs::path fresh(const std::string& name) {
    const fs::path dir = fs::path(CALIPER_BLUEPRINT_TEST_TMP) / name;
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    return fs::canonical(dir);
}

std::string read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

struct Png {
    int w = 0, h = 0;
    std::vector<unsigned char> px;
};

Png load(const std::string& path) {
    Png img;
    int ch = 0;
    unsigned char* px = stbi_load(path.c_str(), &img.w, &img.h, &ch, 4);
    if (!px) return img;
    img.px.assign(px, px + (size_t)img.w * img.h * 4);
    stbi_image_free(px);
    return img;
}

// Pixels that differ between two images in the columns [0, x1).
size_t differ_left(const Png& a, const Png& b, double share) {
    if (a.w != b.w || a.h != b.h) return 0;
    const int x1 = (int)(a.w * share);
    size_t n = 0;
    for (int y = 0; y < a.h; ++y)
        for (int x = 0; x < x1; ++x) {
            const size_t i = ((size_t)y * a.w + x) * 4;
            if (a.px[i] != b.px[i] || a.px[i + 1] != b.px[i + 1] || a.px[i + 2] != b.px[i + 2]) ++n;
        }
    return n;
}

size_t count(const std::string& text, const std::string& what) {
    size_t n = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1)) ++n;
    return n;
}

// The journal's commands from the origin agent, by name.
std::map<std::string, int> agent_commands(const fs::path& ws) {
    std::map<std::string, int> out;
    const auto journal = caliper_builder::read_journal((ws / "journal" / "commands.jsonl").string());
    for (const auto& e : journal.events)
        if (e.origin == caliper_builder::CommandOrigin::agent) ++out[e.name];
    return out;
}

bool metal(const std::string& err) { return err.find("[renderer] metal") != std::string::npos; }

}  // namespace

TEST_CASE("chat app: the side chat on the hidden app's blueprint page, with the cards, Ask in chat and the API it starts" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    if (!exe || !*exe) {
        std::printf("caliper_side_chat_app skipped: needs %s\n", caliper_env::kTestCaliperExe);
        return;
    }
    const char* offline = std::getenv(caliper_env::kAgentOffline);
    REQUIRE_MESSAGE((offline && std::string(offline) == "1"), "run this test through ctest, which sets the switch");
    const fs::path root = fresh("chat-app");
    const fs::path ws = root / "ws", data = root / "data", gates = root / "gates", shots = root / "shots";
    for (const fs::path& d : {ws / "data", data, gates, shots, root / "apps"}) fs::create_directories(d);
    {
        std::ofstream csv(ws / "data" / "run42_metrics.csv");
        csv << "step,loss,accuracy,lr\n";
        for (int i = 0; i < 200; ++i)
            csv << i << "," << 0.1 + 2.0 * std::exp(-i / 50.0) << "," << 0.1 + 0.8 * (1 - std::exp(-i / 40.0)) << ","
                << 3e-4 * std::min(1.0, (i + 1) / 20.0) << "\n";
    }
    const json build = json::array(
        {{{"name", "data.import"}, {"args", {{"paths", {"data/run42_metrics.csv"}}, {"run", true}}}},
         {{"name", "blueprint.new"}, {"args", {{"title", "Run 42"}}}},
         {{"name", "source.add"}, {"args", {{"id", "metrics"}, {"catalog", "table:run42_metrics"}}}},
         {{"name", "panel.create"},
          {"args", {{"id", "curves"}, {"primitive", "series"}, {"title", "Loss and accuracy"},
                    {"bind", {{"x", "metrics.step"}, {"y", {"metrics.loss", "metrics.accuracy"}}}}}}},
         {{"name", "panel.create"},
          {"args", {{"id", "rows"}, {"primitive", "table"}, {"bind", {{"rows", "metrics"}}},
                    {"place", {{"target", "curves"}, {"where", "below"}}}}}},
         {{"name", "instrument.save"}, {"args", {{"id", "run42-dashboard"}, {"overwrite", true}}}},
         {{"name", "instrument.open"}, {"args", {{"id", "run42-dashboard"}}}}});
    {
        std::ofstream f(root / "build.jsonl");
        for (const json& l : build) f << l.dump() << "\n";
    }
    // The person's settings, with keys the app does not know: none of them
    // may move the API off loopback or onto another port.
    {
        json s = {{"agent", "custom"},
                  {"custom_name", "Stub agent"},
                  {"custom_command", "'" + std::string(CALIPER_CHAT_STUB_AGENT) + "' --gate-dir '" + gates.string() + "'"},
                  {"open", false},
                  {"api_address", "0.0.0.0"},
                  {"api_port", 80}};
        std::ofstream(data / "side-chat.json") << s.dump();
    }
    const fs::path decisions = root / "decisions.txt";
    std::ofstream(decisions).close();
    const std::string ui =
        "wait 60; focus rows; wait 3; leave; key escape; wait 10; chat open; wait 10; chat focus; wait 5; shot t-1; "
        "type Add a panel of the learning rate; wait 3; key enter; chat item tool catalog.describe in_progress; "
        "wait 5; shot t-2; touch " + (gates / "turn").string() + "; chat item approval panel.create waiting; "
        "cards 1; shot t-3; append " + decisions.string() + " approve panel.create agent; chat item stop - DONE; "
        "wait 10; shot t-4; chat get " + (root / "chat-read.json").string() + "; "
        "focus curves; wait 3; leave; key cmd+k; until unavailable; wait 3; "
        "type Build a loader for the validation logs; wait 3; key enter; chat draft; wait 5; shot t-5; "
        "chat focus; wait 3; key enter; wait 30; chat until ready; chat focus; wait 3; "
        "type copy-api; wait 3; key enter; wait 30; chat until ready; chat focus; wait 3; "
        "type Compare the first and the last layer; wait 3; key enter; chat until exited; wait 10; quit";
    acp::SpawnOptions o;
    o.argv = {exe, "--hidden", "--workspace", ws.string()};
    o.env = {{caliper_env::kDataDir, data.string()},
             {caliper_env::kUserInstrumentsDir, (root / "apps").string()},
             {caliper_env::kWindowSize, "960x600"},
             {caliper_env::kCommandScript, (root / "build.jsonl").string()},
             {caliper_env::kTestApprovals, decisions.string()},
             {caliper_env::kAgentOffline, "1"},
             {caliper_env::kTestBlueprintUi, ui},
             {caliper_env::kTestBlueprintUiShots, shots.string()},
             {caliper_env::kExitAfter, "150"}};
    o.env_remove = {caliper_env::kApi, "ANTHROPIC_API_KEY", "OPENAI_API_KEY"};
    acp::RunLimits lim;
    lim.timeout_ms = 200000;
    const auto run = acp::run_process(o, lim);
    INFO("stderr tail: " << run.err.substr(run.err.size() > 6000 ? run.err.size() - 6000 : 0));
    REQUIRE(run.error.ok());
    if (!metal(run.err)) {
        std::printf("caliper_side_chat_app skipped: no Metal device\n");
        return;
    }
    CHECK(run.status.success());
    CHECK(run.err.find("[ui] done") != std::string::npos);
    CHECK(run.err.find("[ui] stopped") == std::string::npos);
    // t-3 waited for the strip to show the card at its full height, not for a time.
    CHECK(run.err.find("[ui] the approval strip shows 1 waiting card") != std::string::npos);
    for (const char* n : {"t-1", "t-2", "t-3", "t-4", "t-5"}) {
        const Png p = load((shots / (std::string(n) + ".png")).string());
        CHECK_MESSAGE(((p.w == 960 && p.h == 600) || (p.w == 1920 && p.h == 1200)), n);
    }
    // The agent's panel.create reached the command layer from the origin
    // agent, after the person's approval on the cards.
    CHECK(agent_commands(ws)["panel.create"] == 1);
    CHECK(run.err.find("panel.create (agent) approved") != std::string::npos);
    // Ask in chat put a draft in the chat's input.
    CHECK(run.err.find("chat draft of") != std::string::npos);
    // A second window's read of the turn: chat.get from the origin ui gave
    // every item and the header as the pane held them (the step compares
    // them), with the agent's call and its approval row decided.
    CHECK(run.err.find("[ui] chat get: ") != std::string::npos);
    {
        const json read = json::parse(read_file(root / "chat-read.json"), nullptr, false);
        REQUIRE(read.is_object());
        CHECK(read["header"]["agent"] == "Stub agent");
        bool person = false, approved = false;
        for (const json& it : read["items"]) {
            person = person || (it["kind"] == "person" && it.value("text", "") == "Add a panel of the learning rate");
            approved = approved || (it["kind"] == "approval" && it.value("command", "") == "panel.create" &&
                                    it.value("status", "") == "approved");
        }
        CHECK(person);
        CHECK(approved);
    }
    // The chat started Caliper API on loopback, whatever the settings say,
    // and stopped it when its agent ended.
    const std::string started = "[chat] Caliper API started on 127.0.0.1:";
    REQUIRE(run.err.find(started) != std::string::npos);
    const std::string port = run.err.substr(run.err.find(started) + started.size(), 5);
    CHECK(port.rfind("80\n", 0) != 0);
    CHECK(run.out.find("[api] Caliper API on http://127.0.0.1:") != std::string::npos);   // the line --api prints
    CHECK(run.out.find("0.0.0.0") == std::string::npos);
    CHECK(run.err.find("0.0.0.0") == std::string::npos);
    CHECK(run.err.find("[chat] Caliper API stopped on 127.0.0.1:") != std::string::npos);
    CHECK_FALSE(fs::exists(data / "api.json"));
    // The agent reached Caliper with a token of its own, origin agent, in an
    // API file of its own, which went when its session ended; the person's
    // token, printed on the start line, is in none of what the agent was given
    // (its API file, the app's api.json, its environment), and api.json holds
    // a token for outside agents, not the person's and not the agent's.
    {
        const std::string mark = "with the session token ";
        const size_t at = run.out.find(mark);
        REQUIRE(at != std::string::npos);
        size_t e = at + mark.size();
        while (e < run.out.size() && (std::isalnum((unsigned char)run.out[e]) || run.out[e] == '_' || run.out[e] == '-')) ++e;
        const std::string person = run.out.substr(at + mark.size(), e - at - mark.size());
        // caliper_net::random_token() makes each token: 32 characters of
        // base64url from 24 random bytes (src/host/net/hub.h).
        const size_t token_chars = 32;
        REQUIRE(person.size() == token_chars);
        const json agent_file = json::parse(read_file(gates / "api-seen.json"), nullptr, false);
        const json api_file = json::parse(read_file(gates / "api-json-seen.json"), nullptr, false);
        REQUIRE(agent_file.is_object());
        REQUIRE(api_file.is_object());
        const std::string agent_token = agent_file["token"];
        CHECK(agent_token.size() == token_chars);
        CHECK(agent_token != person);
        CHECK(agent_token != api_file["token"].get<std::string>());
        CHECK(api_file["token"].get<std::string>() != person);
        CHECK(read_file(gates / "env-seen.txt").find(person) == std::string::npos);
        CHECK(read_file(gates / "env-seen.txt").find(agent_token) == std::string::npos);
        const std::string agent_path = read_file(gates / "api-seen-path.txt");
        CHECK(agent_path.find("api-agent-") != std::string::npos);
        CHECK_FALSE(fs::exists(agent_path));
        // The token went into no argument of caliper-mcp: only the file's path did.
        CHECK(run.err.find(agent_token) == std::string::npos);
        CHECK(run.out.find(agent_token) == std::string::npos);
    }
    // The settings were saved with the pane open, and only the keys the app writes.
    const std::string saved = read_file(data / "side-chat.json");
    CHECK(saved.find("\"open\": true") != std::string::npos);
    CHECK(saved.find("api_address") == std::string::npos);
    CHECK(saved.find(CALIPER_CHAT_STUB_AGENT) != std::string::npos);
}

TEST_CASE("chat app: plot attention entropy per layer while it trains, from the in-app chat (the agent is a script)" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    const char* producer_exe = std::getenv(caliper_env::kTestProducerExe);
    const char* instruments = std::getenv(caliper_env::kTestInstruments);
    if (!exe || !*exe || !producer_exe || !*producer_exe || !instruments || !*instruments) {
        std::printf("caliper_side_chat_app skipped: needs %s, %s and %s\n", caliper_env::kTestCaliperExe,
                    caliper_env::kTestProducerExe, caliper_env::kTestInstruments);
        return;
    }
    const fs::path root = fresh("chat-live");
    const fs::path ws = root / "ws", data = root / "data", shots = root / "shots";
    for (const fs::path& d : {ws, data, shots, root / "apps"}) fs::create_directories(d);
    {
        json s = {{"agent", "custom"},
                  {"custom_name", "Stub agent"},
                  {"custom_command", "'" + std::string(CALIPER_CHAT_STUB_AGENT) + "'"},
                  {"open", false}};
        std::ofstream(data / "side-chat.json") << s.dump();
    }
    // Each blueprint edit the agent sends waits for review; the person approves each.
    const fs::path decisions = root / "decisions.txt";
    {
        std::ofstream d(decisions);
        for (int i = 0; i < 10; ++i) d << "approve source.add agent\n";
        for (int i = 0; i < 3; ++i) d << "approve panel.create agent\n";
        d << "approve layout.set agent\napprove blueprint.new agent\napprove instrument.save agent\n";
    }

    // The training script's stand-in: 6 layers of 8 heads over 64 tokens.
    acp::SpawnOptions po;
    po.argv = {producer_exe, "--layers", "6", "--heads", "8", "--tokens", "64", "--hz", "8"};
    caliper_builder::Error e;
    std::unique_ptr<acp::Process> producer = acp::Process::spawn(po, &e);
    REQUIRE_MESSAGE(producer, e.message);
    std::string out, link;
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (link.empty() && std::chrono::steady_clock::now() < until) {
        char b[4096];
        std::size_t got = 0;
        for (acp::Process* p : {producer.get()}) {
            if (p->read_stdout(b, sizeof b, &got, 100) == acp::IoStatus::ok) out.append(b, got);
            if (p->read_stderr(b, sizeof b, &got, 10) == acp::IoStatus::ok) out.append(b, got);
        }
        const size_t at = out.find("[producer] hub ");
        if (at != std::string::npos && out.find('\n', at) != std::string::npos) {
            const size_t s = at + std::string("[producer] hub ").size();
            link = out.substr(s, out.find('\n', at) - s);
        }
    }
    REQUIRE_MESSAGE(!link.empty(), out);

    const std::string ui =
        "page live; wait 120; chat open; wait 10; chat focus; wait 5; type Plot attention entropy per layer while it trains; "
        "wait 3; key enter; chat item tool catalog.list completed; wait 5; shot live-1; chat item stop - DONE; "
        "wait 60; shot live-2a; wait 90; shot live-2b; chat focus; wait 3; "
        "type Compare the first and the last layer; wait 3; key enter; chat until exited; wait 30; quit";
    acp::SpawnOptions o;
    o.argv = {exe, "--hidden", "--instruments", instruments, "--url", link, "--api", "--api-port", "0", "--workspace", ws.string()};
    o.env = {{caliper_env::kDataDir, data.string()},
             {caliper_env::kUserInstrumentsDir, (root / "apps").string()},
             {caliper_env::kWindowSize, "960x600"},
             {caliper_env::kTestApprovals, decisions.string()},
             {caliper_env::kAgentOffline, "1"},
             {caliper_env::kTestBlueprintUi, ui},
             {caliper_env::kTestBlueprintUiShots, shots.string()},
             {caliper_env::kExitAfter, "150"}};
    o.env_remove = {"ANTHROPIC_API_KEY", "OPENAI_API_KEY"};
    acp::RunLimits lim;
    lim.timeout_ms = 200000;
    const auto run = acp::run_process(o, lim);
    producer->terminate(2000);
    INFO("stderr tail: " << run.err.substr(run.err.size() > 6000 ? run.err.size() - 6000 : 0));
    REQUIRE(run.error.ok());
    if (!metal(run.err)) {
        std::printf("caliper_side_chat_app skipped: no Metal device\n");
        return;
    }
    CHECK(run.status.success());
    CHECK(run.err.find("[ui] done") != std::string::npos);
    CHECK(run.err.find("[ui] stopped") == std::string::npos);
    // The script built the blueprint over the live sources through the command
    // layer, every edit approved on the cards, and opened it.
    std::map<std::string, int> cmds = agent_commands(ws);
    CHECK(cmds["blueprint.new"] == 1);
    CHECK(cmds["source.add"] == 9);   // the entropy, the attention, the layers' entropy and one per layer
    CHECK(cmds["panel.create"] == 3);
    CHECK(cmds["layout.set"] == 1);
    // The person approved each blueprint edit on its card.
    CHECK(count(run.err, "(agent) approved") == cmds["source.add"] + cmds["panel.create"] + cmds["layout.set"]);
    CHECK(run.err.find("[ui] shot live-2b") != std::string::npos);
    CHECK(run.err.find("chat ready") != std::string::npos);
    // While it trains: the panels change between two frames a moment apart.
    const Png a = load((shots / "live-2a.png").string()), b = load((shots / "live-2b.png").string());
    REQUIRE(a.w > 0);
    CHECK(differ_left(a, b, 0.6) > 500);
    // The person started the API with --api: the chat neither started nor stopped it.
    CHECK(run.err.find("[chat] Caliper API started") == std::string::npos);
    CHECK(run.err.find("[chat] Caliper API stopped") == std::string::npos);
}

TEST_CASE("chat app: the Shared GPU note while a live run is attached and the agent is marked as local" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    const char* producer_exe = std::getenv(caliper_env::kTestProducerExe);
    const char* instruments = std::getenv(caliper_env::kTestInstruments);
    if (!exe || !*exe || !producer_exe || !*producer_exe || !instruments || !*instruments) {
        std::printf("caliper_side_chat_app skipped: needs %s, %s and %s\n", caliper_env::kTestCaliperExe,
                    caliper_env::kTestProducerExe, caliper_env::kTestInstruments);
        return;
    }
    const fs::path root = fresh("chat-gpu-note");
    const fs::path ws = root / "ws", data = root / "data", shots = root / "shots";
    for (const fs::path& d : {ws, data, shots, root / "apps"}) fs::create_directories(d);
    // The stub as the person's agent, not marked yet; it never starts, since
    // no message is sent.
    {
        json s = {{"agent", "custom"},
                  {"custom_name", "Stub agent"},
                  {"custom_command", "'" + std::string(CALIPER_CHAT_STUB_AGENT) + "'"},
                  {"open", false}};
        std::ofstream(data / "side-chat.json") << s.dump();
    }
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

    // Attached, the note waits for the mark; marked, it shows; detached (⌘D
    // Detach on the live page; esc Home keeps the stream attached), it goes.
    const std::string ui =
        "page live; chat open; chat until idle; chat note none; chat local on; chat note Shared GPU; wait 5; shot gpu; "
        "key cmd+d; page landing; chat note none; quit";
    acp::SpawnOptions o;
    o.argv = {exe, "--hidden", "--instruments", instruments, "--url", link, "--workspace", ws.string()};
    o.env = {{caliper_env::kDataDir, data.string()},
             {caliper_env::kUserInstrumentsDir, (root / "apps").string()},
             {caliper_env::kWindowSize, "960x600"},
             {caliper_env::kAgentOffline, "1"},
             {caliper_env::kTestBlueprintUi, ui},
             {caliper_env::kTestBlueprintUiShots, shots.string()},
             {caliper_env::kExitAfter, "100"}};
    o.env_remove = {"ANTHROPIC_API_KEY", "OPENAI_API_KEY"};
    acp::RunLimits lim;
    lim.timeout_ms = 150000;
    const auto run = acp::run_process(o, lim);
    producer->terminate(2000);
    INFO("stderr tail: " << run.err.substr(run.err.size() > 6000 ? run.err.size() - 6000 : 0));
    REQUIRE(run.error.ok());
    if (!metal(run.err)) {
        std::printf("caliper_side_chat_app skipped: no Metal device\n");
        return;
    }
    CHECK(run.status.success());
    CHECK(run.err.find("[ui] done") != std::string::npos);
    CHECK(run.err.find("[ui] stopped") == std::string::npos);
    const size_t marked = run.err.find("[ui] chat local on");
    const size_t shown = run.err.find("[ui] the chat's note is Shared GPU");
    REQUIRE(marked != std::string::npos);
    REQUIRE(shown != std::string::npos);
    CHECK(marked < shown);
    CHECK(run.err.find("[ui] the chat's note is none", shown) != std::string::npos);
    const Png p = load((shots / "gpu.png").string());
    CHECK(((p.w == 960 && p.h == 600) || (p.w == 1920 && p.h == 1200)));
    // The mark is kept in the chat's settings, for the chosen agent.
    const json saved = json::parse(read_file(data / "side-chat.json"), nullptr, false);
    REQUIRE(saved.is_object());
    CHECK(saved.value("local_model_agents", json::array()) == json::array({"custom"}));
}

// A real agent's turn on a local model takes minutes, longer than the
// kPatience frames a step of the input script waits by default, so the
// script's `patience <seconds>` sets how long the steps after it may wait.
TEST_CASE("chat app: a step of the input script waits as long as patience says, then stops the script" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    if (!exe || !*exe) {
        std::printf("caliper_side_chat_app skipped: needs %s\n", caliper_env::kTestCaliperExe);
        return;
    }
    const fs::path root = fresh("chat-patience");
    const fs::path ws = root / "ws", data = root / "data";
    for (const fs::path& d : {ws, data, root / "apps"}) fs::create_directories(d);
    const fs::path gate = root / "gate", never = root / "never";
    // The gate appears while the first wait-file waits; nothing ever writes `never`.
    const std::string ui = "wait 10; patience 0; patience 3; touch " + gate.string() + "; wait-file " +
                           gate.string() + "; wait-file " + never.string() + "; quit";
    acp::SpawnOptions o;
    o.argv = {exe, "--hidden", "--workspace", ws.string()};
    o.env = {{caliper_env::kDataDir, data.string()},
             {caliper_env::kUserInstrumentsDir, (root / "apps").string()},
             {caliper_env::kWindowSize, "640x400"},
             {caliper_env::kAgentOffline, "1"},
             {caliper_env::kTestBlueprintUi, ui},
             {caliper_env::kExitAfter, "20"}};
    o.env_remove = {caliper_env::kApi, "ANTHROPIC_API_KEY", "OPENAI_API_KEY"};
    acp::RunLimits lim;
    lim.timeout_ms = 90000;
    const auto run = acp::run_process(o, lim);
    INFO("stderr tail: " << run.err.substr(run.err.size() > 4000 ? run.err.size() - 4000 : 0));
    REQUIRE(run.error.ok());
    CHECK(run.err.find("[ui] patience 1800 frames") != std::string::npos);
    CHECK(run.err.find("[ui] patience 3 s") != std::string::npos);
    CHECK(run.err.find("[ui] found gate") != std::string::npos);
    // The step stopped on the seconds of `patience`, not on the default of
    // 1800 frames, whatever the frame rate: its line says how long it waited.
    const std::string stop = "[ui] stopped: wait-file " + never.string() + ": no file " + never.string() + " (after ";
    const size_t at = run.err.find(stop);
    REQUIRE(at != std::string::npos);
    int frames = -1;
    double seconds = -1.0;
    REQUIRE(std::sscanf(run.err.c_str() + at + stop.size(), "%d frames, %lf s)", &frames, &seconds) == 2);
    // It waited the 3 s of patience, and stopped before the default of 1800
    // frames, which proves that the seconds stopped it.
    CHECK(frames < 1800);
    CHECK(seconds >= 3.0);
    CHECK(run.status.success());

    // A value that is not a number of seconds stops the script at once.
    for (auto& v : o.env) {
        if (v.name == caliper_env::kTestBlueprintUi) v.value = "patience soon; quit";
        if (v.name == caliper_env::kExitAfter) v.value = "5";
    }
    const auto bad = acp::run_process(o, lim);
    REQUIRE(bad.error.ok());
    CHECK(bad.err.find("[ui] stopped: patience takes a number of seconds from 0 to 86400") != std::string::npos);
}

TEST_CASE("chat app: Caliper's modes for the chat's agent, the card's three answers, the settings' rules and a saved "
          "Allow all" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    if (!exe || !*exe) {
        std::printf("caliper_side_chat_app skipped: needs %s\n", caliper_env::kTestCaliperExe);
        return;
    }
    const char* offline = std::getenv(caliper_env::kAgentOffline);
    REQUIRE_MESSAGE((offline && std::string(offline) == "1"), "run this test through ctest, which sets the switch");
    // A capture run gives the window's size and a folder for its frames.
    const char* size_env = std::getenv(caliper_env::kTestModesSize);
    const std::string size = size_env && *size_env ? size_env : "960x600";
    const fs::path root = fresh("chat-modes");
    const fs::path ws = root / "ws", data = root / "data", shots = root / "shots";
    for (const fs::path& d : {ws / "data", data, shots, root / "apps"}) fs::create_directories(d);
    {
        std::ofstream csv(ws / "data" / "run42_metrics.csv");
        csv << "step,loss\n";
        for (int i = 0; i < 50; ++i) csv << i << "," << 2.0 * std::exp(-i / 20.0) << "\n";
    }
    const json build = json::array(
        {{{"name", "data.import"}, {"args", {{"paths", {"data/run42_metrics.csv"}}, {"run", true}}}},
         {{"name", "blueprint.new"}, {"args", {{"title", "Run 42"}}}},
         {{"name", "source.add"}, {"args", {{"id", "metrics"}, {"catalog", "table:run42_metrics"}}}},
         {{"name", "panel.create"},
          {"args", {{"id", "curves"}, {"primitive", "series"}, {"title", "Loss"},
                    {"bind", {{"x", "metrics.step"}, {"y", "metrics.loss"}}}}}},
         {{"name", "instrument.save"}, {"args", {{"id", "run42-dashboard"}, {"overwrite", true}}}},
         {{"name", "instrument.open"}, {"args", {{"id", "run42-dashboard"}}}}});
    {
        std::ofstream f(root / "build.jsonl");
        for (const json& l : build) f << l.dump() << "\n";
    }
    {
        json s = {{"agent", "custom"},
                  {"custom_name", "Stub agent"},
                  {"custom_command", "'" + std::string(CALIPER_CHAT_STUB_AGENT) + "'"},
                  {"open", false}};
        std::ofstream(data / "side-chat.json") << s.dump();
    }
    // A saved Allow all for both principals: the app loads it at launch.
    const fs::path perms = data / "agent-permissions.json";
    std::ofstream(perms) << R"({"version": 1, "modes": {"chat": "allow_all", "mcp": "allow_all"}, "rules": []})";
    fs::permissions(perms, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace);
    const fs::path decisions = root / "decisions.txt";
    std::ofstream(decisions).close();
    const std::string d = decisions.string();
    const std::string ui =
        "page blueprint; worker idle; wait 5; chat open; wait 10; chat mode allow_all; wait 5; shot m-allow-all-status; "
        // The settings show it, and the person turns the chat's back to Ask there.
        "settings open; wait 5; shot m-allow-all-settings; settings perm chat ask; settings close; wait 3; "
        "chat focus; wait 3; chat mode ask; "
        // Ask: the edit waits on a card with the three answers; for this session.
        R"(type call panel_patch {"id":"curves","patch":{"title":"Asked"}}; key enter; )"
        "chat item approval panel.patch waiting; cards 1; wait 5; shot m-card; append " + d + " session panel.patch agent; "
        "chat until ready; chat focus; wait 3; "
        R"(type call panel_patch {"id":"curves","patch":{"title":"Session rule"}}; key enter; )"
        "chat item applied panel.patch; chat until ready; chat focus; wait 3; "
        // Always allow panel.create, then the settings list the rule, and it is revoked.
        R"(type call panel_create {"id":"note","primitive":"text","options":{"text":"Saved"}}; key enter; )"
        "chat item approval panel.create waiting; cards 1; append " + d + " always panel.create agent; chat until ready; "
        "settings open; settings rules 1; wait 5; shot m-settings; settings revoke custom panel.create; settings rules 0; "
        "settings close; wait 5; "
        // Shift-Tab: Accept edits applies the edit at once, and Undo takes it back.
        "chat focus; wait 3; key shift+tab; chat mode accept_edits; wait 5; shot m-header; "
        R"(type call panel_create {"id":"note2","primitive":"text","options":{"text":"Accepted"}}; key enter; )"
        "chat item applied panel.create; chat until ready; chat undo panel.create; chat item applied panel.create undone; "
        // Read only refuses the edit.
        "chat focus; wait 3; key shift+tab; chat mode read_only; wait 3; "
        R"(type call panel_patch {"id":"curves","patch":{"title":"Refused"}}; key enter; )"
        "chat item tool panel.patch failed; chat until ready; "
        // Allow all: its banner, a removal without a card, and an overwrite that still asks.
        "chat allow-all on; chat mode allow_all; chat focus; wait 5; shot m-banner; "
        R"(type call panel_remove {"id":"note"}; key enter; )"
        "chat item applied panel.remove; chat until ready; chat focus; wait 3; "
        R"(type call instrument_save {"overwrite":true}; key enter; )"
        "chat item approval instrument.save waiting; cards 1; wait 5; shot m-bound; append " + d + " approve instrument.save agent; "
        "chat until ready; chat allow-all off; chat mode ask; settings perm chat read_only; chat mode read_only; "
        "wait 5; quit";
    acp::SpawnOptions o;
    o.argv = {exe, "--hidden", "--workspace", ws.string()};
    o.env = {{caliper_env::kDataDir, data.string()},
             {caliper_env::kUserInstrumentsDir, (root / "apps").string()},
             {caliper_env::kWindowSize, size},
             {caliper_env::kCommandScript, (root / "build.jsonl").string()},
             {caliper_env::kTestApprovals, decisions.string()},
             {caliper_env::kAgentOffline, "1"},
             {caliper_env::kTestBlueprintUi, ui},
             {caliper_env::kTestBlueprintUiShots, shots.string()},
             {caliper_env::kExitAfter, "200"}};
    o.env_remove = {caliper_env::kApi, "ANTHROPIC_API_KEY", "OPENAI_API_KEY"};
    acp::RunLimits lim;
    lim.timeout_ms = 240000;
    const auto run = acp::run_process(o, lim);
    std::ofstream(root / "stderr.txt") << run.err;   // the whole log, beside the frames
    INFO("stderr tail: " << run.err.substr(run.err.size() > 6000 ? run.err.size() - 6000 : 0));
    REQUIRE(run.error.ok());
    if (!metal(run.err)) {
        std::printf("caliper_side_chat_app skipped: no Metal device\n");
        return;
    }
    CHECK(run.status.success());
    CHECK(run.err.find("[ui] done") != std::string::npos);
    CHECK(run.err.find("[ui] stopped") == std::string::npos);
    if (const char* out = std::getenv(caliper_env::kTestModesShots); out && *out)
        for (const char* n :
             {"m-allow-all-status", "m-allow-all-settings", "m-card", "m-settings", "m-header", "m-banner", "m-bound"})
            fs::copy_file(shots / (std::string(n) + ".png"), fs::path(out) / (std::string(n) + "-" + size + ".png"),
                          fs::copy_options::overwrite_existing);

    // The journal: each command with what let it run.
    std::vector<std::string> seen;
    const auto journal = caliper_builder::read_journal((ws / "journal" / "commands.jsonl").string());
    for (const auto& e : journal.events) {
        if (e.origin == caliper_builder::CommandOrigin::ui && e.name != "history.undo") continue;
        seen.push_back(std::string(caliper_builder::command_origin_name(e.origin)) + " " + e.name + " " + e.event + " " +
                       (e.ok ? "ok" : e.error) + (e.allowed_by.empty() ? "" : " " + e.allowed_by));
    }
    const std::vector<std::string> want = {
        "agent panel.patch do ok",                        // the card's answer: for this session
        "agent panel.patch do ok session_rule",           // the rule of this session
        "agent panel.create do ok",                       // Always allow: approved, then revoked
        "agent panel.create do ok accept_edits",          // Accept edits
        "ui history.undo undo ok",                        // the APPLIED row's Undo
        "agent panel.patch do command.denied",            // Read only
        "agent panel.remove do ok allow_all",             // Allow all
        "agent instrument.save do ok",                        // an overwrite still asks, under Allow all
    };
    CHECK(seen == want);
    // The saved file: owner-only, the chat's saved mode, mcp's Allow all kept, the rule revoked.
    const std::string saved = read_file(perms);
    CHECK(saved.find("\"chat\": \"read_only\"") != std::string::npos);
    CHECK(saved.find("\"mcp\": \"allow_all\"") != std::string::npos);
    CHECK(saved.find("panel.create") == std::string::npos);
    CHECK((fs::status(perms).permissions() & fs::perms::all) == (fs::perms::owner_read | fs::perms::owner_write));
    CHECK(run.err.find("[approval] ap-1 panel.patch (agent) rule for this session") != std::string::npos);
    CHECK(run.err.find("[approval] ap-2 panel.create (agent) rule saved") != std::string::npos);
}

TEST_CASE("chat app: a rule that the person writes into agent-permissions.json while the app runs applies with no "
          "restart, and a file with an error grants nothing" *
          doctest::test_suite("app")) {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    if (!exe || !*exe) {
        std::printf("caliper_side_chat_app skipped: needs %s\n", caliper_env::kTestCaliperExe);
        return;
    }
    const char* offline = std::getenv(caliper_env::kAgentOffline);
    REQUIRE_MESSAGE((offline && std::string(offline) == "1"), "run this test through ctest, which sets the switch");
    const fs::path root = fresh("chat-rules-file");
    const fs::path ws = root / "ws", data = root / "data", shots = root / "shots";
    for (const fs::path& d : {ws / "data", data, shots, root / "apps"}) fs::create_directories(d);
    {
        std::ofstream csv(ws / "data" / "run42_metrics.csv");
        csv << "step,loss\n";
        for (int i = 0; i < 50; ++i) csv << i << "," << 2.0 * std::exp(-i / 20.0) << "\n";
    }
    const json build = json::array(
        {{{"name", "data.import"}, {"args", {{"paths", {"data/run42_metrics.csv"}}, {"run", true}}}},
         {{"name", "blueprint.new"}, {"args", {{"title", "Run 42"}}}},
         {{"name", "source.add"}, {"args", {{"id", "metrics"}, {"catalog", "table:run42_metrics"}}}},
         {{"name", "panel.create"},
          {"args", {{"id", "curves"}, {"primitive", "series"}, {"title", "Loss"},
                    {"bind", {{"x", "metrics.step"}, {"y", "metrics.loss"}}}}}},
         {{"name", "instrument.save"}, {"args", {{"id", "run42-dashboard"}, {"overwrite", true}}}},
         {{"name", "instrument.open"}, {"args", {{"id", "run42-dashboard"}}}}});
    {
        std::ofstream f(root / "build.jsonl");
        for (const json& l : build) f << l.dump() << "\n";
    }
    {
        json s = {{"agent", "custom"},
                  {"custom_name", "Stub agent"},
                  {"custom_command", "'" + std::string(CALIPER_CHAT_STUB_AGENT) + "'"},
                  {"open", false}};
        std::ofstream(data / "side-chat.json") << s.dump();
    }
    // The person's own file, with one rule for the chat's agent, not yet
    // finished: it is not JSON, so it grants nothing.
    const fs::path perms = data / "agent-permissions.json";
    const std::string unfinished = R"({"version": 1, "rules": [{"agent": "custom", "command": "panel.patch"})";
    std::ofstream(perms, std::ios::binary) << unfinished;
    fs::permissions(perms, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace);
    const fs::path decisions = root / "decisions.txt";
    std::ofstream(decisions).close();
    const std::string ui =
        "page blueprint; worker idle; wait 5; chat open; wait 10; "
        // Settings list no rule and show the file's error.
        "settings open; settings rules 0; wait 5; shot r-error; settings close; wait 3; "
        // The agent's edit waits on a card, and the person denies it.
        "chat focus; wait 3; "
        R"(type call panel_patch {"id":"curves","patch":{"title":"Denied"}}; key enter; )"
        "chat item approval panel.patch waiting; cards 1; wait 5; shot r-card; append " + decisions.string() +
        " deny panel.patch agent; chat until ready; "
        // The person finishes the file while the app runs: Settings list its rule.
        "append " + perms.string() + " ]}; settings open; settings rules 1; wait 5; shot r-rule; settings close; wait 3; "
        // The same edit now runs without a card.
        "chat focus; wait 3; "
        R"(type call panel_patch {"id":"curves","patch":{"title":"By the file"}}; key enter; )"
        "chat item applied panel.patch; chat until ready; wait 5; quit";
    acp::SpawnOptions o;
    o.argv = {exe, "--hidden", "--workspace", ws.string()};
    o.env = {{caliper_env::kDataDir, data.string()},
             {caliper_env::kUserInstrumentsDir, (root / "apps").string()},
             {caliper_env::kWindowSize, "960x600"},
             {caliper_env::kCommandScript, (root / "build.jsonl").string()},
             {caliper_env::kTestApprovals, decisions.string()},
             {caliper_env::kAgentOffline, "1"},
             {caliper_env::kTestBlueprintUi, ui},
             {caliper_env::kTestBlueprintUiShots, shots.string()},
             {caliper_env::kExitAfter, "200"}};
    o.env_remove = {caliper_env::kApi, "ANTHROPIC_API_KEY", "OPENAI_API_KEY"};
    acp::RunLimits lim;
    lim.timeout_ms = 240000;
    const auto run = acp::run_process(o, lim);
    std::ofstream(root / "stderr.txt") << run.err;
    INFO("stderr tail: " << run.err.substr(run.err.size() > 6000 ? run.err.size() - 6000 : 0));
    REQUIRE(run.error.ok());
    if (!metal(run.err)) {
        std::printf("caliper_side_chat_app skipped: no Metal device\n");
        return;
    }
    CHECK(run.status.success());
    CHECK(run.err.find("[ui] done") != std::string::npos);
    CHECK(run.err.find("[ui] stopped") == std::string::npos);
    for (const char* n : {"r-error", "r-card", "r-rule"}) CHECK(fs::exists(shots / (std::string(n) + ".png")));
    // One reload, of the finished file, and the app never wrote over the person's text.
    CHECK(count(run.err, "[session] agent-permissions.json reloaded") == 1);
    CHECK(read_file(perms) == unfinished + "]}\n");
    // The journal: the denied card, then the run that the file's rule allowed.
    std::vector<std::string> seen;
    const auto journal = caliper_builder::read_journal((ws / "journal" / "commands.jsonl").string());
    for (const auto& e : journal.events) {
        if (e.origin != caliper_builder::CommandOrigin::agent) continue;
        seen.push_back(e.name + " " + (e.ok ? "ok" : e.error) + (e.allowed_by.empty() ? "" : " " + e.allowed_by));
    }
    CHECK(seen == std::vector<std::string>{"panel.patch command.denied", "panel.patch ok saved_rule"});
}

#endif
