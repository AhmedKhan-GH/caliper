// The side chat in the app (chat_pane.h), headless: its settings file, the
// toggle and its key, the column it claims after the page's strips so the
// canvas keeps the rest, Ask in chat opening it with the handoff draft, a
// command approval of the agent's turn as one row, the line it writes when
// the app starts Caliper API for it, the hook that lets the app stop that API
// when the agent ends, and the pane as the session's chat control with its
// chat event. A real AppSession runs on the test's thread
// as the app's frame loop does; the agents are the stub agents.
#include "api/api_server.h"
#include "api/session_gateway.h"
#include "builder/app_session.h"
#include "builder/chat_pane.h"
#include "blueprint_runtime/blueprint_runtime.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include "ui/work_area.h"

#include <caliper_builder/mcp/loopback_http.h>
#include <caliper_builder/session/session.h>

#include <doctest/doctest.h>

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <sstream>
#include <thread>
#include "../../../../tests/test_wait.h"

using namespace caliper_host;
namespace fs = std::filesystem;
using nlohmann::json;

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

// A headless ImGui context with the house faces, as the app has.
struct Ui {
    ImGuiContext* ctx = nullptr;
    static constexpr float kW = 1440, kH = 900, kPageBar = 28, kStatusBar = 22, kStrip = 120;
    Ui() {
        ctx = ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
        io.DisplaySize = ImVec2(kW, kH);
        io.DeltaTime = 1.0f / 60.0f;
        sternbild::FontPaths fonts = sternbild::default_font_paths();
        fonts.display_font.clear();
        sternbild::load_fonts(fonts);
        sternbild::apply_style();
    }
    ~Ui() { ImGui::DestroyContext(ctx); }
    static void bar(const char* name, ImGuiDir dir, float h) {
        ImGui::BeginViewportSideBar(name, ImGui::GetMainViewport(), dir, h, ImGuiWindowFlags_NoSavedSettings);
        ImGui::End();
    }
    // One frame of a page: its bars and strips, then `inside`, which draws
    // the pane's column and reads the work area left.
    void frame(const std::function<void()>& inside) {
        ImGui::NewFrame();
        bar("##page_bar", ImGuiDir_Up, kPageBar);
        bar("##status_bar", ImGuiDir_Down, kStatusBar);
        bar("##approvals", ImGuiDir_Down, kStrip);
        inside();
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
    }
};

// The app's session on this thread, as the app's frame loop runs it.
struct App {
    AppSession app;
    explicit App(const fs::path& ws) {
        AppSession::Options o;
        o.workspace = ws.string();
        o.chosen = true;
        o.from = "--workspace";
        AppSession::Hooks h;
        h.err = &err;
        app.start(o, h);
    }
    ~App() { app.close(); }
    bool run(ChatPane& pane, const std::function<bool()>& until, int ms = 20000) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(caliper_test::scaled_wait(ms));
        while (std::chrono::steady_clock::now() < end) {
            app.frame();
            pane.frame(app);
            if (until()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }
        return until();
    }
    std::ostringstream err;
};

ChatPaneSettings stub_settings(const std::string& args = "") {
    ChatPaneSettings s;
    s.chat.agent = "custom";
    s.chat.custom_name = "Stub agent";
    s.chat.custom_command = std::string("'") + CALIPER_ACP_STUB_AGENT + "'" + (args.empty() ? "" : " " + args);
    return s;
}

caliper_builder::CommandResult invoke(caliper_builder::Session& s, const std::string& name, json args,
                                      caliper_builder::CommandOrigin origin = caliper_builder::CommandOrigin::ui) {
    caliper_builder::CommandInvocation inv;
    inv.name = name;
    inv.args = std::move(args);
    inv.origin = origin;
    return s.invoke(std::move(inv));
}

}  // namespace

TEST_CASE("chat pane: the settings file holds the agent and the custom command, never a key or an address") {
    const fs::path dir = fresh("chat-pane-settings");
    const std::string path = (dir / "side-chat.json").string();
    ChatPaneSettings s;
    CHECK(read_chat_settings(path, &s));   // missing: the defaults
    CHECK(s.chat.agent.empty());
    CHECK(s.chat.custom_name == "Custom agent");
    CHECK_FALSE(s.open);

    CHECK(s.chat.local_model_agents.empty());

    s = stub_settings("--flag");
    s.chat.allow_always = true;
    s.chat.local_model_agents = {"opencode", "custom"};
    s.open = true;
    REQUIRE(write_chat_settings(path, s));
    ChatPaneSettings r;
    REQUIRE(read_chat_settings(path, &r));
    CHECK(r.chat.agent == "custom");
    CHECK(r.chat.custom_name == "Stub agent");
    CHECK(r.chat.custom_command == s.chat.custom_command);
    CHECK(r.chat.allow_always);
    CHECK(r.chat.local_model_agents == std::vector<std::string>{"opencode", "custom"});
    CHECK(r.open);
    // Only agent ids are kept from the list.
    std::ofstream(path) << R"({"agent": "custom", "local_model_agents": ["opencode", 3, null, "", "custom", "opencode"]})";
    REQUIRE(read_chat_settings(path, &r));
    CHECK(r.chat.local_model_agents == std::vector<std::string>{"opencode", "custom"});
    std::ofstream(path) << R"({"agent": "custom", "local_model_agents": "opencode"})";
    REQUIRE(read_chat_settings(path, &r));
    CHECK(r.chat.local_model_agents.empty());

    // Keys it does not know are not read, and are gone once it writes: no
    // setting chooses the API's address, and none holds a key.
    std::ofstream(path) << R"({"agent": "custom", "api_address": "0.0.0.0", "api_port": 80, "api_key": "sk-test"})";
    REQUIRE(read_chat_settings(path, &r));
    CHECK(r.chat.agent == "custom");
    REQUIRE(write_chat_settings(path, r));
    const std::string text = read_file(path);
    CHECK(text.find("0.0.0.0") == std::string::npos);
    CHECK(text.find("api_port") == std::string::npos);
    CHECK(text.find("sk-test") == std::string::npos);

    std::ofstream(path) << "not json";
    std::string why;
    CHECK_FALSE(read_chat_settings(path, &r, &why));
    CHECK_FALSE(why.empty());
    CHECK(r.chat.agent.empty());
}

TEST_CASE("chat pane: the Chat button and the column that leaves the canvas the rest of the page") {
    const fs::path dir = fresh("chat-pane-toggle");
    fs::create_directories(dir / "empty");
    const std::string path = (dir / "side-chat.json").string();
    REQUIRE(write_chat_settings(path, stub_settings()));
    Ui ui;
    App a(dir / "ws");
    ChatPane pane;
    ChatPane::Options o;
    o.settings_path = path;
    o.path = (dir / "empty").string();
    pane.start(o, {});
    CHECK_FALSE(pane.open());
    CHECK(pane.state() == "none");   // made when it first opens

    pane.toggle();
    CHECK(pane.open());
    ChatPaneSettings saved;
    REQUIRE(read_chat_settings(path, &saved));
    CHECK(saved.open);   // the toggle's state is kept
    REQUIRE(a.run(pane, [&] { return pane.state() != "none"; }));
    CHECK(pane.state() == "idle");

    // Open: the column claims the right edge after the strips; the page's
    // work area is what layout_chat_page() gives the canvas.
    const ChatLayoutMetrics m = ChatLayoutMetrics::for_text_scale(1.0f);
    const ChatColumnLayout want = layout_chat_page({0, 0, Ui::kW, Ui::kH}, Ui::kPageBar, Ui::kStatusBar + Ui::kStrip, true, false, m);
    ImRect left;
    ui.frame([&] {
        pane.draw_column();
        left = work_area();
    });
    CHECK(left.Min.x == doctest::Approx(want.canvas.x));
    CHECK(left.Max.x == doctest::Approx(want.canvas.right()));
    CHECK(left.Min.y == doctest::Approx(want.canvas.y));
    CHECK(left.Max.y == doctest::Approx(want.canvas.bottom()));
    ImGuiWindow* column = ImGui::FindWindowByName("##caliper_side_chat");
    REQUIRE(column != nullptr);
    CHECK(column->Pos.x == doctest::Approx(want.chat.x));
    CHECK(column->Size.x == doctest::Approx(want.chat.w));
    CHECK(column->Pos.y == doctest::Approx(Ui::kPageBar));
    CHECK(column->Pos.y + column->Size.y == doctest::Approx(Ui::kH - Ui::kStatusBar - Ui::kStrip));

    // Press and release the page bar control. The canvas takes the width back.
    ImVec2 toggle_center;
    const auto draw_toggle = [&] {
        ImGui::Begin("Page controls");
        pane.draw_toggle();
        const auto min = ImGui::GetItemRectMin();
        const auto max = ImGui::GetItemRectMax();
        toggle_center = ImVec2((min.x + max.x) * 0.5f, (min.y + max.y) * 0.5f);
        ImGui::End();
    };
    ui.frame(draw_toggle);
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(toggle_center.x, toggle_center.y);
    ui.frame(draw_toggle);
    io.AddMouseButtonEvent(0, true);
    ui.frame(draw_toggle);
    io.AddMouseButtonEvent(0, false);
    ui.frame(draw_toggle);
    CHECK_FALSE(pane.open());
    ui.frame([&] {
        pane.draw_column();
        left = work_area();
    });
    CHECK(left.Max.x == doctest::Approx(Ui::kW));
    REQUIRE(read_chat_settings(path, &saved));
    CHECK_FALSE(saved.open);
}

TEST_CASE("chat pane: the Local model setting is saved, and the GPU note follows the app's live run") {
    const fs::path dir = fresh("chat-pane-local");
    fs::create_directories(dir / "empty");
    const std::string path = (dir / "side-chat.json").string();
    ChatPaneSettings s = stub_settings();
    s.open = true;
    REQUIRE(write_chat_settings(path, s));
    App a(dir / "ws");
    ChatPane pane;
    ChatPane::Options o;
    o.settings_path = path;
    o.path = (dir / "empty").string();
    bool live = false;
    ChatPane::Hooks h;
    h.live_attached = [&live] { return live; };
    pane.start(o, h);
    CHECK_FALSE(pane.set_local_model(true));   // no chat yet
    REQUIRE(a.run(pane, [&] { return pane.state() == "idle"; }));
    CHECK(pane.note().empty());
    REQUIRE(pane.set_local_model(true));
    ChatPaneSettings saved;
    REQUIRE(read_chat_settings(path, &saved));
    CHECK(saved.chat.local_model_agents == std::vector<std::string>{"custom"});
    CHECK(pane.note().empty());   // no live run
    live = true;
    CHECK(pane.note() == "Shared GPU");
    REQUIRE(pane.set_local_model(false));
    CHECK(pane.note().empty());
    REQUIRE(read_chat_settings(path, &saved));
    CHECK(saved.chat.local_model_agents.empty());
}

TEST_CASE("chat pane: Ask in chat opens the pane with the handoff draft, which waits for the chat") {
    const fs::path dir = fresh("chat-pane-handoff");
    fs::create_directories(dir / "empty");
    const std::string path = (dir / "side-chat.json").string();
    REQUIRE(write_chat_settings(path, stub_settings()));
    App a(dir / "ws");
    ChatPane pane;
    ChatPane::Options o;
    o.settings_path = path;
    o.path = (dir / "empty").string();
    pane.start(o, {});
    REQUIRE_FALSE(pane.open());

    WidgetChatRequest r;
    r.request = "Build a loader for the validation logs";
    r.target = WidgetTarget::for_panel("curves");
    caliper_builder::ContextBundle bundle;
    bundle.blocks = json::array({{{"type", "text"}, {"text", "Context for a widget request about the panel curves."}}});
    chat_pane_handoff(pane, r, bundle, nullptr);
    CHECK(pane.open());
    CHECK(pane.draft_chips() == 0);   // the chat is made at the next frame
    REQUIRE(a.run(pane, [&] { return pane.draft_chips() > 0; }));
    SideChat* chat = chat_pane_chat(pane);
    REQUIRE(chat != nullptr);
    CHECK(chat->text() == r.request);
    CHECK(chat->draft().chips == std::vector<std::string>{"context", "ids"});
    CHECK(chat->items().empty());   // nothing is sent by itself
    CHECK(chat->turns() == 0);
}

TEST_CASE("chat pane: the agent's command that waits for approval is one row, and the API line and the end hook") {
    const fs::path dir = fresh("chat-pane-approval");
    fs::create_directories(dir / "empty");
    const std::string path = (dir / "side-chat.json").string();
    // The chat stub, which ignores the opening context the pane sends first.
    fs::create_directories(dir / "gates");
    ChatPaneSettings s = stub_settings();
    s.chat.custom_command = std::string("'") + CALIPER_CHAT_STUB_AGENT + "' --gate-dir '" + (dir / "gates").string() + "'";
    s.open = true;
    REQUIRE(write_chat_settings(path, s));
    App a(dir / "ws");
    caliper_api::Options server_options;
    server_options.port = 0;
    server_options.token = caliper_net::random_token();
    server_options.command_approval_wait_ms = 0;  // Return the card ID as soon as the edit parks.
    caliper_api::Server server(server_options);
    std::string error;
    REQUIRE_MESSAGE(server.start(&error), error);
    const auto address = "127.0.0.1:" + std::to_string(server.port());
    std::string chat_token;
    ChatPane pane;
    ChatPane::Options o;
    o.settings_path = path;
    o.path = (dir / "empty").string();
    int api_starts = 0, ended = 0;
    std::vector<std::string> pointed;
    ChatPane::Hooks h;
    // Each agent session gets an API file of its own, as AppApi issues them.
    std::vector<std::string> issued, ended_files;
    h.start_api = [&](std::string*, std::string* started) {
        if (api_starts++ == 0) *started = address;   // the first call started it
        const fs::path f = dir / ("api-agent-" + std::to_string(api_starts) + ".json");
        chat_token = server.issue_token("agent", "chat");
        std::ofstream(f) << json{{"version", 1}, {"port", server.port()}, {"url", server.base_url()}, {"token", chat_token}};
        issued.push_back(f.string());
        return f.string();
    };
    h.set_chat_turn = [&](const std::string& file, bool open) {
        CHECK(file == issued.back());
        return server.set_chat_turn(chat_token, open);
    };
    h.end_api_file = [&](const std::string& f) {
        server.revoke_token(json::parse(read_file(f)).at("token").get<std::string>());
        ended_files.push_back(f);
    };
    h.agent_ended = [&] { ++ended; };
    h.show_approval = [&](const std::string& id) { pointed.push_back(id); };
    pane.start(o, h);
    REQUIRE(a.run(pane, [&] { return pane.state() == "idle" && a.app.session(); }));
    caliper_builder::Session& session = *a.app.session();
    REQUIRE(invoke(session, "blueprint.new", {{"title", "Dash"}}).ok);

    SideChat* chat = chat_pane_chat(pane);
    REQUIRE(chat != nullptr);
    chat->set_text("hold");
    chat->send();
    REQUIRE(a.run(pane, [&] { return pane.state() == "running"; }));
    // The line the chat writes when the app started Caliper API for it.
    bool api_line = false;
    for (const ChatItem& it : chat->items())
        if (it.kind == ChatItem::Kind::notice && it.text == "API" && !it.lines.empty())
            api_line = it.lines[0] == "Caliper API started on " + address + " for this chat";
    CHECK(api_line);

    server.set_command_gateway(caliper_api::make_session_gateway(session));
    const auto park = [&](const std::string& id) {
        namespace mcp = caliper_builder::mcp;
        mcp::HttpRequest request;
        request.method = "POST";
        request.target = "/v0/commands/panel.create";
        request.headers = {{"Authorization", "Bearer " + chat_token}, {"Content-Type", "application/json"}};
        request.body = json{{"id", id}, {"primitive", "text"}, {"options", {{"text", "Hi"}}}}.dump();
        auto reply = std::async(std::launch::async, [&] {
            return mcp::loopback_http_request("127.0.0.1", server.port(), request, {});
        });
        REQUIRE(a.run(pane, [&] {
            server.take();
            return reply.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
        }));
        const auto response = reply.get();
        REQUIRE(response.status == 200);
        const auto refusal = json::parse(response.body).at("error");
        REQUIRE(refusal.at("code") == "command.needs_approval");
        return refusal.at("approval").get<std::string>();
    };
    const auto first = park("note");
    REQUIRE(a.run(pane, [&] { return pane.has_item("approval", "panel.create", "waiting"); }));
    int rows = 0;
    std::string approval;
    for (const ChatItem& it : chat->items())
        if (it.kind == ChatItem::Kind::approval) {
            ++rows;
            approval = it.approval;
        }
    CHECK(rows == 1);
    REQUIRE(approval == first);
    session.queue().approve(approval);
    // Decided, the row says the outcome the queue recorded.
    REQUIRE(a.run(pane, [&] { return pane.has_item("approval", "panel.create", "approved"); }));
    REQUIRE(session.registry().approve(park("another")).ok);
    const auto late = park("late");
    const auto original = session.registry().history_state().undo.front();
    REQUIRE(original.count == 2);
    std::ofstream(dir / "gates" / "go").close();
    REQUIRE(a.run(pane, [&] { return pane.state() == "ready"; }));
    CHECK(ended == 0);   // the agent is still there
    CHECK(chat->undoable_turn() == 1);
    REQUIRE(session.registry().approve(late).ok);
    const auto steps = session.registry().history_state().undo;
    REQUIRE(steps.size() >= 2);
    CHECK(steps[0].count == 1);
    CHECK(steps[1].id == original.id);
    CHECK(steps[1].count == 2);
    REQUIRE(invoke(session, "history.undo", json::object()).ok);
    CHECK(session.open_blueprint()->blueprint.panels.size() == 2);
    REQUIRE(chat->undo_turn(1));
    CHECK(chat->undoable_turn() == 0);
    CHECK(session.open_blueprint()->blueprint.panels.empty());

    // The agent ends: the app hears it, to stop an API it started for the chat.
    chat->set_text("Compare the first and the last layer");
    chat->send();
    REQUIRE(a.run(pane, [&] { return pane.state() == "exited"; }));
    CHECK(ended == 1);
    CHECK(api_starts == 1);
    // ...and the session's own API file, with its token, ends with it.
    CHECK(ended_files == issued);
    // A restart replaces the agent without an end, with a file of its own.
    chat->restart();
    REQUIRE(a.run(pane, [&] { return pane.state() == "ready"; }));
    CHECK(ended == 1);
    CHECK(api_starts == 2);
    REQUIRE(issued.size() == 2);
    CHECK(issued[1] != issued[0]);
    CHECK(ended_files.size() == 1);
    // The pane's shutdown ends the second.
    pane.shutdown();
    CHECK(ended_files == issued);
}

TEST_CASE("chat pane: local Ollama offer arrives dynamically and saves only the agent id") {
    const fs::path dir = fresh("chat-pane-ollama");
    fs::create_directories(dir / "empty");
    const fs::path bin = dir / "bin";
    fs::create_directories(bin);
    const fs::path py = bin / "fake-python";
    std::ofstream(py) << "#!/bin/sh\nexit 0\n";
    fs::permissions(py, fs::perms::owner_all, fs::perm_options::replace);
    const fs::path src = dir / "src";
    fs::create_directories(src / "python" / "caliper" / "agent");

    const std::string path = (dir / "side-chat.json").string();
    App a(dir / "ws");
    ChatPane pane;
    ChatPane::Options o;
    o.settings_path = path;
    o.path = (dir / "empty").string();
    o.python = py.string();
    o.source = src.string();
    std::optional<ChatPane::OllamaOffer> offer;
    int accepted = 0;
    ChatPane::Hooks h;
    h.ollama_offer = [&] { return offer; };
    h.use_ollama = [&] { ++accepted; };
    pane.start(o, h);
    pane.set_open(true);
    REQUIRE(a.run(pane, [&] { return pane.state() == "no_agent"; }));
    CHECK_FALSE(pane.has_ollama_offer());

    // Offer arrives after background local Ollama detection completes.
    offer = ChatPane::OllamaOffer{"http://127.0.0.1:11434/v1", "qwen3.8:27b"};
    REQUIRE(a.run(pane, [&] { return pane.has_ollama_offer(); }));
    CHECK(pane.state() == "no_agent");   // stays opt-in
    REQUIRE(pane.use_ollama());
    CHECK(pane.state() == "idle");
    CHECK_FALSE(pane.has_ollama_offer());
    CHECK(accepted == 1);

    // side-chat.json records only the agent id and local flag, never an address or key.
    ChatPaneSettings saved;
    REQUIRE(read_chat_settings(path, &saved));
    CHECK(saved.chat.agent == "ollama");
    CHECK(saved.chat.local_model_agents == std::vector<std::string>{"ollama"});
    const std::string raw = read_file(path);
    CHECK(raw.find("11434") == std::string::npos);
    CHECK(raw.find("http://") == std::string::npos);
    pane.shutdown();
}

TEST_CASE("chat pane: answer_permission answers an open agent permission request with allow or deny") {
    const fs::path dir = fresh("chat-pane-permission");
    fs::create_directories(dir / "empty");
    const fs::path api = dir / "api.json";
    std::ofstream(api) << "{}\n";
    const std::string path = (dir / "side-chat.json").string();
    ChatPaneSettings s = stub_settings();
    s.open = true;
    REQUIRE(write_chat_settings(path, s));
    App a(dir / "ws");
    ChatPane pane;
    ChatPane::Options o;
    o.settings_path = path;
    o.path = (dir / "empty").string();
    ChatPane::Hooks h;
    h.start_api = [&](std::string*, std::string*) { return api.string(); };
    pane.start(o, h);
    REQUIRE(a.run(pane, [&] { return pane.state() == "idle" && a.app.session(); }));

    SideChat* chat = chat_pane_chat(pane);
    REQUIRE(chat != nullptr);
    // Nothing open yet.
    CHECK(pane.answer_permission("allow").empty());
    CHECK(pane.answer_permission("invalid").empty());

    // First turn carries the opening block; start the session cleanly first.
    chat->set_text("hello");
    chat->send();
    REQUIRE(a.run(pane, [&] { return pane.state() == "ready"; }));

    // Stub agent sends a permission request on "edit"; allow completes the turn.
    chat->set_text("edit");
    chat->send();
    REQUIRE(a.run(pane, [&] { return pane.has_item("permission", "", "open"); }));
    CHECK(pane.answer_permission("allow") == "Edit demo.blueprint.toml");
    REQUIRE(a.run(pane, [&] { return pane.state() == "ready"; }));
    CHECK_FALSE(pane.has_item("permission", "", "open"));

    // Deny also answers cleanly and completes the turn.
    chat->set_text("edit");
    chat->send();
    REQUIRE(a.run(pane, [&] { return pane.has_item("permission", "", "open"); }));
    CHECK(pane.answer_permission("deny") == "Edit demo.blueprint.toml");
    REQUIRE(a.run(pane, [&] { return pane.state() == "ready"; }));
    pane.shutdown();
}

// The pane is the session's chat control (chat_control.h): the commands of a
// second window read and act on the same conversation from the origin ui,
// and one chat event marks each frame in which an item appeared, a status
// changed or the header changed.
TEST_CASE("chat pane: the chat commands read and act on the pane's conversation, and the chat event marks its changes") {
    const fs::path dir = fresh("chat-pane-commands");
    fs::create_directories(dir / "empty");
    const fs::path api = dir / "api.json";
    std::ofstream(api) << "{}\n";
    const std::string path = (dir / "side-chat.json").string();
    REQUIRE(write_chat_settings(path, stub_settings()));   // the pane is closed
    App a(dir / "ws");
    ChatPane pane;
    ChatPane::Options o;
    o.settings_path = path;
    o.path = (dir / "empty").string();
    ChatPane::Hooks h;
    h.start_api = [&](std::string*, std::string*) { return api.string(); };
    pane.start(o, h);
    REQUIRE(a.run(pane, [&] { return a.app.session() != nullptr; }));
    caliper_builder::Session& session = *a.app.session();

    // Before the chat is made: an empty conversation, and nothing to cancel.
    caliper_builder::CommandResult r = invoke(session, "chat.get", json::object());
    REQUIRE(r.ok);
    CHECK(r.result["header"]["state"] == "none");
    CHECK(r.result["items"].empty());
    CHECK(invoke(session, "chat.cancel", json::object()).result["state"] == "none");
    CHECK(invoke(session, "chat.answer", {{"item", 1}, {"option", "allow"}}).error.code == "acp.unknown_permission");

    // A send makes the chat without opening the pane, and starts the agent;
    // the first message carries the opening context, as the pane's does.
    r = invoke(session, "chat.send", {{"text", "hello"}});
    REQUIRE(r.ok);
    CHECK(r.result["state"] == "starting");
    CHECK_FALSE(pane.open());
    CHECK(invoke(session, "chat.send", {{"text", "again"}}).error.code == "acp.turn_active");
    REQUIRE(a.run(pane, [&] { return pane.state() == "ready"; }));
    SideChat* chat = chat_pane_chat(pane);
    REQUIRE(chat != nullptr);
    // A message that is empty once trimmed is refused, with nothing added.
    const size_t items = chat->items().size();
    r = invoke(session, "chat.send", {{"text", "  "}});
    CHECK(r.error.code == "command.invalid_args");
    CHECK(r.error.where == "args.text");
    CHECK(chat->items().size() == items);

    // chat.get gives each item as the pane holds it, and after a stamp only what changed.
    r = invoke(session, "chat.get", {{"since", 0}});
    REQUIRE(r.ok);
    CHECK(r.result["stamp"] == chat->stamp());
    CHECK(r.result["header"] == chat_header_to_json(chat->header()));
    REQUIRE(r.result["items"].size() == chat->items().size());
    for (const json& got : r.result["items"]) {
        const auto it = std::find_if(chat->items().begin(), chat->items().end(),
                                     [&](const ChatItem& i) { return i.serial == got["serial"].get<std::uint64_t>(); });
        REQUIRE(it != chat->items().end());
        CHECK(got == chat_item_to_json(*it));
    }
    CHECK(invoke(session, "chat.get", {{"since", chat->stamp()}}).result["items"].empty());

    // The agent's own permission request, answered by its item's serial.
    REQUIRE(invoke(session, "chat.send", {{"text", "edit"}}).ok);
    REQUIRE(a.run(pane, [&] { return pane.has_item("permission", "", "open"); }));
    std::uint64_t serial = 0;
    for (const ChatItem& it : chat->items())
        if (it.kind == ChatItem::Kind::permission) serial = it.serial;
    r = invoke(session, "chat.answer", {{"item", serial}, {"option", "no-such-option"}});
    CHECK(r.error.code == "acp.unknown_option");
    CHECK(r.error.where == "args.option");
    r = invoke(session, "chat.answer", {{"item", serial}, {"option", "allow"}});
    REQUIRE(r.ok);
    CHECK(r.result == json{{"item", serial}, {"answer", "Allow"}});
    r = invoke(session, "chat.answer", {{"item", serial}, {"option", "allow"}});
    CHECK(r.error.code == "acp.unknown_permission");
    CHECK(r.error.message.find("Allow") != std::string::npos);
    REQUIRE(a.run(pane, [&] { return pane.state() == "ready"; }));

    // A streamed reply: its chunks add no chat event, and chat.cancel stops it.
    const auto chat_events = [&] {
        return session.events().read(0, caliper_builder::EventFilter{{caliper_builder::EventKind::chat}, {}}, 1024).events;
    };
    const auto ticks = [&] {
        const ChatItem& last = chat->items().back();
        size_t n = 0;
        if (last.kind == ChatItem::Kind::agent)
            for (size_t at = last.text.find("tick "); at != std::string::npos; at = last.text.find("tick ", at + 1)) ++n;
        return n;
    };
    REQUIRE(invoke(session, "chat.send", {{"text", "slow"}}).ok);
    REQUIRE(a.run(pane, [&] { return ticks() > 0; }));
    a.app.frame();
    pane.frame(a.app);
    const size_t events = chat_events().size(), first = ticks();
    REQUIRE(a.run(pane, [&] { return ticks() >= first + 3; }));
    CHECK(chat_events().size() == events);
    CHECK(invoke(session, "chat.cancel", json::object()).result["state"] == "cancelling");
    REQUIRE(a.run(pane, [&] { return pane.state() == "ready"; }));
    a.app.frame();
    pane.frame(a.app);
    const std::vector<caliper_builder::Event> all = chat_events();
    REQUIRE(all.size() > events);
    for (const caliper_builder::Event& e : all) {
        const json j = caliper_builder::event_json(e);
        CHECK(j["origin"] == "ui");
        CHECK(j.contains("state"));
        CHECK(j.contains("stamp"));
        CHECK_FALSE(j.contains("text"));
    }
    CHECK(all.back().fields["state"] == "ready");
    CHECK(all.back().fields["stamp"] == chat->stamp());

    // Without the pane the session has no chat control.
    pane.shutdown();
    CHECK(invoke(session, "chat.get", json::object()).error.code == "command.not_available");
}
