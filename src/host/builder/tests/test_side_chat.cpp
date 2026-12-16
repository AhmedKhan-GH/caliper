// The side chat's state machine against the stub agents, headless: a plain
// turn, a thought, a plan and streamed text, tool calls, a permission request
// allowed and denied, cancel, a stalled agent, an agent that exits in the
// middle of a turn, a wrong protocol version, an agent that needs a login,
// restart, protocol faults, the opening prompt, the mirrored command
// approvals, the handoff draft, no agent found, and the conversation as
// data: its JSON form, its change stamps and the pages of chat.get.
#include "builder/side_chat.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <thread>
#include "../../../../tests/test_wait.h"

using namespace caliper_host;
namespace acp = caliper_builder::acp;
namespace fs = std::filesystem;
using nlohmann::json;

namespace {

struct Fixture {
    fs::path root, ws, api;
    explicit Fixture(const std::string& name) {
        root = fs::path(CALIPER_BLUEPRINT_TEST_TMP) / name;
        std::error_code ec;
        fs::remove_all(root, ec);
        ws = root / "workspace";
        fs::create_directories(ws);
        root = fs::canonical(root);
        ws = fs::canonical(ws);
        api = root / "api.json";
        std::ofstream(api) << "{}\n";
    }
    // A chat with a stub as the person's custom command.
    SideChat::Options options(const std::string& agent_args = "", const char* exe = CALIPER_ACP_STUB_AGENT) const {
        SideChat::Options o;
        o.env.workspace = ws.string();
        o.env.mcp_command = CALIPER_MCP_EXE;
        o.env.api_file = api.string();
        o.env.path = (root / "empty").string();
        o.settings.custom_name = "Stub agent";
        o.settings.custom_command = std::string("'") + exe + "'" + (agent_args.empty() ? "" : " " + agent_args);
        o.settings.agent = "custom";
        o.opening_prompt = false;
        o.client.request_timeout_ms = 20000;
        o.client.cancel_timeout_ms = 2000;
        return o;
    }
};

bool pump_until(SideChat& chat, const std::function<bool()>& cond, int ms = 20000) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(caliper_test::scaled_wait(ms));
    while (std::chrono::steady_clock::now() < end) {
        chat.update();
        if (cond()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    chat.update();
    return cond();
}

bool turn_over(SideChat& chat) {
    return chat.state() == ChatState::ready && !chat.items().empty() && chat.items().back().kind == ChatItem::Kind::stop;
}

const ChatItem* find(const SideChat& chat, ChatItem::Kind kind, int turn = -1) {
    for (const ChatItem& it : chat.items())
        if (it.kind == kind && (turn < 0 || it.turn == turn)) return &it;
    return nullptr;
}

std::vector<ChatItem::Kind> kinds(const SideChat& chat, int turn) {
    std::vector<ChatItem::Kind> out;
    for (const ChatItem& it : chat.items())
        if (it.turn == turn) out.push_back(it.kind);
    return out;
}

void say(SideChat& chat, const std::string& text) {
    chat.set_text(text);
    chat.send();
}

using K = ChatItem::Kind;

}  // namespace

TEST_CASE("side chat: a plain turn starts the agent, sends the message and ends with its stop word") {
    Fixture f("chat-plain");
    SideChat chat(f.options());
    CHECK(chat.state() == ChatState::idle);
    CHECK(chat.agent_title() == "Stub agent");
    CHECK(chat.tag().empty());
    CHECK(chat.input_action() == ChatAction::send);
    say(chat, "  hi there  ");
    CHECK(chat.text().empty());
    CHECK(chat.state() == ChatState::starting);
    CHECK(chat.tag() == "STARTING");
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    CHECK(chat.turns() == 1);
    CHECK(kinds(chat, 1) == std::vector<K>{K::person, K::agent, K::stop});
    CHECK(chat.items()[0].text == "hi there");
    CHECK(chat.items()[1].text == "You said: hi there");
    CHECK(chat.items()[2].text == "DONE");
    CHECK(chat.agent_info().version == "1");
    CHECK(chat.mode() == "default");
    CHECK(chat.last_prompt() == json::array({{{"type", "text"}, {"text", "hi there"}}}));

    // The next message goes to the same session.
    say(chat, "again");
    CHECK(chat.state() == ChatState::running);
    CHECK(chat.tag() == "RUNNING");
    CHECK(chat.input_action() == ChatAction::cancel);
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    CHECK(kinds(chat, 2) == std::vector<K>{K::person, K::agent, K::stop});

    // An empty message sends nothing.
    say(chat, "   ");
    CHECK(chat.turns() == 2);
}

TEST_CASE("side chat: a thought, a plan, streamed text and a mode change") {
    Fixture f("chat-hello");
    SideChat chat(f.options());
    say(chat, "hello");
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    CHECK(kinds(chat, 1) == std::vector<K>{K::person, K::thought, K::plan, K::agent, K::stop});
    CHECK(find(chat, K::thought)->text == "Thinking about hello.");
    REQUIRE(find(chat, K::plan)->plan.size() == 2);
    CHECK(find(chat, K::plan)->plan[0].content == "Say hello");
    CHECK(find(chat, K::plan)->plan[0].status == "in_progress");
    CHECK(find(chat, K::agent)->text == "Hi, world.");   // three chunks, one message
    CHECK(chat.mode() == "plan");
    CHECK_FALSE(chat.mode_skips_permission());
}

TEST_CASE("side chat: a tool call and its permission request, allowed") {
    Fixture f("chat-allow");
    SideChat chat(f.options());
    say(chat, "edit");
    REQUIRE(pump_until(chat, [&] { return find(chat, K::permission) != nullptr; }));
    const ChatItem* tool = find(chat, K::tool);
    REQUIRE(tool);
    CHECK(tool->tool.id == "call_1");
    CHECK(tool->tool.title == "Edit demo.blueprint.toml");
    CHECK(tool->tool.status == "pending");
    CHECK(tool->command.empty());   // the agent's own tool, not a Caliper command
    const ChatItem* p = find(chat, K::permission);
    CHECK(p->answer.empty());
    CHECK(p->diff_path == "demo.blueprint.toml");
    CHECK(p->diff.find("-title = \"Old\"") != std::string::npos);
    CHECK(p->diff.find("+title = \"New\"") != std::string::npos);
    // allow_always only when the settings allow it.
    REQUIRE(p->options.size() == 2);
    CHECK(p->options[0].kind == "allow_once");
    CHECK(p->options[1].kind == "reject_once");
    CHECK(chat.state() == ChatState::running);

    chat.answer_permission(p->permission, "allow");
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    CHECK(find(chat, K::permission)->answer == "Allow");
    CHECK(find(chat, K::tool)->tool.status == "completed");
    CHECK(find(chat, K::agent)->text == "Applied the change.");
    CHECK(chat.items().back().text == "DONE");
}

TEST_CASE("side chat: a permission request denied, and allow_always offered by the setting") {
    Fixture f("chat-deny");
    SideChat::Options o = f.options();
    o.settings.allow_always = true;
    SideChat chat(o);
    say(chat, "edit");
    REQUIRE(pump_until(chat, [&] { return find(chat, K::permission) != nullptr; }));
    const ChatItem* p = find(chat, K::permission);
    REQUIRE(p->options.size() == 3);
    CHECK(p->options[1].kind == "allow_always");
    chat.answer_permission(p->permission, "no-such-option");   // ignored
    CHECK(find(chat, K::permission)->answer.empty());
    chat.answer_permission(p->permission, "reject");
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    CHECK(find(chat, K::permission)->answer == "Reject");
    CHECK(find(chat, K::tool)->tool.status == "failed");
    CHECK(find(chat, K::agent)->text == "Left the blueprint unchanged.");
    CHECK(chat.items().back().text == "DONE");
}

TEST_CASE("side chat: cancel ends the turn as stopped, and withdraws an open permission card") {
    Fixture f("chat-cancel");
    SideChat chat(f.options());
    say(chat, "slow");
    REQUIRE(pump_until(chat, [&] { return find(chat, K::agent) != nullptr; }));
    chat.cancel();
    CHECK(chat.state() == ChatState::cancelling);
    CHECK(chat.tag() == "STOPPING");
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    CHECK(chat.items().back().text == "STOPPED");

    say(chat, "edit");
    REQUIRE(pump_until(chat, [&] { return find(chat, K::permission, 2) != nullptr; }));
    chat.cancel();
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    CHECK(find(chat, K::permission, 2)->answer == "withdrawn");
    CHECK(chat.items().back().text == "STOPPED");
    CHECK(chat.header_actions().empty());
}

TEST_CASE("side chat: a stalled agent shows STALLED with Restart until it speaks again") {
    Fixture f("chat-stall");
    SideChat::Options o = f.options();
    o.client.stall_timeout_ms = 300;
    SideChat chat(o);
    say(chat, "stall");
    REQUIRE(pump_until(chat, [&] { return chat.stalled(); }));
    CHECK(chat.tag() == "STALLED");
    CHECK(chat.header_actions() == std::vector<ChatAction>{ChatAction::restart});
    CHECK(chat.input_action() == ChatAction::cancel);
    const ChatItem* n = find(chat, K::notice);
    REQUIRE(n);
    CHECK(n->text == "STALLED");
    CHECK(n->detail == "acp.stalled");
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    CHECK_FALSE(chat.stalled());
    CHECK(chat.items().back().text == "DONE");
    CHECK(chat.header_actions().empty());
}

TEST_CASE("side chat: an agent that exits in the middle of a turn, then Restart") {
    Fixture f("chat-crash");
    SideChat chat(f.options());
    say(chat, "crash");
    REQUIRE(pump_until(chat, [&] { return chat.state() == ChatState::exited; }));
    CHECK(chat.tag() == "EXITED");
    CHECK(chat.header_actions() == std::vector<ChatAction>{ChatAction::restart});
    CHECK(chat.input_action() == ChatAction::send);
    CHECK(find(chat, K::agent)->text == "About to exit.");
    CHECK(find(chat, K::stop) == nullptr);   // the exit says it, not a stop word
    const ChatItem* n = find(chat, K::notice);
    REQUIRE(n);
    CHECK(n->text == "EXITED");
    CHECK(n->detail == "exit code 3");
    CHECK(chat.error().code == "acp.agent_exited");

    // Restart: a new process and a new session; the conversation stays.
    const size_t before = chat.items().size();
    chat.restart();
    CHECK(chat.state() == ChatState::starting);
    REQUIRE(pump_until(chat, [&] { return chat.state() == ChatState::ready; }));
    CHECK(chat.items().size() == before);
    say(chat, "back");
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    CHECK(chat.items()[chat.items().size() - 2].text == "You said: back");

    // A message sent to an exited agent starts it again.
    say(chat, "crash");
    REQUIRE(pump_until(chat, [&] { return chat.state() == ChatState::exited; }));
    say(chat, "once more");
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    CHECK(chat.items()[chat.items().size() - 2].text == "You said: once more");
}

TEST_CASE("side chat: an agent of another protocol version fails with Restart") {
    Fixture f("chat-version");
    SideChat chat(f.options("--version-reply 2"));
    say(chat, "hi");
    REQUIRE(pump_until(chat, [&] { return chat.state() == ChatState::failed; }));
    CHECK(chat.error().code == "acp.version_unsupported");
    CHECK(chat.tag() == "FAILED");
    CHECK(chat.header_actions() == std::vector<ChatAction>{ChatAction::restart});
    const ChatItem* n = find(chat, K::notice);
    REQUIRE(n);
    CHECK(n->text == "FAILED");
    CHECK(n->detail == "acp.version_unsupported");
    REQUIRE_FALSE(n->lines.empty());
    CHECK(n->lines[0].find("version 2") != std::string::npos);
}

TEST_CASE("side chat: an agent that needs a login shows its own methods and never asks for a key") {
    Fixture f("chat-login");
    SideChat chat(f.options("--auth-required"));
    say(chat, "hi");
    REQUIRE(pump_until(chat, [&] { return chat.state() == ChatState::needs_login; }));
    CHECK(chat.tag() == "LOGIN");
    CHECK(chat.error().code == "acp.auth_required");
    CHECK(chat.header_actions() == std::vector<ChatAction>{ChatAction::restart});
    const ChatItem* n = find(chat, K::notice);
    REQUIRE(n);
    CHECK(n->text == "LOGIN");
    REQUIRE_FALSE(n->lines.empty());
    CHECK(n->lines[0] == "Stub login");   // the agent's own method, by its name
    // The message waits: after the person logs in, Restart sends it.
    CHECK(chat.turns() == 1);
}

TEST_CASE("side chat: protocol faults go to the diagnostics, not the conversation") {
    Fixture f("chat-faults");
    SideChat chat(f.options());
    say(chat, "malformed");
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    // One fault for each of the ten malformed messages of the stub's script
    // (stub_agent.cpp). The empty line is no fault.
    CHECK(chat.faults().size() == 10);
    CHECK(kinds(chat, 1) == std::vector<K>{K::person, K::agent, K::stop});
    CHECK(find(chat, K::agent)->text == "Still here.");
    CHECK(chat.items().back().text == "DONE");
}

TEST_CASE("side chat: the opening context goes once, before a session's first message, for the assistant") {
    Fixture f("chat-opening");
    SideChat::Options o = f.options();
    o.opening_prompt = true;
    SideChat chat(o);
    say(chat, "first");
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    REQUIRE(chat.last_prompt().size() == 2);
    CHECK(chat.last_prompt()[0] == chat_opening_block());
    CHECK(chat.last_prompt()[0]["annotations"]["audience"] == json::array({"assistant"}));
    const std::string opening = chat.last_prompt()[0]["text"].get<std::string>();
    CHECK(opening.find("do not ask for permission") != std::string::npos);
    CHECK(opening.find("caliper://docs/agents/instrument-design.md") != std::string::npos);
    CHECK(opening.find("piece.ui_lint_baked_data") != std::string::npos);
    CHECK(opening.find("max_pending = 8") != std::string::npos);
    CHECK(chat.last_prompt()[1]["text"] == "first");
    say(chat, "second");
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    CHECK(chat.last_prompt().size() == 1);
}

TEST_CASE("side chat: the Shared GPU note while a live run is attached and the agent is marked as local") {
    CHECK(chat_gpu_note(true, true) == "Shared GPU");
    CHECK(chat_gpu_note(true, false).empty());
    CHECK(chat_gpu_note(false, true).empty());
    CHECK(chat_gpu_note(false, false).empty());

    Fixture f("chat-gpu-note");
    bool live = false;
    SideChat::Hooks hooks;
    hooks.live_attached = [&live] { return live; };
    SideChat::Options o = f.options();
    // Not marked: no note, live or not.
    {
        SideChat chat(o, hooks);
        CHECK_FALSE(chat.local_model());
        live = true;
        CHECK(chat.gpu_note().empty());
        live = false;
    }
    // Marked: the note while the run is attached, and in the header's input.
    o.settings.local_model_agents = {"custom"};
    SideChat chat(o, hooks);
    CHECK(chat.local_model());
    CHECK(chat.gpu_note().empty());
    live = true;
    CHECK(chat.gpu_note() == "Shared GPU");
    CHECK(chat_pane_input(chat, {0, 0, 600, 400}).note == "Shared GPU");
    live = false;
    CHECK(chat.gpu_note().empty());
    CHECK(chat_pane_input(chat, {0, 0, 600, 400}).note.empty());
    // The mark is the chosen agent's: another agent's mark is not this one's.
    o.settings.local_model_agents = {"opencode"};
    live = true;
    {
        SideChat other(o, hooks);
        CHECK_FALSE(other.local_model());
        CHECK(other.gpu_note().empty());
    }
    // Without the app's hook there is no live run.
    o.settings.local_model_agents = {"custom"};
    SideChat alone(o);
    CHECK(alone.local_model());
    CHECK(alone.gpu_note().empty());
    // No agent chosen: nothing is marked.
    SideChat::Options none = o;
    none.settings.custom_command.clear();
    none.settings.agent.clear();
    SideChat empty(none, hooks);
    CHECK(empty.agent() == nullptr);
    CHECK_FALSE(empty.local_model());
    CHECK(empty.gpu_note().empty());
}

TEST_CASE("side chat: the Local model setting marks the chosen agent, and the settings change") {
    Fixture f("chat-local-model");
    bool live = true;
    std::vector<ChatSettings> saved;
    SideChat::Hooks hooks;
    hooks.live_attached = [&live] { return live; };
    hooks.settings_changed = [&saved](const ChatSettings& s) { saved.push_back(s); };
    SideChat::Options o = f.options();
    o.settings.local_model_agents = {"opencode"};   // another agent's mark stays
    SideChat chat(o, hooks);
    REQUIRE(chat.agent() != nullptr);
    CHECK(chat.gpu_note().empty());
    REQUIRE(chat.set_local_model(true));
    CHECK(chat.local_model());
    CHECK(chat.gpu_note() == "Shared GPU");
    REQUIRE(saved.size() == 1);
    CHECK(saved.back().local_model_agents == std::vector<std::string>{"opencode", "custom"});
    REQUIRE(chat.set_local_model(true));   // marked once
    CHECK(chat.settings().local_model_agents == std::vector<std::string>{"opencode", "custom"});
    REQUIRE(chat.set_local_model(false));
    CHECK_FALSE(chat.local_model());
    CHECK(chat.gpu_note().empty());
    CHECK(saved.back().local_model_agents == std::vector<std::string>{"opencode"});
    // No agent chosen: nothing to mark.
    SideChat::Options none = o;
    none.settings.custom_command.clear();
    none.settings.agent.clear();
    SideChat empty(none, hooks);
    CHECK_FALSE(empty.set_local_model(true));
    CHECK_FALSE(empty.local_model());
}

TEST_CASE("side chat: a pending command approval of the agent's turn is mirrored in its slot") {
    Fixture f("chat-approvals");
    std::vector<caliper_builder::PendingApproval> pending;
    SideChat::Hooks hooks;
    hooks.pending_approvals = [&pending] { return pending; };
    SideChat chat(f.options(), hooks);
    say(chat, "slow");
    REQUIRE(pump_until(chat, [&] { return chat.state() == ChatState::running; }));
    caliper_builder::PendingApproval a;
    a.approval = "ap-7";
    a.invocation.name = "panel.create";
    a.invocation.origin = caliper_builder::CommandOrigin::agent;
    caliper_builder::PendingApproval other = a;
    other.approval = "ap-8";
    other.invocation.origin = caliper_builder::CommandOrigin::mcp;   // an outside agent's: not this chat's
    pending = {a, other};
    chat.update();
    const ChatItem* slot = find(chat, K::approval);
    REQUIRE(slot);
    CHECK(slot->approval == "ap-7");
    CHECK(slot->command == "panel.create");
    CHECK(slot->answer.empty());
    int slots = 0;
    for (const ChatItem& it : chat.items()) slots += it.kind == K::approval;
    CHECK(slots == 1);
    pending.clear();   // the person decided on the approval card
    chat.update();
    CHECK(find(chat, K::approval)->answer == "decided");
    // The stub's slow turn runs on 200 sleeps of its own, which a loaded
    // runner stretches past any deadline: the turn is stopped, not waited out.
    chat.cancel();
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
}

TEST_CASE("side chat: an approval reissued for changed content keeps its row waiting on the new approval") {
    Fixture f("chat-reissued");
    std::vector<caliper_builder::PendingApproval> pending;
    std::map<std::string, std::string> reissued;   // old approval -> new, as the queue records it
    SideChat::Hooks hooks;
    hooks.pending_approvals = [&pending] { return pending; };
    hooks.reissued_as = [&reissued](const std::string& id) {
        const auto it = reissued.find(id);
        return it == reissued.end() ? std::string() : it->second;
    };
    hooks.approval_outcome = [](const std::string& id) { return id == "ap-3" ? std::string("approved") : std::string(); };
    SideChat chat(f.options(), hooks);
    say(chat, "slow");
    REQUIRE(pump_until(chat, [&] { return chat.state() == ChatState::running; }));
    caliper_builder::PendingApproval a;
    a.approval = "ap-2";
    a.invocation.name = "instrument.save";
    a.invocation.origin = caliper_builder::CommandOrigin::agent;
    pending = {a};
    chat.update();
    REQUIRE(find(chat, K::approval));
    CHECK(find(chat, K::approval)->approval == "ap-2");
    // The content changed while the card waited, and the person approved:
    // the approval is void and reissued as ap-3, which waits.
    a.approval = "ap-3";
    pending = {a};
    reissued["ap-2"] = "ap-3";
    chat.update();
    int rows = 0;
    for (const ChatItem& it : chat.items()) rows += it.kind == K::approval;
    CHECK(rows == 1);
    CHECK(find(chat, K::approval)->approval == "ap-3");
    CHECK(find(chat, K::approval)->answer.empty());
    // The person approves the new card.
    pending.clear();
    chat.update();
    CHECK(find(chat, K::approval)->answer == "approved");
    // The stub's slow turn runs on 200 sleeps of its own, which a loaded
    // runner stretches past any deadline: the turn is stopped, not waited out.
    chat.cancel();
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
}

TEST_CASE("side chat: the handoff from ⌘K is a draft the person sends, shaped for the agent") {
    WidgetChatRequest r;
    r.request = "Build a loader for the validation logs";
    r.target = WidgetTarget::for_panel("curves");
    r.conversation = {{"Use a linear y axis", "Turns off the log scale."}};
    r.diff = "--- before\n+++ after\n@@ -1 +1 @@\n-y_log = true\n+y_log = false\n";
    r.handoff = WidgetHandoff{"loader", "A loader is work for the side chat."};
    caliper_builder::ContextBundle bundle;
    bundle.blocks = json::array(
        {{{"type", "text"}, {"text", "Context for a widget request about the panel curves."}},
         {{"type", "resource"},
          {"resource", {{"uri", "caliper://context/blueprint/curves"}, {"mimeType", "text/plain"}, {"text", "<caliper-data part=\"blueprint\">x</caliper-data>"}}}},
         {{"type", "text"}, {"text", "<caliper-data part=\"source\" about=\"1\">\nrows\n</caliper-data>"}},
         {{"type", "image"}, {"mimeType", "image/png"}, {"data", "iVBORw0KGgo="}}});
    caliper_builder::blueprint::Blueprint blueprint;
    caliper_builder::blueprint::Source metrics;
    metrics.id = "metrics";
    metrics.catalog = "table:run42_metrics";
    blueprint.sources.push_back(metrics);
    caliper_builder::blueprint::Panel curves;
    curves.id = "curves";
    curves.bind["x"].bindings = {"metrics.step"};
    curves.bind["y"].bindings = {"metrics.loss", "metrics.accuracy"};
    blueprint.panels.push_back(curves);

    const ChatDraft d = chat_handoff_draft(r, bundle, &blueprint);
    CHECK(d.text == r.request);
    CHECK(d.chips == std::vector<std::string>{"context", "blueprint curves", "source 1", "render", "conversation", "preview diff", "ids"});
    REQUIRE(d.blocks.size() == 7);
    for (const json& b : d.blocks) CHECK(b["annotations"]["audience"] == json::array({"assistant"}));
    CHECK(d.blocks[4]["text"].get<std::string>().find("Turns off the log scale.") != std::string::npos);
    CHECK(d.blocks[4]["text"].get<std::string>().find("(loader): A loader is work for the side chat.") != std::string::npos);
    CHECK(d.blocks[5]["text"].get<std::string>().find("NOT APPLIED") != std::string::npos);
    CHECK(d.blocks[5]["text"].get<std::string>().find("+y_log = false") != std::string::npos);
    const std::string ids = d.blocks[6]["text"];
    CHECK(ids.find("\"panel\":\"curves\"") != std::string::npos);
    CHECK(ids.find("\"catalog\":\"table:run42_metrics\"") != std::string::npos);

    // Shaped for an agent without embedded context or images: the resource as
    // text, the render left out, the request last.
    acp::AgentInfo plain;
    std::vector<std::string> dropped;
    json blocks = chat_prompt_blocks(d.text, &d, plain, &dropped);
    REQUIRE(blocks.size() == 7);
    CHECK(blocks[1]["type"] == "text");
    CHECK(blocks[1]["text"] == "<caliper-data part=\"blueprint\">x</caliper-data>");
    CHECK(blocks[1]["annotations"]["audience"] == json::array({"assistant"}));
    for (const json& b : blocks) CHECK(b["type"] != "image");
    CHECK(dropped == std::vector<std::string>{"render"});
    CHECK(blocks.back() == json{{"type", "text"}, {"text", r.request}});
    acp::AgentInfo rich;
    rich.prompt_embedded_context = true;
    rich.prompt_image = true;
    blocks = chat_prompt_blocks(d.text, &d, rich);
    REQUIRE(blocks.size() == 8);
    CHECK(blocks[1]["type"] == "resource");
    CHECK(blocks[3]["type"] == "image");

    // In the chat: a draft in the input, sent only by the person.
    Fixture f("chat-handoff");
    SideChat chat(f.options("--embedded-context", CALIPER_CHAT_STUB_AGENT));
    chat.open_handoff(d);
    CHECK(chat.text() == r.request);
    CHECK(chat.draft().chips.size() == 7);
    for (int i = 0; i < 20; ++i) chat.update();
    CHECK(chat.turns() == 0);
    CHECK(chat.items().empty());
    CHECK(chat.state() == ChatState::idle);
    chat.send();
    CHECK(chat.draft().empty());
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    const ChatItem* p = find(chat, K::person);
    REQUIRE(p);
    CHECK(p->text == r.request);
    CHECK(p->chips.size() == 7);
    // The stub declared embedded context and no images.
    const json& sent = chat.last_prompt();
    REQUIRE(sent.size() == 7);
    CHECK(sent[1]["type"] == "resource");
    CHECK(sent.back()["text"] == r.request);
    CHECK(find(chat, K::agent)->text == "You said: " + r.request);

    // Clear drops the draft's blocks.
    chat.open_handoff(d);
    chat.clear_draft();
    CHECK(chat.draft().blocks.empty());
}

TEST_CASE("side chat: no agent found, then a custom command") {
    Fixture f("chat-none");
    SideChat::Options o = f.options();
    o.settings.custom_command.clear();
    o.settings.agent.clear();
    SideChat chat(o);
    CHECK(chat.state() == ChatState::no_agent);
    CHECK(chat.tag() == "NO AGENT");
    CHECK(chat.agent() == nullptr);
    REQUIRE(chat.agents().size() == 4);
    for (const ChatAgent& a : chat.agents()) CHECK_FALSE(a.found);
    CHECK_FALSE(chat.choose_agent("claude"));
    say(chat, "hi");
    CHECK(chat.items().empty());

    ChatSettings saved;
    SideChat::Hooks hooks;
    hooks.settings_changed = [&saved](const ChatSettings& s) { saved = s; };
    SideChat chat2(o, hooks);
    CHECK(chat2.set_custom_agent("Stub agent", "say 'unclosed").code == "acp.bad_command");
    CHECK(chat2.set_custom_agent("Stub agent", "/no/such/agent").code == "chat.no_agent");
    CHECK(chat2.state() == ChatState::no_agent);
    REQUIRE(chat2.set_custom_agent("Stub agent", std::string("'") + CALIPER_ACP_STUB_AGENT + "'").ok());
    CHECK(chat2.state() == ChatState::idle);
    CHECK(saved.agent == "custom");
    CHECK(saved.custom_name == "Stub agent");
    say(chat2, "hi");
    REQUIRE(pump_until(chat2, [&] { return turn_over(chat2); }));
    CHECK(chat2.items()[1].text == "You said: hi");
}

TEST_CASE("side chat: the stop words and the tool status words") {
    CHECK(chat_stop_word("end_turn", {}) == "DONE");
    CHECK(chat_stop_word("cancelled", {}) == "STOPPED");
    CHECK(chat_stop_word("cancelled", {"acp.cancel_unanswered", "x"}) == "STOPPED");
    CHECK(chat_stop_word("refusal", {}) == "DECLINED");
    CHECK(chat_stop_word("max_tokens", {}) == "LIMIT");
    CHECK(chat_stop_word("max_turn_requests", {}) == "LIMIT");
    CHECK(chat_stop_word("", {"acp.prompt_failed", "x"}) == "FAILED");
    CHECK(chat_tool_status_word("pending") == "pending");
    CHECK(chat_tool_status_word("in_progress") == "running");
    CHECK(chat_tool_status_word("completed") == "done");
    CHECK(chat_tool_status_word("failed") == "failed");
    CHECK(chat_tool_status_word("cancelled") == "stopped");
    CHECK(std::string(chat_action_label(ChatAction::custom)) == "Custom command");
    CHECK(std::string(chat_action_label(ChatAction::send)) == "Send");
    CHECK(std::string(chat_action_key(ChatAction::send)) == "Enter");
    CHECK(std::string(chat_action_key(ChatAction::cancel)).empty());
}

TEST_CASE("side chat: the compact diff of a blueprint file's edit, as the cards show it") {
    const std::string before = R"(caliper_blueprint = 4
[[source]]
id = "metrics"
catalog = "table:run42_metrics"
[[panel]]
id = "curves"
primitive = "series"
title = "Loss"
bind = { x = "metrics.step", y = ["metrics.loss"] }
options = { y_log = true }
)";
    std::string after = before;
    after.replace(after.find("y_log = true"), 12, "y_log = false");
    after += R"([[panel]]
id = "lr"
primitive = "series"
title = "Learning rate"
bind = { x = "metrics.step", y = ["metrics.lr"] }
)";
    const std::vector<WidgetDiffLine> d = chat_compact_diff("/w/instruments/d/d.blueprint.toml", before, after);
    REQUIRE(d.size() >= 4);
    CHECK(d[0].key == "primitive");
    CHECK(d[0].after == "\"series\"");
    CHECK(d[1].key == "title");
    CHECK(d[1].after == "\"Learning rate\"");
    bool y_log = false;
    for (const WidgetDiffLine& l : d)
        if (l.key.find("y_log") != std::string::npos) {
            y_log = true;
            CHECK(l.before == "true");
            CHECK(l.after == "false");
        }
    CHECK(y_log);
    for (const WidgetDiffLine& l : d) CHECK(l.key != "panel lr");   // the new panel's keys, not one line
    // Not a blueprint file, or not a blueprint: no compact diff, the card shows the unified diff.
    CHECK(chat_compact_diff("/w/loader.py", before, after).empty());
    CHECK(chat_compact_diff("/w/x.blueprint.toml", "title = \"Old\"\n", "title = \"New\"\n").empty());
}

namespace {

ChatItem call(const std::string& id, const std::string& command, const std::string& status) {
    ChatItem it;
    it.kind = ChatItem::Kind::tool;
    it.tool.id = id;
    it.tool.title = "mcp__caliper__" + caliper_builder::command_tool_name(command);
    it.tool.status = status;
    it.command = command;
    return it;
}

ChatItem approval(const std::string& id, const std::string& command, const std::string& answer) {
    ChatItem it;
    it.kind = ChatItem::Kind::approval;
    it.approval = id;
    it.command = command;
    it.answer = answer;
    return it;
}

ChatItem said(const std::string& text) {
    ChatItem it;
    it.kind = ChatItem::Kind::agent;
    it.text = text;
    return it;
}

}  // namespace

TEST_CASE("side chat rows: a run of one command folds into one group with its approvals") {
    std::vector<ChatItem> items;
    for (int i = 0; i < 7; ++i) {
        items.push_back(call("s" + std::to_string(i), "source.add", "completed"));
        items.push_back(approval("ap-" + std::to_string(i), "source.add", "approved"));
    }
    items.push_back(said("Opened it."));
    const std::vector<ChatRow> rows = chat_rows(items);
    REQUIRE(rows.size() == 2);
    const ChatRow& g = rows[0];
    CHECK(g.kind == ChatRow::Kind::group);
    CHECK(g.command == "source.add");
    CHECK(g.caliper);
    CHECK(g.count == 7);
    CHECK(g.members.size() == 14);   // the calls and their decided approvals
    CHECK(g.approvals == "approved");
    CHECK(g.status == "done");
    CHECK(chat_group_summary(g) == "approved \xC2\xB7 done");
    CHECK_FALSE(g.alert);
    CHECK_FALSE(g.expanded);   // closed until the person opens it
    CHECK(rows[1].kind == ChatRow::Kind::item);
    CHECK(rows[1].item == 14);
    // The person opens it.
    CHECK(chat_rows(items, {{g.key, true}})[0].expanded);
    // A lone call without approvals stays a plain row.
    const std::vector<ChatItem> one = {call("x", "blueprint.get", "completed")};
    REQUIRE(chat_rows(one).size() == 1);
    CHECK(chat_rows(one)[0].kind == ChatRow::Kind::item);
    // A lone call with its approval is a group of one.
    const std::vector<ChatItem> approved = {call("p", "panel.create", "completed"), approval("ap-9", "panel.create", "approved")};
    REQUIRE(chat_rows(approved).size() == 1);
    CHECK(chat_rows(approved)[0].count == 1);
    CHECK(chat_group_summary(chat_rows(approved)[0]) == "approved \xC2\xB7 done");

    // Real agent tool titles fold their decided approvals the same way.
    for (const char* title : {"caliper: panel_create", "mcp.caliper.panel_create", "Run mcp_caliper_panel_create"}) {
        ChatItem t;
        t.kind = ChatItem::Kind::tool;
        t.tool.id = "t1";
        t.tool.title = title;
        t.tool.status = "completed";
        t.command = caliper_command_of(t.tool);
        REQUIRE_MESSAGE(t.command == "panel.create", title);
        const std::vector<ChatRow> folded = chat_rows({t, approval("ap-1", "panel.create", "approved")});
        REQUIRE_MESSAGE(folded.size() == 1, title);
        CHECK(folded[0].kind == ChatRow::Kind::group);
        CHECK(folded[0].command == "panel.create");
        CHECK(chat_group_summary(folded[0]) == "approved \xC2\xB7 done");
    }
}

TEST_CASE("side chat rows: a run is broken by another command, and by the agent's text") {
    const std::vector<ChatItem> items = {call("a", "source.add", "completed"), call("b", "source.add", "completed"),
                                         call("c", "panel.create", "completed"), call("d", "source.add", "completed"),
                                         said("And one more."), call("e", "source.add", "completed"),
                                         call("f", "source.add", "completed")};
    const std::vector<ChatRow> rows = chat_rows(items);
    REQUIRE(rows.size() == 5);
    CHECK(rows[0].kind == ChatRow::Kind::group);
    CHECK(rows[0].count == 2);
    CHECK(rows[0].approvals.empty());
    CHECK(chat_group_summary(rows[0]) == "done");
    CHECK(rows[1].kind == ChatRow::Kind::item);   // panel.create alone
    CHECK(rows[1].item == 2);
    CHECK(rows[2].kind == ChatRow::Kind::item);   // source.add alone again
    CHECK(rows[2].item == 3);
    CHECK(rows[3].kind == ChatRow::Kind::item);   // the text
    CHECK(rows[4].kind == ChatRow::Kind::group);
    CHECK(rows[4].count == 2);
    CHECK(rows[4].members == std::vector<size_t>{5, 6});
}

TEST_CASE("side chat rows: a waiting approval shows on its own after its group until it is decided") {
    std::vector<ChatItem> items = {call("a", "source.add", "completed"), approval("ap-1", "source.add", "approved"),
                                   call("b", "source.add", "in_progress"), approval("ap-2", "source.add", "")};
    std::vector<ChatRow> rows = chat_rows(items);
    REQUIRE(rows.size() == 2);
    CHECK(rows[0].kind == ChatRow::Kind::group);
    CHECK(rows[0].count == 2);
    CHECK(rows[0].status == "running");
    CHECK(rows[0].mark == "in_progress");
    CHECK(rows[0].members == std::vector<size_t>{0, 1, 2});
    CHECK(rows[1].kind == ChatRow::Kind::waiting_approval);
    CHECK(rows[1].item == 3);
    // Decided: it folds into the group.
    items[3].answer = "approved";
    items[2].tool.status = "completed";
    rows = chat_rows(items);
    REQUIRE(rows.size() == 1);
    CHECK(rows[0].members.size() == 4);
    CHECK(chat_group_summary(rows[0]) == "approved \xC2\xB7 done");
}

TEST_CASE("side chat rows: a denied approval or a failed call makes the group an alert, open by default") {
    const std::vector<ChatItem> items = {call("a", "source.add", "completed"), approval("ap-1", "source.add", "approved"),
                                         call("b", "source.add", "failed"), approval("ap-2", "source.add", "denied")};
    const std::vector<ChatRow> rows = chat_rows(items);
    REQUIRE(rows.size() == 1);
    CHECK(rows[0].alert);
    CHECK(rows[0].expanded);
    CHECK(rows[0].status == "failed");
    CHECK(rows[0].approvals == "1 denied \xC2\xB7 1 approved");
    CHECK(chat_group_summary(rows[0]) == "1 denied \xC2\xB7 1 approved \xC2\xB7 failed");
    // The person may close it.
    CHECK_FALSE(chat_rows(items, {{rows[0].key, false}})[0].expanded);
    // A call that failed without an approval is an alert too.
    const std::vector<ChatItem> failed = {call("a", "layout.set", "completed"), call("b", "layout.set", "failed")};
    CHECK(chat_rows(failed)[0].alert);
    CHECK(chat_rows(failed)[0].expanded);
}

// caliper-agent as the person's custom agent, on the Ollama preset with a
// context too small for the general role's tools: the sidecar sends nothing
// and ends the turn with a message, which the chat must show as the agent's
// text, followed by the turn's stop word. No model server answers on the port
// it names, and CALIPER_AGENT_OFFLINE keeps it on this machine.
TEST_CASE("side chat: caliper-agent's turn that does not fit its context ends with its message in the conversation") {
    const std::string python = CALIPER_BUILDER_TEST_PYTHON;
    if (python.empty()) {
        MESSAGE("skipped: CALIPER_BUILDER_TEST_PYTHON names no interpreter with caliper-agent's dependencies");
        return;
    }
    Fixture f("chat-agent-context");
    SideChat::Options o = f.options();
    o.settings.custom_name = "Caliper agent";
    o.settings.custom_command = "/usr/bin/env 'PYTHONPATH=" + std::string(CALIPER_AGENT_SOURCE) +
                                "' PYTHONDONTWRITEBYTECODE=1 CALIPER_AGENT_OFFLINE=1 '" + python +
                                "' -P -m caliper.agent --preset ollama --base-url http://127.0.0.1:9/v1 --model m "
                                "--context-length 4096";
    SideChat chat(o);
    say(chat, "Plot attention entropy per layer while it trains");
    REQUIRE_MESSAGE(pump_until(chat, [&] { return turn_over(chat) || chat.state() == ChatState::exited ||
                                                  chat.state() == ChatState::failed; }, 60000),
                    chat.error().code << " " << chat.error().message);
    CHECK(chat.agent_info().name == "caliper-agent");
    const ChatItem* text = find(chat, K::agent, 1);
    REQUIRE(text);
    CHECK(text->text.find("no longer fits the model's context of 4,096 tokens") != std::string::npos);
    CHECK(text->text.find("--context-length") != std::string::npos);
    // A turn cut short reads as a limit, not as done: the sidecar ends it with
    // the stop reason max_tokens.
    const ChatItem* stop = find(chat, K::stop, 1);
    REQUIRE(stop);
    CHECK(stop->text == "LIMIT");
}

// The chat renders an agent's Markdown (chat_markdown.h) as display only: the
// conversation keeps the text as the agent sent it, marks and all.
TEST_CASE("side chat: the agent's text is kept as it was sent, Markdown and all") {
    Fixture f("chat-markdown-kept");
    SideChat chat(f.options());
    say(chat, "**Blueprint** `attention-entropy` and [a link](https://example.org)");
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    const ChatItem* reply = find(chat, K::agent, 1);
    REQUIRE(reply);
    CHECK(reply->text == "You said: **Blueprint** `attention-entropy` and [a link](https://example.org)");
    CHECK(chat_markdown_plain(reply->text) == "You said: Blueprint attention-entropy and a link");
}

TEST_CASE("side chat: first-run local Ollama offer stays opt-in until accepted, then persists") {
    Fixture f("chat-ollama-offer");
    SideChat::Options o = f.options();
    o.settings = {};
    o.env.path = (f.root / "empty").string();
    fs::create_directories(f.root / "empty");
    ChatAgent offer;
    offer.id = "ollama";
    offer.title = "Ollama";
    offer.argv = {CALIPER_ACP_STUB_AGENT};
    offer.local = true;
    offer.found = true;
    o.ollama_offer = offer;
    int saved_calls = 0, used_calls = 0;
    ChatSettings saved;
    bool live = true;
    SideChat::Hooks h;
    h.settings_changed = [&](const ChatSettings& s) {
        ++saved_calls;
        saved = s;
    };
    h.use_ollama = [&] { ++used_calls; };
    h.live_attached = [&] { return live; };

    // On first run, the offer does not auto-select; the chat stays in NO AGENT.
    SideChat chat(o, h);
    CHECK(chat.state() == ChatState::no_agent);
    CHECK(chat.has_ollama_offer());
    CHECK(saved_calls == 0);
    CHECK(used_calls == 0);

    // Accepting selects Ollama, marks it local (Shared GPU), and notifies hooks.
    REQUIRE(chat.use_ollama());
    CHECK(chat.state() == ChatState::idle);
    CHECK(chat.agent_title() == "Ollama");
    CHECK_FALSE(chat.has_ollama_offer());
    CHECK(chat.local_model());
    CHECK(chat.gpu_note() == "Shared GPU");
    CHECK(saved_calls == 1);
    CHECK(saved.agent == "ollama");
    CHECK(saved.local_model_agents == std::vector<std::string>{"ollama"});
    CHECK(used_calls == 1);

    // On restart with agent == "ollama" saved, it opens ready in idle.
    SideChat::Options o2 = o;
    o2.settings = saved;
    SideChat restarted(o2, h);
    CHECK(restarted.state() == ChatState::idle);
    CHECK(restarted.agent_title() == "Ollama");
    CHECK(restarted.local_model());
    CHECK_FALSE(restarted.has_ollama_offer());
}

// The conversation as data (chat_conversation.h), which chat.get gives a
// second window: what the pane holds survives its JSON form, and each change
// of an item takes the conversation's next stamp.
TEST_CASE("side chat data: the conversation round-trips through chat.get's JSON form") {
    Fixture f("chat-data");
    SideChat chat(f.options());
    CHECK(chat.stamp() == 0);
    say(chat, "hello");
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    say(chat, "edit");
    REQUIRE(pump_until(chat, [&] { return find(chat, K::permission, 2) != nullptr; }));
    chat.note("API", "Caliper API started on 127.0.0.1:1 for this chat");
    // Every item carries the stamp of its last change; the newest is the conversation's.
    std::uint64_t newest = 0;
    for (const ChatItem& it : chat.items()) {
        CHECK(it.stamp > 0);
        newest = std::max(newest, it.stamp);
    }
    CHECK(newest == chat.stamp());

    const ChatSnapshot snapshot{chat.header(), chat.stamp(), chat.items(), 9};
    const json j = chat_snapshot_to_json(snapshot);
    ChatSnapshot back;
    std::string why;
    REQUIRE_MESSAGE(chat_snapshot_from_json(j, &back, &why), why);
    CHECK(chat_snapshot_to_json(back) == j);
    CHECK(back.trim_stamp == 9);
    CHECK(back.header.state == "running");
    CHECK(back.header.agent == "Stub agent");
    CHECK(back.header.agent_mode == "plan");
    CHECK(back.header.tag == "RUNNING");
    REQUIRE(back.items.size() == chat.items().size());
    for (size_t i = 0; i < back.items.size(); ++i) {
        const ChatItem& a = chat.items()[i];
        const ChatItem& b = back.items[i];
        CHECK(b.serial == a.serial);
        CHECK(b.kind == a.kind);
        CHECK(b.text == a.text);
        CHECK(b.command == a.command);
        CHECK(b.tool.title == a.tool.title);
        CHECK(b.tool.id == a.tool.id);
        CHECK(b.diff == a.diff);
        CHECK(b.diff_path == a.diff_path);
        CHECK(b.compact.size() == a.compact.size());
        CHECK(b.plan.size() == a.plan.size());
        CHECK(b.lines == a.lines);
    }
    const ChatItem* p = nullptr;
    for (const ChatItem& it : back.items)
        if (it.kind == K::permission) p = &it;
    REQUIRE(p);
    REQUIRE(p->options.size() == 2);
    CHECK(p->options[0].id == "allow");
    CHECK(p->options[0].name == "Allow");
    CHECK(p->options[0].kind == "allow_once");
    CHECK(p->answer.empty());   // open
    // What only the agent's client needs stays out of the data.
    CHECK(p->permission == 0);

    // A value of the wrong form is refused with the reason.
    json bad = j;
    bad["items"][0]["kind"] = "hover";
    CHECK_FALSE(chat_snapshot_from_json(bad, &back, &why));
    CHECK(why == "an item has no known kind");
    bad = j;
    bad["items"][0].erase("serial");
    CHECK_FALSE(chat_snapshot_from_json(bad, &back, &why));
    CHECK(why == "serial is missing");
}

TEST_CASE("side chat data: a text that grows takes stamps, but only a new item, a status or the state marks the event") {
    Fixture f("chat-stamps");
    SideChat chat(f.options());
    say(chat, "slow");
    REQUIRE(pump_until(chat, [&] { return find(chat, K::agent, 1) != nullptr; }));
    const auto ticks = [&] {
        const ChatItem* a = find(chat, K::agent, 1);
        size_t n = 0;
        for (size_t at = a->text.find("tick "); at != std::string::npos; at = a->text.find("tick ", at + 1)) ++n;
        return n;
    };
    const std::uint64_t event_stamp = chat.event_stamp(), stamp = chat.stamp();
    const size_t items = chat.items().size(), first = ticks();
    // Three more chunks of the same message: three more stamps for that item,
    // the newest of the conversation, and no change that the event reports.
    REQUIRE(pump_until(chat, [&] { return ticks() >= first + 3; }));
    CHECK(chat.items().size() == items);
    CHECK(chat.stamp() >= stamp + 3);
    CHECK(find(chat, K::agent, 1)->stamp == chat.stamp());
    CHECK(chat.event_stamp() == event_stamp);
    // The cancel ends the turn with a stop word: a new item, which the event reports.
    CHECK(chat.cancel() == ChatState::cancelling);
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    CHECK(chat.event_stamp() > event_stamp);
    CHECK(chat.event_stamp() >= chat.items().back().stamp);
}

TEST_CASE("side chat data: a change of the header alone takes a stamp that the event reports") {
    Fixture f("chat-header-stamp");
    bool live = false;
    SideChat::Hooks h;
    h.live_attached = [&] { return live; };
    SideChat chat(f.options(), h);
    REQUIRE(chat.set_local_model(true));
    chat.update();
    const std::uint64_t stamp = chat.stamp();
    const size_t items = chat.items().size();
    CHECK(chat.header().note.empty());
    // A live run attaches: the GPU note appears in the header, and no item changes.
    live = true;
    chat.update();
    CHECK(chat.header().note == "Shared GPU");
    CHECK(chat.items().size() == items);
    CHECK(chat.stamp() == stamp + 1);
    CHECK(chat.event_stamp() == chat.stamp());
    // A reader of the old stamp gets the new header and no item.
    const json page = chat_page(chat.header(), chat.items(), chat.stamp(), chat.trim_stamp(), stamp, std::size_t(1) << 20);
    CHECK(page["header"]["note"] == "Shared GPU");
    CHECK(page["stamp"] == chat.stamp());
    CHECK(page["items"].empty());
    CHECK(page["reset"] == false);
    // Nothing changed: no new stamp.
    chat.update();
    CHECK(chat.stamp() == stamp + 1);
}

TEST_CASE("side chat data: a state's name in the header reads back as the state, and none as idle") {
    for (ChatState s : {ChatState::no_agent, ChatState::idle, ChatState::starting, ChatState::ready, ChatState::running,
                        ChatState::cancelling, ChatState::needs_login, ChatState::exited, ChatState::failed}) {
        ChatState back = s == ChatState::idle ? ChatState::failed : ChatState::idle;
        REQUIRE(chat_state_from_name(chat_state_name(s), &back));
        CHECK(back == s);
    }
    // Before the chat is made: a window may send, as chat.send makes the chat.
    ChatState none = ChatState::no_agent;
    REQUIRE(chat_state_from_name(ChatHeader{}.state, &none));
    CHECK(none == ChatState::idle);
    ChatState other = ChatState::ready;
    CHECK_FALSE(chat_state_from_name("stopped", &other));
    CHECK(other == ChatState::ready);
}

TEST_CASE("side chat data: a page of chat.get holds what changed after a stamp, and a trim resets the reader") {
    Fixture f("chat-page");
    SideChat chat(f.options());
    for (int i = 0; i < 5; ++i) chat.note("API", "line " + std::to_string(i));
    const json all = chat_page(chat.header(), chat.items(), chat.stamp(), chat.trim_stamp(), 0, std::size_t(1) << 20);
    CHECK(all["header"]["state"] == "idle");
    CHECK(all["stamp"] == chat.stamp());
    CHECK(all["items"].size() == 5);
    CHECK(all["more"] == false);
    CHECK(all["reset"] == false);
    CHECK(all["trim_stamp"] == 0);
    // After the third item's stamp: the last two, oldest change first.
    const std::uint64_t third = chat.items()[2].stamp;
    const json later = chat_page(chat.header(), chat.items(), chat.stamp(), chat.trim_stamp(), third, std::size_t(1) << 20);
    REQUIRE(later["items"].size() == 2);
    CHECK(later["items"][0]["serial"] == chat.items()[3].serial);
    CHECK(later["items"][1] == chat_item_to_json(chat.items()[4]));
    // A bound below one item's JSON still gives one item a page, with more.
    const json one = chat_page(chat.header(), chat.items(), chat.stamp(), chat.trim_stamp(), 0, 1);
    CHECK(one["items"].size() == 1);
    CHECK(one["more"] == true);
    // A stamp newer than the conversation's comes from another conversation,
    // such as one before a new chat counted from 0 again: every item, with reset.
    const json other = chat_page(chat.header(), chat.items(), chat.stamp(), chat.trim_stamp(), chat.stamp() + 7,
                                 std::size_t(1) << 20);
    CHECK(other["reset"] == true);
    CHECK(other["items"].size() == 5);

    // The conversation drops its oldest items at its limit (kMaxItems,
    // side_chat.cpp; registry/limits.toml side_chat_items_ring): a reader
    // from before the drop starts again with reset, and its pages, each a
    // tenth of the conversation's JSON, end with every item of it once.
    const std::uint64_t before = chat.stamp();
    for (int i = 0; i < 4000; ++i) chat.note("API", "more");
    REQUIRE(chat.trim_stamp() > before);
    std::size_t bytes = 0;
    for (const ChatItem& it : chat.items()) bytes += chat_item_to_json(it).dump().size() + 1;
    const std::size_t tenth = bytes / 10;
    std::set<std::uint64_t> seen;
    std::uint64_t since = before;
    bool first = true;
    size_t pages = 0;
    for (size_t page = 0; page <= chat.items().size(); ++page) {
        ++pages;
        const json r = chat_page(chat.header(), chat.items(), chat.stamp(), chat.trim_stamp(), since, tenth);
        CHECK(r["reset"] == first);
        CHECK(r["trim_stamp"] == chat.trim_stamp());
        first = false;
        for (const json& it : r["items"]) CHECK(seen.insert(it["serial"].get<std::uint64_t>()).second);
        if (!r["more"].get<bool>()) break;
        since = r["items"].back()["stamp"].get<std::uint64_t>();
    }
    CHECK(seen.size() == chat.items().size());
    CHECK(pages > 1);
    CHECK(pages <= 11);   // ten tenths, and a last item that may not fit in them
    CHECK(chat_page(chat.header(), chat.items(), chat.stamp(), chat.trim_stamp(), chat.stamp(), 1)["items"].empty());
}

TEST_CASE("side chat: the results of send, send_message, cancel and the answer of a permission request") {
    Fixture f("chat-results");
    // No agent: refused, and nothing is added.
    {
        SideChat::Options none = f.options();
        none.settings.custom_command.clear();
        none.settings.agent.clear();
        SideChat lone(none);
        REQUIRE(lone.state() == ChatState::no_agent);
        CHECK(lone.send_message("hi").code == "chat.no_agent");
        CHECK(lone.items().empty());
    }
    SideChat chat(f.options());
    // Nothing to send.
    CHECK(chat.send_message("   ").code == "command.invalid_args");
    chat.set_text("   ");
    CHECK(chat.send().code == "command.invalid_args");
    CHECK(chat.items().empty());
    // No turn: cancel changes nothing.
    CHECK(chat.cancel() == ChatState::idle);

    // A message from another window leaves the input's text alone.
    chat.set_text("a draft of the person's");
    REQUIRE(chat.send_message("hello").ok());
    CHECK(chat.text() == "a draft of the person's");
    CHECK(chat.state() == ChatState::starting);
    // One message waits for the start; a second is refused, and nothing is added.
    const size_t items = chat.items().size();
    CHECK(chat.send_message("again").code == "acp.turn_active");
    CHECK(chat.send().code == "acp.turn_active");
    CHECK(chat.items().size() == items);
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    CHECK(find(chat, K::person, 1)->text == "hello");

    REQUIRE(chat.send_message("edit").ok());
    CHECK(chat.send_message("again").code == "acp.turn_active");   // one turn at a time
    REQUIRE(pump_until(chat, [&] { return find(chat, K::permission, 2) != nullptr; }));
    const std::uint64_t serial = find(chat, K::permission, 2)->serial;
    CHECK(chat.answer_item(find(chat, K::person, 2)->serial, "allow").code == "acp.unknown_permission");
    CHECK(chat.answer_item(serial, "no-such-option").code == "acp.unknown_option");
    std::string answer;
    REQUIRE(chat.answer_item(serial, "allow", &answer).ok());
    CHECK(answer == "Allow");
    // The double answer: the request is closed, and the message says how.
    const caliper_builder::Error again = chat.answer_item(serial, "reject");
    CHECK(again.code == "acp.unknown_permission");
    CHECK(again.message.find("Allow") != std::string::npos);
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));

    // After a cancel the agent withdraws the request before its row says so:
    // the answer in that gap is refused as withdrawn, and the row follows.
    REQUIRE(chat.send_message("edit").ok());
    REQUIRE(pump_until(chat, [&] { return find(chat, K::permission, 3) != nullptr; }));
    const std::uint64_t open = find(chat, K::permission, 3)->serial;
    CHECK(chat.cancel() == ChatState::cancelling);
    const caliper_builder::Error gap = chat.answer_item(open, "allow");
    CHECK(gap.code == "acp.unknown_permission");
    CHECK(gap.message.find("withdrawn") != std::string::npos);
    REQUIRE(pump_until(chat, [&] { return turn_over(chat); }));
    CHECK(find(chat, K::permission, 3)->answer == "withdrawn");
    CHECK(chat.answer_item(open, "allow").message.find("withdrawn") != std::string::npos);
}
