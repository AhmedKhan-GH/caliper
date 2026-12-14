// chat_pane.cpp: the side chat in the app (chat_pane.h).
#include "builder/chat_pane.h"

#include "builder/app_session.h"

#if CALIPER_WITH_BUILDER
#include "../../caliper_codes.gen.h"
#include "blueprint_runtime/blueprint_runtime.h"
#include "names_gen.h"
#include "ui/sternbild_theme.h"
#include "ui/work_area.h"

#include <caliper_builder/session/chat_control.h>
#include <caliper_builder/session/event.h>
#include <caliper_builder/session/session.h>

#include <nlohmann/json.hpp>

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#endif

namespace caliper_host {

#if CALIPER_WITH_BUILDER

namespace {

namespace fs = std::filesystem;
using nlohmann::json;

#ifdef __APPLE__
const char* const kToggleKey = "\xe2\x8c\x98L";   // ⌘L
#else
const char* const kToggleKey = "Ctrl L";
#endif

}  // namespace

bool read_chat_settings(const std::string& path, ChatPaneSettings* out, std::string* why) {
    *out = ChatPaneSettings{};
    std::error_code ec;
    if (path.empty() || !fs::is_regular_file(path, ec)) return true;
    std::ifstream in(path, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    const json j = json::parse(ss.str(), nullptr, false);
    if (!j.is_object()) {
        if (why) *why = "the file is not a JSON object";
        return false;
    }
    auto str = [&j](const char* k, const std::string& d) {
        const auto it = j.find(k);
        return it != j.end() && it->is_string() ? it->get<std::string>() : d;
    };
    auto flag = [&j](const char* k) {
        const auto it = j.find(k);
        return it != j.end() && it->is_boolean() && it->get<bool>();
    };
    out->chat.agent = str("agent", "");
    out->chat.custom_name = str("custom_name", out->chat.custom_name);
    out->chat.custom_command = str("custom_command", "");
    out->chat.allow_always = flag("allow_always");
    // The agents marked as running on a local model: their ids, once each.
    if (const auto it = j.find("local_model_agents"); it != j.end() && it->is_array()) {
        std::vector<std::string>& marked = out->chat.local_model_agents;
        for (const json& v : *it) {
            if (!v.is_string() || marked.size() >= 64) continue;
            const std::string& id = v.get_ref<const std::string&>();
            if (!id.empty() && id.size() <= 64 && std::find(marked.begin(), marked.end(), id) == marked.end())
                marked.push_back(id);
        }
    }
    out->open = flag("open");
    return true;
}

bool write_chat_settings(const std::string& path, const ChatPaneSettings& s, std::string* why) {
    if (path.empty()) return true;
    const json j = {{"agent", s.chat.agent},
                    {"custom_name", s.chat.custom_name},
                    {"custom_command", s.chat.custom_command},
                    {"allow_always", s.chat.allow_always},
                    {"local_model_agents", s.chat.local_model_agents},
                    {"open", s.open}};
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out << j.dump(2) << "\n";
        if (!out) {
            if (why) *why = "cannot write " + tmp;
            return false;
        }
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        if (why) *why = "cannot replace " + path + ": " + ec.message();
        return false;
    }
    return true;
}

// The pane is the session's chat control (chat_control.h): the commands
// chat.get, chat.send, chat.cancel and chat.answer reach the conversation
// through it, on the frame thread.
struct ChatPane::Impl final : caliper_builder::ChatControl {
    Options options;
    Hooks hooks;
    ChatPaneSettings settings;
    bool started = false;
    std::unique_ptr<SideChat> chat;
    std::vector<caliper_builder::PendingApproval> pending;   // as read while the registry was free
    std::optional<ChatDraft> draft;   // a handoff that came before the chat was made
    caliper_builder::Session* session = nullptr;   // the app's, as of the last frame
    // The permissions file's notice as of its change serial, which no two
    // sessions share (Session::permission_change_serial()).
    std::uint64_t notice_serial = 0;
    std::shared_ptr<const ChatNoticeLines> notice;
    AppSession* app = nullptr;                      // the app's session, as of the last frame
    caliper_builder::Session* control_of = nullptr; // the session this pane is the chat control of
    // What the last chat event said: the chat's state and its event stamp.
    std::string event_state = "none";
    std::uint64_t event_stamp = 0;
    bool busy = false;        // a long command holds the session's registry this frame
    std::string agent_file;   // the API file of the agent's session, with its own agent token
    std::string ollama_url, ollama_model;   // last local Ollama offer passed to SideChat

    std::optional<ChatAgent> current_ollama_agent() const {
        if (!hooks.ollama_offer) return std::nullopt;
        const std::optional<OllamaOffer> offer = hooks.ollama_offer();
        if (!offer || offer->base_url.empty() || offer->model.empty()) return std::nullopt;
        ChatAgent a = ollama_chat_agent(options.python, options.source, options.cache_dir, offer->base_url, offer->model);
        return a.found ? std::optional<ChatAgent>(std::move(a)) : std::nullopt;
    }

    void sync_ollama_offer() {
        if (!chat || !hooks.ollama_offer) return;
        const std::optional<OllamaOffer> offer = hooks.ollama_offer();
        const std::string url = offer ? offer->base_url : std::string();
        const std::string model = offer ? offer->model : std::string();
        if (url == ollama_url && model == ollama_model) return;
        ollama_url = url;
        ollama_model = model;
        chat->set_ollama_offer(current_ollama_agent());
    }

    // The agent's session ends with its token: the rules of this session go
    // with it (Session::end_chat_session()); the saved mode stays.
    void end_agent_file() {
        if (!agent_file.empty() && hooks.end_api_file) hooks.end_api_file(agent_file);
        if (!agent_file.empty() && session) session->end_chat_session();
        agent_file.clear();
    }

    void log(const std::string& event, const std::string& object, const std::string& detail) {
        if (hooks.log) hooks.log(event, object, detail);
    }

    caliper_builder::HistoryStepSummary top_step() const {
        if (!session || busy) return {};
        const auto state = session->registry().history_state(1);
        return state.undo.empty() ? caliper_builder::HistoryStepSummary{} : state.undo.front();
    }

    void save() {
        std::string why;
        if (!write_chat_settings(options.settings_path, settings, &why) && hooks.log)
            hooks.log("chat settings not saved", options.settings_path, why);
    }

    void make(AppSession& app) {
        SideChat::Options o;
        o.env.workspace = app.workspace();
        o.env.mcp_command = find_caliper_mcp(options.exe_dir);
        o.env.path = options.path;
        o.settings = settings.chat;
        if (hooks.ollama_offer) {
            if (const std::optional<OllamaOffer> offer = hooks.ollama_offer()) {
                ollama_url = offer->base_url;
                ollama_model = offer->model;
            } else {
                ollama_url.clear();
                ollama_model.clear();
            }
            o.ollama_offer = current_ollama_agent();
        }
        SideChat::Hooks h;
        h.pending_approvals = [this] { return pending; };
        h.show_approval = hooks.show_approval;
        h.approval_outcome = [this](const std::string& id) -> std::string {
            if (!session) return {};
            const std::optional<caliper_builder::CommandResult> r = session->queue().approval_outcome(id);
            if (!r) return {};
            if (r->ok) return "approved";
            if (r->error.code == caliper_codes::kCommandDenied) return "denied";
            if (r->error.code == caliper_codes::kCommandApprovalTimeout) return "timed out";
            if (r->error.code == caliper_codes::kCommandNeedsApproval) return "reissued";
            return "failed";
        };
        h.reissued_as = [this](const std::string& id) -> std::string {
            if (!session) return {};
            const std::optional<caliper_builder::CommandResult> r = session->queue().approval_outcome(id);
            if (r && r->error.code == caliper_codes::kCommandNeedsApproval && r->approval != id) return r->approval;
            return {};
        };
        h.settings_changed = [this](const ChatSettings& s) {
            settings.chat = s;
            save();
        };
        // Caliper's mode for the agent, which the command layer applies to the
        // commands of this chat's token (permissions.h); only the person's
        // own UI changes it, here and in the settings.
        h.permission_mode = [this]() -> std::string {
            if (!session) return {};
            return caliper_builder::agent_mode_label(session->agent_mode(caliper_builder::AgentPrincipal::chat));
        };
        h.permission_note = [this]() -> std::string {
            namespace cb = caliper_builder;
            if (!session || session->permission_save_error().empty() ||
                session->saved_agent_mode(cb::AgentPrincipal::chat) != cb::AgentMode::allow_all ||
                session->agent_mode(cb::AgentPrincipal::chat) == cb::AgentMode::allow_all)
                return {};
            return "Still saved: ending it was not saved, so it returns at the next launch";
        };
        h.set_permission_mode = [this](const std::string& name) {
            const auto mode = caliper_builder::agent_mode_from_name(name);
            if (!session || !mode) return;
            const caliper_builder::Error e = session->set_agent_mode(caliper_builder::AgentPrincipal::chat, *mode);
            log(e ? "mode not set" : "side chat mode", caliper_builder::agent_mode_label(*mode), e ? e.code : "");
        };
        // The notice of what another writer changed in the permissions file,
        // its buttons and its Dismiss (app_session.h).
        h.permission_notice = [this]() -> std::shared_ptr<const ChatNoticeLines> {
            if (!session) return nullptr;
            const std::uint64_t serial = session->permission_change_serial();
            if (serial != notice_serial || !notice) {
                notice = std::make_shared<const ChatNoticeLines>(caliper_host::permission_notice(*session));
                notice_serial = serial;
            }
            return notice;
        };
        h.permission_notice_act = [this](std::size_t line, const std::string& text) {
            if (session && caliper_host::permission_notice_act(*session, line, text))
                log("permissions notice act", text, "");
        };
        h.dismiss_permission_notice = [this] {
            if (!session) return;
            session->dismiss_permission_change();
            log("permissions notice dismissed", "agent-permissions.json", "");
        };
        h.set_turn = [this](bool open) {
            return hooks.set_chat_turn ? hooks.set_chat_turn(agent_file, open) : std::string{};
        };
        h.top_step = [this] { return top_step(); };
        h.undo_step = [this](std::uint64_t id) {
            if (!id || top_step().id != id) return false;
            caliper_builder::CommandInvocation inv;
            inv.name = "history.undo";
            inv.origin = caliper_builder::CommandOrigin::ui;
            const auto r = session->invoke(std::move(inv));
            if (!r.ok) log("undo failed", "history.undo", r.error.code);
            return r.ok;
        };
        h.before_start = [this](ChatEnvironment* env) -> caliper_builder::Error {
            if (!hooks.start_api)
                return {caliper_codes::kChatNoApi, std::string(caliper_names::kProductHttpApiTitle) + " is not running."};
            end_agent_file();   // a restart's agent gets a new token; the old one ends
            // The saved rules that apply are this agent's.
            if (session && chat) session->set_chat_agent(chat->settings().agent);
            std::string why, started;
            const std::string file = hooks.start_api(&why, &started);
            if (file.empty())
                return {caliper_codes::kChatNoApi, std::string(caliper_names::kProductHttpApiTitle) + " did not start: " + why};
            env->api_file = file;
            agent_file = file;
            if (!started.empty() && chat)
                chat->note("API", std::string(caliper_names::kProductHttpApiTitle) + " started on " + started +
                                      " for this chat");
            return {};
        };
        h.agent_ended = [this] {
            end_agent_file();   // the session's token is revoked with it
            if (hooks.agent_ended) hooks.agent_ended();
        };
        h.live_attached = hooks.live_attached;
        h.use_ollama = hooks.use_ollama;
        chat = std::make_unique<SideChat>(std::move(o), std::move(h));
        if (draft) {
            chat->open_handoff(std::move(*draft));
            draft.reset();
        }
    }

    // One chat event after the frame's update, when an item appeared, the
    // status of an item changed or the header changed (the state among it;
    // SideChat::update() stamps a header change). A text that only grew
    // adds none, so that a streamed reply does not push other kinds out of
    // the ring; a window that shows it reads chat.get with its stamp.
    void emit_event() {
        const std::string state = chat_state_name(chat->state());
        if (!session || (state == event_state && chat->event_stamp() == event_stamp)) return;
        event_state = state;
        event_stamp = chat->event_stamp();
        caliper_builder::Event e;
        e.kind = caliper_builder::EventKind::chat;
        e.origin = caliper_builder::command_origin_name(caliper_builder::CommandOrigin::ui);
        e.fields = {{"state", state}, {"stamp", chat->stamp()}};
        session->events().push(std::move(e));
    }

    // ---- ChatControl
    nlohmann::json read(std::uint64_t since, std::size_t max_bytes) override {
        if (!chat) return chat_page(ChatHeader{}, {}, 0, 0, since, max_bytes);
        return chat_page(chat->header(), chat->items(), chat->stamp(), chat->trim_stamp(), since, max_bytes);
    }
    caliper_builder::Error send(const std::string& text, std::string* state) override {
        if (!chat) {
            // A send from another window makes the chat, as the pane's first
            // opening does, without opening the pane; before_start reads the
            // session.
            if (!app) return {caliper_codes::kCommandNotAvailable, "The side chat is not started."};
            session = app->session();
            make(*app);
        }
        const caliper_builder::Error e = chat->send_message(text);
        *state = chat_state_name(chat->state());
        return e;
    }
    std::string cancel() override { return chat ? chat_state_name(chat->cancel()) : std::string("none"); }
    caliper_builder::Error answer(std::uint64_t item, const std::string& option, std::string* answer) override {
        if (!chat)
            return {caliper_codes::kAcpUnknownPermission,
                    "Item " + std::to_string(item) + " of the conversation is no permission request."};
        return chat->answer_item(item, option, answer);
    }
};

ChatPane::ChatPane() : impl_(std::make_unique<Impl>()) {}
ChatPane::~ChatPane() = default;

bool ChatPane::built() { return true; }

void ChatPane::start(Options options, Hooks hooks) {
    Impl& im = *impl_;
    im.options = std::move(options);
    im.hooks = std::move(hooks);
    std::string why;
    if (!read_chat_settings(im.options.settings_path, &im.settings, &why) && im.hooks.log)
        im.hooks.log("chat settings not read", im.options.settings_path, why);
    im.started = true;
}

void ChatPane::frame(AppSession& app) {
    Impl& im = *impl_;
    if (!im.started) return;
    im.app = &app;
    // The pane is the chat control of the app's session once it is open.
    if (caliper_builder::Session* s = app.session(); s && s != im.control_of) {
        s->set_chat_control(&im);
        im.control_of = s;
    }
    if (im.settings.open && !im.chat) {
        app.ensure_open();   // the workspace the agent works in
        im.make(app);
    }
    im.session = app.session();
    im.busy = app.worker_busy();
    if (!im.chat) return;
    // The pending approvals, read only while no long command holds the registry.
    if (caliper_builder::Session* s = app.session(); s && !app.worker_busy()) im.pending = s->registry().pending_approvals();
    // The agent's commands that a mode or a rule let run without a card.
    for (const AppSession::Applied& a : app.take_applied())
        if (a.origin == "agent" && !im.agent_file.empty()) im.chat->applied(a.seq, a.name, a.allowed_by);
    im.sync_ollama_offer();
    im.chat->update();
    im.emit_event();
}

bool ChatPane::open() const { return impl_->settings.open; }

void ChatPane::set_open(bool open) {
    Impl& im = *impl_;
    if (im.settings.open == open) return;
    im.settings.open = open;
    im.save();
    if (open && im.chat) im.chat->focus_input();
}

float ChatPane::toggle_width() {
    return ImGui::CalcTextSize(kToggleKey).x + ImGui::CalcTextSize("Chat").x + 32.0f;
}

void ChatPane::draw_toggle() {
    const bool was_open = open();
    if (sternbild::key_button(kToggleKey, "Chat")) toggle();
    if (was_open)   // the pane is open: the toggle is outlined in bronze
        ImGui::GetWindowDrawList()->AddRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax(), sternbild::col::bronze, 0.0f,
                                            0, 1.0f);
}

void ChatPane::read_keys() {
    if (!impl_->started) return;
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_L)) toggle();
}

void ChatPane::draw_column() {
    Impl& im = *impl_;
    if (!im.started || !im.settings.open || !im.chat) return;
    const BlueprintLook look = house_blueprint_look();
    const ImRect area = work_area();
    ChatColumnInput in;
    in.window = {area.Min.x, area.Min.y, area.GetWidth(), area.GetHeight()};
    const ChatColumnLayout col = layout_chat_column(in, ChatLayoutMetrics::for_text_scale(look.text_scale));
    if (col.column.w < 1.0f || col.column.h < 1.0f) return;
    ImGui::PushStyleColor(ImGuiCol_WindowBg, look.ground);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize, ImVec2(0.0f, 0.0f));
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking |
                                   ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoScrollbar |
                                   ImGuiWindowFlags_NoScrollWithMouse;
    const bool shown = ImGui::BeginViewportSideBar("##caliper_side_chat", ImGui::GetMainViewport(), ImGuiDir_Right,
                                                   col.column.w, flags);
    ImGui::PopStyleVar(3);
    ImGui::PopStyleColor();
    if (shown) {
        const ImVec2 o = ImGui::GetWindowPos(), size = ImGui::GetWindowSize();
        // The chat takes the column's part that layout_chat_column() gives it.
        const float y0 = o.y + (col.chat.y - col.column.y);
        im.chat->draw(ImRect(o, ImVec2(o.x + size.x, y0 + std::min(col.chat.h, size.y))), look);
    }
    ImGui::End();
}

void ChatPane::draw_in(float x, float y, float w, float h) {
    Impl& im = *impl_;
    if (!im.started || !im.settings.open || !im.chat || w < 1.0f || h < 1.0f) return;
    im.chat->draw(ImRect(x, y, x + w, y + h), house_blueprint_look());
}

std::string ChatPane::state() const {
    return impl_->chat ? chat_state_name(impl_->chat->state()) : std::string("none");
}

bool ChatPane::has_item(const std::string& kind, const std::string& command, const std::string& status) const {
    if (!impl_->chat) return false;
    static const char* kinds[] = {"person", "agent", "thought", "tool", "plan", "permission", "approval", "stop", "notice",
                                  "applied"};
    for (const ChatItem& it : impl_->chat->items()) {
        if (kind != kinds[(int)it.kind]) continue;
        if (!command.empty() && it.command != command) continue;
        if (!status.empty()) {
            const std::string st = it.kind == ChatItem::Kind::tool         ? it.tool.status
                                   : it.kind == ChatItem::Kind::approval  ? (it.answer.empty() ? "waiting" : it.answer)
                                   : it.kind == ChatItem::Kind::permission ? (it.answer.empty() ? "open" : it.answer)
                                   : it.kind == ChatItem::Kind::applied    ? (it.answer.empty() ? "applied" : it.answer)
                                                                           : it.text;
            if (st != status) continue;
        }
        return true;
    }
    return false;
}

void ChatPane::focus_input() {
    if (impl_->chat) impl_->chat->focus_input();
}

int ChatPane::draft_chips() const { return impl_->chat ? (int)impl_->chat->draft().chips.size() : 0; }

std::string ChatPane::note() const { return impl_->chat ? impl_->chat->gpu_note() : std::string(); }

bool ChatPane::set_local_model(bool on) { return impl_->chat && impl_->chat->set_local_model(on); }

void ChatPane::open_picker() {
    if (impl_->chat) impl_->chat->open_picker();
}

std::string ChatPane::permission_mode() const { return impl_->chat ? impl_->chat->permission_word() : std::string(); }

void ChatPane::set_allow_all(bool on) {
    if (impl_->chat) impl_->chat->set_allow_all(on);
}

bool ChatPane::undo_applied(const std::string& command) {
    if (!impl_->chat) return false;
    const auto& items = impl_->chat->items();
    for (auto it = items.rbegin(); it != items.rend(); ++it)
        if (it->kind == ChatItem::Kind::applied && it->command == command && it->answer.empty())
            return impl_->chat->undo_applied(it->serial);
    return false;
}

bool ChatPane::has_ollama_offer() const { return impl_->chat && impl_->chat->has_ollama_offer(); }

bool ChatPane::use_ollama() { return impl_->chat && impl_->chat->use_ollama(); }

std::string ChatPane::answer_permission(const std::string& policy) {
    if (!impl_->chat || (policy != "allow" && policy != "deny")) return {};
    const char* first = policy == "allow" ? "allow_once" : "reject_once";
    const char* second = policy == "allow" ? "allow_always" : "reject_always";
    for (const ChatItem& it : impl_->chat->items()) {
        if (it.kind != ChatItem::Kind::permission || !it.answer.empty()) continue;
        std::string chosen;
        for (const char* kind : {first, second}) {
            for (const auto& o : it.options)
                if (o.kind == kind) {
                    chosen = o.id;
                    break;
                }
            if (!chosen.empty()) break;
        }
        if (chosen.empty()) return {};
        const std::string label = chat_permission_label(it);
        impl_->chat->answer_permission(it.permission, chosen);
        return label;
    }
    return {};
}

void ChatPane::shutdown() {
    if (impl_->control_of) impl_->control_of->set_chat_control(nullptr);
    impl_->control_of = nullptr;
    impl_->app = nullptr;
    impl_->chat.reset();
    impl_->end_agent_file();
    impl_->started = false;
}

void chat_pane_handoff(ChatPane& pane, const WidgetChatRequest& request, const caliper_builder::ContextBundle& bundle,
                       const caliper_builder::blueprint::Blueprint* open_blueprint) {
    pane.set_open(true);
    ChatPane::Impl& im = pane.impl();
    ChatDraft d = chat_handoff_draft(request, bundle, open_blueprint);
    // A pane opened for the first time makes its chat at the next frame; the
    // draft waits for it.
    if (im.chat) im.chat->open_handoff(std::move(d));
    else im.draft = std::move(d);
}

SideChat* chat_pane_chat(ChatPane& pane) { return pane.impl().chat.get(); }

#else  // !CALIPER_WITH_BUILDER

struct ChatPane::Impl {};
ChatPane::ChatPane() : impl_(std::make_unique<Impl>()) {}
ChatPane::~ChatPane() = default;
bool ChatPane::built() { return false; }
void ChatPane::start(Options, Hooks) {}
void ChatPane::frame(AppSession&) {}
bool ChatPane::open() const { return false; }
void ChatPane::set_open(bool) {}
void ChatPane::draw_toggle() {}
float ChatPane::toggle_width() { return 0.0f; }
void ChatPane::read_keys() {}
void ChatPane::draw_column() {}
void ChatPane::draw_in(float, float, float, float) {}
std::string ChatPane::state() const { return "none"; }
bool ChatPane::has_item(const std::string&, const std::string&, const std::string&) const { return false; }
void ChatPane::focus_input() {}
int ChatPane::draft_chips() const { return 0; }
std::string ChatPane::note() const { return {}; }
bool ChatPane::set_local_model(bool) { return false; }
void ChatPane::open_picker() {}
std::string ChatPane::permission_mode() const { return {}; }
void ChatPane::set_allow_all(bool) {}
bool ChatPane::undo_applied(const std::string&) { return false; }
bool ChatPane::has_ollama_offer() const { return false; }
bool ChatPane::use_ollama() { return false; }
std::string ChatPane::answer_permission(const std::string&) { return {}; }
void ChatPane::shutdown() {}

#endif

}  // namespace caliper_host
