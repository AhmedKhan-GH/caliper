// The side chat's view without SideChat: the pane drawn in a headless ImGui
// context from a conversation snapshot (chat_conversation.h), with an actions
// object that records what the view asks for. A click and a key act as a
// person's do; no agent, process or thread takes part. The places of the
// clicks come from the pane's layout (layout_chat_pane()) and its metrics.
#include "builder/chat_view.h"

#include "blueprint_runtime/blueprint_runtime.h"

#include <doctest/doctest.h>

#include <imgui.h>
#include <imgui_internal.h>

#include <string>
#include <vector>

using namespace caliper_host;

namespace {

// A window's conversation as a snapshot, its state read from the header's
// name, and the app's data, whose reads it counts.
struct SnapshotSource : ChatViewSource {
    ChatSnapshot snapshot;
    ChatNoticeLines notice;
    std::vector<std::string> chips;
    mutable int app_reads = 0;
    ChatHeader header() const override { return snapshot.header; }
    ChatState state() const override {
        ChatState s = ChatState::no_agent;
        REQUIRE(chat_state_from_name(snapshot.header.state, &s));
        return s;
    }
    const std::vector<ChatItem>& items() const override { return snapshot.items; }
    std::uint64_t trim_stamp() const override { return snapshot.trim_stamp; }
    std::vector<ChatAction> header_actions() const override { return ++app_reads, std::vector<ChatAction>{}; }
    std::string permission_note() const override { return ++app_reads, std::string(); }
    std::shared_ptr<const ChatNoticeLines> permission_notice() const override {
        return ++app_reads, std::make_shared<const ChatNoticeLines>(notice);
    }
    int undoable_turn() const override { return ++app_reads, 0; }
    std::vector<std::string> draft_chips() const override { return ++app_reads, chips; }
    bool draft_blocks() const override { return ++app_reads, false; }
    const std::vector<caliper_builder::Error>& faults() const override {
        ++app_reads;
        return ChatViewSource::faults();
    }
    ChatAgentChoice agents() const override { return ++app_reads, ChatAgentChoice{}; }
};

// Every action, the app's own too, as a line.
struct Recorder : ChatViewActions {
    std::vector<std::string> calls;
    bool accept = true;   // what send() answers
    bool send(const std::string& text) override {
        calls.push_back("send " + text);
        return accept;
    }
    void cancel() override { calls.push_back("cancel"); }
    void answer(std::uint64_t serial, const std::string& option) override {
        calls.push_back("answer " + std::to_string(serial) + " " + option);
    }
    void show_approval(const std::string& approval) override { calls.push_back("show_approval " + approval); }
    void restart() override { calls.push_back("restart"); }
    void choose_agent(const std::string& id) override { calls.push_back("choose_agent " + id); }
    void use_ollama() override { calls.push_back("use_ollama"); }
    void set_local_model(bool on) override { calls.push_back(std::string("set_local_model ") + (on ? "on" : "off")); }
    caliper_builder::Error set_custom_agent(const std::string& name, const std::string&) override {
        calls.push_back("set_custom_agent " + name);
        return {};
    }
    void clear_draft() override { calls.push_back("clear_draft"); }
    void undo_turn(int turn) override { calls.push_back("undo_turn " + std::to_string(turn)); }
    void set_permission_mode(const std::string& mode) override { calls.push_back("set_permission_mode " + mode); }
    void cycle_permission_mode() override { calls.push_back("cycle_permission_mode"); }
    void set_allow_all(bool on) override { calls.push_back(std::string("set_allow_all ") + (on ? "on" : "off")); }
    void permission_notice_act(std::size_t line, const std::string& text) override {
        calls.push_back("permission_notice_act " + std::to_string(line) + " " + text);
    }
    void dismiss_permission_notice() override { calls.push_back("dismiss_permission_notice"); }
};

ChatItem item(ChatItem::Kind kind, std::uint64_t serial) {
    ChatItem it;
    it.kind = kind;
    it.serial = serial;
    it.stamp = serial;
    it.turn = 1;
    return it;
}

ChatHeader header(const std::string& state, const std::string& caliper_mode = "Ask") {
    ChatHeader h;
    h.state = state;
    h.agent = "Stub agent";
    h.tag = state == "running" ? "RUNNING" : "";
    h.caliper_mode = caliper_mode;
    return h;
}

// A conversation of one turn: a waiting approval first, then an open
// permission request of the agent's own tool, the person's message, the
// agent's text and a tool call.
ChatSnapshot conversation() {
    ChatSnapshot s;
    s.header = header("running");
    ChatItem a = item(ChatItem::Kind::approval, 1);
    a.command = "panel.create";
    a.approval = "ap-7";
    ChatItem p = item(ChatItem::Kind::permission, 2);
    p.tool.title = "Write notes.md";
    p.options = {{"allow_once", "Allow", "allow_once"}, {"reject_once", "Deny", "reject_once"}};
    ChatItem m = item(ChatItem::Kind::person, 3);
    m.text = "Add a panel of the learning rate";
    ChatItem t = item(ChatItem::Kind::agent, 4);
    t.text = "The panel **lr** is next.";
    ChatItem c = item(ChatItem::Kind::tool, 5);
    c.command = "blueprint.get";
    c.tool.id = "call-1";
    c.tool.status = "completed";
    s.items = {a, p, m, t, c};
    s.stamp = 5;
    return s;
}

// A headless ImGui context with ImGui's own font, and the pane in a window that fills it.
struct Ui {
    static constexpr float kW = 600, kH = 700;
    ImGuiContext* ctx = nullptr;
    BlueprintLook look;
    const ChatLayoutMetrics m = ChatLayoutMetrics::for_text_scale(1.0f);
    Ui() {
        ctx = ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
        io.DisplaySize = ImVec2(kW, kH);
        io.DeltaTime = 1.0f / 60.0f;
        look.ui = look.mono = io.Fonts->AddFontDefault();
    }
    ~Ui() { ImGui::DestroyContext(ctx); }
    // The pane's rectangles as the view lays them out for `view` and `source`.
    ChatPaneLayout layout(const ChatView& view, const ChatViewSource& source) const {
        const ChatPaneInput in = chat_pane_input(source, source.header(), view.parts(), view.text(), {0, 0, kW, kH});
        return layout_chat_pane(in, m, chat_view_measure(look));
    }
    void frame(ChatView& view, const ChatViewSource& source, ChatViewActions& actions) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(kW, kH));
        ImGui::Begin("##host", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        view.draw(ImRect(0, 0, kW, kH), look, source, actions);
        ImGui::End();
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
    // A press and a release at (x, y), each in a frame of its own, as a person clicks.
    void click(ImVec2 at, ChatView& view, const ChatViewSource& source, ChatViewActions& actions) {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(at.x, at.y);
        frame(view, source, actions);
        io.AddMouseButtonEvent(0, true);
        frame(view, source, actions);
        io.AddMouseButtonEvent(0, false);
        frame(view, source, actions);
    }
    void focus(ChatView& view, const ChatViewSource& source, ChatViewActions& actions) {
        view.focus_input();
        frame(view, source, actions);
        frame(view, source, actions);
    }
    void type_and_enter(const std::string& text, ChatView& view, const ChatViewSource& source, ChatViewActions& actions) {
        ImGuiIO& io = ImGui::GetIO();
        focus(view, source, actions);
        io.AddInputCharactersUTF8(text.c_str());
        frame(view, source, actions);
        io.AddKeyEvent(ImGuiKey_Enter, true);
        frame(view, source, actions);
        io.AddKeyEvent(ImGuiKey_Enter, false);
        frame(view, source, actions);
    }
    void shift_tab(ChatView& view, const ChatViewSource& source, ChatViewActions& actions) {
        ImGuiIO& io = ImGui::GetIO();
        focus(view, source, actions);
        io.AddKeyEvent(ImGuiMod_Shift, true);
        frame(view, source, actions);
        io.AddKeyEvent(ImGuiKey_Tab, true);
        frame(view, source, actions);
        io.AddKeyEvent(ImGuiKey_Tab, false);
        io.AddKeyEvent(ImGuiMod_Shift, false);
        frame(view, source, actions);
    }
    // The middle of the conversation's row `n` (0 first) when the rows above
    // it are one line each.
    ImVec2 row(const ChatPaneLayout& lay, int n) const {
        return ImVec2(lay.conversation.x + lay.conversation.w * 0.5f,
                      lay.conversation.y + m.item_gap + (float)n * (m.item_line + m.item_gap) + m.item_line * 0.5f);
    }
    static ImVec2 middle(const WidgetRect& r) { return ImVec2(r.x + r.w * 0.5f, r.y + r.h * 0.5f); }
    static bool popup_open() { return ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel); }
};

}  // namespace

TEST_CASE("chat view: drawn from a snapshot, the person's clicks and keys reach the actions") {
    Ui ui;
    SnapshotSource src;
    src.snapshot = conversation();
    Recorder rec;
    ChatView view;
    ui.frame(view, src, rec);
    CHECK(rec.calls.empty());
    const ChatPaneLayout lay = ui.layout(view, src);

    // The approval row, the first row, points at its card.
    ui.click(ui.row(lay, 0), view, src, rec);
    // The permission request's first option, Allow: under the card's top
    // pad, its tag line and the gap above its buttons, at the card's inner left.
    const float card = lay.conversation.y + ui.m.item_gap + ui.m.item_line + ui.m.item_gap;
    ui.click(ImVec2(lay.conversation.x + ui.m.item_inset + ui.m.pad + 4.0f,
                    card + ui.m.pad * 0.5f + ui.m.item_line + ui.m.gap + ui.m.button * 0.5f),
             view, src, rec);
    // While a turn runs, the input row's button is Cancel.
    REQUIRE(lay.send.w > 0.0f);
    ui.click(Ui::middle(lay.send), view, src, rec);
    CHECK(rec.calls == std::vector<std::string>{"show_approval ap-7", "answer 2 allow_once", "cancel"});

    // Enter sends the input's text. A send that went empties the input; one
    // that did not keeps the text, as for a turn that runs.
    src.snapshot.header = header("ready");
    rec.calls.clear();
    rec.accept = false;
    ui.type_and_enter("Compare the layers", view, src, rec);
    CHECK(rec.calls == std::vector<std::string>{"send Compare the layers"});
    CHECK(view.text() == "Compare the layers");
    rec.accept = true;
    rec.calls.clear();
    ui.type_and_enter("", view, src, rec);
    CHECK(rec.calls == std::vector<std::string>{"send Compare the layers"});
    CHECK(view.text().empty());

    // The header's "none", before the chat is made, lets the window send.
    src.snapshot.header = header("none", "");
    rec.calls.clear();
    ui.type_and_enter("First message", view, src, rec);
    CHECK(rec.calls == std::vector<std::string>{"send First message"});

    // The snapshot is the view's only input; the view changed none of it.
    CHECK(src.snapshot.items.size() == 5);
    CHECK(src.snapshot.items[1].answer.empty());
}

TEST_CASE("chat view: a window without the app's parts reads none of their data and draws none of their controls") {
    Ui ui;
    SnapshotSource src;
    src.snapshot = conversation();
    src.snapshot.header = header("ready", "Allow all");
    Recorder rec;
    ChatView view(ChatAppParts::none());
    for (const char* s : {"no_agent", "ready", "running"}) {
        src.snapshot.header.state = s;
        ui.frame(view, src, rec);
        ui.frame(view, src, rec);
    }
    src.snapshot.header.state = "ready";
    const ChatPaneLayout lay = ui.layout(view, src);
    // The banner of Allow all shows, without its End; the mode's frame opens
    // no menu; Shift-Tab cycles no mode; the picker's place is the input's.
    REQUIRE_FALSE(lay.banner.empty());
    ui.click(Ui::middle(lay.banner_end), view, src, rec);
    ui.click(Ui::middle(lay.permission), view, src, rec);
    CHECK_FALSE(Ui::popup_open());
    ui.shift_tab(view, src, rec);
    view.open_picker();
    ui.frame(view, src, rec);
    CHECK_FALSE(Ui::popup_open());
    CHECK(src.app_reads == 0);
    CHECK(rec.calls.empty());
    CHECK(lay.picker.empty());
    CHECK(lay.input.x == doctest::Approx(lay.input_row.x + 1.5f * ui.m.gap));
    const ChatPaneInput in = chat_pane_input(src, src.header(), ChatAppParts::none(), "", {0, 0, Ui::kW, Ui::kH});
    CHECK(in.header_actions.empty());
    CHECK(in.faults == 0);
    CHECK_FALSE(in.picker_shown);

    // The app's window reads them, and the same clicks and keys act.
    ChatView app_view;
    ui.frame(app_view, src, rec);
    CHECK(src.app_reads > 0);
    const ChatPaneLayout app = ui.layout(app_view, src);
    ui.click(Ui::middle(app.banner_end), app_view, src, rec);
    ui.shift_tab(app_view, src, rec);
    ui.click(Ui::middle(app.permission), app_view, src, rec);
    CHECK(Ui::popup_open());
    CHECK(rec.calls == std::vector<std::string>{"set_allow_all off", "cycle_permission_mode"});
}

TEST_CASE("chat view: the permissions file's notice shows each line with its button, and folds what does not fit") {
    Ui ui;
    SnapshotSource src;
    src.snapshot = conversation();
    src.notice = {{"Side chat: Allow all, was Ask", "End"},
                  {"Always allow panel.patch for opencode", "Revoke"},
                  {"Removed: Always allow panel.create for claude", ""}};
    Recorder rec;
    ChatView view;
    ui.frame(view, src, rec);
    const ChatPaneLayout lay = ui.layout(view, src);
    REQUIRE(lay.notice_lines.size() == 3);
    REQUIRE(lay.notice_buttons.size() == 3);
    CHECK(lay.notice_hidden == 0);
    CHECK(lay.notice_buttons[2].empty());
    CHECK(lay.conversation.y == doctest::Approx(lay.notice.bottom()));
    // Each button acts for its line; a line without one and the heading's text do nothing.
    ui.click(Ui::middle(lay.notice_buttons[1]), view, src, rec);
    ui.click(Ui::middle(lay.notice_buttons[0]), view, src, rec);
    ui.click(Ui::middle(lay.notice_lines[2]), view, src, rec);
    ui.click(ImVec2(lay.notice.x + lay.notice.w * 0.5f, lay.notice.y + ui.m.row * 0.5f), view, src, rec);
    ui.click(Ui::middle(lay.notice_dismiss), view, src, rec);
    CHECK(rec.calls == std::vector<std::string>{"permission_notice_act 1 Always allow panel.patch for opencode",
                                                "permission_notice_act 0 Side chat: Allow all, was Ask",
                                                "dismiss_permission_notice"});
    // A window without the modes part reads no notice and shows none.
    ChatView bare(ChatAppParts::none());
    src.app_reads = 0;
    CHECK(ui.layout(bare, src).notice.empty());
    CHECK(src.app_reads == 0);
    // In a shorter pane, under Allow all's banner and above a draft's chips,
    // the lines past what fits fold into one row and the conversation keeps a
    // row; with no room for a line, the heading alone gives the number; with
    // no room for the heading, the notice waits. It never reaches the chips.
    src.notice.assign(40, {"Always allow panel.patch for opencode", "Revoke"});
    src.chips = {"panel loss"};
    src.snapshot.header = header("running", "Allow all");
    bool folded_row = false, heading_only = false, left_out = false;
    for (float h = 100; h <= Ui::kH; h += 5) {
        CAPTURE(h);
        const ChatPaneInput in = chat_pane_input(src, src.header(), ChatAppParts{}, "two\nlines", {0, 0, Ui::kW, h});
        const ChatPaneLayout l = layout_chat_pane(in, ui.m, chat_view_measure(ui.look));
        REQUIRE_FALSE(l.banner.empty());
        REQUIRE_FALSE(l.chips.empty());
        if (l.notice.empty()) {
            left_out = true;
            CHECK(l.notice_lines.empty());
            continue;
        }
        CHECK(l.notice.y == doctest::Approx(l.banner.bottom()));
        CHECK(l.notice.bottom() <= l.chips.y - ui.m.gap + 0.01f);
        CHECK(l.notice_lines.size() + (size_t)l.notice_hidden == 40);
        if (l.notice_more.empty()) {
            heading_only = true;
            CHECK(l.notice_lines.empty());
            CHECK(l.notice.h == doctest::Approx(ui.m.row));
        } else {
            folded_row = true;
            CHECK_FALSE(l.notice_lines.empty());
            CHECK(l.conversation.h >= ui.m.row);
        }
        CHECK(l.conversation.y == doctest::Approx(l.notice.bottom()));
    }
    CHECK(folded_row);
    CHECK(heading_only);
    CHECK(left_out);
}

TEST_CASE("chat view: a new conversation forgets the items shown in full, and keeps the input's text") {
    Ui ui;
    SnapshotSource src;
    src.snapshot.header = header("ready");
    ChatItem t = item(ChatItem::Kind::thought, 1);
    t.text = "First line\nSecond line\nThird line";
    ChatItem a = item(ChatItem::Kind::approval, 2);
    a.command = "panel.create";
    a.approval = "ap-1";
    src.snapshot.items = {t, a};
    Recorder rec;
    ChatView view;
    view.set_text("a draft");
    ui.frame(view, src, rec);
    const ChatPaneLayout lay = ui.layout(view, src);
    // The thought shown in full moves the approval's row down, so a click
    // where the row was reaches no row.
    ui.click(ui.row(lay, 0), view, src, rec);
    ui.click(ui.row(lay, 1), view, src, rec);
    CHECK(rec.calls.empty());
    // A new conversation, whose serials start again: the thought is one line again.
    view.forget_conversation();
    ui.click(ui.row(lay, 1), view, src, rec);
    CHECK(rec.calls == std::vector<std::string>{"show_approval ap-1"});
    CHECK(view.text() == "a draft");
}
