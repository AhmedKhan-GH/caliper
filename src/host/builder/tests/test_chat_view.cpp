// The side chat's view without SideChat: the pane drawn in a headless ImGui
// context from a conversation snapshot (chat_conversation.h), with an actions
// object that records what the view asks for. A click and a key act as a
// person's do; no agent, process or thread takes part.
#include "builder/chat_view.h"

#include "blueprint_runtime/blueprint_runtime.h"

#include <doctest/doctest.h>

#include <imgui.h>
#include <imgui_internal.h>

#include <functional>
#include <string>
#include <vector>

using namespace caliper_host;

namespace {

// A window's conversation as a snapshot, and the app's data, whose reads it counts.
struct SnapshotSource : ChatViewSource {
    ChatSnapshot snapshot;
    ChatState chat_state = ChatState::ready;
    mutable int app_reads = 0;
    ChatHeader header() const override { return snapshot.header; }
    ChatState state() const override { return chat_state; }
    const std::vector<ChatItem>& items() const override { return snapshot.items; }
    std::uint64_t trim_stamp() const override { return 0; }
    std::vector<ChatAction> header_actions() const override { return ++app_reads, std::vector<ChatAction>{}; }
    std::string permission_note() const override { return ++app_reads, std::string(); }
    int undoable_turn() const override { return ++app_reads, 0; }
    std::vector<std::string> draft_chips() const override { return ++app_reads, std::vector<std::string>{}; }
    bool draft_blocks() const override { return ++app_reads, false; }
    const std::vector<caliper_builder::Error>& faults() const override {
        ++app_reads;
        return ChatViewSource::faults();
    }
    ChatAgentChoice agents() const override { return ++app_reads, ChatAgentChoice{}; }
};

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
};

ChatItem item(ChatItem::Kind kind, std::uint64_t serial) {
    ChatItem it;
    it.kind = kind;
    it.serial = serial;
    it.stamp = serial;
    it.turn = 1;
    return it;
}

// A conversation of one turn: a waiting approval first, then an open
// permission request of the agent's own tool, the person's message, the
// agent's text and a tool call.
ChatSnapshot conversation() {
    ChatSnapshot s;
    s.header.state = "running";
    s.header.agent = "Stub agent";
    s.header.tag = "RUNNING";
    s.header.caliper_mode = "Ask";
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
    void click(float x, float y, ChatView& view, const ChatViewSource& source, ChatViewActions& actions) {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(x, y);
        frame(view, source, actions);
        io.AddMouseButtonEvent(0, true);
        frame(view, source, actions);
        io.AddMouseButtonEvent(0, false);
        frame(view, source, actions);
    }
    void type_and_enter(const std::string& text, ChatView& view, const ChatViewSource& source, ChatViewActions& actions) {
        ImGuiIO& io = ImGui::GetIO();
        view.focus_input();
        frame(view, source, actions);
        frame(view, source, actions);
        io.AddInputCharactersUTF8(text.c_str());
        frame(view, source, actions);
        io.AddKeyEvent(ImGuiKey_Enter, true);
        frame(view, source, actions);
        io.AddKeyEvent(ImGuiKey_Enter, false);
        frame(view, source, actions);
    }
};

// Rows of the conversation at text scale 1, as the view places them: the
// header's 26 px, then an 8 px gap before each row.
constexpr float kConv = 26, kGap = 8, kLine = 22, kPad = 8;
constexpr float kRowX = 10;   // the rows' left: the pad and 2 px

}  // namespace

TEST_CASE("chat view: drawn from a snapshot, the person's clicks and keys reach the actions") {
    Ui ui;
    SnapshotSource src;
    src.snapshot = conversation();
    src.chat_state = ChatState::running;
    Recorder rec;
    ChatView view;
    ui.frame(view, src, rec);
    CHECK(rec.calls.empty());

    // The approval row, the first row, points at its card.
    ui.click(kRowX + 40, kConv + kGap + kLine * 0.5f, view, src, rec);
    // The permission request's first option, Allow, under the request's tag
    // line: the card's top pad (4), the line, the gap of the buttons (6).
    const float card = kConv + kGap + kLine + kGap;
    ui.click(kRowX + kPad + 6, card + 4 + kLine + 6 + 11, view, src, rec);
    // While a turn runs, the input row's button is Cancel, at the row's right.
    ui.click(Ui::kW - 14, Ui::kH - 23, view, src, rec);
    CHECK(rec.calls == std::vector<std::string>{"show_approval ap-7", "answer 2 allow_once", "cancel"});

    // Enter sends the input's text. A send that went empties the input; one
    // that did not keeps the text, as for a turn that runs.
    src.chat_state = ChatState::ready;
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

    // The snapshot is the view's only input; the view changed none of it.
    CHECK(src.snapshot.items.size() == 5);
    CHECK(src.snapshot.items[1].answer.empty());
}

TEST_CASE("chat view: a window without the app's parts reads none of their data and draws none of their controls") {
    Ui ui;
    SnapshotSource src;
    src.snapshot = conversation();
    Recorder rec;
    ChatView view(ChatAppParts::none());
    for (ChatState s : {ChatState::no_agent, ChatState::ready, ChatState::running}) {
        src.chat_state = s;
        ui.frame(view, src, rec);
        ui.frame(view, src, rec);
    }
    view.open_picker();
    ui.frame(view, src, rec);
    CHECK(src.app_reads == 0);
    CHECK(rec.calls.empty());

    // The layout gives the input the picker's room.
    const ChatLayoutMetrics m = ChatLayoutMetrics::for_text_scale(1.0f);
    const ChatMeasure measure = [](const std::string& t, ChatFont) { return 8.0f * (float)t.size(); };
    const ChatPaneInput in = chat_pane_input(src, src.header(), ChatAppParts::none(), "", {0, 0, Ui::kW, Ui::kH});
    CHECK_FALSE(in.picker_shown);
    CHECK(in.header_actions.empty());
    CHECK(in.faults == 0);
    const ChatPaneLayout lay = layout_chat_pane(in, m, measure);
    CHECK(lay.picker.empty());
    CHECK(lay.input.x == doctest::Approx(lay.input_row.x + 1.5f * m.gap));

    // The app's window reads them.
    ChatView app_view;
    ui.frame(app_view, src, rec);
    CHECK(src.app_reads > 0);
}
