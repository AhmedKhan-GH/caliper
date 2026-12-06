// ============================================================================
// The landing screen (see landing_screen.h for the layout): the start screen
// of Caliper App. A rail of four sections beside one content area, between the
// command bar and the status bar. Everything is drawn with the Sternbild
// primitives (sternbild_theme.h); this file only arranges them.
//
// Patterns, named where they are applied below:
//   left rail of sections, list on the right   JetBrains Welcome screen
//   New Project, Open Project, Attach Session  JetBrains (New Project, Open, Get
//                                              from VCS), VS Code Start
//   recent row: name, then the parent path     VS Code Recent (gettingStarted.ts)
//   search field over the list                 JetBrains Search projects
//   remove from the list only                  JetBrains, VS Code
//   in-app folder dialog                       JetBrains Select Path
//   status bar (VS Code / JetBrains)           backend, GPU, memory, instrument count
//   command bar of key buttons                 Bloomberg command line and function
//                                              keys: each button holds its key
//   dense tables                               Bloomberg, W&B run tables: tabular
//                                              figures, ↑↓ + Enter
//   overview first, details on demand          Shneiderman: list, then inspector
//   error prevention and honesty               disabled actions say why
// ============================================================================

#include "pages/landing_screen.h"

#include "pages/app_icon.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include "ui/work_area.h"
#include "instrument_loader.h"
#include "device_query.h"
#include "host_services.h"
#include "job_system.h"
#include "live/live_attach.h"

#include <ImGuiFileDialog.h>
#include <imgui.h>
#include <imgui_internal.h>   // SetKeyOwner, GetActiveID, ItemAdd, RenderTextEllipsis

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#if defined(__APPLE__)
  #include <sys/sysctl.h>
#elif defined(_WIN32)
  #define WIN32_LEAN_AND_MEAN
  #define NOMINMAX
  #include <windows.h>
#elif defined(__linux__)
  #include <sys/sysinfo.h>
#endif

namespace {

using caliper_host::BuiltInDemo;
using caliper_host::InstrumentEntry;
using caliper_host::InstrumentKind;
using caliper_host::InstrumentLoader;
using caliper_host::InstrumentStatus;
namespace col = sternbild::col;
namespace metric = sternbild::metric;
namespace font_size = sternbild::font_size;
namespace tokens = sternbild::tokens;

// ---- Key caps ---------------------------------------------------------------
// One table, so a face without a glyph is a one-line swap. On macOS the fonts
// module merges Apple Symbols behind the UI and mono faces, so ⌘ and ⏎ render;
// elsewhere they would be missing-glyph boxes, so the ASCII form is compiled
// in. Even on macOS a symbol is only used when the mono face (the face
// key buttons draw keys in) really carries it, in case Apple Symbols was absent.
// Strings are UTF-8 byte escapes so no compiler code page can mangle them.
struct KeyCap {
    const char* symbol;   // UTF-8
    const char* ascii;
    ImWchar probe;        // codepoint of `symbol` to test; 0 = plain ASCII
};
constexpr KeyCap kKeyUp      = {"\xe2\x86\x91", "UP", 0x2191};                 // ↑
constexpr KeyCap kKeyDown    = {"\xe2\x86\x93", "DN", 0x2193};                 // ↓
#ifdef __APPLE__
constexpr KeyCap kKeyEnter   = {"\xe2\x8f\x8e", "ENTER", 0x23ce};              // ⏎
constexpr KeyCap kKeyCommand = {"\xe2\x8c\x98K", "Cmd K", 0x2318};             // ⌘K
constexpr KeyCap kKeyPane[4] = {{"\xe2\x8c\x98" "1", "Cmd 1", 0x2318},         // ⌘1
                                {"\xe2\x8c\x98" "2", "Cmd 2", 0x2318},
                                {"\xe2\x8c\x98" "3", "Cmd 3", 0x2318},
                                {"\xe2\x8c\x98" "4", "Cmd 4", 0x2318}};
constexpr KeyCap kKeyRestart = {"\xe2\x8c\x98R", "Cmd R", 0x2318};             // ⌘R
constexpr KeyCap kKeyAgent   = {"\xe2\x8c\x98,", "Cmd ,", 0x2318};             // ⌘,
#else
constexpr KeyCap kKeyEnter   = {"ENTER", "ENTER", 0};
constexpr KeyCap kKeyCommand = {"Ctrl K", "Ctrl K", 0};
constexpr KeyCap kKeyRestart = {"Ctrl R", "Ctrl R", 0};
constexpr KeyCap kKeyAgent   = {"Ctrl ,", "Ctrl ,", 0};
constexpr KeyCap kKeyPane[4] = {{"Ctrl 1", "Ctrl 1", 0}, {"Ctrl 2", "Ctrl 2", 0},
                                {"Ctrl 3", "Ctrl 3", 0}, {"Ctrl 4", "Ctrl 4", 0}};
#endif
constexpr KeyCap kKeyEscape  = {"esc", "esc", 0};
// The command-line prompt (teal light, as the site draws its carets), not a
// key, but kept here with the other glyphs.
constexpr const char* kPrompt = "\xe2\x80\xba";                               // ›

const char* key(const KeyCap& k) {
    if (k.probe == 0) return k.symbol;
    ImFont* face = sternbild::fonts().mono ? sternbild::fonts().mono
                                           : ImGui::GetFont();
    return face && face->IsGlyphInFont(k.probe) ? k.symbol : k.ascii;
}

// ---- Small helpers ----------------------------------------------------------
// std::string-backed InputText: the resize callback from imgui_stdlib.cpp,
// which is not compiled into the imgui target.
int grow_string(ImGuiInputTextCallbackData* data) {
    if (data->EventFlag == ImGuiInputTextFlags_CallbackResize) {
        auto* s = static_cast<std::string*>(data->UserData);
        s->resize(static_cast<size_t>(data->BufTextLen));
        data->Buf = s->data();
    }
    return 0;
}

std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

std::string upper(std::string s) {
    for (char& c : s) c = (char)std::toupper((unsigned char)c);
    return s;
}

std::string title_case_word(std::string s) {
    if (!s.empty()) s[0] = (char)std::toupper((unsigned char)s[0]);
    return s;
}

std::string join_strings(const std::vector<std::string>& items, const char* sep) {
    std::string out;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out += sep;
        out += items[i];
    }
    return out;
}

std::vector<std::string> split_filter_terms(const std::string& command) {
    std::vector<std::string> terms;
    const std::string needle = lower(command);
    size_t i = 0;
    while (i < needle.size()) {
        while (i < needle.size() && std::isspace((unsigned char)needle[i])) ++i;
        size_t j = i;
        while (j < needle.size() && !std::isspace((unsigned char)needle[j])) ++j;
        if (j > i) terms.push_back(needle.substr(i, j - i));
        i = j;
    }
    return terms;
}

std::string demo_status_text(const LandingScreen::DemoEntry& entry) {
    if (!entry.demo.status.empty()) return entry.demo.status;
    if (!entry.installing_feature.empty()) return "Installing " + entry.installing_feature + "...";
    if (entry.checking) return "Checking...";
    if (!entry.missing_features.empty()) return "Needs " + join_strings(entry.missing_features, ", ");
    return "Ready";
}

ImU32 demo_status_colour(const LandingScreen::DemoEntry& entry) {
    if (!entry.installing_feature.empty()) return col::caliper_teal_light;
    if (entry.checking) return col::secondary;
    if (!entry.missing_features.empty()) return col::warning;
    return col::secondary;
}

// Case-insensitive compare that orders digit runs by value, so version
// 0.10.0 sorts after 0.9.0 and "Scope 2" before "Scope 10".
int natural_compare(const std::string& a, const std::string& b) {
    auto digit = [](char c) { return std::isdigit((unsigned char)c) != 0; };
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (digit(a[i]) && digit(b[j])) {
            size_t ie = i, je = j;
            while (ie < a.size() && digit(a[ie])) ++ie;
            while (je < b.size() && digit(b[je])) ++je;
            while (i + 1 < ie && a[i] == '0') ++i;   // value, not spelling
            while (j + 1 < je && b[j] == '0') ++j;
            if (ie - i != je - j) return ie - i < je - j ? -1 : 1;
            if (int c = a.compare(i, ie - i, b, j, je - j)) return c < 0 ? -1 : 1;
            i = ie;
            j = je;
            continue;
        }
        const int ca = std::tolower((unsigned char)a[i]);
        const int cb = std::tolower((unsigned char)b[j]);
        if (ca != cb) return ca < cb ? -1 : 1;
        ++i;
        ++j;
    }
    if (i < a.size()) return 1;
    if (j < b.size()) return -1;
    return 0;
}

// Instruments columns; the value is the TableSetupColumn user id.
enum Column { kName = 0, kId = 1, kVersion = 2, kTag = 3, kStatus = 4 };

int status_rank(InstrumentStatus s) {
    switch (s) {
        case InstrumentStatus::Closing:
        case InstrumentStatus::Active:      return 0;
        case InstrumentStatus::Ready:       return 1;
        case InstrumentStatus::Refused:     return 2;
        case InstrumentStatus::Failed:      return 3;
        case InstrumentStatus::Quarantined: return 4;
        case InstrumentStatus::Shadowed:    return 5;
    }
    return 6;
}

const char* status_word(InstrumentStatus s) {
    switch (s) {
        case InstrumentStatus::Ready:       return "READY";
        case InstrumentStatus::Active:      return "ACTIVE";
        case InstrumentStatus::Closing:     return "CLOSING";
        case InstrumentStatus::Refused:     return "REFUSED";
        case InstrumentStatus::Failed:      return "FAILED";
        case InstrumentStatus::Quarantined: return "QUARANTINED";
        case InstrumentStatus::Shadowed:    return "SHADOWED";
    }
    return "UNKNOWN";
}

// Pre-attentive colour: the running instrument is the one teal status, as
// state is teal on the start screen; launchable is secondary; anything that
// cannot launch recedes to faint. No red, no green (SPEC §9).
ImU32 status_colour(InstrumentStatus s) {
    switch (s) {
        case InstrumentStatus::Ready:  return col::secondary;
        case InstrumentStatus::Active: return col::caliper_teal_light;
        default:                       return col::faint;
    }
}

bool launchable(const InstrumentEntry& e) { return e.status == InstrumentStatus::Ready; }

// One of the person's dashboards: a blueprint-based instrument of the open
// workspace, listed under Projects; every other entry is an installed
// instrument.
bool dashboard(const InstrumentLoader& loader, int i) {
    return loader.at(i).manifest.kind == caliper_host::InstrumentKind::Blueprint && loader.in_workspace(i) &&
           loader.at(i).manifest.tag != "Demo";
}

const LandingScreen::SavedRow* saved_row(const LandingScreen::Context& ctx, int index) {
    if (!ctx.saved) return nullptr;
    const auto it = ctx.saved->find(ctx.loader->saved_id(ctx.loader->at(index)));
    return it == ctx.saved->end() ? nullptr : &it->second;
}

bool saved_unavailable(const LandingScreen::Context& ctx, const InstrumentEntry& entry) {
    return (ctx.saved_loading || !ctx.saved_error.empty()) && !ctx.loader->saved_id(entry).empty();
}

const std::string& row_id(const InstrumentEntry& entry, const LandingScreen::SavedRow* saved) {
    return saved ? saved->id : entry.manifest.id;
}

bool any_popup_open() {
    return ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId |
                                           ImGuiPopupFlags_AnyPopupLevel);
}

// Text in one face, size and colour at the cell cursor. The theme's cell
// padding already centres one 15 px line in the 22 px row, and the header
// labels sit at the same point, so cells and heads share a top line.
// Optionally flush right, so figures line up on their last digit.
void cell_text(const char* text, ImFont* face, float size, ImU32 colour,
               bool right_align = false) {
    ImGui::PushFont(face, size);   // null face keeps the current font
    if (right_align) {
        const float w = ImGui::CalcTextSize(text).x;
        const float avail = ImGui::GetContentRegionAvail().x;
        if (avail > w) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + avail - w);
    }
    ImGui::PushStyleColor(ImGuiCol_Text, colour);
    ImGui::TextUnformatted(text);
    ImGui::PopStyleColor();
    ImGui::PopFont();
}

// Same, wrapped at the cell or window edge (paths, reasons, prose).
void cell_wrapped(const char* text, ImFont* face, float size, ImU32 colour) {
    ImGui::PushFont(face, size);
    ImGui::PushStyleColor(ImGuiCol_Text, colour);
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
    ImGui::PopFont();
}

// A faint single line: empty states and placeholders.
void faint_line(const char* text) {
    ImGui::PushStyleColor(ImGuiCol_Text, col::faint);
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
}

// Distance from the line top to the baseline for a face at a size, so runs
// at different sizes on one row can share a baseline.
float ascent(ImFont* face, float size) {
    ImGui::PushFont(face, size);
    const float a = ImGui::GetFontBaked()->Ascent;
    ImGui::PopFont();
    return a;
}

// An empty table keeps its header and says so in a single body row; a
// header with no body would put the bottomrule right on the midrule.
constexpr ImVec2 kEmptyTableSize(0.0f, metric::row * 2.0f + 2.0f);

void empty_row(const char* text) {
    ImGui::TableNextRow(ImGuiTableRowFlags_None, metric::row);
    ImGui::TableNextColumn();
    // The sentence runs across the row, not only the first column.
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float right = ImGui::GetCurrentTable() ? ImGui::GetCurrentTable()->WorkRect.Max.x : dl->GetClipRectMax().x;
    dl->PushClipRect(ImVec2(at.x, dl->GetClipRectMin().y), ImVec2(right, dl->GetClipRectMax().y), false);
    dl->AddText(at, col::faint, text);
    dl->PopClipRect();
    ImGui::Dummy(ImVec2(0.0f, ImGui::GetTextLineHeight()));
}

// Total physical memory in bytes, 0 when the platform will not say.
uint64_t physical_memory_bytes() {
#if defined(__APPLE__)
    uint64_t bytes = 0;
    size_t len = sizeof bytes;
    if (sysctlbyname("hw.memsize", &bytes, &len, nullptr, 0) == 0) return bytes;
    return 0;
#elif defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof st;
    if (GlobalMemoryStatusEx(&st)) return (uint64_t)st.ullTotalPhys;
    return 0;
#elif defined(__linux__)
    struct sysinfo si {};
    if (sysinfo(&si) == 0) return (uint64_t)si.totalram * si.mem_unit;
    return 0;
#else
    return 0;
#endif
}

std::string gigabytes(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f GB",
                  (double)bytes / (1024.0 * 1024.0 * 1024.0));
    return buf;
}


int running_jobs() {
    int n = 0;
    for (const auto& v : caliper_host::host_job_system().views())
        n += v.running ? 1 : 0;
    return n;
}

constexpr size_t kLogCap = 500;   // the log keeps the latest lines only

// ⌘1–⌘4 select the rail's sections in this order (kKeyPane).
constexpr const char* kSectionNames[4] = {"Projects", "Demos", "Instruments", "Sessions"};
constexpr const char* kSectionIds[4] = {"projects", "demos", "instruments", "sessions"};

// The rail: the icon at 96 px, so its teal rim reads at a glance, with half
// its size clear around it (the rail is that wide), then the wordmark.
constexpr float kRailWidth = 200.0f;
constexpr float kIconSize = 96.0f;
constexpr float kIconClear = kIconSize * 0.5f;
constexpr float kRailRow = metric::row + metric::pad;   // a section's row
// The share of a section's width that its list takes beside its inspector:
// the old landing's split (0.62), and halves for Projects, whose detail holds
// the dashboards' table.
constexpr float kListShare = 0.62f;
constexpr float kProjectsShare = 0.5f;
constexpr float kPlate = 24.0f;   // primary_button's documented height
constexpr float kFormField = 360.0f;   // New Project's fields
// Headings track as the site's labels do (letter-spacing .16em, site/landing.css).
constexpr float kHeadingTracking = 0.16f;

// A whole-row hit target as sternbild::table_row_selectable, in the start
// screen's teal: caliper_teal_faint under a hovered or selected row, and a 2 px
// caliper_teal bar at the selected row's left edge. The row's text keeps its
// colour. Returns true on click; *double_clicked is set on a double click.
bool teal_row(const char* id, bool selected, bool* double_clicked = nullptr) {
    const ImVec2 spacing = ImGui::GetStyle().ItemSpacing;
    const float pad_y = ImGui::GetStyle().CellPadding.y;
    ImGui::PushStyleColor(ImGuiCol_Header, col::caliper_teal_faint);
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, col::caliper_teal_faint);
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, col::caliper_teal_faint);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(spacing.x, 2.0f * pad_y));
    const bool pressed = ImGui::Selectable(
        id, selected,
        ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowDoubleClick |
            ImGuiSelectableFlags_AllowOverlap,
        ImVec2(0.0f, metric::row - 2.0f * pad_y));
    ImGui::PopStyleVar();
    ImGui::PopStyleColor(3);
    if (double_clicked)
        *double_clicked = ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);
    if (selected) {
        // The row spans the table's outer padding, which the first column's
        // clip rect leaves out: the bar gets a clip rect of its own, in the
        // rows' vertical clip.
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImVec2 mn = ImGui::GetItemRectMin();
        const ImVec2 mx = ImGui::GetItemRectMax();
        const float x = std::floor(mn.x);
        dl->PushClipRect(ImVec2(x, dl->GetClipRectMin().y), ImVec2(x + 2.0f, dl->GetClipRectMax().y), false);
        dl->AddRectFilled(ImVec2(x, std::floor(mn.y)), ImVec2(x + 2.0f, std::floor(mx.y)), col::caliper_teal);
        dl->PopClipRect();
    }
    return pressed;
}

// The start screen's tables: sternbild::begin_table with the outer padding on,
// across the column's whole width (the column window's padding is the cell
// padding), so the rows' ground, the selection bar and the booktabs rules run
// edge to edge while the text keeps the inset of the headings above it. Ends
// with sternbild::end_table(), which pops the cell padding pushed here.
bool list_table(const char* id, int columns, ImVec2 size, ImGuiTableFlags extra) {
    const ImGuiTableFlags sizing = (extra & ImGuiTableFlags_SizingMask_) ? 0 : ImGuiTableFlags_SizingStretchProp;
    const ImGuiTableFlags flags =
        ImGuiTableFlags_ScrollY | ImGuiTableFlags_NoBordersInBody | ImGuiTableFlags_PadOuterX | sizing | extra;
    ImGui::SetCursorPosX(0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImGui::GetStyle().CellPadding);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, IM_COL32_BLACK_TRANS);
    ImGui::PushStyleColor(ImGuiCol_TableBorderStrong, IM_COL32_BLACK_TRANS);
    const bool open = ImGui::BeginTable(id, columns, flags, ImVec2(ImGui::GetWindowWidth(), size.y));
    ImGui::PopStyleColor(2);
    if (!open) ImGui::PopStyleVar();
    return open;
}

// A heading inside the content area: the title in caliper_teal_light, the UI
// face at the label size, uppercase and tracked as the site does, then the
// subtitle in secondary, on a key-button-tall line over a caliper_teal_rule
// rule across the column's whole width. `right_w` (measured by the caller) leaves room at
// the line's right end, where the cursor is left for a key button; otherwise
// the cursor goes below the rule.
void section_heading(const char* title, const char* subtitle, float right_w = 0.0f) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float width = ImGui::GetContentRegionAvail().x;
    const float line = metric::key_button;
    ImFont* ui = sternbild::fonts().ui;
    const float size = tokens::font::size::label;
    char upper_title[96];
    std::snprintf(upper_title, sizeof upper_title, "%s", upper(title).c_str());
    ImGui::PushFont(ui, size);
    const float text_h = ImGui::GetFontSize();
    ImGui::PopFont();
    const float ty = std::floor(at.y + (line - text_h) * 0.5f);
    const float tracking = kHeadingTracking * size;
    sternbild::text_tracked(dl, ui, size, ImVec2(std::floor(at.x), ty), col::caliper_teal_light, upper_title, tracking);
    float x = at.x + sternbild::text_tracked_width(ui, size, upper_title, tracking);
    if (subtitle && *subtitle) {
        ImGui::PushFont(ui, font_size::ui_small);
        const float sh = ImGui::GetFontSize();
        dl->AddText(ImVec2(std::floor(x + metric::pad * 1.5f), std::floor(at.y + (line - sh) * 0.5f)), col::secondary,
                    subtitle);
        ImGui::PopFont();
    }
    const float rule_y = std::floor(at.y + line + tokens::space::s1);
    const ImVec2 win = ImGui::GetWindowPos();
    sternbild::rule_h(dl, std::floor(win.x), std::floor(win.x + ImGui::GetWindowWidth()), rule_y, col::caliper_teal_rule);
    if (right_w > 0.0f) {
        ImGui::SetCursorScreenPos(ImVec2(at.x + width - right_w, at.y));
        return;
    }
    ImGui::SetCursorScreenPos(ImVec2(at.x, rule_y + 1.0f + metric::pad));
    ImGui::Dummy(ImVec2(0.0f, 0.0f));
}

// After a heading's right-end item: the cursor below the rule of the heading
// that section_heading() drew at `at`.
void heading_done(ImVec2 at) {
    const float rule_y = std::floor(at.y + metric::key_button + tokens::space::s1);
    ImGui::SetCursorScreenPos(ImVec2(at.x, rule_y + 1.0f + metric::pad));
    ImGui::Dummy(ImVec2(0.0f, 0.0f));
}

// A ruled fill-in line (SPEC §6.4): no box, no fill, only a 1 px rule under
// the text that turns caliper_teal while editing. Returns true on Enter.
bool ruled_input(const char* id, const char* hint, std::string* text, float width, bool* active) {
    ImGui::PushStyleColor(ImGuiCol_FrameBg, IM_COL32_BLACK_TRANS);
    ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, IM_COL32_BLACK_TRANS);
    ImGui::PushStyleColor(ImGuiCol_FrameBgActive, IM_COL32_BLACK_TRANS);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(0.0f, ImGui::GetStyle().FramePadding.y));
    ImGui::SetNextItemWidth(width);
    const bool entered = ImGui::InputTextWithHint(id, hint, text->data(), text->capacity() + 1,
                                                  ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_CallbackResize,
                                                  grow_string, text);
    *active = ImGui::IsItemActive();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor(3);
    const ImVec2 mn = ImGui::GetItemRectMin();
    const ImVec2 mx = ImGui::GetItemRectMax();
    sternbild::rule_h(ImGui::GetWindowDrawList(), std::floor(mn.x), std::floor(mx.x), std::floor(mx.y) - 1.0f,
                      *active ? col::caliper_teal : col::rule);
    return entered;
}

// The start screen's one bronze button, New Project: a solid plate in the
// accent with the label in `deep` (the site's .btn-solid), as tall as a key
// button and on the line's text baseline like one, so it sits level with the
// key buttons beside it. Hover lifts it to the accent's hover role; pressed is
// parchment with deep ink; keyboard focus is a caliper_teal outline 3 px out.
bool bronze_button(const char* label) {
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    if (window->SkipItems) return false;
    ImGuiContext& g = *GImGui;
    ImFont* ui = sternbild::fonts().ui;
    ImGui::PushFont(ui, font_size::ui);
    const ImGuiID id = window->GetID(label);
    const ImVec2 text = ImGui::CalcTextSize(label);
    const ImVec2 size(std::ceil(text.x + 2.0f * tokens::space::s3), metric::key_button);
    const float text_y = std::floor((size.y - text.y) * 0.5f);
    const float drop = std::max(0.0f, window->DC.CurrLineTextBaseOffset - text_y);
    const ImVec2 pos(std::floor(window->DC.CursorPos.x), std::floor(window->DC.CursorPos.y + drop));
    const ImRect bb(pos, ImVec2(pos.x + size.x, pos.y + size.y));
    ImGui::ItemSize(ImVec2(size.x, size.y + drop), text_y + drop);
    bool pressed = false;
    if (ImGui::ItemAdd(bb, id)) {
        bool hovered = false, held = false;
        pressed = ImGui::ButtonBehavior(bb, id, &hovered, &held);
        const bool disabled = (ImGui::GetItemFlags() & ImGuiItemFlags_Disabled) != 0;
        ImU32 fill = col::bronze;
        ImU32 ink = col::deep;
        if (disabled) {
            fill = col::rule_faint;
            ink = col::faint;
        } else if (held && hovered) {
            fill = col::parchment;
        } else if (hovered) {
            fill = tokens::role::accent_hover.imu32;
        }
        ImDrawList* dl = window->DrawList;
        dl->AddRectFilled(bb.Min, bb.Max, fill);
        if (!disabled && g.NavId == id && g.NavCursorVisible) {
            const float d = tokens::app::focus_offset;
            dl->AddRect(ImVec2(bb.Min.x - d, bb.Min.y - d), ImVec2(bb.Max.x + d, bb.Max.y + d), col::caliper_teal, 0.0f,
                        0, tokens::rule::width);
        }
        dl->AddText(ImVec2(pos.x + std::floor((size.x - text.x) * 0.5f), pos.y + text_y), ink, label);
    }
    ImGui::PopFont();
    return pressed;
}

// Text cut with an ellipsis at `max_w` from the cursor, in one face and colour.
void clipped_text(const char* text, ImFont* face, float size, ImU32 colour, float max_w) {
    ImGui::PushFont(face, size);
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float h = ImGui::GetTextLineHeight();
    const float w = std::max(1.0f, max_w);
    ImGui::PushStyleColor(ImGuiCol_Text, colour);
    ImGui::RenderTextEllipsis(ImGui::GetWindowDrawList(), at, ImVec2(at.x + w, at.y + h), at.x + w, text, nullptr,
                              nullptr);
    ImGui::PopStyleColor();
    ImGui::Dummy(ImVec2(std::min(w, ImGui::CalcTextSize(text).x), h));
    ImGui::PopFont();
}

// A folder as the start screen shows it: the home folder written "~", as VS
// Code's recent list does.
std::string tilde(const std::string& path) {
#ifdef _WIN32
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    if (!home || !*home) return path;
    const std::string h = std::filesystem::path(home).lexically_normal().string();
    if (path == h) return "~";
    if (path.size() > h.size() && path.compare(0, h.size(), h) == 0 &&
        (path[h.size()] == '/' || path[h.size()] == '\\'))
        return "~" + path.substr(h.size());
    return path;
}

// The Event Log's When column: relative, coarse, recomputed every frame, so it
// never needs a clock and never shows a time zone (VS Code Output, Datadog logs).
std::string ago(double seconds) {
    char buf[32];
    if (seconds < 5.0) return "just now";
    if (seconds < 60.0)
        std::snprintf(buf, sizeof buf, "%d s ago", (int)seconds);
    else if (seconds < 3600.0)
        std::snprintf(buf, sizeof buf, "%d min ago", (int)(seconds / 60.0));
    else if (seconds < 86400.0)
        std::snprintf(buf, sizeof buf, "%d h ago", (int)(seconds / 3600.0));
    else
        std::snprintf(buf, sizeof buf, "%d d ago", (int)(seconds / 86400.0));
    return buf;
}

double now_epoch() {
    using clock = std::chrono::system_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

}  // namespace

// ============================================================================
// Frame
// ============================================================================

std::string LandingScreen::demo_missing_feature_message(const std::string& title,
                                                        const std::vector<std::string>& missing_features) {
    if (missing_features.empty()) return {};
    if (missing_features.size() == 1) {
        const std::string& f = missing_features.front();
        if (f == "examples")
            return title + " requires PyTorch, torchvision, and Caliper Py with caliper.finish in the selected Python. "
                   "Reinstall Caliper Py and the Examples feature with caliper setup examples.";
        return title + " requires the " + f + " Python feature (caliper setup " + f + ")";
    }
    return title + " requires Python features: " + join_strings(missing_features, ", ") +
           " (caliper setup " + join_strings(missing_features, " ") + ")";
}

bool LandingScreen::item_rect(const std::string& name, float rect[4]) const {
    const auto it = item_rects_.find(name);
    if (it == item_rects_.end()) return false;
    for (int i = 0; i < 4; ++i) rect[i] = it->second.v[i];
    return true;
}

const LandingScreen::DemoEntry* LandingScreen::find_selected_demo(const Context& ctx) const {
    if (selected_demo_.empty()) return nullptr;
    for (const DemoEntry& entry : ctx.demos) {
        if (entry.demo.id == selected_demo_) return &entry;
    }
    return nullptr;
}

int LandingScreen::selected_index() const {
    if (pending_select_ >= 0) return pending_select_;
    return section_ == Section::projects ? sel_dashboard_ : sel_instrument_;
}

bool LandingScreen::choose_folder(const std::string& folder) {
    if (folder_for_ == FolderFor::none || folder.empty()) return false;
    chosen_folder_ = folder;
    return true;
}

// ↑ ↓ in the shown list: the recent projects while Search Projects has the
// keys (or the list was clicked last), else the dashboards in Projects; the
// demos, or the instruments.
void LandingScreen::step_list(int step) {
    if (step == 0) return;
    auto move = [step](const auto& rows, auto& sel) {
        if (rows.empty()) return;
        const auto it = std::find(rows.begin(), rows.end(), sel);
        const int last = (int)rows.size() - 1;
        const int cur = it == rows.end() ? -1 : (int)(it - rows.begin());
        const int pos = cur < 0 ? (step > 0 ? 0 : last) : std::clamp(cur + step, 0, last);
        sel = rows[(size_t)pos];
    };
    switch (section_) {
        case Section::projects:
            if (search_active_ || (!command_active_ && recent_keys_)) {
                std::vector<std::string> paths;
                for (const size_t i : recent_shown_) paths.push_back(recent_[i].path);
                move(paths, selected_project_);
            } else {
                move(project_rows_, sel_dashboard_);
            }
            break;
        case Section::demos: move(demo_row_ids_, selected_demo_); break;
        case Section::instruments: move(instrument_rows_, sel_instrument_); break;
        case Section::sessions: return;   // draw_sessions() moves its own rows
    }
    scroll_to_selected_ = true;
}

// Enter: opens the selected row of the shown list, or its top row when nothing
// is selected; a row that cannot open does nothing (its inspector says why).
void LandingScreen::activate(const Context& ctx) {
    auto launch = [&](const std::vector<int>& rows, int& sel) {
        const bool visible = std::find(rows.begin(), rows.end(), sel) != rows.end();
        const int target = visible ? sel : (rows.empty() ? -1 : rows.front());
        if (target >= 0 && ctx.loader && launchable(ctx.loader->at(target))) {
            sel = target;
            pending_launch_ = target;
        }
    };
    switch (section_) {
        case Section::projects:
            if (!enter_from_command_ && recent_keys_) {
                for (const size_t i : recent_shown_)
                    if (recent_[i].path == selected_project_) open_project(recent_[i]);
            } else {
                launch(project_rows_, sel_dashboard_);
            }
            break;
        case Section::demos:
            if (const DemoEntry* demo = find_selected_demo(ctx)) activate_demo(*demo, ctx);
            else if (!demo_rows_.empty()) activate_demo(ctx.demos[demo_rows_.front()], ctx);
            break;
        case Section::instruments: launch(instrument_rows_, sel_instrument_); break;
        case Section::sessions: break;   // draw_sessions() attaches
    }
}

void LandingScreen::activate_demo(const DemoEntry& entry, const Context& ctx) {
    selected_demo_ = entry.demo.id;
    if (!entry.demo.launchable) {
        log("demo", entry.demo.title, entry.demo.launch_note);
        return;
    }
    if (!entry.missing_features.empty()) {
        log("demo", entry.demo.title,
            demo_missing_feature_message(entry.demo.title, entry.missing_features));
        return;
    }
    if (!entry.installing_feature.empty() || entry.checking) return;
    if (ctx.launch_demo) pending_demo_launch_ = entry.demo.id;
}

// A recent project opens when its folder is there and it is not open already.
void LandingScreen::open_project(const RecentRow& row) {
    selected_project_ = row.path;
    if (row.exists && !row.open) pending_open_project_ = row.path;
}

// The folder dialog starts in the selected project's parent folder when it is
// there, else in the home folder (JetBrains' Open starts beside the last
// project).
std::string LandingScreen::dialog_start() const {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (const RecentRow& row : recent_) {
        if (row.path != selected_project_) continue;
        const fs::path parent = fs::path(row.path).parent_path();
        if (!parent.empty() && fs::is_directory(parent, ec)) return parent.string();
    }
#ifdef _WIN32
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    return home && *home ? std::string(home) : std::string(".");
}

// Keeps a row selected in every list while any is visible, so each inspector
// has something to show and Enter has something to open. With nothing
// selected yet, the first launchable row takes the selection; when typing
// hides the selected row, the top match takes it, as in the VS Code palette.
void LandingScreen::keep_selections(const Context& ctx) {
    auto keep = [&](int& sel, const std::vector<int>& rows) {
        if (rows.empty() || std::find(rows.begin(), rows.end(), sel) != rows.end()) return;
        int pick = rows.front();
        if (sel < 0 && ctx.loader) {
            for (const int i : rows) {
                if (launchable(ctx.loader->at(i))) {
                    pick = i;
                    break;
                }
            }
        }
        sel = pick;
        scroll_to_selected_ = true;
    };
    keep(sel_dashboard_, project_rows_);
    keep(sel_instrument_, instrument_rows_);
    if (std::find(demo_row_ids_.begin(), demo_row_ids_.end(), selected_demo_) == demo_row_ids_.end())
        selected_demo_ = demo_row_ids_.empty() ? std::string() : demo_row_ids_.front();

    // The project that just opened takes the selection; otherwise a hidden or
    // missing selection goes to the open project, else the top row.
    const bool opened = ctx.open_project != open_project_;
    open_project_ = ctx.open_project;
    bool visible = false;
    std::string open_row;
    for (const size_t i : recent_shown_) {
        visible = visible || recent_[i].path == selected_project_;
        if (recent_[i].open) open_row = recent_[i].path;
    }
    if (opened && !open_row.empty()) selected_project_ = open_row;
    else if (!visible)
        selected_project_ = !open_row.empty()       ? open_row
                            : recent_shown_.empty() ? std::string()
                                                    : recent_[recent_shown_.front()].path;
}

void LandingScreen::draw(const Context& ctx) {
    item_rects_.clear();
    row_status_.clear();
    inspector_requires_text_.clear();
    // The landing (re)appears on the first frame and after every Home: the
    // recent projects' folders are checked again then.
    const int frame = ImGui::GetFrameCount();
    if (last_frame_ < 0 || frame - last_frame_ > 1) recent_revision_ = ~uint64_t(0);
    last_frame_ = frame;

    const int count = ctx.loader ? ctx.loader->count() : 0;
    if (pending_select_ >= 0 && pending_select_ < count) {
        if (dashboard(*ctx.loader, pending_select_)) sel_dashboard_ = pending_select_;
        else sel_instrument_ = pending_select_;
    }
    pending_select_ = -2;
    if (sel_dashboard_ >= count) sel_dashboard_ = -1;
    if (sel_instrument_ >= count) sel_instrument_ = -1;

    ImGui::PushFont(sternbild::fonts().ui, font_size::ui);
    // ImGui's own keyboard focus outline on this screen is teal, as the
    // screen's own focus marks are.
    ImGui::PushStyleColor(ImGuiCol_NavCursor, col::caliper_teal);

    // Chrome first: both bars, and the jobs tray's strip while it is open,
    // are viewport side bars, so they are submitted before the screen that
    // fills the work area they leave.
    agent_settings_ = ctx.agent_settings;
    has_live_ = ctx.live && ctx.show_live;
    if (has_live_) live_ = *ctx.live;
    show_live_ = ctx.show_live;
    // F5: the attached live session's page, from anywhere on the landing.
    if (has_live_ && ImGui::IsKeyPressed(ImGuiKey_F5, false) && !any_popup_open()) pending_show_live_ = true;
    open_blueprint_ = ctx.show_blueprint ? ctx.open_blueprint : std::string();
    show_blueprint_ = ctx.show_blueprint;
    // F6: the open dashboard's page, from anywhere on the landing.
    if (!open_blueprint_.empty() && ImGui::IsKeyPressed(ImGuiKey_F6, false) && !any_popup_open()) pending_show_blueprint_ = true;
    draw_command_bar();
    draw_status_bar(ctx);
    // The jobs tray's progress bars are state: teal on this screen.
    if (ctx.after_bars) {
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram, col::caliper_teal);
        ctx.after_bars();
        ImGui::PopStyleColor();
    }

    if (ctx.loader) rebuild_rows(ctx);
    else {
        rows_.clear();
        project_rows_.clear();
        instrument_rows_.clear();
        dashboards_ = 0;
    }
    rebuild_demo_rows(ctx);
    rebuild_recent(ctx);
    keep_selections(ctx);

    const bool popup = any_popup_open();
    // ⌘1–⌘4 select a section (JetBrains Welcome screen); the same Cmd/Ctrl
    // chord logic as ⌘K.
    static const ImGuiKey section_keys[4] = {ImGuiKey_1, ImGuiKey_2, ImGuiKey_3, ImGuiKey_4};
    for (int i = 0; i < 4; ++i)
        if (!popup && ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | section_keys[i])) section_ = (Section)i;
    // ⌘R: the Inspector's Restart, while the selected instrument offers it.
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_R) && ctx.loader && section_ == Section::instruments &&
        ctx.loader->restartable(sel_instrument_))
        pending_restart_ = sel_instrument_;
    // F2: Open Project, from anywhere on the landing.
    if (ctx.open_project_folder && ImGui::IsKeyPressed(ImGuiKey_F2, false) && !popup) open_dialog_ = true;
    // F3: New Dashboard, titled by the command line's text (without a leading
    // "new "), from anywhere on the landing.
    if (ctx.new_blueprint && ImGui::IsKeyPressed(ImGuiKey_F3, false) && !popup) {
        pending_new_ = true;
        pending_new_title_ = command_.rfind("new ", 0) == 0 ? command_.substr(4) : command_;
    }
    // F4: Attach Session, from anywhere on the landing.
    if (ctx.sessions && ctx.attach && ImGui::IsKeyPressed(ImGuiKey_F4, false) && !popup) open_sessions_ = true;

    // The shown list takes the arrows, and Enter while no field has the keys
    // (a field reads its own Enter). The keys are claimed so ImGui's nav
    // cursor does not also walk through the rows; the command bar's ↑ ↓
    // buttons add their step.
    if (section_ != Section::sessions && !popup) {
        const bool field = command_active_ || search_active_;
        const ImGuiID owner = ImGui::GetID("##landing_keys");
        ImGui::SetKeyOwner(ImGuiKey_UpArrow, owner);
        ImGui::SetKeyOwner(ImGuiKey_DownArrow, owner);
        int step = select_step_;
        if (ImGui::IsKeyPressed(ImGuiKey_DownArrow, true)) step += 1;
        if (ImGui::IsKeyPressed(ImGuiKey_UpArrow, true)) step -= 1;
        if (!field) {
            ImGui::SetKeyOwner(ImGuiKey_Enter, owner);
            ImGui::SetKeyOwner(ImGuiKey_KeypadEnter, owner);
            if (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false))
                enter_requested_ = true;
        }
        step_list(step);
    }

    draw_body(ctx);
    select_step_ = 0;   // spent by step_list or draw_sessions

    ImGui::PopStyleColor();
    ImGui::PopFont();

    // "new <title>" and Enter on the command line: a new dashboard.
    if (enter_requested_ && enter_from_command_ && ctx.new_blueprint && command_.rfind("new ", 0) == 0) {
        pending_new_ = true;
        pending_new_title_ = command_.substr(4);
        enter_requested_ = enter_from_command_ = false;
    }
    if (pending_new_) {
        pending_new_ = false;
        command_.clear();
        // While the line has the keyboard its own text wins over the buffer,
        // so it reloads the cleared one; otherwise the title stayed in the
        // line and filtered the instruments when the person came back Home.
        if (ImGuiInputTextState* line = ImGui::GetInputTextState(command_id_)) line->ReloadUserBufAndMoveToEnd();
        std::string title = pending_new_title_;
        while (!title.empty() && title.front() == ' ') title.erase(title.begin());
        while (!title.empty() && title.back() == ' ') title.pop_back();
        if (ctx.new_blueprint) ctx.new_blueprint(title);
    }
    if (enter_requested_) {
        activate(ctx);
        enter_requested_ = enter_from_command_ = false;
    }

    // Launch after every window of this frame has ended, so the instrument's
    // initialize() never runs inside a half-built landing frame. A restart
    // is a launch too (it ends in initialize()), so it waits the same way.
    if (!pending_install_feature_.empty()) {
        const std::string feat = std::move(pending_install_feature_);
        pending_install_feature_.clear();
        if (ctx.install_feature) ctx.install_feature(feat);
    }
    if (!pending_demo_update_.empty()) {
        const std::string id = std::move(pending_demo_update_);
        pending_demo_update_.clear();
        if (ctx.update_demo) ctx.update_demo(id);
    }
    if (!pending_demo_launch_.empty()) {
        const std::string demo_id = std::move(pending_demo_launch_);
        pending_demo_launch_.clear();
        if (ctx.launch_demo) ctx.launch_demo(demo_id);
    }
    if (pending_launch_ >= 0) {
        const int i = pending_launch_;
        pending_launch_ = -1;
        if (ctx.loader && ctx.launch && i < ctx.loader->count() &&
            launchable(ctx.loader->at(i)) && !saved_unavailable(ctx, ctx.loader->at(i)))
            ctx.launch(i);
    }
    if (pending_restart_ >= 0) {
        const int i = pending_restart_;
        pending_restart_ = -1;
        if (ctx.loader && ctx.restart && ctx.loader->restartable(i))
            ctx.restart(i);
    }
    // F4 or Attach Session: Sessions shows the live sessions, freshly listed.
    // An attach waits for the end of the frame like a launch: the live page
    // opens on the next frame, never inside this one.
    if (open_sessions_) {
        open_sessions_ = false;
        section_ = Section::sessions;
        if (ctx.sessions) ctx.sessions->refresh(/*force=*/true);
    }
    if (!pending_attach_.empty()) {
        const std::string session = std::move(pending_attach_);
        pending_attach_.clear();
        if (ctx.attach) ctx.attach(session);
    }
    if (!pending_attach_url_.empty()) {
        const std::string link = std::move(pending_attach_url_);
        pending_attach_url_.clear();
        if (ctx.attach_url) ctx.attach_url(link);
    }
    if (pending_show_live_) {
        pending_show_live_ = false;
        if (has_live_ && show_live_) show_live_();
    }
    if (pending_show_blueprint_) {
        pending_show_blueprint_ = false;
        if (!open_blueprint_.empty() && show_blueprint_) show_blueprint_();
    }
    if (!pending_open_project_.empty()) {
        const std::string folder = std::move(pending_open_project_);
        pending_open_project_.clear();
        if (ctx.open_project_folder) ctx.open_project_folder(folder);
    }
    if (!pending_remove_recent_.empty()) {
        const std::string folder = std::move(pending_remove_recent_);
        pending_remove_recent_.clear();
        if (ctx.remove_recent) ctx.remove_recent(folder);
    }
}

void LandingScreen::log(std::string event, std::string object,
                        std::string detail) {
    log_.push_back({now_epoch(), std::move(event), std::move(object),
                    std::move(detail)});
    if (log_.size() > kLogCap)
        log_.erase(log_.begin(),
                   log_.begin() + (std::ptrdiff_t)(log_.size() - kLogCap));
}

// ============================================================================
// Command bar
// ============================================================================

// Command bar of key buttons (Bloomberg command line and function keys): the
// line filters the Instruments table as you type and Enter launches, and each
// action that drives it is a button holding its key, so nothing has to be
// remembered (recognition over recall) and no label repeats a button. The
// bar holds the actions; the status bar holds only facts about the machine.
void LandingScreen::draw_command_bar() {
    ImFont* mono = sternbild::fonts().mono;

    // ⌘K on macOS, Ctrl+K elsewhere: ImGui swaps Cmd and Ctrl at the event
    // level when io.ConfigMacOSXBehaviors is set (the Apple default), so
    // ImGuiMod_Ctrl is the Command key there and one chord serves both.
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_K))
        focus_command_ = true;

    // The rail shows the logo, so the bar starts with the command line.
    sternbild::command_bar_begin();

    // The prompt: a mono › in teal light, marking where keys go.
    ImGui::PushFont(mono, font_size::mono);
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, col::caliper_teal_light);
    ImGui::TextUnformatted(kPrompt);
    ImGui::PopStyleColor();
    ImGui::SameLine(0.0f, metric::pad * 0.75f);

    // The field is a ruled fill-in line (SPEC §6.4): no box, no fill, only a
    // 1 px rule under the text that turns caliper_teal while editing.
    const ImGuiID command_id = ImGui::GetID("##command");
    command_id_ = command_id;
    const bool was_active = ImGui::GetActiveID() == command_id;
    const bool esc = ImGui::IsKeyPressed(ImGuiKey_Escape, false);
    if (focus_command_) {
        ImGui::SetKeyboardFocusHere();
        focus_command_ = false;
    }
    ImGui::PushStyleColor(ImGuiCol_FrameBg, IM_COL32_BLACK_TRANS);
    ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, IM_COL32_BLACK_TRANS);
    ImGui::PushStyleColor(ImGuiCol_FrameBgActive, IM_COL32_BLACK_TRANS);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,
                        ImVec2(0.0f, ImGui::GetStyle().FramePadding.y));
    // The hint names what the line filters in the section that shows. In
    // Sessions it filters nothing there; it still filters the other sections
    // and takes "new <title>", so the hint names the line itself.
    static const char* const hints[4] = {"Filter Dashboards", "Filter Demos", "Filter Instruments", "Command"};
    ImGui::SetNextItemWidth(320.0f);
    const bool entered = ImGui::InputTextWithHint(
        "##command", hints[(int)section_],
        command_.data(), command_.capacity() + 1,
        ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_CallbackResize,
        grow_string, &command_);
    command_active_ = ImGui::IsItemActive();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor(3);
    {
        const ImVec2 mn = ImGui::GetItemRectMin();
        const ImVec2 mx = ImGui::GetItemRectMax();
        sternbild::rule_h(ImGui::GetWindowDrawList(), std::floor(mn.x),
                          std::floor(mx.x), std::floor(mx.y) - 1.0f,
                          command_active_ ? col::caliper_teal : col::rule);
    }
    ImGui::PopFont();

    if (entered) {
        enter_requested_ = true;
        enter_from_command_ = true;
    }
    // Esc cancels the line in one press: clear the filter and leave the field
    // for the list (ImGui's own Esc only reverts the edit). With the field
    // idle, Esc still clears a standing filter, so one key always returns to
    // the full list.
    if (esc && was_active) {
        command_.clear();
        command_active_ = false;
    } else if (esc && !command_.empty() && !ImGui::GetIO().WantTextInput && !any_popup_open()) {
        command_.clear();
    }

    // Right-aligned: the live-run indicator (SPEC §6.5, reduced) and the
    // command line's key buttons, each doing exactly what its key does.
    // ImGui has no right-to-left flow and the theme's widths are its own, so
    // the block is placed by its width last frame. The ↑ ↓ pair joins only
    // when it fits; a click on a row selects it all the same.
    ImGui::SameLine(0.0f, metric::gap);
    const float avail = ImGui::GetContentRegionAvail().x;
    const bool updown_fits =
        command_right_w_ > 0.0f && avail >= command_right_w_ + updown_w_;
    {
        const float block_w = command_right_w_ + (updown_fits ? updown_w_ : 0.0f);
        if (command_right_w_ > 0.0f && avail > block_w)
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + avail - block_w);
    }
    const float right_x0 = ImGui::GetCursorScreenPos().x;
    // The attached live session (it stays attached while the landing shows):
    // the live diamond, filled and breathing while its script runs and
    // outlined once it has ended, as on the live page; its script; and F5
    // Live page, the way back to its page.
    if (has_live_) {
        ImGui::Dummy(ImVec2(8.0f, ImGui::GetFrameHeight()));
        const ImVec2 mn = ImGui::GetItemRectMin();
        const ImVec2 mx = ImGui::GetItemRectMax();
        const float phase = (float)std::fmod(ImGui::GetTime(), 2.4) / 2.4f;
        const float alpha = live_.ended ? 1.0f : 0.725f + 0.275f * std::cos(phase * 6.2831853f);
        sternbild::diamond(ImGui::GetWindowDrawList(),
                           ImVec2(std::floor((mn.x + mx.x) * 0.5f), std::floor((mn.y + mx.y) * 0.5f)), 4.0f,
                           sternbild::with_alpha(col::parchment, (int)(255.0f * alpha)), !live_.ended);
        ImGui::SameLine(0.0f, metric::pad);
        ImGui::AlignTextToFramePadding();
        ImGui::PushStyleColor(ImGuiCol_Text, col::secondary);
        ImGui::TextUnformatted(live_.script.empty() ? live_.session.c_str() : live_.script.c_str());
        ImGui::PopStyleColor();
        if (live_.ended) {
            ImGui::SameLine(0.0f, metric::pad);
            ImGui::PushStyleColor(ImGuiCol_Text, col::parchment);
            ImGui::TextUnformatted("SESSION ENDED");
            ImGui::PopStyleColor();
        }
        ImGui::SameLine(0.0f, metric::pad);
        if (sternbild::key_button("F5", "Live page")) pending_show_live_ = true;
        ImGui::SameLine(0.0f, metric::gap);
    }
    // The builder session's open dashboard: its title and F6 Dashboard, the
    // way back to its page.
    if (!open_blueprint_.empty()) {
        ImGui::AlignTextToFramePadding();
        ImGui::PushStyleColor(ImGuiCol_Text, col::secondary);
        ImGui::TextUnformatted(open_blueprint_.c_str());
        ImGui::PopStyleColor();
        ImGui::SameLine(0.0f, metric::pad);
        if (sternbild::key_button("F6", "Dashboard")) pending_show_blueprint_ = true;
        ImGui::SameLine(0.0f, metric::gap);
    }
    if (const int jobs = running_jobs(); jobs > 0) {
        // The live diamond, filled while work runs. Its opacity breathes
        // 100% -> 45% -> 100% over 2.4 s (SPEC §6.5), so liveness reads
        // before the count is read.
        ImGui::Dummy(ImVec2(8.0f, ImGui::GetFrameHeight()));
        const ImVec2 mn = ImGui::GetItemRectMin();
        const ImVec2 mx = ImGui::GetItemRectMax();
        const float phase = (float)std::fmod(ImGui::GetTime(), 2.4) / 2.4f;
        const float alpha = 0.725f + 0.275f * std::cos(phase * 6.2831853f);
        sternbild::diamond(ImGui::GetWindowDrawList(),
                           ImVec2(std::floor((mn.x + mx.x) * 0.5f),
                                  std::floor((mn.y + mx.y) * 0.5f)),
                           4.0f,
                           sternbild::with_alpha(col::parchment, (int)(255.0f * alpha)),
                           true);
        ImGui::SameLine(0.0f, metric::pad);
        char text[48];
        std::snprintf(text, sizeof text, jobs == 1 ? "%d job running"
                                                   : "%d jobs running", jobs);
        ImGui::AlignTextToFramePadding();
        ImGui::PushStyleColor(ImGuiCol_Text, col::secondary);
        ImGui::TextUnformatted(text);
        ImGui::PopStyleColor();
        ImGui::SameLine(0.0f, metric::gap);
    }
    // ⌘K: focus the command line (applied next frame, like the chord).
    if (sternbild::key_button(key(kKeyCommand), "Command")) focus_command_ = true;
    // ↑ ↓: move the selection of the shown list one row, as the arrows do.
    // Drawn when they fit, and once at start-up so their width is known.
    const bool updown_drawn = updown_fits || updown_w_ == 0.0f;
    if (updown_drawn) {
        const float x = ImGui::GetItemRectMax().x;
        const bool any = section_ == Section::projects      ? !recent_shown_.empty() || !project_rows_.empty()
                         : section_ == Section::demos       ? !demo_row_ids_.empty()
                         : section_ == Section::instruments ? !instrument_rows_.empty()
                                                            : false;
        const char* none = "no rows to select";
        ImGui::SameLine(0.0f, metric::pad);
        if (sternbild::key_button(key(kKeyUp), nullptr, any, none)) select_step_ -= 1;
        if (any) ImGui::SetItemTooltip("Previous item");
        ImGui::SameLine(0.0f, metric::pad * 0.5f);
        if (sternbild::key_button(key(kKeyDown), nullptr, any, none)) select_step_ += 1;
        if (any) ImGui::SetItemTooltip("Next item");
        updown_w_ = ImGui::GetItemRectMax().x - x;   // gap included
    }
    // esc: clear the filter, as Esc does from the line. With no filter there
    // is nothing to clear, and it says so.
    ImGui::SameLine(0.0f, metric::pad);
    if (sternbild::key_button(key(kKeyEscape), "Clear", !command_.empty(),
                              "no filter to clear"))
        command_.clear();
    // ⌘, Agent: the widget agent's settings, the landing's way in to them.
    if (agent_settings_) {
        ImGui::SameLine(0.0f, metric::pad);
        if (sternbild::key_button(key(kKeyAgent), "Agent")) agent_settings_();
    }
    command_right_w_ = ImGui::GetItemRectMax().x - right_x0 -
                       (updown_drawn ? updown_w_ : 0.0f);

    sternbild::command_bar_end();
}

// ============================================================================
// Rows
// ============================================================================

void LandingScreen::rebuild_rows(const Context& ctx) {
    const InstrumentLoader& loader = *ctx.loader;
    // Space-separated terms, all of which must appear (case-insensitive) in
    // the name, id or tag: "embed train" narrows the way a terminal filter
    // does; a single term is a plain substring match.
    const std::vector<std::string> terms = split_filter_terms(command_);

    rows_.clear();
    for (int i = 0; i < loader.count(); ++i) {
        const auto& m = loader.at(i).manifest;
        if (m.tag == "Demo" && loader.at(i).status == InstrumentStatus::Shadowed) continue;
        if (!terms.empty()) {
            const std::string hay =
                lower(m.name) + '\n' + lower(m.id) + '\n' + lower(m.tag) + '\n' +
                lower(row_id(loader.at(i), saved_row(ctx, i)));
            bool all = true;
            for (const auto& t : terms) all = all && hay.find(t) != std::string::npos;
            if (!all) continue;
        }
        rows_.push_back(i);
    }

    // The table's sort column first, then tag, then name; stable, so equal
    // rows keep the loader's order and nothing reshuffles between frames.
    const int column = sort_column_;
    const bool descending = sort_descending_;
    auto key_compare = [&](int ia, int ib) {
        const auto& a = loader.at(ia);
        const auto& b = loader.at(ib);
        switch (column) {
            case kName:    return natural_compare(a.manifest.name, b.manifest.name);
            case kId:      return natural_compare(row_id(a, saved_row(ctx, ia)), row_id(b, saved_row(ctx, ib)));
            case kVersion:
                return natural_compare(a.manifest.version, b.manifest.version);
            case kStatus:  return status_rank(a.status) - status_rank(b.status);
            default:       return natural_compare(a.manifest.tag, b.manifest.tag);
        }
    };
    std::stable_sort(rows_.begin(), rows_.end(), [&](int ia, int ib) {
        const InstrumentEntry& a = loader.at(ia);
        const InstrumentEntry& b = loader.at(ib);
        if (int c = key_compare(ia, ib)) return descending ? c > 0 : c < 0;
        if (int c = natural_compare(a.manifest.tag, b.manifest.tag)) return c < 0;
        return natural_compare(a.manifest.name, b.manifest.name) < 0;
    });

    // The person's dashboards (Projects) apart from the installed instruments
    // (Instruments).
    const auto first_instrument = std::stable_partition(
        rows_.begin(), rows_.end(), [&](int i) { return dashboard(loader, i); });
    project_rows_.assign(rows_.begin(), first_instrument);
    instrument_rows_.assign(first_instrument, rows_.end());
    dashboards_ = 0;
    for (int i = 0; i < loader.count(); ++i) dashboards_ += dashboard(loader, i);
}

void LandingScreen::rebuild_demo_rows(const Context& ctx) {
    const std::vector<std::string> terms = split_filter_terms(command_);
    demo_rows_.clear();
    demo_row_ids_.clear();
    for (size_t i = 0; i < ctx.demos.size(); ++i) {
        const BuiltInDemo& d = ctx.demos[i].demo;
        if (!terms.empty()) {
            const std::string hay = lower(d.title) + '\n' + lower(d.id) + '\n' +
                                    lower(d.summary) + '\n' +
                                    lower(join_strings(d.part_names, " "));
            bool all = true;
            for (const auto& t : terms) all = all && hay.find(t) != std::string::npos;
            if (!all) continue;
        }
        demo_rows_.push_back(i);
        demo_row_ids_.push_back(d.id);
    }
}

// The recent projects as Projects lists them: each folder's name, its parent
// with the home folder written "~", whether it is there (checked when the list
// changes and when the screen appears, not every frame), whether it is the
// open project, and which rows Search Projects matches (every term, in any
// case, in the name or the path).
void LandingScreen::rebuild_recent(const Context& ctx) {
    namespace fs = std::filesystem;
    const bool changed = recent_revision_ != ctx.recent_revision || !ctx.recent;
    if (changed) {
        recent_revision_ = ctx.recent_revision;
        recent_.clear();
        if (ctx.recent) {
            for (const caliper_host::RecentProject& p : *ctx.recent) {
                RecentRow row;
                row.path = p.path;
                const fs::path path(p.path);
                row.name = path.filename().string();
                if (row.name.empty()) row.name = p.path;
                row.parent = tilde(path.parent_path().string());
                std::error_code ec;
                row.exists = fs::is_directory(path, ec);
                recent_.push_back(std::move(row));
            }
        }
    }
    // Which row is the open project, worked out again when the list or the
    // project changes (it reads the disk). The open project is there: the
    // session makes a new --workspace folder after the list has checked it.
    if (changed || recent_open_for_ != ctx.open_project) {
        recent_open_for_ = ctx.open_project;
        for (RecentRow& row : recent_) {
            row.open = !ctx.open_project.empty() && caliper_host::same_project(row.path, ctx.open_project);
            row.exists = row.exists || row.open;
        }
    }
    const std::vector<std::string> terms = split_filter_terms(project_search_);
    recent_shown_.clear();
    recent_text_.clear();
    for (size_t i = 0; i < recent_.size(); ++i) {
        const std::string hay = lower(recent_[i].name) + '\n' + lower(recent_[i].path);
        bool all = true;
        for (const auto& t : terms) all = all && hay.find(t) != std::string::npos;
        if (!all) continue;
        recent_shown_.push_back(i);
        if (!recent_text_.empty()) recent_text_ += ',';
        recent_text_ += recent_[i].name;
        if (recent_[i].open) recent_text_ += ":OPEN";
        else if (!recent_[i].exists) recent_text_ += ":NOT FOUND";
    }
}

// ============================================================================
// Body
// ============================================================================

// The screen between the bars: one undecorated window over the work area they
// leave (work_area.h), with the rail at its left and the shown section beside
// it. The command and status bars and the jobs tray are viewport side bars, so
// the window never runs under a bar that has just appeared.
void LandingScreen::draw_body(const Context& ctx) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    const ImRect area = caliper_host::work_area();
    ImGui::SetNextWindowPos(area.Min);
    ImGui::SetNextWindowSize(ImVec2(area.GetWidth(), std::max(1.0f, area.GetHeight())));
    ImGui::SetNextWindowViewport(vp->ID);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::Begin("##sternbild_landing", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                     ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus |
                     ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PopStyleVar(3);

    const float rail_x1 = std::floor(area.Min.x + kRailWidth);
    draw_rail(ctx, area.Min.x, area.Min.y, rail_x1, area.Max.y);
    content_rect_[0] = rail_x1 + 1.0f;
    content_rect_[1] = area.Min.y;
    content_rect_[2] = area.Max.x;
    content_rect_[3] = area.Max.y;

    if (open_dialog_) {
        open_dialog_ = false;
        if (ctx.open_project_folder && folder_for_ == FolderFor::none)
            open_folder_dialog(FolderFor::open_project, dialog_start());
    }

    // The section's content, one gap in from every edge, as a list and its
    // inspector side by side (overview first, details on demand).
    const float x0 = rail_x1 + 1.0f + metric::gap, y0 = area.Min.y + metric::gap;
    const float x1 = area.Max.x - metric::gap, y1 = area.Max.y - metric::gap;
    // The columns start one cell padding out, so their text lines up with the
    // top row's while their rules and rows reach a little past it.
    const float inset = ImGui::GetStyle().CellPadding.x;
    auto columns = [&](float top, float share, const auto& left, const auto& right) {
        const float w = std::max(1.0f, x1 - x0 + 2.0f * inset);
        const float h = std::max(1.0f, y1 - top);
        const float left_w = std::floor((w - metric::gap) * share);
        const ImGuiWindowFlags flags =
            ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoBackground;
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ImGui::GetStyle().CellPadding.x, 0.0f));
        ImGui::SetCursorScreenPos(ImVec2(x0 - inset, top));
        if (ImGui::BeginChild("##list", ImVec2(left_w, h), ImGuiChildFlags_AlwaysUseWindowPadding, flags)) left();
        ImGui::EndChild();
        ImGui::SetCursorScreenPos(ImVec2(x0 - inset + left_w + metric::gap, top));
        if (ImGui::BeginChild("##detail", ImVec2(w - left_w - metric::gap, h), ImGuiChildFlags_AlwaysUseWindowPadding, flags)) right();
        ImGui::EndChild();
        ImGui::PopStyleVar();
    };
    ImGui::PushID(kSectionIds[(int)section_]);
    switch (section_) {
        case Section::projects: {
            draw_projects(ctx, x0, y0, x1, y1);
            const float top = ImGui::GetCursorScreenPos().y;
            columns(top, kProjectsShare, [&] { draw_recent(ctx); }, [&] { draw_project_detail(ctx); });
            break;
        }
        case Section::demos:
            columns(y0, kListShare, [&] { draw_demos(ctx); }, [&] {
                if (const DemoEntry* demo = find_selected_demo(ctx)) draw_demo_inspector(*demo, ctx);
                else {
                    section_heading("Inspector", "none selected");
                    faint_line("Select a demo.");
                }
            });
            break;
        case Section::instruments:
            columns(y0, kListShare, [&] { draw_instruments(ctx); }, [&] { draw_inspector(ctx); });
            break;
        case Section::sessions: {
            const ImGuiWindowFlags flags =
                ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoBackground;
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ImGui::GetStyle().CellPadding.x, 0.0f));
            ImGui::SetCursorScreenPos(ImVec2(x0 - inset, y0));
            if (ImGui::BeginChild("##sessions_list", ImVec2(std::max(1.0f, x1 - x0 + 2.0f * inset), std::max(1.0f, y1 - y0)),
                                  ImGuiChildFlags_AlwaysUseWindowPadding, flags))
                draw_sessions(ctx);
            ImGui::EndChild();
            ImGui::PopStyleVar();
            break;
        }
    }
    ImGui::PopID();

    draw_new_project(ctx);
    draw_folder_dialog(FolderFor::open_project);
    ImGui::End();
}

// The rail (JetBrains Welcome screen): the Caliper icon in full colour at
// 96 px with half its size clear around it, CALIPER in Caliper Display under
// it and the version in faint, then the four sections. A flat ground one step
// deeper than the content, parted from it by a caliper_teal_rule line. The
// selected section has the selected rows' caliper_teal_faint ground with a
// 2 px caliper_teal bar at its left edge, parchment text and its key in
// bronze; the others are muted. ⌘1–⌘4 select them as a click does.
void LandingScreen::draw_rail(const Context& ctx, float x0, float y0, float x1, float y1) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, y1), col::deep);
    sternbild::rule_v(dl, x1, y0, y1, col::caliper_teal_rule);
    const float cx = std::floor((x0 + x1) * 0.5f);
    float y = y0 + kIconClear;
    if (ImTextureData* icon = caliper_host::app_icon_texture())
        dl->AddImage(icon->GetTexRef(), ImVec2(cx - kIconSize * 0.5f, y), ImVec2(cx + kIconSize * 0.5f, y + kIconSize));
    y += kIconSize + kIconClear;
    y += sternbild::wordmark_centred(dl, ImVec2(cx, y), col::parchment);
    if (ctx.version && *ctx.version) {
        ImGui::PushFont(sternbild::fonts().ui, font_size::ui_small);
        const ImVec2 size = ImGui::CalcTextSize(ctx.version);
        dl->AddText(ImVec2(std::floor(cx - size.x * 0.5f), std::floor(y)), col::faint, ctx.version);
        y += size.y;
        ImGui::PopFont();
    }
    y += tokens::space::s8;

    ImFont* ui = sternbild::fonts().ui;
    ImFont* mono = sternbild::fonts().mono;
    for (int i = 0; i < 4; ++i) {
        const bool selected = (int)section_ == i;
        const ImVec2 mn(x0, std::floor(y));
        const ImVec2 mx(x1, std::floor(y + kRailRow));
        ImGui::SetCursorScreenPos(mn);
        ImGui::PushID(i);
        if (ImGui::InvisibleButton("##section", ImVec2(mx.x - mn.x, mx.y - mn.y))) section_ = (Section)i;
        const bool hovered = ImGui::IsItemHovered();
        ImGui::PopID();
        remember_rect(std::string("section:") + kSectionIds[i]);
        if (hovered || selected) dl->AddRectFilled(mn, mx, col::caliper_teal_faint);
        if (selected) dl->AddRectFilled(mn, ImVec2(mn.x + 2.0f, mx.y), col::caliper_teal);
        ImGui::PushFont(ui, font_size::ui);
        const float th = ImGui::GetFontSize();
        dl->AddText(ImVec2(mn.x + tokens::space::s4, std::floor(mn.y + (kRailRow - th) * 0.5f)),
                    selected || hovered ? col::parchment : col::secondary, kSectionNames[i]);
        ImGui::PopFont();
        ImGui::PushFont(mono, font_size::ui_small);
        const char* k = key(kKeyPane[i]);
        const ImVec2 ks = ImGui::CalcTextSize(k);
        dl->AddText(ImVec2(std::floor(mx.x - tokens::space::s4 - ks.x), std::floor(mn.y + (kRailRow - ks.y) * 0.5f)),
                    selected ? col::bronze : col::faint, k);
        ImGui::PopFont();
        y += kRailRow;
    }
}

// Projects' top row (JetBrains Welcome screen): Search Projects, which filters
// the list as the person types, then New Project (the screen's one bronze
// button), F2 Open Project and F4 Attach Session, at the row's right end.
// Leaves the cursor at the top of the list and the detail under it.
void LandingScreen::draw_projects(const Context& ctx, float x0, float y0, float x1, float /*y1*/) {
    ImGui::SetCursorScreenPos(ImVec2(x0, y0));
    ImGui::AlignTextToFramePadding();
    if (focus_search_) {
        ImGui::SetKeyboardFocusHere();
        focus_search_ = false;
    }
    const float field_w = std::max(tokens::space::s18 * 2.0f, x1 - x0 - project_buttons_w_ - metric::gap * 2.0f);
    const bool was_active = search_active_;
    const ImGuiID search_id = ImGui::GetID("##project_search");
    const bool editing = ImGui::GetActiveID() == search_id;
    const bool esc = editing && ImGui::IsKeyPressed(ImGuiKey_Escape, false);
    ImGui::PushFont(sternbild::fonts().ui, font_size::ui);
    if (ruled_input("##project_search", "Search Projects", &project_search_, field_w, &search_active_)) {
        enter_requested_ = true;
        recent_keys_ = true;
    }
    ImGui::PopFont();
    remember_rect("search");
    if (search_active_ && !was_active) recent_keys_ = true;
    if (esc) project_search_.clear();

    // The buttons, placed by their width last frame (ImGui has no
    // right-to-left flow).
    ImGui::SameLine(0.0f, metric::gap);
    if (project_buttons_w_ > 0.0f) ImGui::SetCursorScreenPos(ImVec2(x1 - project_buttons_w_, ImGui::GetCursorScreenPos().y));
    const float bx0 = ImGui::GetCursorScreenPos().x;
    if (bronze_button("New Project")) new_project_open_ = true;
    remember_rect("button:new-project");
    ImGui::SameLine(0.0f, metric::pad);
    if (sternbild::key_button("F2", "Open Project", (bool)ctx.open_project_folder, "projects are not available in this build"))
        open_dialog_ = true;
    remember_rect("button:open-project");
    ImGui::SameLine(0.0f, metric::pad);
    if (sternbild::key_button("F4", "Attach Session", ctx.sessions && ctx.attach,
                              "live sessions are not available in this build"))
        open_sessions_ = true;
    remember_rect("button:attach-session");
    project_buttons_w_ = ImGui::GetItemRectMax().x - bx0;
    ImGui::SetCursorScreenPos(ImVec2(x0, ImGui::GetItemRectMax().y + metric::gap));
}

// The recent projects, newest first: one row per project with its folder name
// and, muted, its parent folder (VS Code Recent), the full path on hover.
// OPEN marks the open project in teal light; a folder that is gone is faint,
// NOT FOUND, and does not open. A click selects, a double click or Enter
// opens, and the row's menu has Open and Remove from Recent Projects.
void LandingScreen::draw_recent(const Context& ctx) {
    ImFont* ui = sternbild::fonts().ui;
    section_heading("Recent Projects", nullptr);
    if (recent_.empty()) {
        // VS Code: "You have no recent folders, open a folder to start."
        faint_line("No recent projects.");
        ImGui::Dummy(ImVec2(0.0f, tokens::space::s1));
        if (sternbild::key_button("F2", "Open Project", (bool)ctx.open_project_folder,
                                  "projects are not available in this build"))
            open_dialog_ = true;
        remember_rect("empty:open-project");
        return;
    }
    ImGui::PushFont(ui, font_size::ui);
    const float status_w = ImGui::CalcTextSize("NOT FOUND").x;
    ImGui::PopFont();
    const float height = std::max(kEmptyTableSize.y, ImGui::GetContentRegionAvail().y);
    if (!list_table("##recent", 2, ImVec2(0.0f, height),
                                ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_NoSavedSettings))
        return;
    ImGui::TableSetupColumn("Project", ImGuiTableColumnFlags_WidthStretch, 1.0f);
    ImGui::TableSetupColumn("Status", ImGuiTableColumnFlags_WidthFixed, status_w);
    for (const size_t i : recent_shown_) {
        const RecentRow& row = recent_[i];
        const bool selected = row.path == selected_project_;
        ImGui::PushID(row.path.c_str());
        ImGui::TableNextRow(ImGuiTableRowFlags_None, metric::row);
        ImGui::TableNextColumn();
        const float cell_x = ImGui::GetCursorPosX();
        const float cell_w = ImGui::GetContentRegionAvail().x;
        bool double_clicked = false;
        if (teal_row("##recent", selected, &double_clicked)) {
            selected_project_ = row.path;
            recent_keys_ = true;
        }
        remember_item("recent:" + row.name);
        ImGui::SetItemTooltip("%s", row.path.c_str());
        if (ImGui::BeginPopupContextItem("##recent_menu")) {
            selected_project_ = row.path;
            if (ImGui::MenuItem("Open", nullptr, false, row.exists && !row.open)) open_project(row);
            remember_item("menu:open");
            if (ImGui::MenuItem("Remove from Recent Projects")) pending_remove_recent_ = row.path;
            remember_item("menu:remove-recent");
            ImGui::EndPopup();
        }
        if (double_clicked) open_project(row);
        if (selected && scroll_to_selected_) {
            const ImVec2 clip_min = ImGui::GetWindowDrawList()->GetClipRectMin();
            const ImVec2 clip_max = ImGui::GetWindowDrawList()->GetClipRectMax();
            if (ImGui::GetItemRectMin().y < clip_min.y || ImGui::GetItemRectMax().y > clip_max.y)
                ImGui::SetScrollHereY(0.5f);
        }
        ImGui::SameLine();
        ImGui::SetCursorPosX(cell_x);
        ImGui::PushFont(ui, font_size::ui);
        const float name_w = std::min(ImGui::CalcTextSize(row.name.c_str()).x, cell_w);
        ImGui::PopFont();
        clipped_text(row.name.c_str(), ui, font_size::ui, row.exists ? col::parchment : col::faint, name_w);
        if (name_w + metric::gap < cell_w) {
            ImGui::SameLine(0.0f, metric::pad * 1.5f);
            clipped_text(row.parent.c_str(), ui, font_size::ui, row.exists ? col::secondary : col::faint,
                         cell_w - name_w - metric::pad * 1.5f);
        }
        ImGui::TableNextColumn();
        if (row.open) cell_text("OPEN", ui, font_size::ui, col::caliper_teal_light);
        else if (!row.exists) cell_text("NOT FOUND", ui, font_size::ui, col::faint);
        ImGui::PopID();
    }
    if (recent_shown_.empty()) empty_row(("No projects match \"" + project_search_ + "\".").c_str());
    sternbild::end_table();
    if (section_ == Section::projects && recent_keys_) scroll_to_selected_ = false;
}

// The selected project: its folder name and full path, then for the open
// project its dashboards with F3 New Dashboard and the selected dashboard's
// actions, as the Inspector offers them; a project that is not open shows an
// Open button instead, and a folder that is gone says so.
void LandingScreen::draw_project_detail(const Context& ctx) {
    const RecentRow* row = nullptr;
    for (const RecentRow& r : recent_)
        if (r.path == selected_project_) row = &r;
    if (!row) return;
    ImFont* ui = sternbild::fonts().ui;
    ImFont* mono = sternbild::fonts().mono;
    ImGui::PushFont(ui, tokens::font::size::name);
    ImGui::PushStyleColor(ImGuiCol_Text, row->exists ? col::parchment : col::faint);
    ImGui::TextUnformatted(row->name.c_str());
    ImGui::PopStyleColor();
    ImGui::PopFont();
    // The full path on one line, with the home folder written "~" and an
    // ellipsis where the column ends; the whole path on hover.
    const std::string shown = tilde(row->path);
    clipped_text(shown.c_str(), mono, font_size::mono, col::secondary, ImGui::GetContentRegionAvail().x);
    ImGui::SetItemTooltip("%s", row->path.c_str());
    ImGui::Dummy(ImVec2(0.0f, metric::gap));

    if (!row->open) {
        ImGui::BeginDisabled(!row->exists || !ctx.open_project_folder);
        if (sternbild::primary_button("Open", ImVec2(0.0f, kPlate), recent_keys_ ? key(kKeyEnter) : nullptr))
            open_project(*row);
        remember_rect("project:open");
        ImGui::EndDisabled();
        if (!row->exists) {
            ImGui::SameLine(0.0f, metric::gap);
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + std::max(0.0f, (kPlate - ImGui::GetTextLineHeight()) * 0.5f));
            faint_line("The folder is not there.");
        }
        return;
    }

    // The open project's dashboards, with F3 New Dashboard at the heading's
    // right end.
    const ImVec2 heading_at = ImGui::GetCursorScreenPos();
    const std::string count = dashboards_ == 1 ? std::string("1 dashboard") : std::to_string(dashboards_) + " dashboards";
    section_heading("Dashboards", count.c_str(), std::max(1.0f, new_dashboard_w_));
    const float bx = ImGui::GetCursorScreenPos().x;
    if (sternbild::key_button("F3", "New Dashboard", (bool)ctx.new_blueprint, "the builder is not in this build")) {
        pending_new_ = true;
        pending_new_title_ = command_.rfind("new ", 0) == 0 ? command_.substr(4) : command_;
    }
    remember_rect("button:new-dashboard");
    new_dashboard_w_ = ImGui::GetItemRectMax().x - bx;
    heading_done(heading_at);
    const bool selected = ctx.loader &&
                          std::find(project_rows_.begin(), project_rows_.end(), sel_dashboard_) != project_rows_.end();
    const float footer_h = selected ? kPlate + 2.0f * metric::pad : 0.0f;
    const float need = metric::row * (1.0f + (float)std::max<size_t>(1, project_rows_.size())) + 2.0f;
    const float h = std::max(kEmptyTableSize.y, std::min(need, ImGui::GetContentRegionAvail().y - footer_h));
    if (ctx.loader) draw_dashboards(ctx, h);
    if (selected) {
        ImGui::Dummy(ImVec2(0.0f, metric::pad));
        draw_launch_footer(sel_dashboard_, ctx);
    }
}

// Demos (JetBrains Learn, VS Code Walkthroughs, Rerun Examples): the built-in
// demos with title, parts and readiness status. A click selects, a double
// click or Enter launches a ready demo. A demo keeps its own workspace under
// app data and does not enter the recent projects.
void LandingScreen::draw_demos(const Context& ctx) {
    ImFont* ui = sternbild::fonts().ui;
    {
        const std::string subtitle = ctx.demos.size() == 1 ? std::string("1 demo")
                                                           : std::to_string(ctx.demos.size()) + " demos";
        section_heading("Demos", subtitle.c_str());
    }
    const float height = std::max(kEmptyTableSize.y, ImGui::GetContentRegionAvail().y);
    if (!list_table("##demos", 3, ImVec2(0.0f, height),
                                ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_NoSavedSettings))
        return;
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("Demo", ImGuiTableColumnFlags_WidthFixed | ImGuiTableColumnFlags_NoHide, 96.0f);
    ImGui::TableSetupColumn("Parts", ImGuiTableColumnFlags_WidthStretch, 1.0f);
    ImGui::TableSetupColumn("Status", ImGuiTableColumnFlags_WidthStretch, 1.25f);
    sternbild::table_header_row(/*top_rule=*/false);   // the heading's rule stands in for it
    for (const size_t idx : demo_rows_) {
        const DemoEntry& entry = ctx.demos[idx];
        const BuiltInDemo& d = entry.demo;
        const bool selected = !selected_demo_.empty() && selected_demo_ == d.id;
        ImGui::PushID(d.id.c_str());
        ImGui::TableNextRow(ImGuiTableRowFlags_None, metric::row);
        ImGui::TableNextColumn();
        const float cell_x = ImGui::GetCursorPosX();
        bool double_clicked = false;
        if (teal_row("##demo", selected, &double_clicked)) selected_demo_ = d.id;
        {
            const ImVec2 mn = ImGui::GetItemRectMin();
            const ImVec2 mx = ImGui::GetItemRectMax();
            item_rects_["demo:" + d.id] = Rect4{{mn.x, mn.y, mx.x - mn.x, mx.y - mn.y}};
        }
        if (double_clicked) activate_demo(entry, ctx);
        if (selected && scroll_to_selected_) {
            const ImVec2 clip_min = ImGui::GetWindowDrawList()->GetClipRectMin();
            const ImVec2 clip_max = ImGui::GetWindowDrawList()->GetClipRectMax();
            if (ImGui::GetItemRectMin().y < clip_min.y || ImGui::GetItemRectMax().y > clip_max.y)
                ImGui::SetScrollHereY(0.5f);
            scroll_to_selected_ = false;
        }
        ImGui::SameLine();
        ImGui::SetCursorPosX(cell_x);
        cell_text(d.title.c_str(), ui, font_size::ui, col::parchment);
        ImGui::TableNextColumn();
        const std::string parts = d.part_names.empty() ? std::string("none")
                                                       : join_strings(d.part_names, ", ");
        clipped_text(parts.c_str(), ui, font_size::ui, d.part_names.empty() ? col::faint : col::secondary,
                     ImGui::GetContentRegionAvail().x);
        ImGui::TableNextColumn();
        const std::string status = demo_status_text(entry);
        cell_text(status.c_str(), ui, font_size::ui, demo_status_colour(entry));
        ImGui::PopID();
    }
    if (demo_rows_.empty())
        empty_row(ctx.demos.empty() ? "No demos." : ("No demos match \"" + command_ + "\".").c_str());
    sternbild::end_table();
}

// The open project's dashboards in Projects: name, id and status, as the
// Instruments rows show them, with the same selection and hover.
void LandingScreen::draw_dashboards(const Context& ctx, float height) {
    const InstrumentLoader& loader = *ctx.loader;
    ImFont* ui = sternbild::fonts().ui;
    ImFont* mono = sternbild::fonts().mono;
    if (!list_table("##dashboards", 3, ImVec2(0.0f, height),
                                ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_NoSavedSettings))
        return;
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("Dashboard", ImGuiTableColumnFlags_WidthFixed | ImGuiTableColumnFlags_NoHide, 150.0f);
    ImGui::TableSetupColumn("Id", ImGuiTableColumnFlags_WidthFixed);
    ImGui::TableSetupColumn("Status", ImGuiTableColumnFlags_WidthStretch, 1.0f);
    sternbild::table_header_row(/*top_rule=*/false);   // the heading's rule stands in for it
    for (const int idx : project_rows_) {
        const InstrumentEntry& e = loader.at(idx);
        const auto* saved = saved_row(ctx, idx);
        const bool selected = idx == sel_dashboard_;
        ImGui::PushID(idx);
        ImGui::TableNextRow(ImGuiTableRowFlags_None, metric::row);
        ImGui::TableNextColumn();
        const float cell_x = ImGui::GetCursorPosX();
        bool double_clicked = false;
        if (teal_row("##dash", selected, &double_clicked)) {
            sel_dashboard_ = idx;
            recent_keys_ = false;
        }
        if (saved) remember_item("instrument:" + saved->id);
        if (double_clicked && launchable(e)) pending_launch_ = idx;
        if (selected && scroll_to_selected_) {
            const ImVec2 clip_min = ImGui::GetWindowDrawList()->GetClipRectMin();
            const ImVec2 clip_max = ImGui::GetWindowDrawList()->GetClipRectMax();
            if (ImGui::GetItemRectMin().y < clip_min.y || ImGui::GetItemRectMax().y > clip_max.y)
                ImGui::SetScrollHereY(0.5f);
            scroll_to_selected_ = false;
        }
        ImGui::SameLine();
        ImGui::SetCursorPosX(cell_x);
        cell_text(e.manifest.name.c_str(), ui, font_size::ui, col::parchment);
        ImGui::TableNextColumn();
        cell_text(row_id(e, saved).c_str(), mono, font_size::mono, col::secondary);
        ImGui::TableNextColumn();
        draw_row_status(e, saved, selected, ctx);
        ImGui::PopID();
    }
    if (project_rows_.empty())
        empty_row(dashboards_ == 0 ? "No dashboards." : ("No dashboards match \"" + command_ + "\".").c_str());
    sternbild::end_table();
}

// Sessions (F4 Attach Session): the live sessions of training scripts on this
// machine, read from their session files (<app data>/live/<pid>.json), and
// the streams of caliper.serve() from their stream files (<app data>/streams/
// <pid>.json, state "stream", attached by their stream URL), relisted once a
// second, as a dense table like Instruments: script, pid, start
// time, state and the views it shows. The live core's listing rules apply: a
// killed script's row is reclaimed (its file and shared memory go) at the next
// listing, and a closing or already-viewed one stays, marked, and cannot be
// attached. ↑↓ move, Enter or a double click attaches; under the table the
// ⏎ Attach plate (disabled with the reason beside it when the row cannot
// attach) and the stream link field.
bool LandingScreen::attached(const caliper_live::SessionEntry& e) const {
    return has_live_ && !live_.session.empty() && e.session == live_.session;
}

void LandingScreen::draw_sessions(const Context& ctx) {
    if (!ctx.sessions || !ctx.attach) {
        section_heading("Sessions", nullptr);
        faint_line("Live sessions are not available in this build.");
        return;
    }
    caliper_live::SessionList& list = *ctx.sessions;
    list.refresh();
    const auto& rows = list.sessions();
    {
        char subtitle[64];
        const int n = (int)rows.size();
        std::snprintf(subtitle, sizeof subtitle, n == 1 ? "%d session" : "%d sessions", n);
        section_heading("Sessions", subtitle);
    }
    ImFont* ui = sternbild::fonts().ui;
    ImFont* mono = sternbild::fonts().mono;

    // The selection follows the token, so a relist that reorders or drops rows
    // keeps it; with none, the first row that can attach takes it.
    int sel = list.find(session_selected_);
    if (sel < 0 && !rows.empty()) {
        sel = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (caliper_live::can_attach(rows[i]) || attached(rows[i])) {
                sel = (int)i;
                break;
            }
        }
    }

    // The section's keys, claimed like the other lists' so ImGui's nav cursor
    // does not also act on them. While a field has the keys, they are its own.
    bool attach = false;
    if (!any_popup_open() && !stream_link_active_ && !command_active_) {
        const ImGuiID owner = ImGui::GetID("##session_keys");
        for (const ImGuiKey k : {ImGuiKey_UpArrow, ImGuiKey_DownArrow, ImGuiKey_Enter, ImGuiKey_KeypadEnter})
            ImGui::SetKeyOwner(k, owner);
        int step = select_step_;
        if (ImGui::IsKeyPressed(ImGuiKey_DownArrow, true)) step += 1;
        if (ImGui::IsKeyPressed(ImGuiKey_UpArrow, true)) step -= 1;
        if (step != 0 && !rows.empty()) {
            sel = std::clamp(sel + step, 0, (int)rows.size() - 1);
            scroll_to_session_ = true;
        }
        attach = ImGui::IsKeyPressed(ImGuiKey_Enter, false) ||
                 ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false);
    }

    // The footer is the plate and a padding above and below it, as in the
    // Inspector (plus the stream link row when the host takes links); the
    // table takes the rest of the section.
    const float footer_h =
        kPlate + 2.0f * metric::pad + (ctx.attach_url ? kPlate + metric::gap : 0.0f);
    const float table_y = ImGui::GetCursorPosY();
    const float table_h =
        std::max(metric::row * 2.0f, ImGui::GetContentRegionAvail().y - footer_h);
    if (list_table("##sessions", 5, ImVec2(0.0f, table_h),
                               ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("Script", ImGuiTableColumnFlags_WidthFixed, 150.0f);
        ImGui::TableSetupColumn(">Pid", ImGuiTableColumnFlags_WidthFixed, 56.0f);
        ImGui::TableSetupColumn("Started", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("State", ImGuiTableColumnFlags_WidthFixed, 110.0f);
        ImGui::TableSetupColumn("Views", ImGuiTableColumnFlags_WidthStretch);
        sternbild::table_header_row(/*top_rule=*/false);   // the heading's rule stands in for it

        for (int i = 0; i < (int)rows.size(); ++i) {
            const caliper_live::SessionEntry& e = rows[(size_t)i];
            const bool selected = i == sel;
            const bool here = attached(e);
            const bool can = here || caliper_live::can_attach(e);
            ImGui::PushID(e.session.c_str());
            ImGui::TableNextRow(ImGuiTableRowFlags_None, metric::row);

            ImGui::TableNextColumn();
            const float cell_x = ImGui::GetCursorPosX();
            bool double_clicked = false;
            if (teal_row("##row", selected, &double_clicked)) sel = i;
            if (double_clicked && can) {
                sel = i;
                attach = true;
            }
            if (selected && scroll_to_session_) {
                const ImVec2 clip_min = ImGui::GetWindowDrawList()->GetClipRectMin();
                const ImVec2 clip_max = ImGui::GetWindowDrawList()->GetClipRectMax();
                if (ImGui::GetItemRectMin().y < clip_min.y ||
                    ImGui::GetItemRectMax().y > clip_max.y)
                    ImGui::SetScrollHereY(0.5f);
            }

            // A row that cannot attach recedes to faint, like an instrument
            // that cannot launch; its STATE says why.
            const ImU32 ink = can ? col::parchment : col::faint;
            const ImU32 meta = can ? col::secondary : col::faint;
            ImGui::SameLine();
            ImGui::SetCursorPosX(cell_x);
            cell_text(e.script.empty() ? e.session.c_str() : e.script.c_str(), ui, font_size::ui, ink);
            ImGui::TableNextColumn();
            cell_text(std::to_string(e.pid).c_str(), mono, font_size::mono, ink, true);
            ImGui::TableNextColumn();
            const std::string started = caliper_live::clock_time(e.start_unix_ms) + "  " +
                                        caliper_live::age_text(e.start_unix_ms);
            cell_text(started.c_str(), mono, font_size::mono, meta);
            ImGui::TableNextColumn();
            // The attached session's state is the live mark, in teal light.
            cell_text(here ? "attached" : caliper_live::state_text(e).c_str(), ui, font_size::ui,
                      here ? col::caliper_teal_light : meta);
            ImGui::TableNextColumn();
            cell_text(caliper_live::view_names(e).c_str(), mono, font_size::mono, meta);
            ImGui::PopID();
        }
        if (rows.empty())
            empty_row(list.error().empty()
                          ? "No live sessions. A script opens one on its first "
                            "caliper.show() or caliper.serve(), and it is listed here while it runs."
                          : list.error().c_str());
        sternbild::end_table();
    }
    scroll_to_session_ = false;
    session_selected_ = sel >= 0 ? rows[(size_t)sel].session : std::string();

    // Footer: ⏎ Attach, disabled with the reason beside it when the selected
    // row cannot attach.
    ImGui::SetCursorPosY(table_y + table_h + metric::pad);
    const caliper_live::SessionEntry* cur = sel >= 0 ? &rows[(size_t)sel] : nullptr;
    const bool cur_attached = cur && attached(*cur);
    const bool can = cur && (cur_attached || caliper_live::can_attach(*cur));
    const float button_y = ImGui::GetCursorPosY();
    ImGui::BeginDisabled(!can);
    // The attached session's row opens its page, as F5 Live page does.
    if (sternbild::primary_button(cur_attached ? "Live page" : "Attach", ImVec2(0.0f, kPlate), key(kKeyEnter)))
        attach = true;
    remember_rect("session:attach");
    ImGui::EndDisabled();
    if (!can) {
        const char* reason = "no session to attach to";
        if (cur) {
            switch (caliper_live::session_state(*cur)) {
                case caliper_live::SessionState::Viewed:
                    reason = "another viewer is attached (one per session)";
                    break;
                case caliper_live::SessionState::Closing:
                    reason = "the script is closing its session";
                    break;
                case caliper_live::SessionState::Incompatible:
                    reason = "written by another Caliper version";
                    break;
                default:
                    break;
            }
        }
        // The plate gave its label's line to the row, so the reason sits on it.
        ImGui::SameLine(0.0f, metric::gap);
        ImGui::PushStyleColor(ImGuiCol_Text, col::faint);
        ImGui::TextUnformatted(reason);
        ImGui::PopStyleColor();
    }

    // A stream on this machine by its link (wire protocol v3), for a script
    // that streams with caliper.serve(): Enter in the field or Attach link.
    if (ctx.attach_url) {
        ImGui::SetCursorPosY(button_y + kPlate + metric::gap);
        ImGui::SetNextItemWidth(std::max(160.0f, ImGui::GetContentRegionAvail().x - 120.0f));
        const bool entered = ImGui::InputTextWithHint(
            "##stream_link", "or a stream link: http://127.0.0.1:<port>/?token=...",
            stream_link_.data(), stream_link_.capacity() + 1,
            ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_CallbackResize,
            grow_string, &stream_link_);
        stream_link_active_ = ImGui::IsItemActive();
        ImGui::SameLine(0.0f, metric::gap);
        ImGui::BeginDisabled(stream_link_.empty());
        const bool clicked = sternbild::word_button("Attach link");
        ImGui::EndDisabled();
        if ((entered || clicked) && !stream_link_.empty()) pending_attach_url_ = stream_link_;
    }

    // A caliper.serve() stream's row attaches by its stream URL, as a pasted
    // link does; the token in it is never shown. The attached session's row
    // shows its page.
    if (attach && can) {
        if (cur_attached) pending_show_live_ = true;
        else if (!cur->stream_url.empty() && ctx.attach_url) pending_attach_url_ = cur->stream_url;
        else if (cur->stream_url.empty()) pending_attach_ = cur->session;
    }
}

// Instruments: the overview (Shneiderman). Dense table (Bloomberg, W&B run
// tables): tabular mono figures for ids and versions, a sortable header, row
// hover, the selected row in bronze, full-row hit targets (Fitts), ↑↓ to move
// and Enter or a double click to launch.
void LandingScreen::draw_instruments(const Context& ctx) {
    const InstrumentLoader* loader = ctx.loader;
    // The installed instruments: every entry but the workspace's dashboards,
    // which Projects lists.
    const int installed = (loader ? loader->count() : 0) - dashboards_;
    {
        int unavailable = 0;
        for (int i = 0; loader && i < loader->count(); ++i)
            unavailable += !dashboard(*loader, i) && !launchable(loader->at(i)) &&
                           loader->at(i).status != InstrumentStatus::Active;
        char subtitle[64];
        if (unavailable > 0)
            std::snprintf(subtitle, sizeof subtitle,
                          "%d installed \xc2\xb7 %d unavailable", installed, unavailable);
        else
            std::snprintf(subtitle, sizeof subtitle, "%d installed", installed);
        section_heading("Instruments", subtitle);
    }
    ImFont* ui = sternbild::fonts().ui;
    ImFont* mono = sternbild::fonts().mono;

    if (!loader || installed <= 0) {
        faint_line("No instruments found. Drop a dylib + <name>.caliper.toml "
                   "into the instruments folder.");
        return;
    }
    const std::vector<int>& shown = instrument_rows_;

    // An empty result keeps the header (the columns stay legible) and says
    // so in the body, instead of a blank list.
    const ImVec2 size = shown.empty() ? kEmptyTableSize : ImVec2(0.0f, 0.0f);
    // Columns sit tight on their content, terminal style; the last column
    // takes the slack so the eye never crosses a gap to reach the next value.
    // ID auto-fits; VERSION leaves room for the sort chevron. No saved
    // settings: only the sort column was persisted, which reordered the
    // columns after a restart; the column order and the tag sort are fixed.
    if (list_table("##instruments", 5, size,
                               ImGuiTableFlags_Sortable |
                                   ImGuiTableFlags_SizingFixedFit |
                                   ImGuiTableFlags_NoSavedSettings)) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("Name",
                                ImGuiTableColumnFlags_WidthFixed |
                                    ImGuiTableColumnFlags_NoHide,
                                150.0f, kName);
        ImGui::TableSetupColumn("Id", ImGuiTableColumnFlags_WidthFixed, 0.0f, kId);
        // '>' marks a numeric column: the theme right-aligns its head over
        // the right-aligned figures and does not draw the marker.
        ImGui::TableSetupColumn(">Version", ImGuiTableColumnFlags_WidthFixed, 64.0f,
                                kVersion);
        ImGui::TableSetupColumn("Tag",
                                ImGuiTableColumnFlags_WidthFixed |
                                    ImGuiTableColumnFlags_DefaultSort,
                                80.0f, kTag);
        ImGui::TableSetupColumn("Status", ImGuiTableColumnFlags_WidthStretch, 1.0f,
                                kStatus);

        // A header that looks sortable sorts: clicking a column re-sorts the
        // rows (tag, then name, break ties) for the session.
        if (ImGuiTableSortSpecs* specs = ImGui::TableGetSortSpecs()) {
            if (specs->SpecsCount > 0) {
                const ImGuiTableColumnSortSpecs& s = specs->Specs[0];
                const int column = (int)s.ColumnUserID;
                const bool descending =
                    s.SortDirection == ImGuiSortDirection_Descending;
                if (column != sort_column_ || descending != sort_descending_) {
                    sort_column_ = column;
                    sort_descending_ = descending;
                    rebuild_rows(ctx);
                }
            }
            specs->SpecsDirty = false;
        }
        sternbild::table_header_row(/*top_rule=*/false);   // the heading's rule stands in for it

        for (const int idx : shown) {
            const InstrumentEntry& e = loader->at(idx);
            const auto* saved = saved_row(ctx, idx);
            const bool selected = idx == sel_instrument_;
            ImGui::PushID(idx);
            ImGui::TableNextRow(ImGuiTableRowFlags_None, metric::row);

            ImGui::TableNextColumn();
            const float cell_x = ImGui::GetCursorPosX();
            bool double_clicked = false;
            if (teal_row("##row", selected, &double_clicked)) sel_instrument_ = idx;
            if (saved) remember_item("instrument:" + saved->id);
            if (double_clicked && launchable(e)) pending_launch_ = idx;

            // Keep a keyboard-moved selection in view. The cell clip rect of an
            // unfrozen row starts below the frozen header, so a row hidden
            // under the header counts as out of view too; centring it avoids
            // landing it right back under the header.
            if (selected && scroll_to_selected_) {
                const ImVec2 clip_min = ImGui::GetWindowDrawList()->GetClipRectMin();
                const ImVec2 clip_max = ImGui::GetWindowDrawList()->GetClipRectMax();
                if (ImGui::GetItemRectMin().y < clip_min.y ||
                    ImGui::GetItemRectMax().y > clip_max.y)
                    ImGui::SetScrollHereY(0.5f);
            }

            // The row hit target spans the row; the cell text starts at the
            // cell's own left edge, aligned with its header.
            ImGui::SameLine();
            ImGui::SetCursorPosX(cell_x);
            cell_text(e.manifest.name.c_str(), ui, font_size::ui, col::parchment);
            ImGui::TableNextColumn();
            cell_text(row_id(e, saved).c_str(), mono, font_size::mono, col::secondary);
            ImGui::TableNextColumn();
            cell_text(e.manifest.version.c_str(), mono, font_size::mono, col::parchment, true);
            ImGui::TableNextColumn();
            cell_text(e.manifest.tag.c_str(), ui, font_size::ui, col::secondary);
            ImGui::TableNextColumn();
            draw_row_status(e, saved, selected, ctx);
            ImGui::PopID();
        }
        if (shown.empty())
            empty_row(("No instruments match \"" + command_ + "\".").c_str());
        sternbild::end_table();
    }
    scroll_to_selected_ = false;
}

void LandingScreen::draw_row_status(const InstrumentEntry& entry, const SavedRow* saved, bool selected, const Context& ctx) {
    (void)selected;   // the row's bar and ground mark the selection; its text keeps its colour
    if (saved_unavailable(ctx, entry)) {
        if (ctx.saved_loading) {
            // Progress is state: teal.
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, col::caliper_teal);
            ImGui::ProgressBar(-static_cast<float>(ImGui::GetTime()), ImVec2(-1, ImGui::GetTextLineHeight()), "Loading");
            ImGui::PopStyleColor();
        } else
            ImGui::TextUnformatted(ctx.saved_error.c_str());
        row_status_[ctx.loader->saved_id(entry)] = ctx.saved_loading ? "Loading" : ctx.saved_error;
        return;
    }
    std::string status = status_word(entry.status);
    if (saved && saved->original) status += " · Original";
    if (saved && saved->dirty) status += " · unsaved";
    cell_text(status.c_str(), sternbild::fonts().ui, font_size::ui, status_colour(entry.status));
    if (saved) row_status_[saved->id] = std::move(status);
}

void LandingScreen::remember_item(const std::string& name) {
    if (!ImGui::IsItemVisible()) return;
    const ImDrawList* list = ImGui::GetWindowDrawList();
    const ImVec2 mn = ImMax(ImGui::GetItemRectMin(), list->GetClipRectMin());
    const ImVec2 mx = ImMin(ImGui::GetItemRectMax(), list->GetClipRectMax());
    if (mn.x >= mx.x || mn.y >= mx.y) return;
    item_rects_[name] = Rect4{{mn.x, mn.y, mx.x - mn.x, mx.y - mn.y}};
}

// The last item's whole rectangle, clipped or not (buttons and rail rows).
void LandingScreen::remember_rect(const std::string& name) {
    const ImVec2 mn = ImGui::GetItemRectMin();
    const ImVec2 mx = ImGui::GetItemRectMax();
    item_rects_[name] = Rect4{{mn.x, mn.y, mx.x - mn.x, mx.y - mn.y}};
}

void LandingScreen::draw_file_actions(const SavedRow& row, const Context& ctx) {
    ImGui::SameLine(0.0f, metric::gap);
    if (sternbild::word_button("Actions")) ImGui::OpenPopup("##instrument_actions");
    remember_item("instrument-actions");
    if (ImGui::BeginPopup("##instrument_actions")) {
        auto item = [&](const char* label, const char* name, FileAction action) {
            if (ImGui::MenuItem(label)) ctx.file_action(action, row.id);
            remember_item(name);
        };
        item("Open as Copy", "action:open-copy", FileAction::open_copy);
        item("Duplicate", "action:duplicate", FileAction::duplicate);
        if (!row.read_only) {
            item("Rename", "action:rename", FileAction::rename);
            item("Remove", "action:remove", FileAction::remove);
        }
        ImGui::EndPopup();
    }
}

// Inspector: details on demand (Shneiderman) for the selected row, as a
// two-column definition list that scrolls on its own, over a fixed footer
// holding the one primary action (Fitts: a single target per column, always in
// the same place and never scrolled out of reach by a long summary).
void LandingScreen::draw_inspector(const Context& ctx) {
    const InstrumentLoader* loader = ctx.loader;
    const bool any = loader && sel_instrument_ >= 0 && sel_instrument_ < loader->count();
    section_heading("Inspector", any ? loader->at(sel_instrument_).manifest.name.c_str() : "none selected");
    if (loader && ctx.stop_instrument) {
        for (const auto& closing : loader->closing_catalog_entries()) {
            ImGui::PushID(closing->manifest.id.c_str());
            ImGui::Text("Closing %s", closing->manifest.name.c_str());
            ImGui::SameLine();
            if (ImGui::Button("Stop")) ctx.stop_instrument(closing->manifest.id);
            ImGui::PopID();
        }
    }
    if (!any) {
        faint_line("Select an instrument.");
        return;
    }
    const InstrumentEntry& e = loader->at(sel_instrument_);

    const auto* saved = saved_row(ctx, sel_instrument_);
    if (saved && saved->read_only) faint_line("Original. Make a copy to rename or remove it.");

    // The footer is the plate and a padding above and below it; the list
    // takes the rest of the column.
    const float footer_h = kPlate + 2.0f * metric::pad;
    const float table_y = ImGui::GetCursorPosY();
    const float table_h =
        std::max(metric::row, ImGui::GetContentRegionAvail().y - footer_h);
    if (list_table("##inspector", 2, ImVec2(0.0f, table_h), ImGuiTableFlags_SizingFixedFit)) {
        draw_inspector_rows(e, ctx);
        sternbild::end_table();
    }
    ImGui::SetCursorPosY(table_y + table_h + metric::pad);
    draw_launch_footer(sel_instrument_, ctx);
}

// The one ⏎ Launch (or Open, for a saved dashboard) plate, its key inside it,
// since Enter on the list or the command line does the same. Disabled when the
// row cannot launch, with the reason beside it in faint (honesty: a disabled
// control says why); one line, cut with an ellipsis, since the STATUS row
// carries the full text. A quarantined instrument says instead what brings it
// back: after a C++ exception (the stack unwound, nothing is corrupt) a ⌘R
// Restart key button that unloads and relaunches it; after a signal (memory
// may be corrupt) only a restart of Caliper itself.
void LandingScreen::draw_launch_footer(int index, const Context& ctx) {
    const InstrumentLoader* loader = ctx.loader;
    if (!loader || index < 0 || index >= loader->count()) return;
    const InstrumentEntry& e = loader->at(index);
    const auto* saved = saved_row(ctx, index);
    const bool ready = launchable(e) && !saved_unavailable(ctx, e);
    const float button_y = ImGui::GetCursorPosY();
    ImGui::BeginDisabled(!ready);
    if (sternbild::primary_button(saved ? "Open" : "Launch", ImVec2(0.0f, kPlate), key(kKeyEnter)))
        pending_launch_ = index;
    remember_rect("inspector:primary");
    ImGui::EndDisabled();
    if (saved && ctx.file_action) draw_file_actions(*saved, ctx);
    if (!ready && loader->restartable(index)) {
        // key_button sits on the plate's text baseline, so the two share a
        // line without any offset here.
        ImGui::SameLine(0.0f, metric::gap);
        if (sternbild::key_button(key(kKeyRestart), "Restart"))
            pending_restart_ = index;
    } else if (e.process && ctx.stop_instrument && e.status != InstrumentStatus::Active) {
        ImGui::SameLine(0.0f, metric::gap);
        if (ImGui::Button("Stop")) ctx.stop_instrument(e.manifest.id);
    } else if (!ready) {
        ImGui::SameLine(0.0f, metric::gap);
        const float text_h = ImGui::GetTextLineHeight();
        ImGui::SetCursorPosY(button_y + std::max(0.0f, (kPlate - text_h) * 0.5f));
        const char* reason = e.status == InstrumentStatus::Active ? "running"
                             : e.status == InstrumentStatus::Quarantined
                                 ? "restart Caliper to reload"
                             : e.status_text.empty() ? "not available"
                                                     : e.status_text.c_str();
        const ImVec2 at = ImGui::GetCursorScreenPos();
        const float w = std::max(1.0f, ImGui::GetContentRegionAvail().x);
        ImGui::PushStyleColor(ImGuiCol_Text, col::faint);
        ImGui::RenderTextEllipsis(ImGui::GetWindowDrawList(), at,
                                  ImVec2(at.x + w, at.y + text_h), at.x + w, reason,
                                  nullptr, nullptr);
        ImGui::PopStyleColor();
        ImGui::Dummy(ImVec2(w, text_h));
    }
}

// The Inspector's definition rows: label (small uppercase secondary) left,
// value right, one row per manifest field, in manifest order.
void LandingScreen::draw_inspector_rows(const caliper_host::InstrumentEntry& e, const Context& ctx) {
    const auto& m = e.manifest;
    ImFont* ui = sternbild::fonts().ui;
    ImFont* mono = sternbild::fonts().mono;

    ImGui::TableSetupColumn("Field", ImGuiTableColumnFlags_WidthFixed, 110.0f);
    ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch);

    // A definition row: label (small uppercase secondary) left, value right.
    // The label is a size smaller than the value, so it is lowered onto the
    // value's baseline rather than sharing its top.
    const float label_dy = std::max(
        0.0f, ascent(ui, font_size::ui) - ascent(ui, font_size::ui_small));
    auto field = [label_dy](const char* name) {
        ImGui::TableNextRow(ImGuiTableRowFlags_None, metric::row);
        ImGui::TableNextColumn();
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + label_dy);
        sternbild::label(name);
        ImGui::TableNextColumn();
    };
    // Service lists: one id per line in mono, each line its own item so the
    // row grows with the list; an empty list says "none" in faint.
    auto list = [&](const std::vector<std::string>& items) {
        if (items.empty()) cell_text("none", mono, font_size::mono, col::faint);
        for (const auto& s : items)
            cell_text(s.c_str(), mono, font_size::mono, col::parchment);
    };
    // Optional strings: absent values are said, not left blank.
    auto mono_value = [&](const std::string& s, const char* absent) {
        if (s.empty()) cell_text(absent, mono, font_size::mono, col::faint);
        else cell_text(s.c_str(), mono, font_size::mono, col::parchment);
    };

    field("Name");
    cell_wrapped(m.name.c_str(), ui, font_size::ui, col::parchment);
    field("Id");
    mono_value(m.id, "unknown");
    field("Version");
    mono_value(m.version, "unknown");
    field("Tag");
    if (m.tag.empty()) cell_text("none", ui, font_size::ui, col::faint);
    else cell_text(m.tag.c_str(), ui, font_size::ui, col::parchment);
    if (m.kind == InstrumentKind::Blueprint) {
        // A blueprint-based instrument is data: its kind, its blueprint's facts and its
        // file, in place of a library's epoch, services and binary.
        field("Kind");
        cell_text("blueprint", mono, font_size::mono, col::parchment);
        BlueprintInstrumentFacts facts;
        const bool known = !e.blueprint_path.empty() && ctx.blueprint_facts && ctx.blueprint_facts(e, &facts);
        if (known && facts.error.empty()) {
            field("Blueprint format");
            cell_text(std::to_string(facts.format).c_str(), mono, font_size::mono, col::parchment);
            field("Panels");
            cell_text(std::to_string(facts.panels).c_str(), mono, font_size::mono, col::parchment);
            field("Sources");
            cell_text(std::to_string(facts.sources).c_str(), mono, font_size::mono, col::parchment);
        }
        field("Min host");
        mono_value(m.min_host, "none");
        field("Blueprint");
        const std::string blueprint = e.blueprint_path.empty() ? std::string("missing")
                                 : ctx.shown_path       ? ctx.shown_path(e.blueprint_path)
                                                        : e.blueprint_path;
        cell_wrapped(blueprint.c_str(), mono, font_size::mono, col::faint);
        field("Status");
        cell_text(status_word(e.status), ui, font_size::ui, status_colour(e.status));
        if (!launchable(e) && !e.status_text.empty())
            cell_wrapped(e.status_text.c_str(), ui, font_size::ui, col::faint);
        else if (known && !facts.error.empty())
            cell_wrapped(facts.error.c_str(), ui, font_size::ui, col::faint);
        field("Summary");
        if (m.summary.empty()) cell_text("none", ui, font_size::ui, col::faint);
        else cell_wrapped(m.summary.c_str(), ui, font_size::ui, col::parchment);
        return;
    }
    field("ABI epoch");
    cell_text(std::to_string(m.abi_epoch).c_str(), mono, font_size::mono,
              col::parchment);
    field("Min host");
    mono_value(m.min_host, "none");
    field("Libtorch");
    mono_value(m.torch, "none");
    field("Required");
    list(m.required_services);
    field("Optional");
    list(m.optional_services);
    field("Data schema");
    mono_value(m.data_schema ? std::to_string(m.data_schema) : std::string(),
               "none");
    field("SDK");
    mono_value(m.sdk, "unknown");
    field("Binary");
    cell_wrapped(e.dylib_path.empty() ? "missing" : e.dylib_path.c_str(), mono,
                 font_size::mono, col::faint);
    field("Status");
    cell_text(status_word(e.status), ui, font_size::ui, status_colour(e.status));
    if (!launchable(e) && !e.status_text.empty())
        cell_wrapped(e.status_text.c_str(), ui, font_size::ui, col::faint);
    field("Summary");
    if (m.summary.empty()) cell_text("none", ui, font_size::ui, col::faint);
    else cell_wrapped(m.summary.c_str(), ui, font_size::ui, col::parchment);
}

void LandingScreen::draw_demo_inspector(const DemoEntry& entry, const Context& ctx) {
    const BuiltInDemo& d = entry.demo;
    ImFont* ui = sternbild::fonts().ui;
    ImFont* mono = sternbild::fonts().mono;

    section_heading("Inspector", d.title.c_str());

    const float footer_h = kPlate + 2.0f * metric::pad;
    const float table_y = ImGui::GetCursorPosY();
    const float table_h = std::max(metric::row, ImGui::GetContentRegionAvail().y - footer_h);

    const bool has_missing = !entry.missing_features.empty();
    const std::string primary_missing = has_missing ? entry.missing_features.front() : std::string();
    const std::string req_text =
        has_missing ? ("Python feature '" + join_strings(entry.missing_features, "', '") +
                       "' (caliper setup " + join_strings(entry.missing_features, " ") + ")")
                    : std::string();
    if (has_missing) inspector_requires_text_ = req_text;

    if (list_table("##inspector", 2, ImVec2(0.0f, table_h), ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn("Field", ImGuiTableColumnFlags_WidthFixed, 110.0f);
        ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch);

        const float label_dy = std::max(0.0f, ascent(ui, font_size::ui) - ascent(ui, font_size::ui_small));
        auto field = [label_dy](const char* name) {
            ImGui::TableNextRow(ImGuiTableRowFlags_None, metric::row);
            ImGui::TableNextColumn();
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + label_dy);
            sternbild::label(name);
            ImGui::TableNextColumn();
        };

        field("Name");
        cell_wrapped(d.title.c_str(), ui, font_size::ui, col::parchment);
        field("Kind");
        cell_text(d.demo_dir.empty() ? "built-in demo" : "installed demo", mono, font_size::mono, col::parchment);
        field("Parts");
        if (d.part_names.empty()) {
            cell_text("none", ui, font_size::ui, col::faint);
        } else {
            const std::string parts = join_strings(d.part_names, ", ");
            cell_wrapped(parts.c_str(), ui, font_size::ui, col::parchment);
        }
        field("Requires");
        if (has_missing) {
            cell_wrapped(req_text.c_str(), ui, font_size::ui, col::warning);
        } else if (!d.python_features.empty()) {
            const std::string installed =
                "Python feature '" + join_strings(d.python_features, "', '") + "' (installed)";
            cell_wrapped(installed.c_str(), ui, font_size::ui, col::secondary);
        } else {
            cell_text("none", ui, font_size::ui, col::faint);
        }
        field("Status");
        const std::string status = demo_status_text(entry);
        cell_text(upper(status).c_str(), ui, font_size::ui, demo_status_colour(entry));
        if (!entry.installing_feature.empty()) {
            const std::string msg = "Installing " + entry.installing_feature + "...";
            cell_wrapped(msg.c_str(), ui, font_size::ui, col::secondary);
        } else if (has_missing) {
            const std::string msg = demo_missing_feature_message(d.title, entry.missing_features);
            cell_wrapped(msg.c_str(), ui, font_size::ui, col::faint);
        }
        if (!entry.install_note.empty()) {
            cell_wrapped(entry.install_note.c_str(), ui, font_size::ui, col::warning);
        }
        field("Summary");
        if (d.summary.empty()) cell_text("none", ui, font_size::ui, col::faint);
        else cell_wrapped(d.summary.c_str(), ui, font_size::ui, col::parchment);

        sternbild::end_table();
    }

    ImGui::SetCursorPosY(table_y + table_h + metric::pad);
    const float button_y = ImGui::GetCursorPosY();
    auto draw_footer_note = [&](const std::string& text, ImU32 colour) {
        if (text.empty()) return;
        ImGui::SameLine(0.0f, metric::gap);
        const float text_h = ImGui::GetTextLineHeight();
        ImGui::SetCursorPosY(button_y + std::max(0.0f, (kPlate - text_h) * 0.5f));
        const ImVec2 at = ImGui::GetCursorScreenPos();
        const float w = std::max(1.0f, ImGui::GetContentRegionAvail().x);
        ImGui::PushStyleColor(ImGuiCol_Text, colour);
        ImGui::RenderTextEllipsis(ImGui::GetWindowDrawList(), at, ImVec2(at.x + w, at.y + text_h), at.x + w,
                                  text.c_str(), nullptr, nullptr);
        ImGui::PopStyleColor();
        ImGui::Dummy(ImVec2(w, text_h));
    };

    if (!entry.installing_feature.empty()) {
        const std::string label = "Installing " + entry.installing_feature + "...";
        ImGui::BeginDisabled(true);
        sternbild::primary_button(label.c_str(), ImVec2(0.0f, kPlate));
        {
            const ImVec2 mn = ImGui::GetItemRectMin();
            const ImVec2 mx = ImGui::GetItemRectMax();
            item_rects_["inspector:primary"] = Rect4{{mn.x, mn.y, mx.x - mn.x, mx.y - mn.y}};
        }
        ImGui::EndDisabled();
        draw_footer_note("installing in background", col::faint);
    } else if (entry.checking) {
        ImGui::BeginDisabled(true);
        sternbild::primary_button("Launch", ImVec2(0.0f, kPlate), key(kKeyEnter));
        {
            const ImVec2 mn = ImGui::GetItemRectMin();
            const ImVec2 mx = ImGui::GetItemRectMax();
            item_rects_["inspector:primary"] = Rect4{{mn.x, mn.y, mx.x - mn.x, mx.y - mn.y}};
        }
        ImGui::EndDisabled();
        draw_footer_note("checking Python environment", col::faint);
    } else if (has_missing) {
        const std::string install_label = "Install " + title_case_word(primary_missing);
        const bool can_install_now = entry.can_install && static_cast<bool>(ctx.install_feature);
        ImGui::BeginDisabled(!can_install_now);
        if (sternbild::primary_button(install_label.c_str(), ImVec2(0.0f, kPlate))) {
            pending_install_feature_ = primary_missing;
        }
        {
            const ImVec2 mn = ImGui::GetItemRectMin();
            const ImVec2 mx = ImGui::GetItemRectMax();
            item_rects_["inspector:primary"] = Rect4{{mn.x, mn.y, mx.x - mn.x, mx.y - mn.y}};
        }
        ImGui::EndDisabled();
        if (can_install_now) {
            draw_footer_note("caliper setup " + primary_missing, col::faint);
        } else {
            draw_footer_note("Run: caliper setup " + primary_missing, col::secondary);
        }
    } else if (d.update_required) {
        ImGui::BeginDisabled(!ctx.update_demo);
        if (sternbild::primary_button("Update", ImVec2(0.0f, kPlate))) pending_demo_update_ = d.id;
        const ImVec2 mn = ImGui::GetItemRectMin(), mx = ImGui::GetItemRectMax();
        item_rects_["inspector:primary"] = Rect4{{mn.x, mn.y, mx.x - mn.x, mx.y - mn.y}};
        ImGui::EndDisabled();
    } else {
        const bool ready = d.launchable && static_cast<bool>(ctx.launch_demo);
        ImGui::BeginDisabled(!ready);
        if (sternbild::primary_button("Launch", ImVec2(0.0f, kPlate), key(kKeyEnter))) {
            pending_demo_launch_ = d.id;
        }
        {
            const ImVec2 mn = ImGui::GetItemRectMin();
            const ImVec2 mx = ImGui::GetItemRectMax();
            item_rects_["inspector:primary"] = Rect4{{mn.x, mn.y, mx.x - mn.x, mx.y - mn.y}};
        }
        if (ready) remember_item("demo-launch:" + d.id);
        ImGui::EndDisabled();
    }
}

// ============================================================================
// New Project and the folder dialog
// ============================================================================

// New Project (Xcode: a name, then a save location, with no default folder): a
// small form with Name and Location, where Browse opens the folder dialog.
// Create makes <Location>/<Name> through Context::new_project, which opens it
// as the workspace and adds it to the list; a refusal stays in the form. Enter
// creates and Esc cancels, as in the other forms of the app.
void LandingScreen::draw_new_project(const Context& ctx) {
    const char* title = "New Project";
    if (new_project_open_) {
        new_project_open_ = false;
        new_name_.clear();
        new_location_.clear();
        new_error_.clear();
        ImGui::OpenPopup(title);
    }
    const ImVec2 centre((content_rect_[0] + content_rect_[2]) * 0.5f, (content_rect_[1] + content_rect_[3]) * 0.5f);
    ImGui::SetNextWindowPos(centre, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings))
        return;
    remember_rect("new-project");
    if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
    sternbild::label("Name");
    ImGui::SetNextItemWidth(kFormField);
    if (ImGui::InputText("##name", new_name_.data(), new_name_.capacity() + 1, ImGuiInputTextFlags_CallbackResize,
                         grow_string, &new_name_))
        new_error_.clear();
    remember_rect("new-project:name");
    ImGui::Dummy(ImVec2(0.0f, tokens::space::s1));
    sternbild::label("Location");
    const float browse_x = ImGui::GetCursorPosX() + kFormField;
    ImGui::SetNextItemWidth(kFormField);
    if (ImGui::InputText("##location", new_location_.data(), new_location_.capacity() + 1,
                         ImGuiInputTextFlags_CallbackResize, grow_string, &new_location_))
        new_error_.clear();
    remember_rect("new-project:location");
    ImGui::SameLine(0.0f, 0.0f);
    ImGui::SetCursorPosX(browse_x + metric::pad);
    if (sternbild::key_button("", "Browse")) {
        std::error_code ec;
        open_folder_dialog(FolderFor::location,
                           std::filesystem::is_directory(new_location_, ec) ? new_location_ : dialog_start());
    }
    remember_rect("new-project:browse");
    // Enter and Esc belong to the folder dialog while it is open, also on the
    // frame it closes.
    const bool dialog = folder_for_ != FolderFor::none;
    draw_folder_dialog(FolderFor::location);
    if (!new_error_.empty()) {
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + kFormField);
        ImGui::PushStyleColor(ImGuiCol_Text, col::warning);
        ImGui::TextWrapped("%s", new_error_.c_str());
        ImGui::PopStyleColor();
        ImGui::PopTextWrapPos();
    }
    ImGui::Dummy(ImVec2(0.0f, metric::pad));
    const bool ready = !new_name_.empty() && !new_location_.empty() && ctx.new_project;
    ImGui::BeginDisabled(!ready);
    const bool create = sternbild::primary_button("Create") ||
                        (!dialog && (ImGui::IsKeyPressed(ImGuiKey_Enter, false) ||
                                     ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)));
    remember_rect("new-project:create");
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, metric::gap);
    const bool cancel = sternbild::key_button("esc", "Cancel") || (!dialog && ImGui::IsKeyPressed(ImGuiKey_Escape, false));
    remember_rect("new-project:cancel");
    bool done = cancel;
    if (!cancel && create && ready) {
        std::string why;
        done = ctx.new_project(new_name_, new_location_, &why);
        if (!done) new_error_ = why.empty() ? std::string("The project was not made.") : why;
    }
    if (done) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}

// The in-app folder dialog (the vendored ImGuiFileDialog, as JetBrains shows its
// own Select Path dialog), over the content area beside the rail: Open
// Project's folder, or New Project's location.
void LandingScreen::open_folder_dialog(FolderFor what, const std::string& start) {
    IGFD::FileDialogConfig config;
    config.path = start;
    config.flags = ImGuiFileDialogFlags_Modal | ImGuiFileDialogFlags_DontShowHiddenFiles;
    const bool open = what == FolderFor::open_project;
    // A null filter makes it a folder chooser.
    ImGuiFileDialog::Instance()->OpenDialog(open ? "open_project" : "location", open ? "Open Project" : "Location",
                                            nullptr, config);
    folder_for_ = what;
    chosen_folder_.clear();
}

void LandingScreen::draw_folder_dialog(FolderFor what) {
    if (folder_for_ != what) return;
    ImGuiFileDialog* dialog = ImGuiFileDialog::Instance();
    const char* key = what == FolderFor::open_project ? "open_project" : "location";
    const ImVec2 at(content_rect_[0], content_rect_[1]);
    const ImVec2 size(std::max(1.0f, content_rect_[2] - content_rect_[0]), std::max(1.0f, content_rect_[3] - content_rect_[1]));
    ImGui::SetNextWindowPos(at);
    ImGui::SetNextWindowSize(size);
    std::string chosen;
    bool closed = false;
    // The dialog's rows select in the screen's teal.
    ImGui::PushStyleColor(ImGuiCol_Header, col::caliper_teal_faint);
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, col::caliper_teal_faint);
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, col::caliper_teal_faint);
    const bool answered = dialog->Display(key, ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                                 ImGuiWindowFlags_NoSavedSettings,
                        size, size);
    ImGui::PopStyleColor(3);
    if (answered) {
        if (dialog->IsOk()) chosen = dialog->GetCurrentPath();
        closed = true;
    }
    if (!closed && dialog->IsOpened(key)) {
        item_rects_["folder-dialog"] = Rect4{{at.x, at.y, size.x, size.y}};
        // The driver's `landing choose`, as OK; Esc, as Cancel, while no field
        // of the dialog has the keys.
        if (!chosen_folder_.empty()) {
            chosen = chosen_folder_;
            closed = true;
        } else if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) && !ImGui::GetIO().WantTextInput) {
            closed = true;
        }
    }
    if (!closed) return;
    dialog->Close();
    folder_for_ = FolderFor::none;
    chosen_folder_.clear();
    if (chosen.empty()) return;
    if (what == FolderFor::open_project) pending_open_project_ = caliper_host::project_folder(chosen);
    else new_location_ = chosen;
}

// ============================================================================
// Event Log
// ============================================================================

// Event Log behind the status bar (JetBrains: the status bar shows the newest
// event, and a click opens the Event Log): the newest event at the bar's left,
// cut to the room that the bar's facts leave, and a click on it opens or closes
// the Event Log window over the content area's lower half with the log as a
// table (When, Event, Object, Detail), newest first and with a relative When.
// The log stays in memory, kLogCap lines. Drawn from the status bar only.
void LandingScreen::draw_event_log(float room) {
    const LogLine* newest = log_.empty() ? nullptr : &log_.back();
    if (newest) {
        std::string text = newest->event;
        if (!newest->object.empty()) text += "  " + newest->object;
        ImGui::PushFont(sternbild::fonts().ui, font_size::ui_small);
        const ImVec2 at = ImGui::GetCursorScreenPos();
        const float h = ImGui::GetFrameHeight();
        const float w = std::max(1.0f, std::min(ImGui::CalcTextSize(text.c_str()).x, room));
        if (ImGui::InvisibleButton("##newest_event", ImVec2(w, h))) event_log_open_ = !event_log_open_;
        remember_rect("status:event");
        const bool hovered = ImGui::IsItemHovered();
        ImGui::SetItemTooltip("Event Log");
        const float ty = at.y + ImGui::GetStyle().FramePadding.y;
        ImGui::PushStyleColor(ImGuiCol_Text, hovered || event_log_open_ ? col::parchment : col::secondary);
        ImGui::RenderTextEllipsis(ImGui::GetWindowDrawList(), ImVec2(at.x, ty), ImVec2(at.x + w, ty + h), at.x + w,
                                  text.c_str(), nullptr, nullptr);
        ImGui::PopStyleColor();
        ImGui::PopFont();
    }
    if (!event_log_open_) return;

    const ImRect area = caliper_host::work_area();
    const float x0 = content_rect_[2] > content_rect_[0] ? content_rect_[0] : area.Min.x;
    const float half = std::floor(area.GetHeight() * 0.5f);
    ImGui::SetNextWindowPos(ImVec2(x0, area.Max.y - half), ImGuiCond_Appearing);
    ImGui::SetNextWindowSize(ImVec2(area.Max.x - x0, half), ImGuiCond_Appearing);
    if (ImGui::Begin("Event Log", &event_log_open_,
                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking)) {
        const ImVec2 mn = ImGui::GetWindowPos();
        const ImVec2 size = ImGui::GetWindowSize();
        item_rects_["event-log"] = Rect4{{mn.x, mn.y, size.x, size.y}};
        if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) && ImGui::IsKeyPressed(ImGuiKey_Escape, false))
            event_log_open_ = false;
        ImFont* ui = sternbild::fonts().ui;
        ImFont* mono = sternbild::fonts().mono;
        if (log_.empty()) {
            faint_line("No events.");
        } else if (sternbild::begin_table("##event_log", 4, ImVec2(0.0f, 0.0f),
                                          ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_ScrollX)) {
            // When is as wide as its widest value ("59 min ago"), so the column
            // never jitters as the times tick over.
            ImGui::PushFont(mono, font_size::mono);
            const float when_w = ImGui::CalcTextSize("59 min ago").x;
            ImGui::PopFont();
            ImGui::TableSetupScrollFreeze(0, 1);
            ImGui::TableSetupColumn("When", ImGuiTableColumnFlags_WidthFixed, when_w);
            ImGui::TableSetupColumn("Event", ImGuiTableColumnFlags_WidthFixed);
            ImGui::TableSetupColumn("Object", ImGuiTableColumnFlags_WidthFixed);
            ImGui::TableSetupColumn("Detail", ImGuiTableColumnFlags_WidthFixed);
            sternbild::table_header_row();
            const double now = now_epoch();
            ImGuiListClipper clipper;
            clipper.Begin((int)log_.size(), metric::row);
            while (clipper.Step()) {
                for (int r = clipper.DisplayStart; r < clipper.DisplayEnd; ++r) {
                    const LogLine& line = log_[log_.size() - 1 - (size_t)r];   // newest first
                    ImGui::TableNextRow(ImGuiTableRowFlags_None, metric::row);
                    ImGui::TableNextColumn();
                    cell_text(ago(std::max(0.0, now - line.time_sec)).c_str(), mono, font_size::mono, col::faint);
                    ImGui::TableNextColumn();
                    cell_text(line.event.c_str(), ui, font_size::ui, col::parchment);
                    ImGui::TableNextColumn();
                    cell_text(line.object.c_str(), mono, font_size::mono, col::parchment);
                    ImGui::TableNextColumn();
                    cell_text(line.detail.c_str(), mono, font_size::mono, col::secondary);
                }
            }
            sternbild::end_table();
        }
    }
    ImGui::End();
}

// ============================================================================
// Status bar
// ============================================================================

namespace {
std::function<std::string()>& host_status_note() {
    static std::function<std::string()> note;
    return note;
}
}  // namespace

void set_host_status_note(std::function<std::string()> note) { host_status_note() = std::move(note); }

namespace {
std::function<std::string()>& host_status_flag() {
    static std::function<std::string()> flag;
    return flag;
}
}  // namespace

void set_host_status_flag(std::function<std::string()> flag) { host_status_flag() = std::move(flag); }

void draw_host_status_items(const char* renderer_name) {
    sternbild::status_item(upper(renderer_name ? renderer_name : "").c_str());
    sternbild::status_item(caliper_host::device_info().name.c_str());
    if (host_status_flag()) {
        const std::string flag = host_status_flag()();
        if (!flag.empty()) sternbild::status_item(flag.c_str(), sternbild::col::bronze);
    }
    if (host_status_note()) {
        const std::string note = host_status_note()();
        if (!note.empty()) sternbild::status_item(note.c_str());
    }
}

// Status bar (VS Code / JetBrains): the machine at a glance, always in the
// same place: backend, device, memory, what is installed. Facts only: every
// action is a key button in the command bar or a section, so none appears
// twice (the sections' ⌘1–⌘4 are the rail's rows, which show the section on click).
void LandingScreen::draw_status_bar(const Context& ctx) {
    const auto& dev = caliper_host::device_info();
    static const uint64_t total_memory = physical_memory_bytes();

    sternbild::status_bar_begin();
    // The newest event at the bar's left, in the room that the facts, placed
    // at the right end by their width last frame, leave.
    const float bar_x = ImGui::GetCursorScreenPos().x;
    const float avail = ImGui::GetContentRegionAvail().x;
    draw_event_log(std::max(0.0f, avail - status_facts_w_ - metric::gap));
    if (status_facts_w_ > 0.0f) {
        ImGui::SameLine(0.0f, 0.0f);
        ImGui::SetCursorScreenPos(ImVec2(std::max(ImGui::GetCursorScreenPos().x + metric::gap,
                                                  bar_x + avail - status_facts_w_),
                                         ImGui::GetCursorScreenPos().y));
    }
    const float facts_x = ImGui::GetCursorScreenPos().x;
    // status_item() places itself after the previous item, dot-separated.
    draw_host_status_items(ctx.renderer_name);
    if (total_memory > 0) {
        sternbild::status_item((gigabytes(total_memory) + " RAM").c_str());
    }
    // free_memory_hint is the device's working-set budget (Metal reports its
    // recommendedMaxWorkingSetSize), not free memory, so it is named that.
    if (dev.free_memory_hint > 0) {
        const std::string budget = gigabytes(dev.free_memory_hint) + " GPU budget";
        sternbild::status_item(budget.c_str());
    }
    if (ctx.loader) {
        int unavailable = 0;
        // A shadowed copy is another copy of a listed instrument, not an
        // instrument of its own.
        int n = 0;
        for (int i = 0; i < ctx.loader->count(); ++i) {
            const InstrumentStatus s = ctx.loader->at(i).status;
            // The workspace's dashboards are the person's, under Projects.
            if (s == InstrumentStatus::Shadowed || dashboard(*ctx.loader, i)) continue;
            n++;
            unavailable += (s != InstrumentStatus::Ready && s != InstrumentStatus::Active);
        }
        char text[64];
        std::snprintf(text, sizeof text,
                      n == 1 ? "%d instrument" : "%d instruments", n);
        sternbild::status_item(text);
        if (unavailable > 0) {
            std::snprintf(text, sizeof text, "%d unavailable", unavailable);
            sternbild::status_item(text);
        }
    }
    status_facts_w_ = ImGui::GetItemRectMax().x - facts_x;

    sternbild::status_bar_end();
}
