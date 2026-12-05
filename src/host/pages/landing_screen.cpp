// ============================================================================
// The landing screen (see landing_screen.h for the layout). A workstation
// home in the density of a Bloomberg terminal or Foundry: a command bar, four
// docked panes of dense tables, a status bar. Everything is drawn with the
// Sternbild primitives (sternbild_theme.h); this file only arranges them.
//
// Patterns, named where they are applied below:
//   status bar (VS Code / JetBrains)       backend, GPU, memory, instrument count
//   command bar of key buttons             Bloomberg command line and function
//                                          keys: each button holds its key
//   dense tables                           Bloomberg, W&B run tables: tabular
//                                          figures, ↑↓ + Enter, one accent
//   docked panes with headers and keys     Bloomberg Launchpad, VS Code panel
//                                          focus: ⌘1–⌘4, bronze when focused
//   numbered menu of ways in               Bloomberg menus, VS Code Welcome
//   log with relative times                VS Code Output, Datadog logs
//   overview first, details on demand      Shneiderman: Instruments, Inspector
//   Fitts / Hick                           one primary action, full-row hits
//   pre-attentive colour                   bronze marks focus and selection
//   error prevention and honesty           disabled actions say why
// ============================================================================

#include "pages/landing_screen.h"

#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include "ui/work_area.h"
#include "instrument_loader.h"
#include "device_query.h"
#include "host_services.h"
#include "job_system.h"
#include "live/live_attach.h"

#include <imgui.h>
#include <imgui_internal.h>   // DockBuilder*, SetKeyOwner, GetActiveID

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
// The command-line prompt (bronze, like the design's), not a key, but kept
// here with the other glyphs.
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
    if (!entry.installing_feature.empty()) return col::bronze;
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

// Pre-attentive colour: the running instrument is the one bronze status;
// launchable is secondary; anything that cannot launch recedes to faint.
// No red, no green (SPEC §9).
ImU32 status_colour(InstrumentStatus s) {
    switch (s) {
        case InstrumentStatus::Ready:  return col::secondary;
        case InstrumentStatus::Active: return col::bronze;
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
    ImGui::PushStyleColor(ImGuiCol_Text, col::faint);
    ImGui::TextUnformatted(text);
    ImGui::PopStyleColor();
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

constexpr size_t kLogCap = 500;   // Activity keeps the latest lines only

// Pane titles double as dock-by-title keys and imgui.ini window names.
constexpr const char* kProjects    = "Projects";
constexpr const char* kInstruments = "Instruments";
constexpr const char* kInspector   = "Inspector";
constexpr const char* kActivity    = "Activity";
// ⌘1–⌘4 in this order (kKeyPane).
constexpr const char* kPanes[4] = {kProjects, kInstruments, kInspector, kActivity};

// Pane window. The style's WindowPadding stays: pane_header() pins its strip
// to the window top regardless and starts the content one padding below the
// strip, so a table's toprule never sits on the strip's rule. The pane never
// scrolls as a whole (its tables scroll inside), so nothing slides under the
// header.
bool begin_pane(const char* title, ImGuiWindowFlags extra = 0) {
    ImGuiWindowFlags flags = ImGuiWindowFlags_NoCollapse |
                             ImGuiWindowFlags_NoScrollbar |
                             ImGuiWindowFlags_NoScrollWithMouse;
    return ImGui::Begin(title, nullptr, flags | extra);
}

// Pane header (Bloomberg Launchpad, VS Code panels): title, subtitle and the
// pane's own shortcut on a strip; bronze while the pane has focus. Must be
// the pane's first call. Content is then held below the strip whatever
// cursor the header leaves.
void pane_header(const char* title, const char* subtitle, const KeyCap& shortcut) {
    const bool focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
    sternbild::pane_header(title, subtitle, key(shortcut), focused);
    const float content_y = ImGui::GetWindowPos().y + metric::pane_header;
    const ImVec2 cursor = ImGui::GetCursorScreenPos();
    if (cursor.y < content_y) ImGui::SetCursorScreenPos(ImVec2(cursor.x, content_y));
}

// Activity WHEN column: relative, coarse, recomputed every frame, so it never
// needs a clock and never shows a time zone (VS Code Output, Datadog logs).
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

void LandingScreen::apply_selection_step(int step) {
    const size_t demo_count = demo_row_ids_.size();
    const size_t total = demo_count + rows_.size();
    if (step == 0 || total == 0) return;

    int cur = -1;
    if (!selected_demo_.empty()) {
        const auto it = std::find(demo_row_ids_.begin(), demo_row_ids_.end(), selected_demo_);
        if (it != demo_row_ids_.end()) cur = (int)(it - demo_row_ids_.begin());
    } else if (selected_ >= 0) {
        const auto it = std::find(rows_.begin(), rows_.end(), selected_);
        if (it != rows_.end()) cur = (int)(demo_count + (size_t)(it - rows_.begin()));
    }

    const int last = (int)total - 1;
    const int pos = cur < 0 ? (step > 0 ? 0 : last) : std::clamp(cur + step, 0, last);
    if ((size_t)pos < demo_count) {
        selected_demo_ = demo_row_ids_[(size_t)pos];
        selected_ = -1;
    } else {
        selected_ = rows_[(size_t)pos - demo_count];
        selected_demo_.clear();
    }
    scroll_to_selected_ = true;
}

void LandingScreen::activate_demo(const DemoEntry& entry, const Context& ctx) {
    selected_demo_ = entry.demo.id;
    selected_ = -1;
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

void LandingScreen::draw(const Context& ctx) {
    item_rects_.clear();
    row_status_.clear();
    inspector_requires_text_.clear();
    // The landing (re)appears on the first frame and after every Home. Its
    // panes "just appeared", so ImGui would hand focus to whichever was begun
    // last; the overview table takes it instead, so ↑↓ and Enter work without
    // a click. Asked on two frames: a pane docked on the first frame can take
    // focus back on the next.
    const int frame = ImGui::GetFrameCount();
    if (last_frame_ < 0 || frame - last_frame_ > 1) {
        focus_instruments_ = 2;
        // Home from a live page returns to the session list it attached from.
        if (attach_mode_) focus_projects_ = 2;
    }
    last_frame_ = frame;

    if (selected_ >= (ctx.loader ? ctx.loader->count() : 0)) selected_ = -1;

    ImGui::PushFont(sternbild::fonts().ui, font_size::ui);

    // Chrome first: both bars, and the jobs tray's strip while it is open,
    // are viewport side bars, so they are submitted before the dock space
    // that fills the work area they leave.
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
    if (ctx.after_bars) ctx.after_bars();

    // Overview first, details on demand, keyboard first: a row is always
    // selected while any is visible, so the Inspector has something to show
    // and Enter has something to launch. With nothing selected yet, the first
    // launchable row takes the selection (or the first built-in demo when no
    // instruments are listed); when typing hides the selected row, the top
    // match takes it, as in the VS Code palette, so the bronze row is always
    // what Enter will launch.
    if (ctx.loader) rebuild_rows(ctx);
    else {
        rows_.clear();
        project_rows_.clear();
        dashboards_ = 0;
    }
    rebuild_demo_rows(ctx);

    if (!selected_demo_.empty()) {
        const bool demo_visible =
            std::find(demo_row_ids_.begin(), demo_row_ids_.end(), selected_demo_) != demo_row_ids_.end();
        if (demo_visible) {
            selected_ = -1;
        } else {
            selected_demo_.clear();
        }
    }
    if (selected_demo_.empty()) {
        const bool visible =
            std::find(rows_.begin(), rows_.end(), selected_) != rows_.end();
        if (!visible) {
            if (!rows_.empty()) {
                int pick = rows_.front();
                if (selected_ < 0) {
                    for (const int i : rows_) {
                        if (launchable(ctx.loader->at(i))) {
                            pick = i;
                            break;
                        }
                    }
                }
                selected_ = pick;
                scroll_to_selected_ = true;
            } else if (!demo_row_ids_.empty()) {
                selected_demo_ = demo_row_ids_.front();
                selected_ = -1;
                scroll_to_selected_ = true;
            }
        }
    }

    // ⌘1–⌘4 focus a pane (VS Code panel focus, Bloomberg panel keys); the
    // same Cmd/Ctrl chord logic as ⌘K. Applied after the frame, like the
    // other focus requests, so a pane appearing this frame cannot take it.
    static const ImGuiKey pane_keys[4] = {ImGuiKey_1, ImGuiKey_2, ImGuiKey_3,
                                          ImGuiKey_4};
    for (int i = 0; i < 4; ++i)
        if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | pane_keys[i]))
            focus_pane_ = kPanes[i];
    // ⌘R: the Inspector's Restart, while the selected row offers it.
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_R) && ctx.loader &&
        ctx.loader->restartable(selected_))
        pending_restart_ = selected_;
    // F3: New dashboard, the Projects way in, titled by the command line's
    // text (without a leading "new "), from anywhere on the landing.
    if (ctx.new_blueprint && ImGui::IsKeyPressed(ImGuiKey_F3, false) && !any_popup_open()) {
        pending_new_ = true;
        pending_new_title_ = command_.rfind("new ", 0) == 0 ? command_.substr(4) : command_;
    }
    // F4: Attach to process, the Projects way in, from anywhere on the landing.
    if (ctx.sessions && ctx.attach && ImGui::IsKeyPressed(ImGuiKey_F4, false) &&
        !any_popup_open())
        open_sessions_ = true;

    draw_dock_space();
    if (begin_pane(kProjects)) draw_projects(ctx);
    ImGui::End();
    // The table owns the arrows and Enter (SetKeyOwner in draw_instruments);
    // NoNavInputs keeps ImGui's nav cursor from also moving in this pane.
    if (begin_pane(kInstruments, ImGuiWindowFlags_NoNavInputs)) draw_instruments(ctx);
    ImGui::End();
    if (begin_pane(kInspector)) draw_inspector(ctx);
    ImGui::End();
    if (begin_pane(kActivity)) draw_activity();
    ImGui::End();
    select_step_ = 0;   // spent by draw_instruments, or moot with no rows

    ImGui::PopFont();

    // Enter launches the selected row, or the top row when nothing is
    // selected; a row that cannot launch does nothing (the Inspector already
    // says why). From the command line, focus then moves to the table with
    // the filter kept, so ↑↓ can pick another row without the mouse.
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
        ctx.new_blueprint(title);
    }
    if (enter_requested_) {
        if (const DemoEntry* demo = find_selected_demo(ctx)) {
            activate_demo(*demo, ctx);
        } else {
            const bool visible =
                std::find(rows_.begin(), rows_.end(), selected_) != rows_.end();
            const int target = visible ? selected_
                                       : (rows_.empty() ? -1 : rows_.front());
            if (target >= 0 && ctx.loader && launchable(ctx.loader->at(target))) {
                selected_ = target;
                pending_launch_ = target;
            } else if (target < 0 && !demo_rows_.empty()) {
                activate_demo(ctx.demos[demo_rows_.front()], ctx);
            } else if (enter_from_command_) {
                focus_instruments_ = std::max(focus_instruments_, 1);
            }
        }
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
    // F4 or its button: Projects lists the live sessions, freshly listed, and
    // takes the keys. An attach waits for the end of the frame like a launch:
    // the live page opens on the next frame, never inside this one.
    if (open_sessions_) {
        open_sessions_ = false;
        attach_mode_ = true;
        focus_projects_ = 2;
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

    if (focus_pane_) {
        ImGui::SetWindowFocus(focus_pane_);
        focus_pane_ = nullptr;
        focus_instruments_ = 0;   // an explicit ⌘n wins over the default
        focus_projects_ = 0;
    } else if (focus_projects_ > 0) {
        ImGui::SetWindowFocus(kProjects);
        --focus_projects_;
        focus_instruments_ = 0;
    } else if (focus_instruments_ > 0) {
        ImGui::SetWindowFocus(kInstruments);
        --focus_instruments_;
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

    sternbild::command_bar_begin();
    sternbild::masthead();   // ends on the same line, metric::gap after

    // The prompt: a mono › in bronze, the accent marking where keys go.
    ImGui::PushFont(mono, font_size::mono);
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, col::bronze);
    ImGui::TextUnformatted(kPrompt);
    ImGui::PopStyleColor();
    ImGui::SameLine(0.0f, metric::pad * 0.75f);

    // The field is a ruled fill-in line (SPEC §6.4): no box, no fill, only a
    // 1 px rule under the text that turns parchment while editing.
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
    ImGui::SetNextItemWidth(320.0f);
    const bool entered = ImGui::InputTextWithHint(
        "##command", "Filter instruments",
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
                          command_active_ ? col::parchment : col::rule);
    }
    ImGui::PopFont();

    if (entered) {
        enter_requested_ = true;
        enter_from_command_ = true;
    }
    // Esc cancels the line in one press: clear the filter and leave the field
    // for the table (ImGui's own Esc only reverts the edit). With the field
    // idle, Esc still clears a standing filter, so one key always returns to
    // the full list. While the session list has the keys, its Esc (back to
    // the ways in) is the only one.
    if (esc && was_active) {
        command_.clear();
        command_active_ = false;
        focus_instruments_ = std::max(focus_instruments_, 1);
    } else if (esc && !command_.empty() && !ImGui::GetIO().WantTextInput &&
               !any_popup_open() && !projects_focused_) {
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
    // ↑ ↓: move the selection one row, as the arrows do; focus then goes to
    // the table so the arrow keys carry on from the click. Drawn when they
    // fit, and once at start-up so their width is known.
    const bool updown_drawn = updown_fits || updown_w_ == 0.0f;
    if (updown_drawn) {
        const float x = ImGui::GetItemRectMax().x;
        const bool any = !rows_.empty() || !demo_row_ids_.empty();
        const char* none = "no demos or instruments to select";
        ImGui::SameLine(0.0f, metric::pad);
        if (sternbild::key_button(key(kKeyUp), nullptr, any, none)) select_step_ -= 1;
        if (any) ImGui::SetItemTooltip("Previous item");
        ImGui::SameLine(0.0f, metric::pad * 0.5f);
        if (sternbild::key_button(key(kKeyDown), nullptr, any, none)) select_step_ += 1;
        if (any) ImGui::SetItemTooltip("Next item");
        updown_w_ = ImGui::GetItemRectMax().x - x;   // gap included
        if (select_step_ != 0) focus_instruments_ = std::max(focus_instruments_, 1);
    }
    // esc: clear the filter and hand the keys to the table, as Esc does from
    // the line. With no filter there is nothing to clear, and it says so.
    ImGui::SameLine(0.0f, metric::pad);
    if (sternbild::key_button(key(kKeyEscape), "Clear", !command_.empty(),
                              "no filter to clear")) {
        command_.clear();
        focus_instruments_ = std::max(focus_instruments_, 1);
    }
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

    // The person's dashboards first, as Projects lists them above the
    // instruments, so that ↑↓ and the command line's top match walk one list
    // through both panes.
    const auto first_instrument = std::stable_partition(
        rows_.begin(), rows_.end(), [&](int i) { return dashboard(loader, i); });
    project_rows_.assign(rows_.begin(), first_instrument);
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

// ============================================================================
// Dock space
// ============================================================================

// Panes via ImGui docking (Bloomberg Launchpad, Blender areas): one
// undecorated host between the two fixed bars, four panes tiled on 1 px
// rules, each opened by its own header strip (pane_header) instead of a
// docking tab. The tab bar is removed outright (NoTabBar): AutoHideTabBar
// would leave ImGui's "unhide" triangle in every pane's corner, on top of
// the header title. Undocking and the per-node window menu are off: the four
// panes are the landing, not a desktop to rearrange, so the only edit is
// moving a splitter, and that persists in the app-data imgui.ini like the
// instrument layout does.
void LandingScreen::draw_dock_space() {
    // The command and status bars and the jobs tray are viewport side bars:
    // they reserve their height from the work area, so the host is simply the
    // work area they leave in this frame (work_area.h), with no bar heights
    // to subtract, and it never runs under a bar that has just appeared.
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    const ImRect area = caliper_host::work_area();
    const float height = std::max(1.0f, area.GetHeight());
    ImGui::SetNextWindowPos(area.Min);
    ImGui::SetNextWindowSize(ImVec2(area.GetWidth(), height));
    ImGui::SetNextWindowViewport(vp->ID);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::Begin("##sternbild_landing", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoBringToFrontOnFocus |
                     ImGuiWindowFlags_NoNavFocus | ImGuiWindowFlags_NoDocking);
    ImGui::PopStyleVar(3);

    const ImGuiID dock_id = ImGui::GetID("sternbild_landing_dockspace");

    // First-run layout, attempted once per process, with the same guard as
    // the instrument page in main.cpp:
    //  - fresh dockspace (no imgui.ini history): build the four-pane tiling,
    //    left 0.62 (Projects 0.32 over Instruments: Projects holds the
    //    workspace's dashboards over the ways in), right 0.38 (Inspector over
    //    Activity).
    //  - restored dockspace: dock ONLY panes that have no saved settings yet
    //    (a pane added after the ini was written); the user's splits win.
    if (!layout_built_) {
        static const char* const panes[] = {kProjects, kInstruments, kInspector,
                                            kActivity};
        auto unseen = [](const char* w) {
            return ImGui::FindWindowSettingsByID(ImHashStr(w)) == nullptr;
        };
        ImGuiDockNode* node = ImGui::DockBuilderGetNode(dock_id);
        if (node == nullptr || node->IsEmpty()) {
            ImGui::DockBuilderRemoveNode(dock_id);
            ImGui::DockBuilderAddNode(dock_id, ImGuiDockNodeFlags_DockSpace);
            ImGui::DockBuilderSetNodeSize(dock_id, ImVec2(area.GetWidth(), height));
            ImGuiID left = 0, right = 0;
            ImGui::DockBuilderSplitNode(dock_id, ImGuiDir_Left, 0.62f, &left, &right);
            ImGuiID projects = 0, instruments = 0;
            ImGui::DockBuilderSplitNode(left, ImGuiDir_Up, 0.32f, &projects,
                                        &instruments);
            ImGuiID inspector = 0, activity = 0;
            ImGui::DockBuilderSplitNode(right, ImGuiDir_Up, 0.55f, &inspector,
                                        &activity);
            ImGui::DockBuilderDockWindow(kProjects, projects);
            ImGui::DockBuilderDockWindow(kInstruments, instruments);
            ImGui::DockBuilderDockWindow(kInspector, inspector);
            ImGui::DockBuilderDockWindow(kActivity, activity);
            ImGui::DockBuilderFinish(dock_id);
        } else {
            bool any_unseen = false;
            for (const char* w : panes) any_unseen |= unseen(w);
            if (any_unseen) {
                ImGuiDockNode* central = ImGui::DockBuilderGetCentralNode(dock_id);
                const ImGuiID target = central ? central->ID : dock_id;
                for (const char* w : panes)
                    if (unseen(w)) ImGui::DockBuilderDockWindow(w, target);
                ImGui::DockBuilderFinish(dock_id);
            }
        }
        layout_built_ = true;
    }

    ImGuiDockNodeFlags dock_flags = ImGuiDockNodeFlags_NoUndocking;
    dock_flags |= ImGuiDockNodeFlags_NoWindowMenuButton;
    dock_flags |= ImGuiDockNodeFlags_NoTabBar;
    ImGui::DockSpace(dock_id, ImVec2(0.0f, 0.0f), dock_flags);
    ImGui::End();
}

// ============================================================================
// Panes
// ============================================================================

// Projects: the person's own work over the ways to start more. The open
// workspace's dashboards (its blueprint-based instruments, which F3 New dashboard
// makes and ⌘S saves) are a dense table like Instruments, one selection with it: ↑↓
// walk both as one list, Enter or a double click opens. Under them, or alone
// while there are none, the numbered menu of ways in (Bloomberg numbered
// menus, VS Code Welcome; landing/final): number, the way in as a key button
// holding its function key, and the command-line words, so the eventual
// paths are learnable now (progressive disclosure, Hick: two choices). F4
// Attach to process works: it turns the pane into the list of live sessions
// (draw_sessions). F2 Open folder waits for the project model, so its button
// is disabled, faint, and says why on hover (honesty: never a silent dead
// control); the command-line words stay faint, since the command line does
// not take them yet.
void LandingScreen::draw_projects(const Context& ctx) {
    if (attach_mode_ && ctx.sessions) {
        draw_sessions(ctx);
        return;
    }
    projects_focused_ = false;

    // The sessions are listed (once a second) while the menu shows too, so the
    // pane can say a script is waiting to be attached to.
    int live = 0;
    if (ctx.sessions) {
        ctx.sessions->refresh();
        for (const auto& e : ctx.sessions->sessions()) live += caliper_live::can_attach(e);
    }
    {
        std::string subtitle;
        if (!ctx.demos.empty()) {
            subtitle = ctx.demos.size() == 1 ? std::string("1 demo")
                                             : std::to_string(ctx.demos.size()) + " demos";
        }
        if (dashboards_ > 0) {
            if (!subtitle.empty()) subtitle += " \xc2\xb7 ";
            subtitle += dashboards_ == 1 ? std::string("1 dashboard")
                                         : std::to_string(dashboards_) + " dashboards";
        } else if (subtitle.empty()) {
            subtitle = "none yet";
        }
        if (live > 0)
            subtitle += " \xc2\xb7 " + std::to_string(live) + (live == 1 ? " live session" : " live sessions");
        pane_header(kProjects, subtitle.c_str(), kKeyPane[0]);
    }

    // Keyboard: while Projects has focus, the arrows and Enter move and open
    // as in Instruments, over the one list of demos, dashboards and instruments
    // (the step is applied in draw_instruments()).
    if ((dashboards_ > 0 || !ctx.demos.empty()) &&
        ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) &&
        !command_active_ && !any_popup_open()) {
        const ImGuiID owner = ImGui::GetID("##project_keys");
        ImGui::SetKeyOwner(ImGuiKey_UpArrow, owner);
        ImGui::SetKeyOwner(ImGuiKey_DownArrow, owner);
        ImGui::SetKeyOwner(ImGuiKey_Enter, owner);
        ImGui::SetKeyOwner(ImGuiKey_KeypadEnter, owner);
        if (ImGui::IsKeyPressed(ImGuiKey_DownArrow, true)) select_step_ += 1;
        if (ImGui::IsKeyPressed(ImGuiKey_UpArrow, true)) select_step_ -= 1;
        if (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false))
            enter_requested_ = true;
    }

    struct WayIn {
        const char* n;
        const char* key;
        const char* action;
        const char* command;
        bool attach;          // F4: the live sessions
        bool make;            // F3: a new dashboard
    };
    static const WayIn ways[] = {
        {"1", "F2", "Open folder", "open <folder>", false, false},
        {"2", "F3", "New dashboard", "new <title>", false, true},
        {"3", "F4", "Attach to process", "attach <pid>", true, false},
    };
    const bool can_list = ctx.sessions && ctx.attach;
    ImFont* mono = sternbild::fonts().mono;
    // A way-in row is its key button and the cell padding around it. The
    // button reports its text line to the row, so the words after it share
    // that line; the number before it is dropped by the same inset by hand.
    const float way_row = metric::key_button + 2.0f * ImGui::GetStyle().CellPadding.y;
    const float text_dy = std::floor((metric::key_button - font_size::ui) * 0.5f);
    const float ways_h = metric::row + way_row * 3.0f + 2.0f;
    const float gap = std::round(metric::row * 0.5f);

    // Built-in demos, right above dashboards / Way in.
    const bool show_demos = !ctx.demos.empty();
    const bool show_dash = dashboards_ > 0 && ctx.loader != nullptr;
    if (show_demos) {
        const float need_demos = metric::row * (1.0f + (float)std::max<size_t>(1, demo_rows_.size())) + 2.0f;
        const float reserve_below = ways_h + gap + (show_dash ? kEmptyTableSize.y + gap : 0.0f);
        const float room = ImGui::GetContentRegionAvail().y - reserve_below;
        const float h = std::max(kEmptyTableSize.y, std::min(need_demos, room));
        draw_demos(ctx, h);
        ImGui::Dummy(ImVec2(1.0f, gap));
    }

    // The dashboards, over the ways in, in what the ways leave (at least a
    // row; the table scrolls inside).
    if (show_dash) {
        const float need = metric::row * (1.0f + (float)std::max<size_t>(1, project_rows_.size())) + 2.0f;
        const float room = ImGui::GetContentRegionAvail().y - ways_h - gap;
        const float h = std::max(kEmptyTableSize.y, std::min(need, room));
        draw_dashboards(ctx, h);
        ImGui::Dummy(ImVec2(1.0f, gap));
    }
    const float height = std::max(1.0f, std::min(ways_h, ImGui::GetContentRegionAvail().y));
    if (sternbild::begin_table("##projects", 3, ImVec2(0.0f, height),
                               ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("#", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("Way in", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("Command", ImGuiTableColumnFlags_WidthStretch);
        sternbild::table_header_row();
        for (const WayIn& w : ways) {
            ImGui::TableNextRow(ImGuiTableRowFlags_None, way_row);
            ImGui::TableNextColumn();
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + text_dy);
            cell_text(w.n, mono, font_size::mono, col::faint, true);
            ImGui::TableNextColumn();
            if (w.attach) {
                if (sternbild::key_button(w.key, w.action, can_list,
                                          "live sessions are not available in this build"))
                    open_sessions_ = true;
            } else if (w.make) {
                if (sternbild::key_button(w.key, w.action, (bool)ctx.new_blueprint,
                                          "the builder is not in this build")) {
                    pending_new_ = true;
                    pending_new_title_ = command_.rfind("new ", 0) == 0 ? command_.substr(4) : command_;
                }
            } else {
                sternbild::key_button(w.key, w.action, false, "not yet available");
            }
            ImGui::TableNextColumn();
            cell_text(w.command, mono, font_size::mono, col::faint);
        }
        sternbild::end_table();
    }
}

// Built-in demos under Projects: title, parts and readiness status, sharing
// selection and keyboard navigation with dashboards and instruments.
void LandingScreen::draw_demos(const Context& ctx, float height) {
    ImFont* ui = sternbild::fonts().ui;
    if (!sternbild::begin_table("##demos", 3, ImVec2(0.0f, height),
                                ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_NoSavedSettings))
        return;
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("Demo", ImGuiTableColumnFlags_WidthFixed | ImGuiTableColumnFlags_NoHide, 96.0f);
    ImGui::TableSetupColumn("Parts", ImGuiTableColumnFlags_WidthStretch, 1.0f);
    ImGui::TableSetupColumn("Status", ImGuiTableColumnFlags_WidthStretch, 1.25f);
    sternbild::table_header_row();
    for (const size_t idx : demo_rows_) {
        const DemoEntry& entry = ctx.demos[idx];
        const BuiltInDemo& d = entry.demo;
        const bool selected = !selected_demo_.empty() && selected_demo_ == d.id;
        ImGui::PushID(d.id.c_str());
        ImGui::TableNextRow(ImGuiTableRowFlags_None, metric::row);
        ImGui::TableNextColumn();
        const float cell_x = ImGui::GetCursorPosX();
        bool double_clicked = false;
        if (sternbild::table_row_selectable("##demo", selected, &double_clicked)) {
            selected_demo_ = d.id;
            selected_ = -1;
        }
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
        cell_text(d.title.c_str(), ui, font_size::ui, sternbild::row_text(selected, col::parchment));
        ImGui::TableNextColumn();
        const std::string parts = d.part_names.empty() ? std::string("none")
                                                       : join_strings(d.part_names, ", ");
        cell_text(parts.c_str(), ui, font_size::ui,
                  sternbild::row_text(selected, d.part_names.empty() ? col::faint : col::secondary));
        ImGui::TableNextColumn();
        const std::string status = demo_status_text(entry);
        cell_text(status.c_str(), ui, font_size::ui,
                  sternbild::row_text(selected, demo_status_colour(entry)));
        ImGui::PopID();
    }
    if (demo_rows_.empty()) empty_row(("No demos match \"" + command_ + "\".").c_str());
    sternbild::end_table();
}

// The workspace's dashboards under Projects: name, id and status, as the
// Instruments rows show them, with the same selection, hover and bronze.
void LandingScreen::draw_dashboards(const Context& ctx, float height) {
    const InstrumentLoader& loader = *ctx.loader;
    ImFont* ui = sternbild::fonts().ui;
    ImFont* mono = sternbild::fonts().mono;
    if (!sternbild::begin_table("##dashboards", 3, ImVec2(0.0f, height),
                                ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_NoSavedSettings))
        return;
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("Dashboard", ImGuiTableColumnFlags_WidthFixed | ImGuiTableColumnFlags_NoHide, 150.0f);
    ImGui::TableSetupColumn("Id", ImGuiTableColumnFlags_WidthFixed);
    ImGui::TableSetupColumn("Status", ImGuiTableColumnFlags_WidthStretch, 1.0f);
    sternbild::table_header_row();
    for (const int idx : project_rows_) {
        const InstrumentEntry& e = loader.at(idx);
        const auto* saved = saved_row(ctx, idx);
        const bool selected = selected_demo_.empty() && idx == selected_;
        ImGui::PushID(idx);
        ImGui::TableNextRow(ImGuiTableRowFlags_None, metric::row);
        ImGui::TableNextColumn();
        const float cell_x = ImGui::GetCursorPosX();
        bool double_clicked = false;
        if (sternbild::table_row_selectable("##dash", selected, &double_clicked)) {
            selected_ = idx;
            selected_demo_.clear();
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
        cell_text(e.manifest.name.c_str(), ui, font_size::ui, sternbild::row_text(selected, col::parchment));
        ImGui::TableNextColumn();
        cell_text(row_id(e, saved).c_str(), mono, font_size::mono, sternbild::row_text(selected, col::secondary));
        ImGui::TableNextColumn();
        draw_row_status(e, saved, selected, ctx);
        ImGui::PopID();
    }
    if (project_rows_.empty()) empty_row(("No dashboards match \"" + command_ + "\".").c_str());
    sternbild::end_table();
}

// Projects in attach mode (F4): the live sessions of training scripts on this
// machine, read from their session files (<app data>/live/<pid>.json), and
// the streams of caliper.serve() from their stream files (<app data>/streams/
// <pid>.json, state "stream", attached by their stream URL), relisted once a
// second, as a dense table like Instruments: script, pid, start
// time, state and the views it shows. The live core's listing rules apply: a
// killed script's row is reclaimed (its file and shared memory go) at the next
// listing, and a closing or already-viewed one stays, marked, and cannot be
// attached. ↑↓ move, Enter or a double click attaches, esc goes back to the
// ways in; under the table the ⏎ Attach plate (disabled with the reason beside
// it when the row cannot attach) and the esc Back key button.
bool LandingScreen::attached(const caliper_live::SessionEntry& e) const {
    return has_live_ && !live_.session.empty() && e.session == live_.session;
}

void LandingScreen::draw_sessions(const Context& ctx) {
    caliper_live::SessionList& list = *ctx.sessions;
    list.refresh();
    const auto& rows = list.sessions();
    {
        char subtitle[64];
        const int n = (int)rows.size();
        std::snprintf(subtitle, sizeof subtitle,
                      n == 1 ? "attach to process \xc2\xb7 %d session"
                             : "attach to process \xc2\xb7 %d sessions", n);
        pane_header(kProjects, subtitle, kKeyPane[0]);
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

    // Keys while this pane has focus, claimed like the Instruments table's so
    // ImGui's nav cursor does not also act on them; the command bar leaves its
    // Esc to this pane (projects_focused_).
    const bool focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
    projects_focused_ = focused;
    bool attach = false;
    bool back = false;
    // While the stream link field has the keys, they are its own.
    if (focused && !any_popup_open() && !stream_link_active_) {
        const ImGuiID owner = ImGui::GetID("##session_keys");
        for (const ImGuiKey k : {ImGuiKey_UpArrow, ImGuiKey_DownArrow, ImGuiKey_Enter,
                                 ImGuiKey_KeypadEnter, ImGuiKey_Escape})
            ImGui::SetKeyOwner(k, owner);
        int step = 0;
        if (ImGui::IsKeyPressed(ImGuiKey_DownArrow, true)) step += 1;
        if (ImGui::IsKeyPressed(ImGuiKey_UpArrow, true)) step -= 1;
        if (step != 0 && !rows.empty()) {
            sel = std::clamp(sel + step, 0, (int)rows.size() - 1);
            scroll_to_session_ = true;
        }
        attach = ImGui::IsKeyPressed(ImGuiKey_Enter, false) ||
                 ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false);
        back = ImGui::IsKeyPressed(ImGuiKey_Escape, false);
    }

    // The footer is the plate and a padding above and below it, as in the
    // Inspector (plus the stream link row when the host takes links); the
    // table takes the rest of the pane.
    constexpr float kPlate = 24.0f;   // primary_button's documented height
    const float footer_h =
        kPlate + 2.0f * metric::pad + (ctx.attach_url ? kPlate + metric::gap : 0.0f);
    const float table_y = ImGui::GetCursorPosY();
    const float table_h =
        std::max(metric::row * 2.0f, ImGui::GetContentRegionAvail().y - footer_h);
    if (sternbild::begin_table("##sessions", 5, ImVec2(0.0f, table_h),
                               ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("Script", ImGuiTableColumnFlags_WidthFixed, 150.0f);
        ImGui::TableSetupColumn(">Pid", ImGuiTableColumnFlags_WidthFixed, 56.0f);
        ImGui::TableSetupColumn("Started", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("State", ImGuiTableColumnFlags_WidthFixed, 110.0f);
        ImGui::TableSetupColumn("Views", ImGuiTableColumnFlags_WidthStretch);
        sternbild::table_header_row();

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
            if (sternbild::table_row_selectable("##row", selected, &double_clicked)) sel = i;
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
            cell_text(e.script.empty() ? e.session.c_str() : e.script.c_str(), ui,
                      font_size::ui, sternbild::row_text(selected, ink));
            ImGui::TableNextColumn();
            cell_text(std::to_string(e.pid).c_str(), mono, font_size::mono,
                      sternbild::row_text(selected, ink), true);
            ImGui::TableNextColumn();
            const std::string started = caliper_live::clock_time(e.start_unix_ms) + "  " +
                                        caliper_live::age_text(e.start_unix_ms);
            cell_text(started.c_str(), mono, font_size::mono,
                      sternbild::row_text(selected, meta));
            ImGui::TableNextColumn();
            cell_text(here ? "attached" : caliper_live::state_text(e).c_str(), ui, font_size::ui,
                      sternbild::row_text(selected, here ? ink : meta));
            ImGui::TableNextColumn();
            cell_text(caliper_live::view_names(e).c_str(), mono, font_size::mono,
                      sternbild::row_text(selected, meta));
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
    // row cannot attach, then esc Back.
    ImGui::SetCursorPosY(table_y + table_h + metric::pad);
    const caliper_live::SessionEntry* cur = sel >= 0 ? &rows[(size_t)sel] : nullptr;
    const bool cur_attached = cur && attached(*cur);
    const bool can = cur && (cur_attached || caliper_live::can_attach(*cur));
    const float button_y = ImGui::GetCursorPosY();
    ImGui::BeginDisabled(!can);
    // The attached session's row opens its page, as F5 Live page does.
    if (sternbild::primary_button(cur_attached ? "Live page" : "Attach", ImVec2(0.0f, kPlate), key(kKeyEnter)))
        attach = true;
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, metric::gap);
    if (sternbild::key_button(key(kKeyEscape), "Back")) back = true;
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
        ImGui::SameLine(0.0f, metric::gap);
        const float text_h = ImGui::GetTextLineHeight();
        ImGui::SetCursorPosY(button_y + std::max(0.0f, (kPlate - text_h) * 0.5f));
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
    if (back) {
        attach_mode_ = false;
        projects_focused_ = false;
        focus_projects_ = 0;
        focus_instruments_ = std::max(focus_instruments_, 1);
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
        pane_header(kInstruments, subtitle, kKeyPane[1]);
    }
    ImFont* ui = sternbild::fonts().ui;
    ImFont* mono = sternbild::fonts().mono;

    // Keyboard: arrows move the selection while this pane has focus, or while
    // the command line is being edited (Bloomberg: type, arrow, Enter, never
    // leaving the line). The arrows are claimed for the pane every frame so
    // ImGui's own keyboard nav does not also walk a nav cursor through the
    // rows; Enter is claimed only when the command line is not editing, since
    // the field reads Enter itself. The command bar's ↑ ↓ buttons add their
    // step to the keys'.
    const bool focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
    int step = select_step_;
    if ((focused || command_active_) && !any_popup_open()) {
        const ImGuiID owner = ImGui::GetID("##instrument_keys");
        ImGui::SetKeyOwner(ImGuiKey_UpArrow, owner);
        ImGui::SetKeyOwner(ImGuiKey_DownArrow, owner);
        if (!command_active_) {
            ImGui::SetKeyOwner(ImGuiKey_Enter, owner);
            ImGui::SetKeyOwner(ImGuiKey_KeypadEnter, owner);
        }
        if (ImGui::IsKeyPressed(ImGuiKey_DownArrow, true)) step += 1;
        if (ImGui::IsKeyPressed(ImGuiKey_UpArrow, true)) step -= 1;
        if (!command_active_ && (ImGui::IsKeyPressed(ImGuiKey_Enter, false) ||
                                 ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)))
            enter_requested_ = true;
    }
    if (step != 0) apply_selection_step(step);
    if (!loader || installed <= 0) {
        faint_line("No instruments found. Drop a dylib + <name>.caliper.toml "
                   "into the instruments folder.");
        return;
    }
    // The instruments are the rows after the dashboards (rebuild_rows()).
    const std::vector<int> shown(rows_.begin() + (std::ptrdiff_t)project_rows_.size(), rows_.end());

    // An empty result keeps the header (the columns stay legible) and says
    // so in the body, instead of a blank pane.
    const ImVec2 size = shown.empty() ? kEmptyTableSize : ImVec2(0.0f, 0.0f);
    // Columns sit tight on their content, terminal style; the last column
    // takes the slack so the eye never crosses a gap to reach the next value.
    // ID auto-fits; VERSION leaves room for the sort chevron. No saved
    // settings: only the sort column was persisted, which reordered the
    // columns after a restart; the column order and the tag sort are fixed.
    if (sternbild::begin_table("##instruments", 5, size,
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
        sternbild::table_header_row();

        for (const int idx : shown) {
            const InstrumentEntry& e = loader->at(idx);
            const auto* saved = saved_row(ctx, idx);
            const bool selected = selected_demo_.empty() && idx == selected_;
            ImGui::PushID(idx);
            ImGui::TableNextRow(ImGuiTableRowFlags_None, metric::row);

            ImGui::TableNextColumn();
            const float cell_x = ImGui::GetCursorPosX();
            bool double_clicked = false;
            if (sternbild::table_row_selectable("##row", selected, &double_clicked)) {
                selected_ = idx;
                selected_demo_.clear();
            }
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
            cell_text(e.manifest.name.c_str(), ui, font_size::ui,
                      sternbild::row_text(selected, col::parchment));
            ImGui::TableNextColumn();
            cell_text(row_id(e, saved).c_str(), mono, font_size::mono,
                      sternbild::row_text(selected, col::secondary));
            ImGui::TableNextColumn();
            cell_text(e.manifest.version.c_str(), mono, font_size::mono,
                      sternbild::row_text(selected, col::parchment), true);
            ImGui::TableNextColumn();
            cell_text(e.manifest.tag.c_str(), ui, font_size::ui,
                      sternbild::row_text(selected, col::secondary));
            ImGui::TableNextColumn();
            draw_row_status(e, saved, selected, ctx);
            ImGui::PopID();
        }
        if (shown.empty())
            empty_row(("No instruments match \"" + command_ + "\".").c_str());
        sternbild::end_table();
    }
    // A dashboard's or demo's row scrolls into view in Projects on the next frame.
    if (selected_demo_.empty() &&
        std::find(project_rows_.begin(), project_rows_.end(), selected_) == project_rows_.end())
        scroll_to_selected_ = false;
}

void LandingScreen::draw_row_status(const InstrumentEntry& entry, const SavedRow* saved, bool selected, const Context& ctx) {
    if (saved_unavailable(ctx, entry)) {
        if (ctx.saved_loading)
            ImGui::ProgressBar(-static_cast<float>(ImGui::GetTime()), ImVec2(-1, ImGui::GetTextLineHeight()), "Loading");
        else
            ImGui::TextUnformatted(ctx.saved_error.c_str());
        row_status_[ctx.loader->saved_id(entry)] = ctx.saved_loading ? "Loading" : ctx.saved_error;
        return;
    }
    std::string status = status_word(entry.status);
    if (saved && saved->original) status += " · Original";
    if (saved && saved->dirty) status += " · unsaved";
    cell_text(status.c_str(), sternbild::fonts().ui, font_size::ui,
              sternbild::row_text(selected, status_colour(entry.status)));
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
// holding the one primary action (Fitts: a single target per pane, always in
// the same place and never scrolled out of reach by a long summary).
void LandingScreen::draw_inspector(const Context& ctx) {
    if (ctx.loader && ctx.stop_instrument) {
        for (const auto& closing : ctx.loader->closing_catalog_entries()) {
            ImGui::PushID(closing->manifest.id.c_str());
            ImGui::Text("Closing %s", closing->manifest.name.c_str());
            ImGui::SameLine();
            if (ImGui::Button("Stop")) ctx.stop_instrument(closing->manifest.id);
            ImGui::PopID();
        }
    }
    if (const DemoEntry* demo = find_selected_demo(ctx)) {
        draw_demo_inspector(*demo, ctx);
        return;
    }
    const InstrumentLoader* loader = ctx.loader;
    const bool any = loader && selected_ >= 0 && selected_ < loader->count();
    pane_header(kInspector,
                any ? loader->at(selected_).manifest.name.c_str() : "none selected",
                kKeyPane[2]);
    if (!any) {
        faint_line("Select a demo or instrument.");
        return;
    }
    const InstrumentEntry& e = loader->at(selected_);

    const auto* saved = saved_row(ctx, selected_);
    if (saved && saved->read_only) faint_line("Original. Make a copy to rename or remove it.");

    // The footer is the plate and a padding above and below it; the list
    // takes the rest of the pane.
    constexpr float kPlate = 24.0f;   // primary_button's documented height
    const float footer_h = kPlate + 2.0f * metric::pad;
    const float table_y = ImGui::GetCursorPosY();
    const float table_h =
        std::max(metric::row, ImGui::GetContentRegionAvail().y - footer_h);
    if (sternbild::begin_table("##inspector", 2, ImVec2(0.0f, table_h),
                               ImGuiTableFlags_SizingFixedFit)) {
        draw_inspector_rows(e, ctx);
        sternbild::end_table();
    }

    // Footer: the one ⏎ Launch plate, its key inside it, since Enter on the
    // table or the command line does the same. Disabled when the row cannot
    // launch, with the reason beside it in faint (honesty: a disabled control
    // says why); one line, cut with an ellipsis, since the STATUS row above
    // carries the full text. A quarantined instrument says instead what brings
    // it back: after a C++ exception (the stack unwound, nothing is corrupt) a
    // ⌘R Restart key button that unloads and relaunches it; after a signal
    // (memory may be corrupt) only a restart of Caliper itself.
    ImGui::SetCursorPosY(table_y + table_h + metric::pad);
    const bool ready = launchable(e) && !saved_unavailable(ctx, e);
    const float button_y = ImGui::GetCursorPosY();
    ImGui::BeginDisabled(!ready);
    if (sternbild::primary_button(saved ? "Open" : "Launch", ImVec2(0.0f, kPlate), key(kKeyEnter)))
        pending_launch_ = selected_;
    {
        const ImVec2 mn = ImGui::GetItemRectMin();
        const ImVec2 mx = ImGui::GetItemRectMax();
        item_rects_["inspector:primary"] = Rect4{{mn.x, mn.y, mx.x - mn.x, mx.y - mn.y}};
    }
    ImGui::EndDisabled();
    if (saved && ctx.file_action) draw_file_actions(*saved, ctx);
    if (!ready && loader->restartable(selected_)) {
        // key_button sits on the plate's text baseline, so the two share a
        // line without any offset here.
        ImGui::SameLine(0.0f, metric::gap);
        if (sternbild::key_button(key(kKeyRestart), "Restart"))
            pending_restart_ = selected_;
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

    pane_header(kInspector, d.title.c_str(), kKeyPane[2]);

    constexpr float kPlate = 24.0f;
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

    if (sternbild::begin_table("##inspector", 2, ImVec2(0.0f, table_h), ImGuiTableFlags_SizingFixedFit)) {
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

// Activity: what the machine is doing (running jobs, live) above what it did
// (the host log, newest last). Mono throughout so times and percentages sit
// in fixed columns.
void LandingScreen::draw_activity() {
    pane_header(kActivity, "this machine \xc2\xb7 newest first", kKeyPane[3]);
    ImFont* ui = sternbild::fonts().ui;
    ImFont* mono = sternbild::fonts().mono;
    ImGui::PushFont(mono, font_size::mono);

    bool any_running = false;
    for (const auto& v : caliper_host::host_job_system().views()) {
        if (!v.running) continue;
        any_running = true;
        char pct[8];
        std::snprintf(pct, sizeof pct, "%3d%%", (int)std::lround(v.progress * 100.0f));
        ImGui::PushStyleColor(ImGuiCol_Text, col::parchment);
        ImGui::TextUnformatted(pct);
        ImGui::SameLine(0.0f, metric::pad);
        ImGui::TextUnformatted(v.label.c_str());
        ImGui::PopStyleColor();
        if (!v.message.empty()) {
            ImGui::SameLine(0.0f, metric::pad);
            ImGui::PushStyleColor(ImGuiCol_Text, col::faint);
            ImGui::TextUnformatted(v.message.c_str());
            ImGui::PopStyleColor();
        }
    }
    if (any_running) ImGui::Separator();
    ImGui::PopFont();

    // The host log as a table (VS Code Output, Datadog log explorer), newest
    // first so the latest event is where the eye lands, with a relative WHEN
    // instead of a clock. Objects are paths and ids: never wrapped, so the
    // table scrolls sideways (ScrollX) rather than cutting them at the edge.
    if (log_.empty()) {
        faint_line("No activity.");
        return;
    }
    if (!sternbild::begin_table("##activity", 4, ImVec2(0.0f, 0.0f),
                                ImGuiTableFlags_SizingFixedFit |
                                    ImGuiTableFlags_ScrollX))
        return;
    // WHEN is as wide as its widest value ("59 min ago"), so the column never
    // jitters as the times tick over.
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
            cell_text(ago(std::max(0.0, now - line.time_sec)).c_str(), mono,
                      font_size::mono, col::faint);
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
// action is a key button in the command bar or a pane, so none appears twice
// (the panes' ⌘1–⌘4 are their header strips, which focus the pane on click).
void LandingScreen::draw_status_bar(const Context& ctx) {
    const auto& dev = caliper_host::device_info();
    static const uint64_t total_memory = physical_memory_bytes();

    sternbild::status_bar_begin();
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

    sternbild::status_bar_end();
}
