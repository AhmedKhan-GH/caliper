// page_runtime.cpp: the instrument page of Caliper Web (page_runtime.h). The app's BlueprintRuntime
// draws the open instrument from the mirror of the app's session (blueprint_mirror.h), which the
// snapshots of page.snapshot fill.
#include "page_runtime.h"

#include "blueprint_runtime/blueprint_mirror.h"
#include "blueprint_runtime/blueprint_runtime.h"
#include "live/live_views_scene.h"   // open_layer
#include "pages/loading_run.h"
#include "pages/project_loading.h"
#include "ui/sternbild_theme.h"
#include "ui/work_area.h"
#include "ui_piece/ui_imgui.h"   // draw_ui_loading_state

#include <caliper_builder/commands/command.h>
#include <caliper_builder/session/page_snapshot.h>
#include <caliper_builder/session/piece_library.h>
#include <caliper_builder/session/program_host.h>   // ProgramStatus

#include <emscripten/emscripten.h>
#include <imgui.h>
#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>

namespace caliper_web {
namespace {

namespace bp = caliper_builder::blueprint;
namespace cb = caliper_builder;
using nlohmann::json;

struct Page {
    explicit Page(CaliperCore* c, std::string id) : core(c), instrument(std::move(id)) {}
    CaliperCore* core = nullptr;
    std::string instrument;   // the instrument that the page's address names; empty: the open one
    caliper_host::BlueprintTextures textures;
    caliper_host::BlueprintRuntime runtime{textures};
    caliper_host::BlueprintMirror mirror;
    // The loading surfaces of the app's blueprint page, over the mirror's run: the run's status strip, the
    // cover of the whole instrument while it loads, and the stage that the cover reports.
    caliper_host::ProjectLoading load;
    std::string load_instrument;   // the instrument that `load` belongs to
    // The notices that the runtime shows now, from the last frame.
    std::map<std::string, cb::SnapshotNotice> notices;
    std::string answer = "connecting";   // the last answer's state: ok, or the refusal's code
    // Facts for Module.caliperStats.page.
    std::uint64_t snapshots = 0, frames_applied = 0, blueprints = 0, refused = 0;
    std::uint64_t last_bytes = 0;
    double last_decode_ms = 0.0, last_apply_ms = 0.0;
    double draw_ms_sum = 0.0;
    std::uint64_t frames = 0;
    ImRect area;   // where the instrument drew in the last frame
};
std::unique_ptr<Page> g_page;

// The runtime's notices follow the app's: a refusal shows as the panel's notice, and a notice that
// the app cleared is cleared with a success.
void sync_notices(Page& p) {
    const std::uint64_t gen = p.runtime.blueprint_generation();
    const auto& now = p.mirror.notices();
    for (const auto& [panel, n] : now) {
        const auto it = p.notices.find(panel);
        if (it != p.notices.end() && it->second.command == n.command && it->second.error.code == n.error.code &&
            it->second.error.message == n.error.message)
            continue;
        p.runtime.note_command_result(panel, n.command, cb::CommandResult::failure("", n.error), gen);
    }
    for (const auto& [panel, n] : p.notices)
        if (!now.count(panel)) p.runtime.note_command_result(panel, n.command, cb::CommandResult::success("", json::object()), gen);
    p.notices = now;
}

}  // namespace

void page_runtime_start(CaliperCore* core, const std::string& instrument) {
    g_page = std::make_unique<Page>(core, instrument);
    Page& p = *g_page;
    p.runtime.set_source(&p.mirror.panels());
    p.runtime.set_instruments(&p.mirror.events(), &p.mirror.run());
    p.runtime.set_instrument_state(&p.mirror.values(), &p.mirror.history());
    // The scenes of scene panels draw on the module's WebGPU renderer, as its own scene views do.
    p.runtime.set_scene_layer([core](std::unique_ptr<caliper_gfx::Backend>* owned, caliper_gfx::Backend** gfx,
                                     const caliper_gfx::ProgramDesc** programs, std::string* why) {
        return caliper_live_views::open_layer(core, "scenes", owned, gfx, programs, why);
    });
}

bool page_runtime_active() { return g_page != nullptr; }

void page_runtime_stop() { g_page.reset(); }

std::string page_runtime_request() {
    if (!g_page) return "{}";
    const Page& p = *g_page;
    json args = json::object();
    if (!p.instrument.empty()) args["instrument"] = p.instrument;
    if (!p.mirror.blueprint_version().empty()) args["known_blueprint"] = p.mirror.blueprint_version();
    if (!p.mirror.frame_version().empty()) args["known_frame"] = p.mirror.frame_version();
    if (const std::optional<std::int64_t> step = p.mirror.page_step()) args["cursor_step"] = *step;
    return args.dump();
}

bool page_runtime_apply(const std::string& envelope_json, std::string* why) {
    if (!g_page) {
        *why = "the page has not started";
        return false;
    }
    Page& p = *g_page;
    const double t0 = emscripten_get_now();
    const json env = json::parse(envelope_json, nullptr, false);
    if (!env.is_object()) {
        *why = "the answer is not a JSON object";
        return false;
    }
    ++p.snapshots;
    p.last_bytes = envelope_json.size();
    if (!env.value("ok", false)) {
        const json err = env.value("error", json::object());
        p.answer = err.is_object() ? err.value("code", std::string("error")) : std::string("error");
        ++p.refused;
        *why = p.answer;
        return false;
    }
    cb::PageSnapshotDecode decoded = cb::page_snapshot_from_json(env.value("result", json::object()));
    const double t1 = emscripten_get_now();
    if (!decoded.ok()) {
        *why = decoded.why;
        return false;
    }
    const caliper_host::BlueprintMirror::Applied applied = p.mirror.apply(std::move(decoded.snapshot));
    if (!applied.why.empty()) {
        *why = applied.why;
        return false;
    }
    p.answer = "ok";
    if (applied.blueprint) {
        ++p.blueprints;
        p.notices.clear();
        // Another instrument starts its own load, as the app's page selects one when its instrument changes.
        if (p.mirror.instrument() != p.load_instrument) {
            p.load = caliper_host::ProjectLoading{};
            p.load_instrument = p.mirror.instrument();
        }
        if (p.mirror.blueprint()) p.runtime.set_blueprint(*p.mirror.blueprint());
        else p.runtime.clear_blueprint();
    }
    if (applied.frame) {
        ++p.frames_applied;
        sync_notices(p);
    }
    p.last_decode_ms = t1 - t0;
    p.last_apply_ms = emscripten_get_now() - t1;
    return true;
}

void page_runtime_draw(float w, float h, float scale) {
    (void)w;
    (void)h;
    (void)scale;
    Page& p = *g_page;
    const double t0 = emscripten_get_now();
    const std::optional<bp::Blueprint>& blueprint = p.mirror.blueprint();
    // The page bar, as the app's instrument pages begin theirs, with the instrument's title where the app
    // writes it.
    if (sternbild::page_bar_begin()) {
        std::string title = p.instrument;
        if (blueprint && blueprint->instrument.title && !blueprint->instrument.title->empty())
            title = *blueprint->instrument.title;
        ImGui::PushStyleColor(ImGuiCol_Text, sternbild::col::secondary);
        ImGui::TextUnformatted(title.c_str());
        ImGui::PopStyleColor();
        ImGui::EndMainMenuBar();
    }
    // The status bar: the page's facts, as the app's blueprint page gives its own.
    sternbild::status_bar_begin();
    sternbild::status_item("WEBGPU");
    if (blueprint) {
        char text[64];
        const std::size_t panels = blueprint->panels.size(), sources = blueprint->sources.size();
        std::snprintf(text, sizeof text, panels == 1 ? "%zu panel" : "%zu panels", panels);
        sternbild::status_item(text);
        std::snprintf(text, sizeof text, sources == 1 ? "%zu source" : "%zu sources", sources);
        sternbild::status_item(text);
        if (blueprint->instrument.layout_locked.value_or(false)) sternbild::status_item("layout locked");
    }
    if (p.answer != "ok") sternbild::status_item(p.answer.c_str(), sternbild::col::bronze);
    sternbild::status_bar_end();

    // The instrument over the work area that the bars leave, as the app's blueprint page draws it.
    const ImRect area = caliper_host::work_area();
    p.area = area;
    ImGui::SetNextWindowPos(area.Min);
    ImGui::SetNextWindowSize(area.GetSize());
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, sternbild::col::ground);
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus |
                                   ImGuiWindowFlags_NoNavFocus | ImGuiWindowFlags_NoScrollWithMouse;
    if (ImGui::Begin("##caliper.page", nullptr, flags)) {
        if (blueprint && !p.mirror.open_in_app()) {
            // A saved instrument that the app does not have open: the banner of the page that this one
            // replaces, in the same words, over the panels' data as panel.data reads it. A panel without
            // data shows that page's state of such a panel, in its words, not a source's.
            caliper_host::LoadingRun loading_run(&p.mirror.run(),
                caliper_host::LoadSurface{"Instrument not open in the app", "shows data when it is open in the app",
                                          0, 0, false, true});
            ImRect shown = area;
            const char* text = "The app does not have this instrument open. It shows data when the instrument is open in the app.";
            const float h = ImGui::GetFrameHeight();
            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->AddRectFilled(area.Min, ImVec2(area.Max.x, area.Min.y + h), sternbild::col::plate);
            dl->AddText(ImVec2(area.Min.x + sternbild::metric::pad, area.Min.y + (h - ImGui::GetFontSize()) * 0.5f),
                        sternbild::col::secondary, text);
            shown.Min.y += h;
            p.runtime.draw(shown, caliper_host::house_blueprint_look());
        } else if (blueprint) {
            // The open instrument, with the loading surfaces of the app's blueprint page: the run's status
            // above the panels while the blueprint reads a live source, and one cover over the whole
            // instrument while it loads, from the mirror's run and the load facts of the snapshot.
            caliper_host::LoadingRun loading_run(&p.mirror.run());
            std::optional<caliper_host::LoadSurface> status;
            if (caliper_host::ProjectLoading::live_sources(*blueprint))
                status = p.load.run_status(p.mirror.load_state(), p.mirror.run().state().attached);
            p.load.draw_instrument(p.runtime, area, caliper_host::house_blueprint_look(), status,
                                   caliper_host::LoadFacts{true, p.mirror.load_shaders()});
        } else {
            // Before the first snapshot: the loading state that the runtime's panels show.
            caliper_ui::draw_ui_loading_state(area.Min, area.Max, caliper::SourceGate{}, caliper_ui::sternbild_ui_look());
        }
    }
    ImGui::End();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(3);
    p.draw_ms_sum += emscripten_get_now() - t0;
    ++p.frames;
}

std::string page_runtime_stats() {
    if (!g_page) return "{}";
    const Page& p = *g_page;
    json panels = json::object();
    if (p.mirror.blueprint())
        for (const bp::Panel& panel : p.mirror.blueprint()->panels)
            panels[panel.id] = {{"notice", p.runtime.panel_notice(panel.id)},
                                {"phase", static_cast<int>(p.runtime.panel_phase(panel.id))},
                                {"prepared", p.runtime.prepared(panel.id) != nullptr}};
    // The draw halves of the programs of the scene panels, as the runtime's draw host reports them.
    json programs = json::array();
    for (const cb::ProgramStatus& st : caliper_host::app_draw_status_host()->status()) {
        json item = {{"id", st.id}, {"state", st.state}};
        if (st.draw) {
            item["draw"] = {{"state", st.draw->state}, {"draws", st.draw->draws}, {"instances", st.draw->instances},
                            {"resource_step", st.draw->resource_step ? json(*st.draw->resource_step) : json()}};
            if (st.draw->error) item["draw"]["error"] = st.draw->error->code + ": " + st.draw->error->message;
        }
        if (st.error) item["error"] = st.error->code + ": " + st.error->message;
        programs.push_back(std::move(item));
    }
    // The layout of the last draw, relative to the instrument's area, as the app's tools report theirs.
    json layout = json::array();
    for (const caliper_host::BlueprintLayoutPanel& l : p.runtime.layout().panels)
        layout.push_back({{"id", l.id}, {"control", l.control}, {"tab", l.tab},
                          {"rect", {{"x", l.rect.x - p.area.Min.x}, {"y", l.rect.y - p.area.Min.y}, {"w", l.rect.w}, {"h", l.rect.h}}}});
    // The values of the blueprint's states as the page holds them now, the person's own changes included.
    json states = json::object();
    if (p.mirror.blueprint())
        for (const bp::StateVar& sv : p.mirror.blueprint()->states) {
            bp::Reference ref;
            ref.kind = bp::Reference::Kind::state;
            ref.target = sv.id;
            states[sv.id] = g_page->mirror.values().value(ref);
        }
    return json{{"answer", p.answer},
                {"states", std::move(states)},
                {"programs", std::move(programs)},
                {"layout", std::move(layout)},
                {"instrument", p.mirror.instrument()},
                {"openInApp", p.mirror.open_in_app()},
                {"blueprintVersion", p.mirror.blueprint_version()},
                {"frameVersion", p.mirror.frame_version()},
                {"snapshots", p.snapshots},
                {"framesApplied", p.frames_applied},
                {"blueprints", p.blueprints},
                {"refused", p.refused},
                {"lastBytes", p.last_bytes},
                {"lastDecodeMs", p.last_decode_ms},
                {"lastApplyMs", p.last_apply_ms},
                {"frames", p.frames},
                {"drawMs", p.frames ? p.draw_ms_sum / static_cast<double>(p.frames) : 0.0},
                {"covered", p.runtime.page_covered()},
                {"area", {p.area.Min.x, p.area.Min.y, p.area.GetWidth(), p.area.GetHeight()}},
                {"panels", std::move(panels)}}
        .dump();
}

// The pieces of the last snapshot, for the runtime's workspace pieces below; null before the start.
const caliper_builder::MemoryWorkspacePieces* page_pieces() { return g_page ? &g_page->mirror.pieces() : nullptr; }

}  // namespace caliper_web

namespace caliper_host {

namespace {

// The runtime's workspace pieces in the module: the pieces of the last snapshot, whatever the
// workspace's name (blueprint_runtime.h: a host without the folder links its own definition).
class PagePieces final : public caliper_builder::WorkspacePieces {
public:
    caliper_builder::FoundPiece find(std::string_view name, std::optional<std::uint32_t> version) const override {
        static const caliper_builder::MemoryWorkspacePieces none;
        const caliper_builder::MemoryWorkspacePieces* pieces = caliper_web::page_pieces();
        return pieces ? pieces->find(name, version) : none.find(name, version);
    }
};

}  // namespace

std::unique_ptr<caliper_builder::WorkspacePieces> workspace_pieces(const std::string& workspace) {
    (void)workspace;
    return std::make_unique<PagePieces>();
}

}  // namespace caliper_host

extern "C" {

// Applies one answer of page.snapshot: the command's whole envelope, as JSON text, so that its 64-bit
// numbers reach the module as written. 1 when the page took it.
EMSCRIPTEN_KEEPALIVE int caliper_views_page_apply(const char* envelope_json) {
    std::string why;
    if (!envelope_json) return 0;
    if (caliper_web::page_runtime_apply(envelope_json, &why)) return 1;
    std::fprintf(stderr, "page.snapshot: %s\n", why.c_str());
    return 0;
}

// The arguments of the page's next page.snapshot, as JSON text: the versions it holds and its own held
// cursor. The caller frees the text with free().
EMSCRIPTEN_KEEPALIVE char* caliper_views_page_request() {
    const std::string args = caliper_web::page_runtime_request();
    char* out = static_cast<char*>(std::malloc(args.size() + 1));
    if (out) std::memcpy(out, args.c_str(), args.size() + 1);
    return out;
}

}  // extern "C"
